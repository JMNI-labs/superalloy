//! Offload-aware GDSF-clock prefix checkpoint tree, 4-page contiguous `PageId` allocator,
//! `compact_ancestor`, and fence-gated physical ID retirement.

use std::collections::{BTreeSet, HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::TemperError;
use crate::hash::{PrefixHistory, PrefixKey};

/// Contiguous run alignment for `attn_mpp` (prevents 10-14% scattered-page verify penalty).
pub const CONTIGUOUS_RUN_PAGES: usize = 4;
/// Batch size for coalesced ascending-order page returns.
pub const FREE_SORT_BATCH: usize = 64;

/// Logical KV page identifier indexing all `KV_PAGES` planes on a rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PageId(pub u32);

/// ContinuationPool snapshot row identifier (`0` is reserved for the immutable null row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SnapshotId(pub u32);

/// Unique identifier for a GPU-resident prefix checkpoint node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CheckpointId(pub u64);

/// Monotonic GPU completion fence value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Fence(pub u64);

/// Eviction retention role ordering (`Endpoint < Message < Anchor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum RetentionRole {
    Endpoint = 0,
    Message = 1,
    Anchor = 2,
}

impl RetentionRole {
    #[inline]
    fn gdsf_weight(self) -> f64 {
        match self {
            RetentionRole::Endpoint => 1.0,
            RetentionRole::Message => 4.0,
            RetentionRole::Anchor => 16.0,
        }
    }
}

/// Physical resources retired logically at eviction/compaction, held until `completed_fence >= retire_after`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetiredResources {
    pub pages: Vec<PageId>,
    pub snapshot: Option<SnapshotId>,
    pub retire_after: Fence,
}

/// Contiguous 4-page aligned `PageId` allocator.
///
/// Groups free `PageId`s into 4-page aligned runs (`id % 4 == 0`) so multi-page allocations
/// return contiguous aligned blocks for `attn_mpp`, and buffers freed pages into ascending
/// sorted batches of up to 64 blocks to preserve contiguity.
#[derive(Debug, Clone)]
pub struct ContiguousPageAllocator {
    total_pages: u32,
    /// Aligned 4-page run bases (`base % 4 == 0`, meaning `[base, base+1, base+2, base+3]` are all free).
    free_quads: BTreeSet<u32>,
    /// Individual free pages not currently part of a full aligned 4-page quad.
    free_singles: BTreeSet<u32>,
    /// Staging buffer for ascending-order coalescing of freed pages.
    pending_free: Vec<PageId>,
}

impl ContiguousPageAllocator {
    pub fn new(total_pages: u32) -> Self {
        let mut free_quads = BTreeSet::new();
        let mut free_singles = BTreeSet::new();
        let full_quads = total_pages / (CONTIGUOUS_RUN_PAGES as u32);
        for q in 0..full_quads {
            free_quads.insert(q * (CONTIGUOUS_RUN_PAGES as u32));
        }
        for p in (full_quads * (CONTIGUOUS_RUN_PAGES as u32))..total_pages {
            free_singles.insert(p);
        }
        Self {
            total_pages,
            free_quads,
            free_singles,
            pending_free: Vec::new(),
        }
    }

    pub fn total_pages(&self) -> u32 {
        self.total_pages
    }

    pub fn free_count(&self) -> usize {
        self.free_quads.len() * CONTIGUOUS_RUN_PAGES
            + self.free_singles.len()
            + self.pending_free.len()
    }

    pub fn free_quad_count(&self) -> usize {
        self.free_quads.len()
    }

    /// Flush buffered frees in ascending order, coalescing completed 4-page aligned quads.
    pub fn flush_pending_frees(&mut self) {
        if self.pending_free.is_empty() {
            return;
        }
        self.pending_free.sort_unstable();
        let drained = std::mem::take(&mut self.pending_free);
        for pid in drained {
            debug_assert!(pid.0 < self.total_pages);
            self.free_singles.insert(pid.0);
            let quad_base = pid.0 - (pid.0 % CONTIGUOUS_RUN_PAGES as u32);
            if quad_base + (CONTIGUOUS_RUN_PAGES as u32) <= self.total_pages
                && (0..CONTIGUOUS_RUN_PAGES as u32).all(|off| self.free_singles.contains(&(quad_base + off)))
            {
                for off in 0..CONTIGUOUS_RUN_PAGES as u32 {
                    self.free_singles.remove(&(quad_base + off));
                }
                self.free_quads.insert(quad_base);
            }
        }
    }

    /// Return freed pages to the allocator. Coalesces in ascending order in batches of 64.
    pub fn free_pages(&mut self, pages: impl IntoIterator<Item = PageId>) {
        self.pending_free.extend(pages);
        if self.pending_free.len() >= FREE_SORT_BATCH {
            self.flush_pending_frees();
        }
    }

    /// Allocate `count` pages, prioritizing 4-page aligned contiguous runs.
    pub fn alloc(&mut self, count: usize) -> Option<Vec<PageId>> {
        if count == 0 {
            return Some(Vec::new());
        }
        if self.free_count() < count {
            return None;
        }
        if !self.pending_free.is_empty() {
            self.flush_pending_frees();
        }
        let mut out = Vec::with_capacity(count);

        // 1. Satisfy full 4-page chunks directly from aligned quads.
        while out.len() + CONTIGUOUS_RUN_PAGES <= count {
            if let Some(base) = self.free_quads.pop_first() {
                for off in 0..CONTIGUOUS_RUN_PAGES as u32 {
                    out.push(PageId(base + off));
                }
            } else {
                break;
            }
        }

        // 2. Satisfy remaining (< 4, or if quads exhausted) from singles first, splitting a quad only when needed.
        while out.len() < count {
            if let Some(p) = self.free_singles.pop_first() {
                out.push(PageId(p));
            } else if let Some(base) = self.free_quads.pop_first() {
                let need = (count - out.len()).min(CONTIGUOUS_RUN_PAGES);
                for off in 0..need as u32 {
                    out.push(PageId(base + off));
                }
                for off in (need as u32)..(CONTIGUOUS_RUN_PAGES as u32) {
                    self.free_singles.insert(base + off);
                }
            } else {
                // Rollback shouldn't happen due to free_count check above.
                self.free_pages(out);
                return None;
            }
        }
        Some(out)
    }
}

/// Snapshot row free-list allocator (`1..=total_snapshot_rows`, never returning null row `0`).
#[derive(Debug, Clone)]
pub struct SnapshotAllocator {
    free: BTreeSet<u32>,
    total: u32,
}

impl SnapshotAllocator {
    pub fn new(first_snapshot_row: u32, count: u32) -> Result<Self, TemperError> {
        if first_snapshot_row == 0 {
            return Err(TemperError::Checkpoint(
                "snapshot rows must start >= 1 (row 0 is the immutable null row)".to_string(),
            ));
        }
        let mut free = BTreeSet::new();
        for i in 0..count {
            free.insert(first_snapshot_row + i);
        }
        Ok(Self { free, total: count })
    }

    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    pub fn total_count(&self) -> u32 {
        self.total
    }

    pub fn alloc(&mut self) -> Option<SnapshotId> {
        self.free.pop_first().map(SnapshotId)
    }

    pub fn free(&mut self, id: SnapshotId) {
        debug_assert!(id.0 > 0);
        self.free.insert(id.0);
    }
}

/// Immutable GPU-resident prefix checkpoint node inside [`PrefixCheckpointTree`].
#[derive(Debug, Clone)]
pub struct CheckpointNode {
    pub id: CheckpointId,
    pub key: PrefixKey,
    pub bucket_digest: [u8; 16],
    pub parent: Option<CheckpointId>,
    pub children: Vec<CheckpointId>,
    pub tail_pages: Vec<PageId>,
    pub snapshot: SnapshotId,
    pub role: RetentionRole,
    pub direct_pins: u32,
    pub access_count: u64,
    pub last_touch_tick: u64,
    pub gdsf_priority: f64,
    pub ready_after: Fence,
    /// Optional trailing token IDs (`max_ngram_order - 1`) ending at this checkpoint boundary.
    pub trailing_tokens: Vec<u32>,
}

impl CheckpointNode {
    pub fn child_count(&self) -> usize {
        self.children.len()
    }
}

/// Outcome of one GDSF-clock eviction step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvictionAction {
    /// Unpinned leaf removed; both its tail pages and snapshot enter fence-gated retirement.
    LeafRemoved {
        evicted: CheckpointId,
        key: PrefixKey,
        retired_pages: usize,
        retired_snapshot: SnapshotId,
    },
    /// Unpinned single-child ancestor compacted: `tail_pages` transferred to `heir`,
    /// and ONLY the ancestor's `SnapshotId` enters fence-gated retirement.
    AncestorCompacted {
        compacted: CheckpointId,
        key: PrefixKey,
        heir: CheckpointId,
        heir_key: PrefixKey,
        transferred_pages: usize,
        retired_snapshot: SnapshotId,
    },
}

/// Lookup match returned by O(1) bucket scan on [`PrefixCheckpointTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointMatch {
    pub id: CheckpointId,
    pub key: PrefixKey,
    pub snapshot: SnapshotId,
    pub full_page_chain: Vec<PageId>,
    pub trailing_tokens: Vec<u32>,
}

/// Match returned when a request's prefix key chain hits a compacted ancestor whose
/// KV pages are still resident inside a live descendant's `tail_pages` (#1482).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactedBranchMatch {
    /// Prefix key of the compacted ancestor.
    pub key: PrefixKey,
    /// Live descendant checkpoint currently owning the ancestor's pages.
    pub heir_id: CheckpointId,
    /// Token boundary of the compacted ancestor.
    pub consumed_tokens: u64,
    /// Number of leading pages in the heir's `tail_pages` that belong to the ancestor.
    pub pages_to_split: usize,
    /// Original retention role of the compacted ancestor.
    pub retention_role: RetentionRole,
}

/// Internal reverse-index entry from a compacted ancestor key to its live heir.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CompactedAncestorEntry {
    key: PrefixKey,
    heir_id: CheckpointId,
    consumed_tokens: u64,
    split_pages: usize,
    retention_role: RetentionRole,
    bucket_digest: [u8; 16],
    trailing_tokens: Vec<u32>,
}

/// Offload-aware GDSF-clock prefix checkpoint tree managing GPU UMA checkpoints,
/// 4-page contiguous page allocation, `compact_ancestor`, zero-copy prefix split, and
/// fence-gated physical ID retirement.
#[derive(Debug)]
pub struct PrefixCheckpointTree {
    page_tokens: u64,
    page_bytes: u64,
    row_bytes: u64,
    next_id: u64,
    tick: u64,
    gdsf_clock: f64,
    completed_fence: Fence,
    nodes: HashMap<CheckpointId, CheckpointNode>,
    by_key: HashMap<PrefixKey, CheckpointId>,
    /// O(1) lookup buckets keyed by aligned 64-token boundary digest.
    buckets: HashMap<[u8; 16], Vec<CheckpointId>>,
    /// Reverse index from compacted ancestor `PrefixKey` -> live heir carrying its pages.
    compacted: HashMap<PrefixKey, CompactedAncestorEntry>,
    pub pages: ContiguousPageAllocator,
    pub snapshots: SnapshotAllocator,
    retired: VecDeque<RetiredResources>,
}

impl PrefixCheckpointTree {
    pub fn new(
        page_tokens: u64,
        page_bytes: u64,
        row_bytes: u64,
        total_pages: u32,
        first_snapshot_row: u32,
        total_snapshots: u32,
    ) -> Result<Self, TemperError> {
        if !matches!(page_tokens, 16 | 32 | 64 | 128 | 256) {
            return Err(TemperError::Checkpoint(format!(
                "invalid page_tokens {page_tokens}"
            )));
        }
        let snapshots = SnapshotAllocator::new(first_snapshot_row, total_snapshots)?;
        Ok(Self {
            page_tokens,
            page_bytes: page_bytes.max(1),
            row_bytes: row_bytes.max(1),
            next_id: 1,
            tick: 0,
            gdsf_clock: 0.0,
            completed_fence: Fence(0),
            nodes: HashMap::new(),
            by_key: HashMap::new(),
            buckets: HashMap::new(),
            compacted: HashMap::new(),
            pages: ContiguousPageAllocator::new(total_pages),
            snapshots,
            retired: VecDeque::new(),
        })
    }

    pub fn completed_fence(&self) -> Fence {
        self.completed_fence
    }

    pub fn gdsf_clock(&self) -> f64 {
        self.gdsf_clock
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn pending_retired_count(&self) -> usize {
        self.retired.len()
    }

    pub fn get(&self, id: CheckpointId) -> Option<&CheckpointNode> {
        self.nodes.get(&id)
    }

    pub fn id_for_key(&self, key: &PrefixKey) -> Option<CheckpointId> {
        self.by_key.get(key).copied()
    }

    /// Publish an immutable checkpoint owning `tail_pages` and `snapshot`.
    ///
    /// Strictly validates `tail_pages.len() == consumed / page_tokens - parent_consumed / page_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn publish(
        &mut self,
        parent: Option<CheckpointId>,
        key: PrefixKey,
        bucket_digest: [u8; 16],
        tail_pages: Vec<PageId>,
        snapshot: SnapshotId,
        role: RetentionRole,
        ready_after: Fence,
    ) -> Result<CheckpointId, TemperError> {
        if snapshot.0 == 0 {
            return Err(TemperError::Checkpoint(
                "cannot publish checkpoint with null SnapshotId(0)".to_string(),
            ));
        }
        let parent_consumed = if let Some(pid) = parent {
            let pnode = self.nodes.get(&pid).ok_or_else(|| {
                TemperError::Checkpoint(format!("parent checkpoint {pid:?} does not exist"))
            })?;
            if key.consumed_tokens < pnode.key.consumed_tokens {
                return Err(TemperError::Checkpoint(format!(
                    "child consumed_tokens ({}) < parent consumed_tokens ({})",
                    key.consumed_tokens, pnode.key.consumed_tokens
                )));
            }
            pnode.key.consumed_tokens
        } else {
            0
        };

        let expected_tail_pages =
            (key.consumed_tokens / self.page_tokens) - (parent_consumed / self.page_tokens);
        if tail_pages.len() as u64 != expected_tail_pages {
            return Err(TemperError::Checkpoint(format!(
                "tail_pages.len() ({}) != expected ({expected_tail_pages}) for consumed={} parent={parent_consumed} page_tokens={}",
                tail_pages.len(),
                key.consumed_tokens,
                self.page_tokens
            )));
        }

        if let Some(&existing_id) = self.by_key.get(&key) {
            // Existing checkpoint for identical key: keep existing, caller should release duplicate resources.
            return Err(TemperError::Checkpoint(format!(
                "checkpoint for key {:?} already published as {existing_id:?}",
                key
            )));
        }

        self.tick += 1;
        let id = CheckpointId(self.next_id);
        self.next_id += 1;

        let size_units = self.node_size_units(tail_pages.len());
        let priority = self.gdsf_clock + role.gdsf_weight() / size_units;

        let node = CheckpointNode {
            id,
            key,
            bucket_digest,
            parent,
            children: Vec::new(),
            tail_pages,
            snapshot,
            role,
            direct_pins: 0,
            access_count: 1,
            last_touch_tick: self.tick,
            gdsf_priority: priority,
            ready_after,
            trailing_tokens: Vec::new(),
        };

        if let Some(pid) = parent {
            if let Some(pnode) = self.nodes.get_mut(&pid) {
                pnode.children.push(id);
            }
        }
        self.by_key.insert(key, id);
        self.buckets.entry(bucket_digest).or_default().push(id);
        // A live node supersedes any compacted reverse-index entry for the same prefix key.
        self.compacted.remove(&key);
        self.nodes.insert(id, node);
        Ok(id)
    }

    /// Attach trailing token IDs (`max_ngram_order - 1`) to a published checkpoint node.
    pub fn set_trailing_tokens(
        &mut self,
        id: CheckpointId,
        trailing_tokens: Vec<u32>,
    ) -> Result<(), TemperError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or_else(|| TemperError::Checkpoint(format!("unknown checkpoint {id:?}")))?;
        node.trailing_tokens = trailing_tokens;
        Ok(())
    }

    fn node_size_units(&self, tail_pages_len: usize) -> f64 {
        let bytes = (tail_pages_len as u64)
            .saturating_mul(self.page_bytes)
            .saturating_add(self.row_bytes);
        (bytes as f64 / self.row_bytes as f64).max(1.0)
    }

    /// Pin a checkpoint against leaf eviction and ancestor compaction.
    pub fn pin(&mut self, id: CheckpointId) -> Result<(), TemperError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or_else(|| TemperError::Checkpoint(format!("unknown checkpoint {id:?}")))?;
        node.direct_pins = node
            .direct_pins
            .checked_add(1)
            .ok_or_else(|| TemperError::Checkpoint("pin count overflow".to_string()))?;
        Ok(())
    }

    /// Unpin a checkpoint.
    pub fn unpin(&mut self, id: CheckpointId) -> Result<(), TemperError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or_else(|| TemperError::Checkpoint(format!("unknown checkpoint {id:?}")))?;
        if node.direct_pins == 0 {
            return Err(TemperError::Checkpoint(format!(
                "unpin underflow on checkpoint {id:?}"
            )));
        }
        node.direct_pins -= 1;
        Ok(())
    }

    /// Record reuse of a checkpoint, updating its GDSF-clock priority.
    pub fn touch(&mut self, id: CheckpointId) -> Result<(), TemperError> {
        self.tick += 1;
        let tick = self.tick;
        let clock = self.gdsf_clock;
        let page_bytes = self.page_bytes;
        let row_bytes = self.row_bytes;

        let node = self
            .nodes
            .get_mut(&id)
            .ok_or_else(|| TemperError::Checkpoint(format!("unknown checkpoint {id:?}")))?;
        node.access_count += 1;
        node.last_touch_tick = tick;
        let bytes = (node.tail_pages.len() as u64)
            .saturating_mul(page_bytes)
            .saturating_add(row_bytes);
        let size_units = (bytes as f64 / row_bytes as f64).max(1.0);
        node.gdsf_priority =
            clock + (node.role.gdsf_weight() * (node.access_count as f64)) / size_units;
        Ok(())
    }

    /// Reconstruct the complete ascending page chain from root to `id`.
    pub fn full_page_chain(&self, id: CheckpointId) -> Result<Vec<PageId>, TemperError> {
        let mut segments: Vec<&[PageId]> = Vec::new();
        let mut cursor = Some(id);
        let mut total = 0usize;
        while let Some(cid) = cursor {
            let node = self
                .nodes
                .get(&cid)
                .ok_or_else(|| TemperError::Checkpoint(format!("broken parent link {cid:?}")))?;
            total += node.tail_pages.len();
            segments.push(&node.tail_pages);
            cursor = node.parent;
        }
        let mut chain = Vec::with_capacity(total);
        for seg in segments.into_iter().rev() {
            chain.extend_from_slice(seg);
        }
        Ok(chain)
    }

    /// O(1)-bucket longest-prefix lookup against `history` for checkpoints ready by `completed_fence`.
    pub fn lookup(&self, history: &PrefixHistory) -> Option<CheckpointMatch> {
        self.lookup_up_to(history, history.len() as usize)
    }

    /// O(1)-bucket longest-prefix lookup against `history` capped at `max_consumed` tokens
    /// for checkpoints ready by `completed_fence`.
    pub fn lookup_up_to(
        &self,
        history: &PrefixHistory,
        max_consumed: usize,
    ) -> Option<CheckpointMatch> {
        if self.buckets.is_empty() {
            return None;
        }
        let max_len = history.len().min(max_consumed as u64);
        if max_len == 0 {
            return None;
        }
        for (_boundary, bucket_digest) in history.bucket_digests_descending(max_len, 0) {
            let Some(candidates) = self.buckets.get(&bucket_digest) else {
                continue;
            };
            let mut best: Option<&CheckpointNode> = None;
            for &cid in candidates {
                let Some(node) = self.nodes.get(&cid) else {
                    continue;
                };
                if node.ready_after > self.completed_fence {
                    continue;
                }
                if node.key.consumed_tokens > max_len {
                    continue;
                }
                if let Some(best_node) = best {
                    if node.key.consumed_tokens <= best_node.key.consumed_tokens {
                        continue;
                    }
                }
                if history.key_at(node.key.consumed_tokens) == Some(node.key) {
                    best = Some(node);
                }
            }
            if let Some(winner) = best {
                let chain = self.full_page_chain(winner.id).ok()?;
                return Some(CheckpointMatch {
                    id: winner.id,
                    key: winner.key,
                    snapshot: winner.snapshot,
                    full_page_chain: chain,
                    trailing_tokens: winner.trailing_tokens.clone(),
                });
            }
        }
        None
    }

    /// Find the deepest compacted ancestor among `prefix_keys` whose heir is still live in the tree.
    ///
    /// `prefix_keys` may contain a request's prefix key chain in any order; ordering does not
    /// affect selection because the deepest matching `consumed_tokens` wins.
    pub fn lookup_compacted_ancestor(
        &self,
        prefix_keys: &[PrefixKey],
    ) -> Option<CompactedBranchMatch> {
        let mut best: Option<&CompactedAncestorEntry> = None;
        for key in prefix_keys {
            let Some(entry) = self.compacted.get(key) else {
                continue;
            };
            if !self.nodes.contains_key(&entry.heir_id) {
                continue;
            }
            if entry.split_pages == 0 {
                continue;
            }
            let deeper = match best {
                None => true,
                Some(cur) => entry.consumed_tokens > cur.consumed_tokens,
            };
            if deeper {
                best = Some(entry);
            }
        }
        best.map(|entry| CompactedBranchMatch {
            key: entry.key,
            heir_id: entry.heir_id,
            consumed_tokens: entry.consumed_tokens,
            pages_to_split: entry.split_pages,
            retention_role: entry.retention_role,
        })
    }

    /// Zero-copy split a previously compacted ancestor back out of its live heir (#1482).
    ///
    /// Drains the ancestor's leading `split_pages` out of `heir.tail_pages` in place (zero KV page
    /// allocation or payload copy), re-inserts the ancestor node between the heir's old parent and
    /// the heir, attaches `restored_snapshot`, and removes `key` from the compacted reverse index.
    pub fn split_compacted_ancestor(
        &mut self,
        key: PrefixKey,
        heir_id: CheckpointId,
        consumed_tokens: u64,
        restored_snapshot: SnapshotId,
        retention_role: RetentionRole,
    ) -> Result<CheckpointId, TemperError> {
        if restored_snapshot.0 == 0 {
            return Err(TemperError::Checkpoint(
                "cannot split ancestor with null SnapshotId(0)".to_string(),
            ));
        }
        if key.consumed_tokens != consumed_tokens {
            return Err(TemperError::Checkpoint(format!(
                "split key consumed_tokens ({}) != consumed_tokens argument ({consumed_tokens})",
                key.consumed_tokens
            )));
        }
        let entry = self.compacted.get(&key).cloned().ok_or_else(|| {
            TemperError::Checkpoint(format!(
                "prefix key {key:?} is not a tracked compacted ancestor"
            ))
        })?;
        if entry.heir_id != heir_id || entry.consumed_tokens != consumed_tokens {
            return Err(TemperError::Checkpoint(format!(
                "compacted ancestor index mismatch for {key:?}: expected heir {:?} at consumed {}, got heir {heir_id:?} at consumed {consumed_tokens}",
                entry.heir_id, entry.consumed_tokens
            )));
        }

        let (heir_consumed, old_parent, parent_consumed, heir_ready_after, heir_len) = {
            let heir = self.nodes.get(&heir_id).ok_or_else(|| {
                TemperError::Checkpoint(format!("heir checkpoint {heir_id:?} is not live"))
            })?;
            let parent_consumed = match heir.parent {
                None => 0,
                Some(pid) => self
                    .nodes
                    .get(&pid)
                    .ok_or_else(|| {
                        TemperError::Checkpoint(format!(
                            "broken parent link {pid:?} for heir {heir_id:?}"
                        ))
                    })?
                    .key
                    .consumed_tokens,
            };
            (
                heir.key.consumed_tokens,
                heir.parent,
                parent_consumed,
                heir.ready_after,
                heir.tail_pages.len(),
            )
        };

        if consumed_tokens <= parent_consumed || consumed_tokens >= heir_consumed {
            return Err(TemperError::Checkpoint(format!(
                "split consumed_tokens ({consumed_tokens}) must lie strictly between parent consumed ({parent_consumed}) and heir consumed ({heir_consumed})"
            )));
        }
        let split_pages = ((consumed_tokens / self.page_tokens)
            - (parent_consumed / self.page_tokens)) as usize;
        if split_pages == 0 || split_pages > heir_len {
            return Err(TemperError::Checkpoint(format!(
                "split_pages ({split_pages}) must be in 1..={heir_len} for heir {heir_id:?}"
            )));
        }
        if split_pages != entry.split_pages {
            return Err(TemperError::Checkpoint(format!(
                "split_pages ({split_pages}) disagrees with compacted index ({}) for key {key:?}",
                entry.split_pages
            )));
        }

        // Validate checkpoint-id space BEFORE mutating any tree state so an exhausted id
        // cannot drain `heir.tail_pages`, bump `tick`, or leave the tree partially modified.
        let id = CheckpointId(self.next_id);
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| TemperError::Checkpoint("checkpoint id space exhausted".to_string()))?;

        // Drain the ancestor's leading pages out of the heir in place (zero KV page allocation).
        let ancestor_pages: Vec<PageId> = {
            let heir = self
                .nodes
                .get_mut(&heir_id)
                .expect("heir checkpoint liveness validated above");
            heir.tail_pages.drain(..split_pages).collect()
        };
        debug_assert_eq!(ancestor_pages.len(), split_pages);

        self.next_id = next_id;
        self.tick += 1;

        let ancestor_size_units = self.node_size_units(ancestor_pages.len());
        let ancestor_priority =
            self.gdsf_clock + retention_role.gdsf_weight() / ancestor_size_units;
        let ancestor_node = CheckpointNode {
            id,
            key,
            bucket_digest: entry.bucket_digest,
            parent: old_parent,
            children: vec![heir_id],
            tail_pages: ancestor_pages,
            snapshot: restored_snapshot,
            role: retention_role,
            direct_pins: 0,
            access_count: 1,
            last_touch_tick: self.tick,
            gdsf_priority: ancestor_priority,
            ready_after: heir_ready_after,
            trailing_tokens: entry.trailing_tokens.clone(),
        };

        // Re-link old parent -> new ancestor.
        if let Some(pid) = old_parent {
            if let Some(parent) = self.nodes.get_mut(&pid) {
                if let Some(slot) = parent.children.iter_mut().find(|c| **c == heir_id) {
                    *slot = id;
                }
            }
        }

        // Update heir parent link and recompute its GDSF size/priority after shrinking tail_pages.
        let clock = self.gdsf_clock;
        let page_bytes = self.page_bytes;
        let row_bytes = self.row_bytes;
        {
            let heir = self
                .nodes
                .get_mut(&heir_id)
                .expect("heir checkpoint liveness validated above");
            heir.parent = Some(id);
            let bytes = (heir.tail_pages.len() as u64)
                .saturating_mul(page_bytes)
                .saturating_add(row_bytes);
            let size_units = (bytes as f64 / row_bytes as f64).max(1.0);
            heir.gdsf_priority =
                clock + (heir.role.gdsf_weight() * (heir.access_count as f64)) / size_units;
        }

        self.by_key.insert(key, id);
        self.buckets.entry(entry.bucket_digest).or_default().push(id);
        self.nodes.insert(id, ancestor_node);

        // Remove the split key from the compacted reverse index and repair every remaining entry
        // pointing at the same heir:
        //  - shallower prefixes (consumed < split point) now live inside the new ancestor;
        //  - deeper prefixes (consumed > split point) shift left by `split_pages`.
        self.compacted.remove(&key);
        let mut drop_keys = Vec::new();
        for (entry_key, e) in self.compacted.iter_mut() {
            if e.heir_id != heir_id {
                continue;
            }
            if e.consumed_tokens < consumed_tokens {
                e.heir_id = id;
            } else if e.consumed_tokens > consumed_tokens {
                match e.split_pages.checked_sub(split_pages) {
                    Some(remaining) if remaining > 0 => e.split_pages = remaining,
                    _ => drop_keys.push(*entry_key),
                }
            } else {
                drop_keys.push(*entry_key);
            }
        }
        for k in drop_keys {
            self.compacted.remove(&k);
        }

        Ok(id)
    }

    /// Compact a single-child unpinned ancestor (`direct_pins == 0 && child_count == 1`),
    /// transferring all of its `tail_pages` to its sole `heir` and retiring ONLY its `SnapshotId`
    /// behind `retire_after`.
    pub fn compact_ancestor(
        &mut self,
        ancestor_id: CheckpointId,
        retire_after: Fence,
    ) -> Result<EvictionAction, TemperError> {
        let (
            key,
            bucket_digest,
            parent_id,
            heir_id,
            ancestor_pages,
            ancestor_snapshot,
            priority,
            ancestor_role,
            ancestor_trailing,
            ancestor_consumed,
        ) = {
            let node = self.nodes.get(&ancestor_id).ok_or_else(|| {
                TemperError::Checkpoint(format!("unknown ancestor {ancestor_id:?}"))
            })?;
            if node.direct_pins != 0 {
                return Err(TemperError::Checkpoint(format!(
                    "cannot compact pinned ancestor {ancestor_id:?}"
                )));
            }
            if node.children.len() != 1 {
                return Err(TemperError::Checkpoint(format!(
                    "compact_ancestor requires child_count == 1 (got {})",
                    node.children.len()
                )));
            }
            (
                node.key,
                node.bucket_digest,
                node.parent,
                node.children[0],
                node.tail_pages.clone(),
                node.snapshot,
                node.gdsf_priority,
                node.role,
                node.trailing_tokens.clone(),
                node.key.consumed_tokens,
            )
        };

        let transferred_pages = ancestor_pages.len();

        // Prepend ancestor tail_pages onto heir's tail_pages, preserving exact page chain order.
        let heir_key = {
            let heir = self.nodes.get_mut(&heir_id).ok_or_else(|| {
                TemperError::Checkpoint(format!("missing heir {heir_id:?}"))
            })?;
            let mut combined = Vec::with_capacity(ancestor_pages.len() + heir.tail_pages.len());
            combined.extend(ancestor_pages);
            combined.extend_from_slice(&heir.tail_pages);
            heir.tail_pages = combined;
            heir.parent = parent_id;
            heir.key
        };

        // Re-link grandparent -> heir.
        if let Some(gp_id) = parent_id {
            if let Some(gp) = self.nodes.get_mut(&gp_id) {
                if let Some(slot) = gp.children.iter_mut().find(|c| **c == ancestor_id) {
                    *slot = heir_id;
                }
            }
        }

        // Remove ancestor node from maps & lookup buckets.
        self.nodes.remove(&ancestor_id);
        self.by_key.remove(&key);
        self.remove_from_bucket(bucket_digest, ancestor_id);
        self.gdsf_clock = self.gdsf_clock.max(priority);

        // Update the compacted reverse index (#1482):
        //  - entries whose heir was this ancestor now point at the new heir;
        //  - entries already pointing at the heir at deeper boundaries shift right by the
        //    transferred prefix pages.
        for entry in self.compacted.values_mut() {
            if entry.heir_id == ancestor_id {
                entry.heir_id = heir_id;
            } else if entry.heir_id == heir_id && entry.consumed_tokens > ancestor_consumed {
                entry.split_pages = entry.split_pages.saturating_add(transferred_pages);
            }
        }
        self.compacted.insert(
            key,
            CompactedAncestorEntry {
                key,
                heir_id,
                consumed_tokens: ancestor_consumed,
                split_pages: transferred_pages,
                retention_role: ancestor_role,
                bucket_digest,
                trailing_tokens: ancestor_trailing,
            },
        );

        // Fence-gate ONLY the ancestor's SnapshotId (pages were conserved on heir!).
        self.enqueue_retired(RetiredResources {
            pages: Vec::new(),
            snapshot: Some(ancestor_snapshot),
            retire_after,
        });

        Ok(EvictionAction::AncestorCompacted {
            compacted: ancestor_id,
            key,
            heir: heir_id,
            heir_key,
            transferred_pages,
            retired_snapshot: ancestor_snapshot,
        })
    }

    /// Evict one victim chosen by GDSF-clock ranking over unpinned leaves and single-child
    /// unpinned ancestors (`direct_pins == 0 && child_count <= 1`).
    ///
    /// Returns `Ok(None)` if no evictable node exists.
    pub fn evict_one(&mut self, retire_after: Fence) -> Result<Option<EvictionAction>, TemperError> {
        let victim_id = self.select_gdsf_victim();
        let Some(vid) = victim_id else {
            return Ok(None);
        };

        let is_single_child_ancestor = self
            .nodes
            .get(&vid)
            .map(|n| n.children.len() == 1)
            .unwrap_or(false);

        if is_single_child_ancestor {
            return Ok(Some(self.compact_ancestor(vid, retire_after)?));
        }

        // Leaf removal.
        let node = self
            .nodes
            .remove(&vid)
            .ok_or_else(|| TemperError::Checkpoint("victim vanished".to_string()))?;
        debug_assert!(node.direct_pins == 0 && node.children.is_empty());

        if let Some(pid) = node.parent {
            if let Some(parent) = self.nodes.get_mut(&pid) {
                parent.children.retain(|&c| c != vid);
            }
        }
        self.by_key.remove(&node.key);
        self.remove_from_bucket(node.bucket_digest, vid);
        self.compacted.retain(|_, e| e.heir_id != vid);
        self.gdsf_clock = self.gdsf_clock.max(node.gdsf_priority);

        let retired_pages = node.tail_pages.len();
        let retired_snapshot = node.snapshot;
        self.enqueue_retired(RetiredResources {
            pages: node.tail_pages,
            snapshot: Some(retired_snapshot),
            retire_after,
        });

        Ok(Some(EvictionAction::LeafRemoved {
            evicted: vid,
            key: node.key,
            retired_pages,
            retired_snapshot,
        }))
    }

    /// Select the lowest-ranked evictable node by `(RetentionRole, gdsf_priority, last_touch_tick, id)`.
    fn select_gdsf_victim(&self) -> Option<CheckpointId> {
        let mut best: Option<&CheckpointNode> = None;
        for node in self.nodes.values() {
            if node.direct_pins != 0 || node.children.len() > 1 {
                continue;
            }
            let better = match best {
                None => true,
                Some(cur) => {
                    (
                        node.role,
                        node.gdsf_priority.to_bits(),
                        node.last_touch_tick,
                        node.id,
                    ) < (
                        cur.role,
                        cur.gdsf_priority.to_bits(),
                        cur.last_touch_tick,
                        cur.id,
                    )
                }
            };
            if better {
                best = Some(node);
            }
        }
        best.map(|n| n.id)
    }

    fn remove_from_bucket(&mut self, bucket: [u8; 16], id: CheckpointId) {
        if let Some(vec) = self.buckets.get_mut(&bucket) {
            vec.retain(|&x| x != id);
            if vec.is_empty() {
                self.buckets.remove(&bucket);
            }
        }
    }

    /// Explicitly enqueue retired physical resources behind a fence.
    /// Physical IDs are NEVER returned to free pools until `advance_completed(fence)` passes `retire_after`.
    pub fn enqueue_retired(&mut self, res: RetiredResources) {
        if res.retire_after <= self.completed_fence {
            self.release_physical(res);
        } else {
            self.retired.push_back(res);
        }
    }

    /// Advance the GPU completed fence and return all retired physical `PageId`s and `SnapshotId`s
    /// whose `retire_after <= completed_fence` to their free pools.
    pub fn advance_completed(&mut self, completed_fence: Fence) -> usize {
        if completed_fence > self.completed_fence {
            self.completed_fence = completed_fence;
        }
        let mut released_entries = 0usize;
        let mut remaining = VecDeque::new();
        while let Some(res) = self.retired.pop_front() {
            if res.retire_after <= self.completed_fence {
                self.release_physical(res);
                released_entries += 1;
            } else {
                remaining.push_back(res);
            }
        }
        self.retired = remaining;
        released_entries
    }

    fn release_physical(&mut self, res: RetiredResources) {
        if !res.pages.is_empty() {
            self.pages.free_pages(res.pages);
        }
        if let Some(snap) = res.snapshot {
            self.snapshots.free(snap);
        }
    }
}

#[cfg(test)]
mod lookup_up_to_tests {
    use super::*;
    use crate::hash::{OffloadIdentity, StateMode};

    #[test]
    fn lookup_up_to_caps_match_strictly_at_max_consumed() {
        let mut tree = PrefixCheckpointTree::new(16, 4096, 1024, 32, 5, 8).unwrap();
        let id = OffloadIdentity::derive("test-model", StateMode::Ordinary);
        let tokens: Vec<u32> = (0..64).collect();
        let hist = PrefixHistory::new(id, &tokens);

        let p1 = tree.pages.alloc(2).unwrap();
        let s1 = tree.snapshots.alloc().unwrap();
        let cp32 = tree
            .publish(
                None,
                hist.key_at(32).unwrap(),
                hist.bucket_digest_at(32).unwrap(),
                p1,
                s1,
                RetentionRole::Message,
                Fence(0),
            )
            .unwrap();

        let p2 = tree.pages.alloc(2).unwrap();
        let s2 = tree.snapshots.alloc().unwrap();
        let cp64 = tree
            .publish(
                Some(cp32),
                hist.key_at(64).unwrap(),
                hist.bucket_digest_at(64).unwrap(),
                p2,
                s2,
                RetentionRole::Endpoint,
                Fence(0),
            )
            .unwrap();

        assert_eq!(tree.lookup(&hist).unwrap().id, cp64);
        assert_eq!(tree.lookup_up_to(&hist, 64).unwrap().id, cp64);
        // Capping to `prompt_len - 1` (63) skips cp64 and falls back to ancestor cp32!
        assert_eq!(tree.lookup_up_to(&hist, 63).unwrap().id, cp32);
        assert_eq!(tree.lookup_up_to(&hist, 32).unwrap().id, cp32);
        assert!(tree.lookup_up_to(&hist, 31).is_none());
        assert!(tree.lookup_up_to(&hist, 0).is_none());
    }

    #[test]
    fn split_compacted_ancestor_exhausted_checkpoint_id_leaves_heir_intact() {
        let mut tree = PrefixCheckpointTree::new(16, 4096, 1024, 32, 5, 8).unwrap();
        let id = OffloadIdentity::derive("test-model-id-exhausted", StateMode::Ordinary);
        let tokens: Vec<u32> = (0..256).collect();
        let hist = PrefixHistory::new(id, &tokens);
        let key_a = hist.key_at(64).unwrap();

        let pages_a = tree.pages.alloc(4).unwrap();
        let snap_a = tree.snapshots.alloc().unwrap();
        let cp_a = tree
            .publish(
                None,
                key_a,
                hist.bucket_digest_at(64).unwrap(),
                pages_a.clone(),
                snap_a,
                RetentionRole::Endpoint,
                Fence(0),
            )
            .unwrap();

        let pages_b = tree.pages.alloc(4).unwrap();
        let snap_b = tree.snapshots.alloc().unwrap();
        let cp_b = tree
            .publish(
                Some(cp_a),
                hist.key_at(128).unwrap(),
                hist.bucket_digest_at(128).unwrap(),
                pages_b,
                snap_b,
                RetentionRole::Message,
                Fence(0),
            )
            .unwrap();
        tree.compact_ancestor(cp_a, Fence(0)).unwrap();

        let heir_pages_before = tree.get(cp_b).unwrap().tail_pages.clone();
        assert_eq!(heir_pages_before.len(), 8);
        let free_pages_before = tree.pages.free_count();
        let len_before = tree.len();
        let tick_before = tree.tick;

        // Force the next checkpoint id to be the last representable value.
        tree.next_id = u64::MAX;
        let restored_snap = tree.snapshots.alloc().unwrap();
        let err = tree
            .split_compacted_ancestor(
                key_a,
                cp_b,
                64,
                restored_snap,
                RetentionRole::Endpoint,
            )
            .expect_err("exhausted id space must reject the split");
        assert!(err.to_string().contains("checkpoint id space exhausted"));

        // No tree state may be mutated by the rejected split.
        assert_eq!(tree.get(cp_b).unwrap().tail_pages, heir_pages_before);
        assert_eq!(tree.get(cp_b).unwrap().parent, None);
        assert_eq!(tree.pages.free_count(), free_pages_before);
        assert_eq!(tree.len(), len_before);
        assert_eq!(tree.tick, tick_before);
        assert_eq!(tree.next_id, u64::MAX);
        assert!(tree.id_for_key(&key_a).is_none());
        assert!(tree.lookup_compacted_ancestor(&[key_a]).is_some());
        tree.snapshots.free(restored_snap);
    }
}
