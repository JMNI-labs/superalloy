//! `superalloy-temper`: UMA-native tiered prefix cache, GDSF-clock checkpoint tree,
//! `F_NOCACHE` NVMe `DiskStore`, and scheduler-owned coalesced `RestoreTicket`s.
//!
//! Strictly ZERO Metal / `quench` dependency.

pub mod checkpoint;
pub mod disk;
pub mod error;
pub mod hash;
pub mod record;
pub mod store;
pub mod tickets;

pub use checkpoint::{
    CheckpointId, CheckpointMatch, CheckpointNode, CompactedBranchMatch, ContiguousPageAllocator,
    EvictionAction, Fence, PageId, PrefixCheckpointTree, RetentionRole, RetiredResources,
    SnapshotAllocator, SnapshotId, CONTIGUOUS_RUN_PAGES, FREE_SORT_BATCH,
};
pub use disk::{
    warm_retirement_pin_budget, DiskEvent, DiskLookupHit, DiskNode, DiskStore, DiskStoreConfig,
    DiskStoreStats, DEFAULT_MAX_WAVE_PAGES, MOVES_MAX,
};
pub use error::TemperError;
pub use hash::{
    CacheGeometry, OffloadIdentity, PagePlaneSpec, PrefixHistory, PrefixKey, StateMode,
    CORE_PARAMS_PREFIX_DOMAIN, HASH_BLOCK_TOKENS, OFFLOAD_IDENTITY_DOMAIN, PREFIX_SALT_DOMAIN,
};
pub use record::{
    blake2b_128, read_compact_catalog, read_record_header, read_record_verified,
    write_compact_catalog, write_record_atomic, write_record_atomic_with_trailing_tokens,
    CatalogEntry, CheckpointPayload, CopyDescriptor, RecordHeader, CATALOG_FILENAME, CATALOG_MAGIC,
    FLAG_HAS_TRAILING_TOKENS, MAX_TRAILING_TOKENS, RECORD_ALIGNMENT, RECORD_MAGIC, RECORD_VERSION,
};
pub use store::{
    HostHit, HostStore, HostStoreBuilder, StoreConfig, StoreEvent, StoreOffer, StoreOutcome,
    StoreStats, UmaDiskHostStore,
};
pub use tickets::{
    CompletedTicket, RequestId, RestoreTicket, RestoreTicketPool, TicketAttach, TicketId,
    WaitBudgetDecision, WaitBudgetPolicy,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_temper_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct TempCleanup(PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample_geometry(page_tokens: u64) -> CacheGeometry {
        CacheGeometry {
            ranks: 1,
            page_tokens,
            planes: vec![
                PagePlaneSpec {
                    name: "kv.layer0.k".to_string(),
                    unit_bytes: 8192,
                },
                PagePlaneSpec {
                    name: "kv.layer0.v".to_string(),
                    unit_bytes: 8192,
                },
            ],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 1024,
        }
    }

    #[test]
    fn prefix_hashing_and_domain_separation() {
        let id_ord = OffloadIdentity::derive("org/test-model", StateMode::Ordinary);
        let id_spec = OffloadIdentity::derive("org/test-model", StateMode::LearnedSpeculation);
        let id_copy = OffloadIdentity::derive("org/test-model", StateMode::CopySpeculation);
        assert_ne!(id_ord, id_spec);
        assert_ne!(id_spec, id_copy);

        let tokens: Vec<u32> = (0..300).map(|i| i * 3 + 7).collect();
        let h_ord = PrefixHistory::new(id_ord, &tokens);
        let h_spec = PrefixHistory::new(id_spec, &tokens);
        // Same tokens under different StateModes produce disjoint keys (ordinary never loads into speculative).
        assert_ne!(h_ord.key_at(192), h_spec.key_at(192));

        // Prefix invariance: extending tokens never changes earlier PrefixKeys.
        let mut extended = tokens.clone();
        extended.extend(1000..1128);
        let h_ext = PrefixHistory::new(id_ord, &extended);
        for c in [0u64, 17, 64, 127, 128, 192, 255, 300] {
            assert_eq!(h_ord.key_at(c), h_ext.key_at(c));
        }

        // Layout fingerprint is invariant to plane ordering and distinguishes different geometries.
        let g1 = sample_geometry(64);
        let mut g2 = g1.clone();
        g2.planes.reverse();
        assert_eq!(g1.layout_fingerprint(), g2.layout_fingerprint());
        assert_ne!(g1.layout_fingerprint(), sample_geometry(128).layout_fingerprint());
    }

    #[test]
    fn prefix_history_core_parameters_salting_canonicalization_and_order_invariance() {
        let id = OffloadIdentity::derive("org/test-model", StateMode::Ordinary);
        let tokens: Vec<u32> = (0..256).map(|i| i * 5 + 1).collect();

        // 1. Empty core_params is bit-exact identical to PrefixHistory::new().
        let h_base = PrefixHistory::new(id, &tokens);
        let h_empty = PrefixHistory::with_core_parameters(id, &tokens, &[]);
        assert_eq!(h_base.root_bucket_digest(), h_empty.root_bucket_digest());
        for c in [0u64, 32, 64, 128, 192, 256] {
            assert_eq!(h_base.key_at(c), h_empty.key_at(c));
            assert_eq!(h_base.bucket_digest_at(c), h_empty.bucket_digest_at(c));
        }

        // 2. Distinct values (0.0 vs 1.0) produce strictly distinct keys at every offset.
        let h_zero = PrefixHistory::with_core_parameters(id, &tokens, &[("steering_scale", 0.0)]);
        let h_one = PrefixHistory::with_core_parameters(id, &tokens, &[("steering_scale", 1.0)]);
        assert_ne!(h_zero.root_bucket_digest(), h_one.root_bucket_digest());
        assert_ne!(h_zero.root_bucket_digest(), h_base.root_bucket_digest());
        for c in [0u64, 64, 128, 256] {
            assert_ne!(h_zero.key_at(c), h_one.key_at(c));
            assert_ne!(h_zero.bucket_digest_at(c), h_one.bucket_digest_at(c));
        }

        // 3. Signed zero canonicalization: -0.0f32 == +0.0f32.
        let h_neg_zero =
            PrefixHistory::with_core_parameters(id, &tokens, &[("steering_scale", -0.0f32)]);
        assert_eq!(h_zero.root_bucket_digest(), h_neg_zero.root_bucket_digest());
        for c in [0u64, 64, 128, 256] {
            assert_eq!(h_zero.key_at(c), h_neg_zero.key_at(c));
        }

        // 4. Parameter order invariance: [("alpha", 0.5), ("steering_scale", 1.0)] == reversed.
        let h_ab = PrefixHistory::with_core_parameters(
            id,
            &tokens,
            &[("alpha", 0.5), ("steering_scale", 1.0)],
        );
        let h_ba = PrefixHistory::with_core_parameters(
            id,
            &tokens,
            &[("steering_scale", 1.0), ("alpha", 0.5)],
        );
        assert_eq!(h_ab.root_bucket_digest(), h_ba.root_bucket_digest());
        for c in [0u64, 64, 128, 256] {
            assert_eq!(h_ab.key_at(c), h_ba.key_at(c));
        }
    }

    #[test]
    fn gdsf_eviction_compact_ancestor_fence_retirement_and_4page_allocator() {
        // 1. 4-page contiguous allocator returns 4-page aligned contiguous runs.
        let mut alloc = ContiguousPageAllocator::new(32);
        let run8 = alloc.alloc(8).expect("alloc 8");
        assert_eq!(run8, (0..8).map(PageId).collect::<Vec<_>>());
        assert_eq!(run8[0].0 % 4, 0);
        assert_eq!(run8[4].0 % 4, 0);

        // Free out of order, then flush -> coalesces back into 4-page quads!
        let shuffled = vec![
            PageId(3),
            PageId(1),
            PageId(7),
            PageId(0),
            PageId(5),
            PageId(2),
            PageId(6),
            PageId(4),
        ];
        alloc.free_pages(shuffled);
        alloc.flush_pending_frees();
        assert_eq!(alloc.free_quad_count(), 8);
        let run4 = alloc.alloc(4).expect("alloc 4");
        assert_eq!(run4, vec![PageId(0), PageId(1), PageId(2), PageId(3)]);

        // 2. PrefixCheckpointTree: publish validation, GDSF-clock eviction, compact_ancestor page conservation,
        //    and strict fence-gated physical ID reuse!
        let id = OffloadIdentity::derive("org/test-model", StateMode::Ordinary);
        let tokens: Vec<u32> = (0..512).collect();
        let hist = PrefixHistory::new(id, &tokens);

        let mut tree = PrefixCheckpointTree::new(64, 16_384, 1024, 32, 1, 8).unwrap();

        // Publish with wrong tail_pages.len() must fail!
        let bad_pages = tree.pages.alloc(1).unwrap();
        let bad_snap = tree.snapshots.alloc().unwrap();
        assert!(tree
            .publish(
                None,
                hist.key_at(128).unwrap(),
                hist.bucket_digest_at(128).unwrap(),
                bad_pages.clone(), // expects 2 pages, supplied 1
                bad_snap,
                RetentionRole::Endpoint,
                Fence(0),
            )
            .is_err());
        tree.pages.free_pages(bad_pages);
        tree.snapshots.free(bad_snap);

        // Build chain A (128 tok, 2 pages) -> B (256 tok, 2 pages), plus separate leaf C (128 tok, Anchor).
        let pages_a = tree.pages.alloc(2).unwrap();
        let snap_a = tree.snapshots.alloc().unwrap();
        let cp_a = tree
            .publish(
                None,
                hist.key_at(128).unwrap(),
                hist.bucket_digest_at(128).unwrap(),
                pages_a.clone(),
                snap_a,
                RetentionRole::Endpoint,
                Fence(0),
            )
            .unwrap();

        let pages_b = tree.pages.alloc(2).unwrap();
        let snap_b = tree.snapshots.alloc().unwrap();
        let cp_b = tree
            .publish(
                Some(cp_a),
                hist.key_at(256).unwrap(),
                hist.bucket_digest_at(256).unwrap(),
                pages_b.clone(),
                snap_b,
                RetentionRole::Message, // Higher retention role than Endpoint A!
                Fence(0),
            )
            .unwrap();

        // Also touch B so B has higher GDSF priority than A.
        tree.touch(cp_b).unwrap();

        let free_pages_before = tree.pages.free_count();
        let free_snaps_before = tree.snapshots.free_count();

        // Evict one at Fence(10): A is an unpinned single-child ancestor (Endpoint < Message),
        // so GDSF selects A for `compact_ancestor`!
        let action = tree.evict_one(Fence(10)).unwrap().expect("eviction action");
        match action {
            EvictionAction::AncestorCompacted {
                compacted,
                heir,
                transferred_pages,
                retired_snapshot,
                ..
            } => {
                assert_eq!(compacted, cp_a);
                assert_eq!(heir, cp_b);
                assert_eq!(transferred_pages, 2);
                assert_eq!(retired_snapshot, snap_a);
            }
            other => panic!("expected AncestorCompacted, got {other:?}"),
        }

        // Page conservation: B's full_page_chain is STILL exactly pages_a ++ pages_b!
        let expected_chain: Vec<PageId> = pages_a.iter().chain(pages_b.iter()).copied().collect();
        assert_eq!(tree.full_page_chain(cp_b).unwrap(), expected_chain);
        // Zero pages were retired during compaction!
        assert_eq!(tree.pages.free_count(), free_pages_before);

        // STRICT FENCE GATE: snap_a MUST NOT be returned to free pool before advance_completed(Fence(10))!
        assert_eq!(tree.snapshots.free_count(), free_snaps_before);
        tree.advance_completed(Fence(9));
        assert_eq!(
            tree.snapshots.free_count(),
            free_snaps_before,
            "SnapshotId reused prematurely before Fence(10)!"
        );
        tree.advance_completed(Fence(10));
        assert_eq!(tree.snapshots.free_count(), free_snaps_before + 1);

        // Now evict leaf B at Fence(20) -> pages AND snapshot held until Fence(20).
        let free_pages_pre_leaf = tree.pages.free_count();
        let free_snaps_pre_leaf = tree.snapshots.free_count();
        let action2 = tree.evict_one(Fence(20)).unwrap().expect("leaf eviction");
        assert!(matches!(
            action2,
            EvictionAction::LeafRemoved {
                retired_pages: 4,
                ..
            }
        ));
        assert_eq!(tree.pages.free_count(), free_pages_pre_leaf);
        assert_eq!(tree.snapshots.free_count(), free_snaps_pre_leaf);

        tree.advance_completed(Fence(19));
        assert_eq!(tree.pages.free_count(), free_pages_pre_leaf);
        assert_eq!(tree.snapshots.free_count(), free_snaps_pre_leaf);

        tree.advance_completed(Fence(20));
        assert_eq!(tree.pages.free_count(), free_pages_pre_leaf + 4);
        assert_eq!(tree.snapshots.free_count(), free_snaps_pre_leaf + 1);
        assert_eq!(tree.pages.free_count(), 32);
        assert_eq!(tree.snapshots.free_count(), 8);
    }

    #[test]
    fn uma_rule_refuses_duplicate_memory_store() {
        let id = OffloadIdentity::derive("org/test-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let err = HostStoreBuilder::build(
            StoreConfig {
                memory_bytes: 64 * 1024 * 1024,
                allow_non_uma_memory_store: false,
                disk: None,
            },
            id,
            geo,
        );
        assert!(matches!(err, Err(TemperError::UmaMemoryStoreRefused(_))));
    }

    #[test]
    fn disk_store_spill_compact_catalog_reload_and_waiter_safe_coalesced_restore() {
        let dir = temp_dir("disk_e2e");
        let _cleanup = TempCleanup(dir.clone());

        let id = OffloadIdentity::derive("org/test-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let tokens: Vec<u32> = (0..256).map(|i| i + 100).collect();
        let hist = PrefixHistory::new(id, &tokens);

        let key_parent = hist.key_at(128).unwrap();
        let bucket_parent = hist.bucket_digest_at(128).unwrap();
        let key_child = hist.key_at(256).unwrap();
        let bucket_child = hist.bucket_digest_at(256).unwrap();

        let page_bytes = geo.total_page_bytes() as usize;
        let row_bytes = geo.total_row_bytes() as usize;
        let make_page = |seed: u8| -> Vec<u8> {
            (0..page_bytes)
                .map(|i| seed.wrapping_add((i % 251) as u8))
                .collect()
        };
        let make_row = |seed: u8| -> Vec<u8> {
            (0..row_bytes)
                .map(|i| seed.wrapping_mul(3).wrapping_add((i % 199) as u8))
                .collect()
        };

        let all_pages = vec![make_page(1), make_page(2), make_page(3), make_page(4)];
        let row_parent = make_row(10);
        let row_child = make_row(20);

        // Phase 1: Spill parent + child checkpoints via F_NOCACHE DiskStore, then clean shutdown drain.
        {
            let mut store = HostStoreBuilder::build(
                StoreConfig {
                    memory_bytes: 0,
                    allow_non_uma_memory_store: false,
                    disk: Some(DiskStoreConfig {
                        base_dir: dir.clone(),
                        disk_limit_bytes: 64 * 1024 * 1024,
                        max_wave_pages: 64,
                        max_inflight_writes: 8,
                    }),
                },
                id,
                geo.clone(),
            )
            .unwrap()
            .expect("disk store");

            assert_eq!(
                store
                    .store(StoreOffer {
                        key: key_parent,
                        offered_ancestors: vec![],
                        bucket_digest: bucket_parent,
                        full_pages: all_pages[0..2].to_vec(),
                        row: row_parent.clone(),
                    })
                    .unwrap(),
                StoreOutcome::Queued
            );

            // Wait for parent commit so child links cleanly under parent.
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut parent_committed = false;
            let mut events = Vec::new();
            while !parent_committed && Instant::now() < deadline {
                store.poll(&mut events).unwrap();
                for ev in events.drain(..) {
                    if matches!(ev, StoreEvent::Stored { key, .. } if key == key_parent) {
                        parent_committed = true;
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(parent_committed, "parent checkpoint failed to commit");

            assert_eq!(
                store
                    .store(StoreOffer {
                        key: key_child,
                        offered_ancestors: vec![key_parent],
                        bucket_digest: bucket_child,
                        full_pages: all_pages.clone(),
                        row: row_child.clone(),
                    })
                    .unwrap(),
                StoreOutcome::Queued
            );

            // Event-driven clean shutdown drain MUST flush accepted child write AND persist compact catalog.
            store.close_with_drain(Duration::from_secs(5)).unwrap();
            assert_eq!(store.stats().committed_records, 2);
        }

        // Phase 2: Restart DiskStore -> MUST reload from compact startup metadata catalog!
        let mut store2 = HostStoreBuilder::build(
            StoreConfig {
                memory_bytes: 0,
                allow_non_uma_memory_store: false,
                disk: Some(DiskStoreConfig {
                    base_dir: dir.clone(),
                    disk_limit_bytes: 64 * 1024 * 1024,
                    max_wave_pages: 64,
                    max_inflight_writes: 8,
                }),
            },
            id,
            geo.clone(),
        )
        .unwrap()
        .expect("restarted disk store");

        let st = store2.stats();
        assert!(
            st.loaded_from_compact_catalog,
            "restart must load via compact startup catalog"
        );
        assert_eq!(st.committed_records, 2);

        // Exclusive flock blocks a second concurrent DiskStore on the same namespace.
        assert!(DiskStore::open(
            DiskStoreConfig {
                base_dir: dir.clone(),
                disk_limit_bytes: 64 * 1024 * 1024,
                max_wave_pages: 64,
                max_inflight_writes: 8,
            },
            id,
            geo.clone(),
        )
        .is_err());

        // O(1) lookup finds child chain (256 tokens) from cold GPU (resident = 0).
        let hit = store2.lookup(&hist, 0).expect("disk hit for child");
        assert_eq!(hit.key, key_child);
        assert_eq!(hit.restore_pages, 4);

        // Wait-budget gate check: restoring 4 pages (~65 KiB) vs recomputing 256 tokens passes (< 0.5x).
        let budget = WaitBudgetPolicy::default();
        let decision = budget.evaluate(hit.transfer_bytes, hit.consumed_tokens);
        assert!(decision.allowed);
        // Tiny token replacement with huge transfer bytes fails gate.
        assert!(!budget.evaluate(512 * 1024 * 1024, 16).allowed);

        // Phase 3: Coalesced 2-waiter restore where Waiter #1 cancels mid-restore
        // and Waiter #2 completes bit-exact!
        let mut tickets = RestoreTicketPool::new();
        let mut alloc_calls = 0usize;

        let attach1 = tickets
            .attach_or_create(RequestId(1), hit.key, None, hit.transfer_bytes, || {
                alloc_calls += 1;
                Ok((vec![PageId(10), PageId(11), PageId(12), PageId(13)], SnapshotId(5)))
            })
            .unwrap();
        let ticket_id = match attach1 {
            TicketAttach::Created(tid) => tid,
            other => panic!("expected Created, got {other:?}"),
        };

        // Submit ONE fetch for ticket_id.
        store2.fetch(&hit, ticket_id).unwrap();

        // Request #2 arrives for the SAME prefix -> coalesces onto existing ticket with ZERO extra allocs!
        let attach2 = tickets
            .attach_or_create(RequestId(2), hit.key, None, hit.transfer_bytes, || {
                alloc_calls += 1;
                Ok((vec![], SnapshotId(99)))
            })
            .unwrap();
        assert_eq!(attach2, TicketAttach::JoinedExisting(ticket_id));
        assert_eq!(alloc_calls, 1);

        // Waiter #1 cancels mid-restore -> detaches cleanly WITHOUT aborting ticket or disturbing Waiter #2!
        assert_eq!(tickets.cancel_waiter(RequestId(1)), Some(ticket_id));
        assert_eq!(tickets.active_ticket_count(), 1);
        assert_eq!(tickets.get_by_id(ticket_id).unwrap().waiters, vec![RequestId(2)]);

        // Poll DiskStore until urgent read completes.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut fetched_payload: Option<CheckpointPayload> = None;
        let mut events = Vec::new();
        while fetched_payload.is_none() && Instant::now() < deadline {
            store2.poll(&mut events).unwrap();
            for ev in events.drain(..) {
                match ev {
                    StoreEvent::Fetched {
                        ticket_id: tid,
                        payload,
                        ..
                    } if tid == ticket_id => {
                        fetched_payload = Some(payload);
                    }
                    StoreEvent::FetchFailed { error, .. } => {
                        panic!("unexpected fetch failure: {error}");
                    }
                    _ => {}
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        let completed = tickets
            .complete(ticket_id, Ok(fetched_payload.expect("restore payload")))
            .unwrap();
        // Waiter #2 is the sole remaining waiter and receives bit-exact pages + row!
        assert_eq!(completed.ticket.waiters, vec![RequestId(2)]);
        assert_eq!(
            completed.ticket.destination_pages,
            vec![PageId(10), PageId(11), PageId(12), PageId(13)]
        );
        assert_eq!(completed.ticket.destination_snapshot, SnapshotId(5));
        let restored = completed.result.unwrap();
        assert_eq!(restored.pages, all_pages);
        assert_eq!(restored.row.as_deref(), Some(row_child.as_slice()));

        store2.close_with_drain(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn corrupt_record_checksum_and_orphan_pruning_on_fallback_scan() {
        let dir = temp_dir("corrupt_orphan");
        let _cleanup = TempCleanup(dir.clone());

        let id = OffloadIdentity::derive("org/test-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let tokens: Vec<u32> = (0..256).map(|i| i + 500).collect();
        let hist = PrefixHistory::new(id, &tokens);

        let k_root = hist.key_at(128).unwrap();
        let b_root = hist.bucket_digest_at(128).unwrap();
        let k_child = hist.key_at(256).unwrap();
        let b_child = hist.bucket_digest_at(256).unwrap();

        let page_bytes = geo.total_page_bytes() as usize;
        let row_bytes = geo.total_row_bytes() as usize;
        let pages_root = vec![vec![0x11u8; page_bytes], vec![0x22u8; page_bytes]];
        let pages_child = vec![vec![0x33u8; page_bytes], vec![0x44u8; page_bytes]];
        let row = vec![0x77u8; row_bytes];

        let ns_dir = dir.join(geo.namespace_dir_name(id));
        fs::create_dir_all(&ns_dir).unwrap();

        let (_hdr_r, _len_r, path_root) = write_record_atomic(
            &ns_dir,
            id,
            &geo,
            k_root,
            None,
            b_root,
            &CheckpointPayload {
                pages: pages_root.clone(),
                row: Some(row.clone()),
            },
        )
        .unwrap();

        let (_hdr_c, _len_c, path_child) = write_record_atomic(
            &ns_dir,
            id,
            &geo,
            k_child,
            Some(k_root),
            b_child,
            &CheckpointPayload {
                pages: pages_child,
                row: Some(row),
            },
        )
        .unwrap();

        // Corrupt one byte in the first page of root -> verified read MUST reject checksum mismatch!
        let mut raw = fs::read(&path_root).unwrap();
        let flip_idx = (2 * RECORD_ALIGNMENT) + 17; // Inside page 0 segment.
        raw[flip_idx] ^= 0xAA;
        fs::write(&path_root, &raw).unwrap();
        let err = read_record_verified(&path_root, id, &geo, 0, true, 64).unwrap_err();
        assert!(err.to_string().contains("checksum mismatch"));

        // Delete root file so child becomes an orphan, then open DiskStore without compact catalog ->
        // fallback scan MUST prune the orphaned child cleanly!
        fs::remove_file(&path_root).unwrap();
        assert!(path_child.is_file());
        let mut store = DiskStore::open(
            DiskStoreConfig {
                base_dir: dir.clone(),
                disk_limit_bytes: 32 * 1024 * 1024,
                max_wave_pages: 64,
                max_inflight_writes: 4,
            },
            id,
            geo,
        )
        .unwrap();
        assert!(!store.stats().loaded_from_compact_catalog);
        assert_eq!(store.stats().committed_records, 0);
        assert!(!path_child.exists(), "orphan record must be pruned on startup scan");
        store.close_with_drain(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn property_page_and_snapshot_conservation_across_tree_lifecycle() {
        let total_pages = 64u32;
        let total_snaps = 16u32;
        let id = OffloadIdentity::derive("org/prop-model", StateMode::Ordinary);
        let mut tree = PrefixCheckpointTree::new(64, 16_384, 1024, total_pages, 1, total_snaps).unwrap();

        // Publish 4 separate branches of depth 3 (total 12 snapshots, 36 pages).
        let mut branch_tips = Vec::new();
        for b in 0..4u32 {
            let mut tokens = Vec::new();
            let mut parent = None;
            for depth in 1..=3u64 {
                tokens.extend((0..64).map(|t| b * 10_000 + (depth as u32) * 100 + t));
                let hist = PrefixHistory::new(id, &tokens);
                let consumed = depth * 64;
                let p = tree.pages.alloc(1).expect("alloc 1 page");
                let s = tree.snapshots.alloc().expect("alloc snap");
                let role = match depth {
                    1 => RetentionRole::Endpoint,
                    2 => RetentionRole::Message,
                    _ => RetentionRole::Anchor,
                };
                let cid = tree
                    .publish(
                        parent,
                        hist.key_at(consumed).unwrap(),
                        hist.bucket_digest_at(consumed).unwrap(),
                        p,
                        s,
                        role,
                        Fence(0),
                    )
                    .unwrap();
                parent = Some(cid);
            }
            branch_tips.push(parent.unwrap());
        }

        // Pin branch 0's tip so only its unpinned ancestors can compact, never evict the tip itself.
        tree.pin(branch_tips[0]).unwrap();

        let mut fence_seq = 1u64;
        while let Some(_act) = tree.evict_one(Fence(fence_seq)).unwrap() {
            fence_seq += 1;
        }
        // Only the pinned tip (branch 0, depth 3, carrying all 3 conserved pages) survives!
        assert_eq!(tree.len(), 1);
        assert_eq!(tree.full_page_chain(branch_tips[0]).unwrap().len(), 3);

        // Before advancing fence, retired resources are NOT yet back in free pools.
        assert!(tree.pending_retired_count() > 0);
        tree.advance_completed(Fence(fence_seq));
        assert_eq!(tree.pending_retired_count(), 0);
        // Exact conservation: 3 live pages + free_pages == total_pages, 1 live snap + free_snaps == total_snaps!
        assert_eq!(tree.pages.free_count() + 3, total_pages as usize);
        assert_eq!(tree.snapshots.free_count() + 1, total_snaps as usize);

        // Unpin final tip, evict, advance fence -> 100% of pages and snapshots recovered!
        tree.unpin(branch_tips[0]).unwrap();
        assert!(tree.evict_one(Fence(fence_seq + 1)).unwrap().is_some());
        tree.advance_completed(Fence(fence_seq + 1));
        assert_eq!(tree.pages.free_count(), total_pages as usize);
        assert_eq!(tree.snapshots.free_count(), total_snaps as usize);
    }

    #[test]
    fn disk_store_lookup_hits_64_token_prefix_for_192_token_prompt() {
        let dir = temp_dir("c1_prefix_64_of_192");
        let _cleanup = TempCleanup(dir.clone());

        let id = OffloadIdentity::derive("org/c1-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let prompt_192: Vec<u32> = (0..192).map(|i| i * 7 + 3).collect();
        let hist_192 = PrefixHistory::new(id, &prompt_192);
        let key_64 = hist_192.key_at(64).unwrap();
        let bucket_64 = hist_192.bucket_digest_at(64).unwrap();

        let mut store = DiskStore::open(
            DiskStoreConfig {
                base_dir: dir.clone(),
                disk_limit_bytes: 32 * 1024 * 1024,
                max_wave_pages: 64,
                max_inflight_writes: 4,
            },
            id,
            geo.clone(),
        )
        .unwrap();

        let page0 = vec![0x42u8; geo.total_page_bytes() as usize];
        let row0 = vec![0x99u8; geo.total_row_bytes() as usize];
        assert!(store
            .submit_write(key_64, &[], bucket_64, &[page0], row0)
            .unwrap());

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut events = Vec::new();
        let mut committed = false;
        while !committed && Instant::now() < deadline {
            store.poll(&mut events).unwrap();
            for ev in events.drain(..) {
                if matches!(ev, DiskEvent::Stored { key, .. } if key == key_64) {
                    committed = true;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(committed, "64-token record must commit");

        // Lookup a 192-token prompt whose 192 and 128 buckets are absent -> MUST NOT abort on
        // first bucket miss, and MUST hit the 64-token prefix!
        let hit = store
            .lookup(&hist_192, 0)
            .expect("192-token prompt must hit 64-token stored prefix");
        assert_eq!(hit.consumed_tokens, 64);
        assert_eq!(hit.key, key_64);
        assert_eq!(hit.restore_pages, 1);
        store.close_with_drain(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn prefix_history_cache_salt_and_blake2b_u16_parity() {
        let id = OffloadIdentity::derive("org/salt-model", StateMode::Ordinary);
        let tokens: Vec<u32> = (0..192).map(|i| i * 11 + 5).collect();

        let h_base = PrefixHistory::new(id, &tokens);
        let h_none = PrefixHistory::new_with_salt(id, &tokens, None);
        let h_a = PrefixHistory::new_with_salt(id, &tokens, Some("tenant-a"));
        let h_b = PrefixHistory::new_with_salt(id, &tokens, Some("tenant-b"));

        assert_eq!(h_base.root_bucket_digest(), h_none.root_bucket_digest());
        for c in [0u64, 64, 128, 192] {
            assert_eq!(h_base.key_at(c), h_none.key_at(c));
            assert_ne!(h_base.key_at(c), h_a.key_at(c));
            assert_ne!(h_a.key_at(c), h_b.key_at(c));
        }

        // Verify empty-index short-circuit returns None cleanly.
        let empty_tree = PrefixCheckpointTree::new(64, 16_384, 1024, 16, 1, 4).unwrap();
        assert!(empty_tree.lookup(&h_base).is_none());
    }

    #[test]
    fn disk_store_prune_expired_and_warm_retirement_pin_budget() {
        assert_eq!(warm_retirement_pin_budget(0), 0);
        assert_eq!(warm_retirement_pin_budget(1), 1);
        assert_eq!(warm_retirement_pin_budget(10), 8);
        assert_eq!(warm_retirement_pin_budget(100), MOVES_MAX);

        let dir = temp_dir("prune_expired");
        let _cleanup = TempCleanup(dir.clone());
        let id = OffloadIdentity::derive("org/ttl-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let tokens: Vec<u32> = (0..128).map(|i| i + 10).collect();
        let hist = PrefixHistory::new(id, &tokens);
        let k1 = hist.key_at(64).unwrap();
        let b1 = hist.bucket_digest_at(64).unwrap();

        let mut store = DiskStore::open(
            DiskStoreConfig {
                base_dir: dir.clone(),
                disk_limit_bytes: 32 * 1024 * 1024,
                max_wave_pages: 64,
                max_inflight_writes: 100,
            },
            id,
            geo.clone(),
        )
        .unwrap()
        .with_retention_slot_budget(10);
        assert_eq!(store.max_inflight_writes(), 8);

        let page0 = vec![0x55u8; geo.total_page_bytes() as usize];
        let row0 = vec![0x33u8; geo.total_row_bytes() as usize];
        assert!(store.submit_write(k1, &[], b1, &[page0], row0).unwrap());

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut events = Vec::new();
        let mut committed = false;
        while !committed && Instant::now() < deadline {
            store.poll(&mut events).unwrap();
            for ev in events.drain(..) {
                if matches!(ev, DiskEvent::Stored { key, .. } if key == k1) {
                    committed = true;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(committed);
        assert_eq!(store.stats().committed_records, 1);

        // With generous TTL (3600s), record survives prune_expired and remains hittable.
        assert_eq!(store.prune_expired(3600).unwrap(), 0);
        assert!(store.lookup(&hist, 0).is_some());

        // With max_age_secs = Some(0), lookup auto-prunes the expired record and returns None.
        store.set_max_age(Some(0));
        assert!(store.lookup(&hist, 0).is_none());
        assert_eq!(store.stats().committed_records, 0);
        store.close_with_drain(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn record_header_trailing_tokens_flag_and_backward_compatibility() {
        let dir = temp_dir("trailing_tokens");
        let _cleanup = TempCleanup(dir.clone());

        let id = OffloadIdentity::derive("org/ngram-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let tokens: Vec<u32> = (100..228).collect();
        let hist = PrefixHistory::new(id, &tokens);
        let k64 = hist.key_at(64).unwrap();
        let b64 = hist.bucket_digest_at(64).unwrap();
        let payload = CheckpointPayload {
            pages: vec![vec![0x12u8; geo.total_page_bytes() as usize]],
            row: Some(vec![0x34u8; geo.total_row_bytes() as usize]),
        };

        // 1. Legacy record without trailing_tokens: flags == 0 and decodes empty trailing_tokens.
        let ns_legacy = dir.join("legacy");
        fs::create_dir_all(&ns_legacy).unwrap();
        let (hdr_legacy, _, path_legacy) =
            write_record_atomic(&ns_legacy, id, &geo, k64, None, b64, &payload).unwrap();
        assert_eq!(hdr_legacy.flags & FLAG_HAS_TRAILING_TOKENS, 0);
        assert!(hdr_legacy.trailing_tokens.is_empty());
        let (dec_legacy, _, _) = read_record_header(&path_legacy).unwrap();
        assert_eq!(dec_legacy.flags & FLAG_HAS_TRAILING_TOKENS, 0);
        assert!(dec_legacy.trailing_tokens.is_empty());

        // 2. Record with FLAG_HAS_TRAILING_TOKENS round-trips exact trailing token IDs.
        let ns_ngram = dir.join("ngram");
        fs::create_dir_all(&ns_ngram).unwrap();
        let trailing = vec![162u32, 163u32];
        let (hdr_ngram, _, path_ngram) = write_record_atomic_with_trailing_tokens(
            &ns_ngram,
            id,
            &geo,
            k64,
            None,
            b64,
            &payload,
            &trailing,
        )
        .unwrap();
        assert_ne!(hdr_ngram.flags & FLAG_HAS_TRAILING_TOKENS, 0);
        assert_eq!(hdr_ngram.trailing_tokens, trailing);
        let (dec_ngram, _, _) = read_record_header(&path_ngram).unwrap();
        assert_ne!(dec_ngram.flags & FLAG_HAS_TRAILING_TOKENS, 0);
        assert_eq!(dec_ngram.trailing_tokens, trailing);

        // 3. CheckpointNode / CheckpointMatch propagate trailing_tokens.
        let mut tree = PrefixCheckpointTree::new(64, 16_384, 1024, 16, 1, 4).unwrap();
        let pages = tree.pages.alloc(1).unwrap();
        let snap = tree.snapshots.alloc().unwrap();
        let cid = tree
            .publish(None, k64, b64, pages, snap, RetentionRole::Message, Fence(0))
            .unwrap();
        tree.set_trailing_tokens(cid, trailing.clone()).unwrap();
        let m = tree.lookup(&hist).expect("checkpoint match");
        assert_eq!(m.trailing_tokens, trailing);
    }

    fn build_three_level_chain(
        tree: &mut PrefixCheckpointTree,
        hist: &PrefixHistory,
    ) -> (
        CheckpointId,
        CheckpointId,
        CheckpointId,
        Vec<PageId>,
        Vec<PageId>,
        Vec<PageId>,
    ) {
        let pages_a = tree.pages.alloc(2).unwrap();
        let snap_a = tree.snapshots.alloc().unwrap();
        let cp_a = tree
            .publish(
                None,
                hist.key_at(128).unwrap(),
                hist.bucket_digest_at(128).unwrap(),
                pages_a.clone(),
                snap_a,
                RetentionRole::Endpoint,
                Fence(0),
            )
            .unwrap();

        let pages_b = tree.pages.alloc(2).unwrap();
        let snap_b = tree.snapshots.alloc().unwrap();
        let cp_b = tree
            .publish(
                Some(cp_a),
                hist.key_at(256).unwrap(),
                hist.bucket_digest_at(256).unwrap(),
                pages_b.clone(),
                snap_b,
                RetentionRole::Message,
                Fence(0),
            )
            .unwrap();

        let pages_c = tree.pages.alloc(2).unwrap();
        let snap_c = tree.snapshots.alloc().unwrap();
        let cp_c = tree
            .publish(
                Some(cp_b),
                hist.key_at(384).unwrap(),
                hist.bucket_digest_at(384).unwrap(),
                pages_c.clone(),
                snap_c,
                RetentionRole::Anchor,
                Fence(0),
            )
            .unwrap();

        (cp_a, cp_b, cp_c, pages_a, pages_b, pages_c)
    }

    #[test]
    fn compacted_ancestor_zero_copy_split_preserves_pages_and_allows_new_branch() {
        let id = OffloadIdentity::derive("org/split-model", StateMode::Ordinary);
        let tokens: Vec<u32> = (0..512).collect();
        let hist = PrefixHistory::new(id, &tokens);
        let key_a = hist.key_at(128).unwrap();
        let key_b = hist.key_at(256).unwrap();
        let key_c_new = hist.key_at(192).unwrap();

        let mut tree = PrefixCheckpointTree::new(64, 16_384, 1024, 32, 1, 8).unwrap();
        let pages_a = tree.pages.alloc(2).unwrap();
        let snap_a = tree.snapshots.alloc().unwrap();
        let cp_a = tree
            .publish(
                None,
                key_a,
                hist.bucket_digest_at(128).unwrap(),
                pages_a.clone(),
                snap_a,
                RetentionRole::Endpoint,
                Fence(0),
            )
            .unwrap();
        let pages_b = tree.pages.alloc(2).unwrap();
        let snap_b = tree.snapshots.alloc().unwrap();
        let cp_b = tree
            .publish(
                Some(cp_a),
                key_b,
                hist.bucket_digest_at(256).unwrap(),
                pages_b.clone(),
                snap_b,
                RetentionRole::Message,
                Fence(0),
            )
            .unwrap();
        tree.set_trailing_tokens(cp_a, vec![11, 12]).unwrap();

        // Compact A into B.
        tree.compact_ancestor(cp_a, Fence(5)).unwrap();
        assert_eq!(tree.get(cp_b).unwrap().tail_pages.len(), 4);
        let m = tree
            .lookup_compacted_ancestor(&[key_b, key_a])
            .expect("compacted ancestor match");
        assert_eq!(m.key, key_a);
        assert_eq!(m.heir_id, cp_b);
        assert_eq!(m.consumed_tokens, 128);
        assert_eq!(m.pages_to_split, 2);
        assert_eq!(m.retention_role, RetentionRole::Endpoint);

        // Split A back out with a fresh SnapshotId: ZERO page allocations or copies.
        let free_pages_before = tree.pages.free_count();
        let free_snaps_before = tree.snapshots.free_count();
        let nodes_before = tree.len();
        let restored_snap = tree.snapshots.alloc().unwrap();
        let free_snaps_after_alloc = tree.snapshots.free_count();

        let cp_a2 = tree
            .split_compacted_ancestor(
                key_a,
                cp_b,
                128,
                restored_snap,
                RetentionRole::Endpoint,
            )
            .unwrap();
        assert_ne!(cp_a2, cp_a);
        assert_eq!(tree.pages.free_count(), free_pages_before);
        assert_eq!(tree.snapshots.free_count(), free_snaps_after_alloc);
        assert!(free_snaps_before > free_snaps_after_alloc);
        assert_eq!(tree.len(), nodes_before + 1);

        let node_a = tree.get(cp_a2).unwrap();
        assert_eq!(node_a.tail_pages, pages_a);
        assert_eq!(node_a.parent, None);
        assert_eq!(node_a.children, vec![cp_b]);
        assert_eq!(node_a.snapshot, restored_snap);
        assert_eq!(node_a.trailing_tokens, vec![11, 12]);
        assert_eq!(node_a.child_count(), 1);
        let node_b = tree.get(cp_b).unwrap();
        assert_eq!(node_b.tail_pages, pages_b);
        assert_eq!(node_b.parent, Some(cp_a2));
        assert_eq!(node_b.children.len(), 0);

        let expected_a: Vec<PageId> = pages_a.clone();
        let expected_b: Vec<PageId> = pages_a.iter().chain(pages_b.iter()).copied().collect();
        assert_eq!(tree.full_page_chain(cp_a2).unwrap(), expected_a);
        assert_eq!(tree.full_page_chain(cp_b).unwrap(), expected_b);
        assert_eq!(tree.lookup(&hist).unwrap().id, cp_b);
        assert!(tree.lookup_compacted_ancestor(&[key_a]).is_none());

        // A new branch C attaches right under the restored ancestor A!
        let pages_c = tree.pages.alloc(1).unwrap();
        let snap_c = tree.snapshots.alloc().unwrap();
        let cp_c = tree
            .publish(
                Some(cp_a2),
                key_c_new,
                hist.bucket_digest_at(192).unwrap(),
                pages_c.clone(),
                snap_c,
                RetentionRole::Message,
                Fence(0),
            )
            .unwrap();
        let expected_c: Vec<PageId> = pages_a.iter().chain(pages_c.iter()).copied().collect();
        assert_eq!(tree.full_page_chain(cp_c).unwrap(), expected_c);
        assert_eq!(tree.get(cp_a2).unwrap().children, vec![cp_b, cp_c]);
        // Both original full chains are still intact after branching.
        assert_eq!(tree.full_page_chain(cp_b).unwrap(), expected_b);
    }

    #[test]
    fn cascading_compaction_splits_cleanly_at_shallow_and_mid_boundaries() {
        let id = OffloadIdentity::derive("org/cascade-model", StateMode::Ordinary);
        let tokens: Vec<u32> = (0..512).collect();
        let hist = PrefixHistory::new(id, &tokens);

        // Case 1: cascading A -> B -> C compacted into C, split A then B.
        let mut tree = PrefixCheckpointTree::new(64, 16_384, 1024, 32, 1, 8).unwrap();
        let (cp_a, cp_b, cp_c, pages_a, pages_b, pages_c) =
            build_three_level_chain(&mut tree, &hist);
        tree.compact_ancestor(cp_a, Fence(1)).unwrap();
        tree.compact_ancestor(cp_b, Fence(1)).unwrap();
        assert_eq!(tree.get(cp_c).unwrap().tail_pages.len(), 6);

        let deepest = tree
            .lookup_compacted_ancestor(&[
                hist.key_at(128).unwrap(),
                hist.key_at(256).unwrap(),
            ])
            .expect("cascading compacted ancestors");
        assert_eq!(deepest.consumed_tokens, 256);
        assert_eq!(deepest.heir_id, cp_c);
        assert_eq!(deepest.pages_to_split, 4);
        assert_eq!(deepest.retention_role, RetentionRole::Message);

        let free_pages_before = tree.pages.free_count();
        let snap_a2 = tree.snapshots.alloc().unwrap();
        let cp_a2 = tree
            .split_compacted_ancestor(
                hist.key_at(128).unwrap(),
                cp_c,
                128,
                snap_a2,
                RetentionRole::Endpoint,
            )
            .unwrap();
        assert_eq!(tree.pages.free_count(), free_pages_before);
        assert_eq!(tree.get(cp_a2).unwrap().tail_pages, pages_a);
        assert_eq!(tree.get(cp_c).unwrap().tail_pages.len(), 4);
        assert_eq!(tree.get(cp_c).unwrap().parent, Some(cp_a2));

        // Remaining compacted B entry now splits relative to A with 2 pages.
        let mid = tree
            .lookup_compacted_ancestor(&[hist.key_at(256).unwrap()])
            .expect("B entry reparented after splitting A");
        assert_eq!(mid.key, hist.key_at(256).unwrap());
        assert_eq!(mid.heir_id, cp_c);
        assert_eq!(mid.pages_to_split, 2);

        let snap_b2 = tree.snapshots.alloc().unwrap();
        let cp_b2 = tree
            .split_compacted_ancestor(
                hist.key_at(256).unwrap(),
                cp_c,
                256,
                snap_b2,
                RetentionRole::Message,
            )
            .unwrap();
        let expected_a = pages_a.clone();
        let expected_b: Vec<PageId> = pages_a.iter().chain(pages_b.iter()).copied().collect();
        let expected_c_full: Vec<PageId> = pages_a
            .iter()
            .chain(pages_b.iter())
            .chain(pages_c.iter())
            .copied()
            .collect();
        assert_eq!(tree.get(cp_b2).unwrap().parent, Some(cp_a2));
        assert_eq!(tree.get(cp_b2).unwrap().tail_pages, pages_b);
        assert_eq!(tree.get(cp_b2).unwrap().children, vec![cp_c]);
        assert_eq!(tree.get(cp_c).unwrap().tail_pages, pages_c);
        assert_eq!(tree.full_page_chain(cp_a2).unwrap(), expected_a);
        assert_eq!(tree.full_page_chain(cp_b2).unwrap(), expected_b);
        assert_eq!(tree.full_page_chain(cp_c).unwrap(), expected_c_full);
        assert_eq!(tree.pages.free_count(), free_pages_before);

        // Case 2: same cascade, split the mid boundary B directly out of C first, then A from B.
        let mut tree2 = PrefixCheckpointTree::new(64, 16_384, 1024, 32, 1, 8).unwrap();
        let (cp_a, cp_b, cp_c, pages_a, pages_b, pages_c) =
            build_three_level_chain(&mut tree2, &hist);
        tree2.compact_ancestor(cp_a, Fence(1)).unwrap();
        tree2.compact_ancestor(cp_b, Fence(1)).unwrap();
        let free_pages_before = tree2.pages.free_count();

        let snap_b = tree2.snapshots.alloc().unwrap();
        let cp_b2 = tree2
            .split_compacted_ancestor(
                hist.key_at(256).unwrap(),
                cp_c,
                256,
                snap_b,
                RetentionRole::Message,
            )
            .unwrap();
        assert_eq!(tree2.pages.free_count(), free_pages_before);
        let expected_ab: Vec<PageId> = pages_a.iter().chain(pages_b.iter()).copied().collect();
        let expected_bc: Vec<PageId> = pages_a
            .iter()
            .chain(pages_b.iter())
            .chain(pages_c.iter())
            .copied()
            .collect();
        assert_eq!(tree2.get(cp_b2).unwrap().tail_pages, expected_ab);
        assert_eq!(tree2.get(cp_c).unwrap().parent, Some(cp_b2));
        assert_eq!(tree2.get(cp_c).unwrap().tail_pages, pages_c);
        assert_eq!(tree2.full_page_chain(cp_c).unwrap(), expected_bc);

        // A's compacted entry was reparented to the freshly split B.
        let a_match = tree2
            .lookup_compacted_ancestor(&[hist.key_at(128).unwrap()])
            .expect("A entry reparented to split B");
        assert_eq!(a_match.heir_id, cp_b2);
        assert_eq!(a_match.pages_to_split, 2);

        let snap_a = tree2.snapshots.alloc().unwrap();
        let cp_a2 = tree2
            .split_compacted_ancestor(
                hist.key_at(128).unwrap(),
                cp_b2,
                128,
                snap_a,
                RetentionRole::Endpoint,
            )
            .unwrap();
        assert_eq!(tree2.pages.free_count(), free_pages_before);
        assert_eq!(tree2.get(cp_a2).unwrap().tail_pages, pages_a);
        assert_eq!(tree2.get(cp_b2).unwrap().parent, Some(cp_a2));
        assert_eq!(tree2.get(cp_b2).unwrap().tail_pages, pages_b);
        assert_eq!(tree2.full_page_chain(cp_a2).unwrap(), pages_a);
        assert_eq!(tree2.full_page_chain(cp_b2).unwrap(), expected_ab);
        assert_eq!(tree2.full_page_chain(cp_c).unwrap(), expected_bc);
    }

    #[test]
    fn oversized_record_is_rejected_before_evicting_existing_disk_records() {
        let dir = temp_dir("oversized_no_evict");
        let _cleanup = TempCleanup(dir.clone());
        let id = OffloadIdentity::derive("org/oversize-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let limit = 100_000u64;
        let mut store = DiskStore::open(
            DiskStoreConfig {
                base_dir: dir.clone(),
                disk_limit_bytes: limit,
                max_wave_pages: 64,
                max_inflight_writes: 4,
            },
            id,
            geo.clone(),
        )
        .unwrap();

        let tokens64: Vec<u32> = (0..64).map(|i| i + 1).collect();
        let hist64 = PrefixHistory::new(id, &tokens64);
        let k1 = hist64.key_at(64).unwrap();
        let b1 = hist64.bucket_digest_at(64).unwrap();
        let page = vec![0x11u8; geo.total_page_bytes() as usize];
        let row = vec![0x22u8; geo.total_row_bytes() as usize];
        assert!(store.submit_write(k1, &[], b1, &[page], row).unwrap());

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut events = Vec::new();
        let mut committed = false;
        while !committed && Instant::now() < deadline {
            store.poll(&mut events).unwrap();
            for ev in events.drain(..) {
                if matches!(ev, DiskEvent::Stored { key, .. } if key == k1) {
                    committed = true;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(committed);
        let before = store.stats();
        assert_eq!(before.committed_records, 1);
        assert_eq!(before.evicted_records, 0);
        let path1 = store.namespace_dir().join(k1.record_filename());
        assert!(path1.is_file());

        // 8-page tail record (~160 KiB) exceeds the 100 KB limit: must fail BEFORE any eviction.
        let tokens512: Vec<u32> = (0..512).map(|i| i + 1).collect();
        let hist512 = PrefixHistory::new(id, &tokens512);
        let k2 = hist512.key_at(512).unwrap();
        let b2 = hist512.bucket_digest_at(512).unwrap();
        let big_pages = vec![vec![0x33u8; geo.total_page_bytes() as usize]; 8];
        let row2 = vec![0x44u8; geo.total_row_bytes() as usize];
        let err = store
            .submit_write(k2, &[k1], b2, &big_pages, row2)
            .unwrap_err();
        assert!(err.to_string().contains("exceeds disk_limit_bytes"));

        let after = store.stats();
        assert_eq!(after.committed_records, 1);
        assert_eq!(after.evicted_records, 0);
        assert_eq!(after.inflight_writes, 0);
        assert_eq!(after.used_bytes, before.used_bytes);
        assert!(store.contains_committed(&k1));
        assert!(path1.is_file());
        store.close_with_drain(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn disk_store_row_only_load_and_checksum_validation() {
        let dir = temp_dir("row_only");
        let _cleanup = TempCleanup(dir.clone());
        let id = OffloadIdentity::derive("org/row-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let tokens: Vec<u32> = (0..192).map(|i| i + 7).collect();
        let hist = PrefixHistory::new(id, &tokens);
        let key = hist.key_at(128).unwrap();
        let bucket = hist.bucket_digest_at(128).unwrap();

        let mut store = DiskStore::open(
            DiskStoreConfig {
                base_dir: dir.clone(),
                disk_limit_bytes: 32 * 1024 * 1024,
                max_wave_pages: 64,
                max_inflight_writes: 4,
            },
            id,
            geo.clone(),
        )
        .unwrap();
        let page0 = vec![0x5Au8; geo.total_page_bytes() as usize];
        let row0: Vec<u8> = (0..geo.total_row_bytes() as usize)
            .map(|i| ((i * 13 + 5) % 251) as u8)
            .collect();
        assert!(store
            .submit_write(key, &[], bucket, &[page0, vec![0x6Bu8; geo.total_page_bytes() as usize]], row0.clone())
            .unwrap());

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut events = Vec::new();
        let mut committed = false;
        while !committed && Instant::now() < deadline {
            store.poll(&mut events).unwrap();
            for ev in events.drain(..) {
                if matches!(ev, DiskEvent::Stored { key: k, .. } if k == key) {
                    committed = true;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(committed);

        let hit = store.lookup(&hist, 0).expect("disk hit");
        assert_eq!(hit.restore_pages, 2);
        let loaded = store.load_row_only(&hit).unwrap();
        assert_eq!(loaded, row0);

        // Async row-only restore emits Fetched with zero pages and exact row bytes.
        store.submit_row_read(777, &hit).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut row_fetched = false;
        while !row_fetched && Instant::now() < deadline {
            store.poll(&mut events).unwrap();
            for ev in events.drain(..) {
                if let DiskEvent::Fetched {
                    req_id,
                    payload,
                    ..
                } = ev
                {
                    if req_id == 777 {
                        assert!(payload.pages.is_empty());
                        assert_eq!(payload.row.as_deref(), Some(row0.as_slice()));
                        row_fetched = true;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(row_fetched, "row-only read must complete");
        store.release_chain_pins(&[hit.key]);

        // Corrupting the row segment must fail BLAKE2b-128 row checksum verification.
        let path = store.namespace_dir().join(hit.key.record_filename());
        let (hdr, _len, _has_row) = read_record_header(&path).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw[hdr.row_segment_offset as usize] ^= 0xAA;
        fs::write(&path, &raw).unwrap();
        let err = store.load_row_only(&hit).unwrap_err();
        assert!(err.to_string().contains("checksum mismatch"));
        store.close_with_drain(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn host_store_fetch_with_zero_restore_pages_reads_only_continuation_row() {
        let dir = temp_dir("host_row_only");
        let _cleanup = TempCleanup(dir.clone());
        let id = OffloadIdentity::derive("org/host-row-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let tokens: Vec<u32> = (0..128).map(|i| i + 50).collect();
        let hist = PrefixHistory::new(id, &tokens);
        let key = hist.key_at(64).unwrap();
        let bucket = hist.bucket_digest_at(64).unwrap();
        let row0: Vec<u8> = (0..geo.total_row_bytes() as usize)
            .map(|i| ((i * 7 + 9) % 253) as u8)
            .collect();

        let mut store = HostStoreBuilder::build(
            StoreConfig {
                memory_bytes: 0,
                allow_non_uma_memory_store: false,
                disk: Some(DiskStoreConfig {
                    base_dir: dir.clone(),
                    disk_limit_bytes: 32 * 1024 * 1024,
                    max_wave_pages: 64,
                    max_inflight_writes: 4,
                }),
            },
            id,
            geo.clone(),
        )
        .unwrap()
        .expect("disk host store");

        assert_eq!(
            store
                .store(StoreOffer {
                    key,
                    offered_ancestors: vec![],
                    bucket_digest: bucket,
                    full_pages: vec![vec![0x7Cu8; geo.total_page_bytes() as usize]],
                    row: row0.clone(),
                })
                .unwrap(),
            StoreOutcome::Queued
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut events = Vec::new();
        let mut stored = false;
        while !stored && Instant::now() < deadline {
            store.poll(&mut events).unwrap();
            for ev in events.drain(..) {
                if matches!(ev, StoreEvent::Stored { key: k, .. } if k == key) {
                    stored = true;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(stored);

        let mut hit = store.lookup(&hist, 0).expect("host hit");
        assert_eq!(hit.restore_pages, 1);
        // Simulate zero-copy prefix split: all pages already resident, only row needed.
        hit.restore_pages = 0;
        store.fetch(&hit, TicketId(9)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut fetched = false;
        while !fetched && Instant::now() < deadline {
            store.poll(&mut events).unwrap();
            for ev in events.drain(..) {
                if let StoreEvent::Fetched {
                    ticket_id,
                    payload,
                    ..
                } = ev
                {
                    if ticket_id == TicketId(9) {
                        assert!(payload.pages.is_empty());
                        assert_eq!(payload.row.as_deref(), Some(row0.as_slice()));
                        fetched = true;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(fetched, "row-only host fetch must complete");
        store.close_with_drain(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn disk_store_eviction_wave_reclaims_multiple_records_and_respects_limit() {
        let dir = temp_dir("eviction_wave");
        let _cleanup = TempCleanup(dir.clone());
        let id = OffloadIdentity::derive("org/evict-wave-model", StateMode::Ordinary);
        let geo = sample_geometry(64);
        let record_bytes = 4 * RECORD_ALIGNMENT as u64; // header + csum + 1 page + row
        let limit = 64 * record_bytes;
        let mut store = DiskStore::open(
            DiskStoreConfig {
                base_dir: dir.clone(),
                disk_limit_bytes: limit,
                max_wave_pages: 64,
                max_inflight_writes: 4,
            },
            id,
            geo.clone(),
        )
        .unwrap();

        let page = vec![0x21u8; geo.total_page_bytes() as usize];
        let row = vec![0x32u8; geo.total_row_bytes() as usize];
        let mut leaf_keys = Vec::new();
        let mut events = Vec::new();
        for i in 0..60u32 {
            let tokens: Vec<u32> = (0..64u32)
                .map(|t| i.wrapping_mul(1000).wrapping_add(t + 1))
                .collect();
            let hist = PrefixHistory::new(id, &tokens);
            let key = hist.key_at(64).unwrap();
            let bucket = hist.bucket_digest_at(64).unwrap();
            assert!(store.submit_write(key, &[], bucket, &[page.clone()], row.clone()).unwrap());
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut committed = false;
            while !committed && Instant::now() < deadline {
                store.poll(&mut events).unwrap();
                for ev in events.drain(..) {
                    if matches!(ev, DiskEvent::Stored { key: k, .. } if k == key) {
                        committed = true;
                    }
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(committed, "leaf {i} failed to commit");
            leaf_keys.push(key);
        }
        assert_eq!(store.stats().committed_records, 60);
        assert_eq!(store.stats().used_bytes, 60 * record_bytes);

        // One 50-page root record (~868 KiB) forces a single eviction wave to reclaim ~10 leaves.
        let tokens_big: Vec<u32> = (0..3200u32).map(|i| i * 3 + 11).collect();
        let hist_big = PrefixHistory::new(id, &tokens_big);
        let key_big = hist_big.key_at(3200).unwrap();
        let bucket_big = hist_big.bucket_digest_at(3200).unwrap();
        let big_pages = vec![vec![0x43u8; geo.total_page_bytes() as usize]; 50];
        assert!(store
            .submit_write(key_big, &[], bucket_big, &big_pages, row.clone())
            .unwrap());

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut big_committed = false;
        while !big_committed && Instant::now() < deadline {
            store.poll(&mut events).unwrap();
            for ev in events.drain(..) {
                if matches!(ev, DiskEvent::Stored { key: k, .. } if k == key_big) {
                    big_committed = true;
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(big_committed, "large record failed to commit");

        let st = store.stats();
        assert_eq!(st.evicted_records, 10);
        assert_eq!(st.committed_records, 51);
        assert!(st.used_bytes <= limit);
        // Oldest leaves were reclaimed first; newer leaves and the large record survive.
        for k in &leaf_keys[..10] {
            assert!(!store.contains_committed(k), "oldest leaf must be evicted first");
        }
        for k in &leaf_keys[10..] {
            assert!(store.contains_committed(k), "newer leaf must survive");
        }
        let hit = store.lookup(&hist_big, 0).expect("large record hittable");
        assert_eq!(hit.key, key_big);
        assert_eq!(hit.restore_pages, 50);
        store.close_with_drain(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn duplicate_ticket_and_waiter_ids_are_rejected_and_cancellation_cleans_up() {
        let key_a = PrefixKey {
            consumed_tokens: 64,
            digest: [0x11; 16],
        };
        let key_b = PrefixKey {
            consumed_tokens: 128,
            digest: [0x22; 16],
        };
        let mut pool = RestoreTicketPool::new();
        let mut allocs = 0usize;
        let tid = match pool
            .attach_or_create(RequestId(1), key_a, None, 256, || {
                allocs += 1;
                Ok((vec![PageId(1), PageId(2)], SnapshotId(1)))
            })
            .unwrap()
        {
            TicketAttach::Created(tid) => tid,
            other => panic!("expected Created, got {other:?}"),
        };
        assert_eq!(allocs, 1);

        // Duplicate active RequestId is rejected without allocating permits.
        let err = pool.attach_or_create(RequestId(1), key_a, None, 256, || {
            allocs += 1;
            Ok((vec![PageId(3)], SnapshotId(2)))
        });
        assert!(err.is_err());
        assert_eq!(allocs, 1);
        assert_eq!(pool.active_ticket_count(), 1);
        assert_eq!(pool.active_waiter_count(), 1);

        // Second request joins existing ticket with zero extra allocation.
        assert_eq!(
            pool.attach_or_create(RequestId(2), key_a, None, 256, || {
                allocs += 1;
                Ok((vec![], SnapshotId(9)))
            })
            .unwrap(),
            TicketAttach::JoinedExisting(tid)
        );
        assert_eq!(allocs, 1);

        // Cancel waiter 1: detaches cleanly, doesn't disturb waiter 2, and blocks reattach while
        // the ticket is still in flight.
        assert_eq!(pool.cancel_waiter(RequestId(1)), Some(tid));
        assert_eq!(pool.active_waiter_count(), 1);
        assert_eq!(pool.get_by_id(tid).unwrap().waiters, vec![RequestId(2)]);
        assert!(pool
            .attach_or_create(RequestId(1), key_b, None, 256, || {
                allocs += 1;
                Ok((vec![], SnapshotId(10)))
            })
            .is_err());
        assert_eq!(allocs, 1);

        // Tick another ticket where the sole waiter cancels: completion still returns the ticket's
        // destination permits to the caller for fence-gated release (no leaked permit).
        let tid_b = match pool
            .attach_or_create(RequestId(3), key_b, None, 64, || {
                Ok((vec![PageId(4)], SnapshotId(3)))
            })
            .unwrap()
        {
            TicketAttach::Created(tid) => tid,
            other => panic!("expected Created, got {other:?}"),
        };
        assert_eq!(pool.cancel_waiter(RequestId(3)), Some(tid_b));
        let completed_b = pool
            .complete(tid_b, Ok(CheckpointPayload { pages: vec![], row: None }))
            .unwrap();
        assert!(completed_b.ticket.waiters.is_empty());
        assert_eq!(completed_b.ticket.destination_pages, vec![PageId(4)]);
        assert_eq!(completed_b.ticket.destination_snapshot, SnapshotId(3));

        // Completing active ticket 1 returns remaining waiter and destination pages.
        let completed = pool
            .complete(tid, Ok(CheckpointPayload { pages: vec![], row: None }))
            .unwrap();
        assert_eq!(completed.ticket.waiters, vec![RequestId(2)]);
        assert_eq!(completed.ticket.destination_pages, vec![PageId(1), PageId(2)]);
        assert_eq!(completed.ticket.destination_snapshot, SnapshotId(1));
        assert_eq!(pool.active_ticket_count(), 0);
        assert_eq!(pool.active_waiter_count(), 0);

        // Duplicate complete is rejected cleanly.
        assert!(pool
            .complete(tid, Ok(CheckpointPayload { pages: vec![], row: None }))
            .is_err());

        // After completion, cancelled request IDs are released and can be reused cleanly.
        let tid_reused = match pool
            .attach_or_create(RequestId(1), key_b, None, 64, || {
                Ok((vec![PageId(5)], SnapshotId(4)))
            })
            .unwrap()
        {
            TicketAttach::Created(tid) => tid,
            other => panic!("expected Created, got {other:?}"),
        };
        assert_ne!(tid_reused, tid);
    }
}
