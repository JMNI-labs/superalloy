//! Scheduler-owned coalesced `RestoreTicket`s with wait-budget gating, shared-prefix fan-out,
//! and waiter-safe cancellation.

use std::collections::HashMap;
use std::time::Duration;

use crate::checkpoint::{CheckpointId, PageId, SnapshotId};
use crate::error::TemperError;
use crate::hash::PrefixKey;
use crate::record::CheckpointPayload;

/// Unique request identifier attached to a restore ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub u64);

/// Unique ticket identifier owned by the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TicketId(pub u64);

/// Wait-budget gate deciding whether restoring from NVMe beats recomputing prefill.
///
/// Default rule: admit restore only if `transfer_time < 0.5 * replaced_prefill_time`.
#[derive(Debug, Clone, Copy)]
pub struct WaitBudgetPolicy {
    /// Maximum allowed ratio `transfer_time / replaced_prefill_time` (default `0.5`).
    pub max_transfer_to_prefill_ratio: f64,
    /// Estimated NVMe sustained read rate (bytes/sec).
    pub nvme_read_bytes_per_sec: f64,
    /// Estimated prefill compute rate (tokens/sec).
    pub prefill_tokens_per_sec: f64,
    /// Fixed per-restore setup overhead (seconds).
    pub setup_overhead_secs: f64,
}

impl Default for WaitBudgetPolicy {
    fn default() -> Self {
        Self {
            max_transfer_to_prefill_ratio: 0.5,
            nvme_read_bytes_per_sec: 4.0 * 1024.0 * 1024.0 * 1024.0, // 4 GiB/s NVMe
            prefill_tokens_per_sec: 2_500.0,
            setup_overhead_secs: 0.0005, // 0.5 ms
        }
    }
}

/// Evaluation result from [`WaitBudgetPolicy::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaitBudgetDecision {
    pub allowed: bool,
    pub estimated_transfer_secs: f64,
    pub replaced_prefill_secs: f64,
}

impl WaitBudgetPolicy {
    /// Evaluate whether `transfer_time < max_transfer_to_prefill_ratio * replaced_prefill_time`.
    pub fn evaluate(&self, transfer_bytes: u64, replaced_tokens: u64) -> WaitBudgetDecision {
        if replaced_tokens == 0 || self.nvme_read_bytes_per_sec <= 0.0 || self.prefill_tokens_per_sec <= 0.0 {
            return WaitBudgetDecision {
                allowed: false,
                estimated_transfer_secs: f64::INFINITY,
                replaced_prefill_secs: 0.0,
            };
        }
        let estimated_transfer_secs =
            self.setup_overhead_secs + (transfer_bytes as f64 / self.nvme_read_bytes_per_sec);
        let replaced_prefill_secs = replaced_tokens as f64 / self.prefill_tokens_per_sec;
        let allowed =
            estimated_transfer_secs < self.max_transfer_to_prefill_ratio * replaced_prefill_secs;
        WaitBudgetDecision {
            allowed,
            estimated_transfer_secs,
            replaced_prefill_secs,
        }
    }

    pub fn estimated_transfer_duration(&self, transfer_bytes: u64) -> Duration {
        let secs =
            self.setup_overhead_secs + (transfer_bytes as f64 / self.nvme_read_bytes_per_sec.max(1.0));
        Duration::from_secs_f64(secs.max(0.0))
    }
}

/// In-flight scheduler-owned restore ticket.
///
/// Owns destination `pages` and `snapshot` independently of any individual request so cancelling
/// one waiter NEVER aborts the transfer or frees physical IDs under in-flight I/O.
#[derive(Debug, Clone)]
pub struct RestoreTicket {
    pub id: TicketId,
    pub key: PrefixKey,
    pub gpu_ancestor: Option<CheckpointId>,
    pub destination_pages: Vec<PageId>,
    pub destination_snapshot: SnapshotId,
    pub transfer_bytes: u64,
    pub waiters: Vec<RequestId>,
}

impl RestoreTicket {
    /// Checked destination permit byte size (`destination_pages.len() * page_bytes + row_bytes`).
    pub fn checked_destination_bytes(&self, page_bytes: u64, row_bytes: u64) -> Option<u64> {
        (self.destination_pages.len() as u64)
            .checked_mul(page_bytes)?
            .checked_add(row_bytes)
    }
}

/// Result of attaching a request to [`RestoreTicketPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TicketAttach {
    /// New transfer ticket created; caller must submit `HostStore::fetch` for this ticket.
    Created(TicketId),
    /// Coalesced onto an already in-flight ticket; no duplicate I/O should be submitted!
    JoinedExisting(TicketId),
}

/// Completion notification emitted when an in-flight restore finishes.
#[derive(Debug)]
pub struct CompletedTicket {
    pub ticket: RestoreTicket,
    pub result: Result<CheckpointPayload, String>,
}

/// Scheduler-owned registry of in-flight coalesced restore tickets.
#[derive(Debug, Default)]
pub struct RestoreTicketPool {
    next_id: u64,
    by_key: HashMap<PrefixKey, RestoreTicket>,
    by_id: HashMap<TicketId, PrefixKey>,
    waiter_to_ticket: HashMap<RequestId, TicketId>,
    /// Cancelled waiters mapped to the ticket they detached from (cleaned on completion).
    cancelled_waiters: HashMap<RequestId, TicketId>,
}

impl RestoreTicketPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_ticket_count(&self) -> usize {
        self.by_key.len()
    }

    pub fn active_waiter_count(&self) -> usize {
        self.waiter_to_ticket.len()
    }

    pub fn get_by_id(&self, id: TicketId) -> Option<&RestoreTicket> {
        let key = self.by_id.get(&id)?;
        self.by_key.get(key)
    }

    pub fn get_by_key(&self, key: &PrefixKey) -> Option<&RestoreTicket> {
        self.by_key.get(key)
    }

    /// Attach `request_id` to an existing in-flight restore for `key`, or create a new ticket
    /// owning `(destination_pages, destination_snapshot)`.
    ///
    /// When joining an existing ticket, `alloc_resources` is NOT invoked (zero duplicate pages!).
    pub fn attach_or_create<F>(
        &mut self,
        request_id: RequestId,
        key: PrefixKey,
        gpu_ancestor: Option<CheckpointId>,
        transfer_bytes: u64,
        alloc_resources: F,
    ) -> Result<TicketAttach, TemperError>
    where
        F: FnOnce() -> Result<(Vec<PageId>, SnapshotId), TemperError>,
    {
        if self.waiter_to_ticket.contains_key(&request_id) {
            return Err(TemperError::Ticket(format!(
                "request {request_id:?} is already attached to a restore ticket"
            )));
        }
        if self.cancelled_waiters.contains_key(&request_id) {
            return Err(TemperError::Ticket(format!(
                "request {request_id:?} was cancelled and cannot be reattached while its ticket is in flight"
            )));
        }

        if let Some(existing) = self.by_key.get_mut(&key) {
            if existing.waiters.contains(&request_id) {
                return Err(TemperError::Ticket(format!(
                    "request {request_id:?} is already waiting on ticket {:?}",
                    existing.id
                )));
            }
            existing.waiters.push(request_id);
            let tid = existing.id;
            self.waiter_to_ticket.insert(request_id, tid);
            return Ok(TicketAttach::JoinedExisting(tid));
        }

        // Reserve the ticket ID BEFORE allocating destination permit resources so overflow or a
        // duplicate active ticket ID never leaks pages/snapshots.
        let next = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| TemperError::Ticket("restore ticket id space exhausted".to_string()))?;
        let id = TicketId(next);
        if self.by_id.contains_key(&id) {
            return Err(TemperError::Ticket(format!(
                "duplicate active restore ticket id {id:?}"
            )));
        }
        let (destination_pages, destination_snapshot) = alloc_resources()?;
        self.next_id = next;
        let ticket = RestoreTicket {
            id,
            key,
            gpu_ancestor,
            destination_pages,
            destination_snapshot,
            transfer_bytes,
            waiters: vec![request_id],
        };
        self.by_key.insert(key, ticket);
        self.by_id.insert(id, key);
        self.waiter_to_ticket.insert(request_id, id);
        Ok(TicketAttach::Created(id))
    }

    /// Waiter-safe cancellation: detaches `request_id` cleanly from its ticket WITHOUT aborting
    /// the in-flight transfer or disturbing any other waiter sharing the ticket!
    ///
    /// Returns `Some(ticket_id)` if `request_id` was waiting on a ticket.
    pub fn cancel_waiter(&mut self, request_id: RequestId) -> Option<TicketId> {
        let tid = self.waiter_to_ticket.remove(&request_id)?;
        if let Some(key) = self.by_id.get(&tid) {
            if let Some(ticket) = self.by_key.get_mut(key) {
                ticket.waiters.retain(|&w| w != request_id);
            }
        }
        self.cancelled_waiters.insert(request_id, tid);
        Some(tid)
    }

    /// Complete an in-flight ticket when disk/host transfer finishes.
    /// Returns the ticket (with all remaining non-cancelled waiters) and the transfer result.
    pub fn complete(
        &mut self,
        ticket_id: TicketId,
        result: Result<CheckpointPayload, String>,
    ) -> Result<CompletedTicket, TemperError> {
        let key = self.by_id.remove(&ticket_id).ok_or_else(|| {
            TemperError::Ticket(format!("unknown restore ticket {ticket_id:?}"))
        })?;
        let ticket = self.by_key.remove(&key).ok_or_else(|| {
            TemperError::Ticket(format!("ticket {ticket_id:?} missing from key map"))
        })?;
        for &w in &ticket.waiters {
            self.waiter_to_ticket.remove(&w);
        }
        // Cancelled waiters for this ticket are fully released with the ticket's permits.
        self.cancelled_waiters.retain(|_, tid| *tid != ticket_id);
        Ok(CompletedTicket { ticket, result })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticket_id_overflow_fails_cleanly_without_allocating_permits() {
        let mut pool = RestoreTicketPool::new();
        pool.next_id = u64::MAX;
        let key = PrefixKey {
            consumed_tokens: 64,
            digest: [0x5A; 16],
        };
        let mut allocated = false;
        let err = pool
            .attach_or_create(RequestId(1), key, None, 128, || {
                allocated = true;
                Ok((vec![PageId(1)], SnapshotId(1)))
            })
            .unwrap_err();
        assert!(err.to_string().contains("id space exhausted"));
        assert!(!allocated, "permits must not be allocated on ticket id overflow");
        assert_eq!(pool.active_ticket_count(), 0);
        assert_eq!(pool.active_waiter_count(), 0);
    }

    #[test]
    fn duplicate_active_waiter_join_is_rejected_cleanly() {
        let mut pool = RestoreTicketPool::new();
        let key = PrefixKey {
            consumed_tokens: 64,
            digest: [0x6B; 16],
        };
        let attach = pool
            .attach_or_create(RequestId(42), key, None, 512, || {
                Ok((vec![PageId(7)], SnapshotId(3)))
            })
            .unwrap();
        let TicketAttach::Created(tid) = attach else {
            panic!("expected Created");
        };
        // Same request ID joining the same key must be rejected, not pushed twice.
        assert!(pool
            .attach_or_create(RequestId(42), key, None, 512, || {
                Ok((vec![PageId(8)], SnapshotId(4)))
            })
            .is_err());
        let ticket = pool.get_by_id(tid).unwrap();
        assert_eq!(ticket.waiters, vec![RequestId(42)]);
        assert_eq!(pool.active_waiter_count(), 1);
        assert_eq!(ticket.checked_destination_bytes(4096, 1024), Some(5120));
        assert_eq!(ticket.checked_destination_bytes(u64::MAX, 1), None);
        assert_eq!(ticket.checked_destination_bytes(u64::MAX - 10, 100), None);
    }
}
