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
mod tests;
