use thiserror::Error;

#[derive(Debug, Error)]
pub enum LatticeError {
    #[error("invalid world topology: {0}")]
    InvalidTopology(String),
    #[error("grant verification failed: {0}")]
    GrantVerification(String),
    #[error("grant expired (now={now_unix_s}, expires={expires_at_unix_s})")]
    GrantExpired {
        now_unix_s: u64,
        expires_at_unix_s: u64,
    },
    #[error("rank consensus mismatch at sequence {sequence}: {detail}")]
    ConsensusMismatch { sequence: u64, detail: String },
    #[error("coordinator already shut down")]
    ShutDown,
    #[error("transport poisoned or failed: {0}")]
    Transport(String),
    #[error("RDMA verbs unavailable: {0}")]
    RdmaUnavailable(String),
    #[error("collective operation '{operation}' timed out after {elapsed_ms} ms")]
    Timeout { operation: String, elapsed_ms: u64 },
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("peer rank {rank} failed: {detail}")]
    PeerFailed { rank: u32, detail: String },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}
