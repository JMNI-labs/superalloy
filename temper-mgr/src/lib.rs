//! `superalloy-temper-mgr`: Cross-process Unix-domain-socket record broker and client protocol
//! for sharing committed `superalloy-temper` `F_NOCACHE` NVMe prefix-cache records safely with
//! `flock` locking and clean shutdown drain.
//!
//! Strictly ZERO Metal / `quench` dependency.

pub mod broker;
pub mod client;
pub mod error;
pub mod protocol;

pub use broker::{BrokerConfig, TemperBroker, CLIENT_IO_TIMEOUT, MAX_ACTIVE_CLIENTS};
pub use client::{ClientHandshake, TemperClient};
pub use error::BrokerError;
pub use protocol::{
    BrokerHit, BrokerRequest, BrokerResponse, BROKER_PROTOCOL_VERSION, MAX_BLOB_FRAME_BYTES,
    MAX_CONTROL_FRAME_BYTES, MAX_PAYLOAD_FRAME_BYTES, MAX_PREFIX_KEY_CHAIN_LEN,
};

#[cfg(test)]
mod tests;
