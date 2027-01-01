//! `superalloy`: Application library orchestrating verified `ingot` loading, `publisher.json`
//! trust management, `.verified` blob cache inspection/GC, Hub download planning, Metal 4
//! hardware `doctor` diagnostics, and zero-Python `forge` serving sessions.

pub mod cache;
pub mod cluster;
pub mod config;
pub mod doctor;
pub mod error;
pub mod hub;
pub mod session;
pub mod trust;

pub use cache::{CacheVerificationResult, CachedModelSummary, GcReport, ModelCacheManager};
pub use cluster::{
    build_remote_follower_args, build_remote_follower_shell_command, build_session_grants,
    compute_remote_path, detect_local_binary, discover_local_tb5_links, issue_session_grant,
    load_grant_from_path_or_stdin, match_tb5_peer_link, parse_hosts, parse_tb5_slash30_links,
    prepare_turnkey_cluster_launch, resolve_peer_staging_address, resolve_remote_binary,
    resolve_rendezvous_addr, select_remote_binary_from_probe, shell_quote, stage_ingot_to_peers,
    validate_safe_path, write_private_grant_file, FollowerForwardOptions, FollowerProcessGuard,
    HostSpec, PeerStagingReport, PeerStagingStatus, ResolvedPeerAddress, StagingReport,
    Tb5Slash30Link, TurnkeyLaunchContext, DEFAULT_GRANT_TTL_SECS, DEFAULT_REMOTE_BIN_REL,
    DEFAULT_RENDEZVOUS_PORT, SSH_CONNECT_TIMEOUT_SECS,
};
pub use config::{default_config_path, SuperalloyConfig};
pub use doctor::{run_doctor, DoctorReport};
pub use error::SuperalloyError;
pub use hub::{
    adopt_cached_blob, find_hf_cache_blob, format_byte_count, parse_hub_search_response,
    parse_hub_tree_response, validate_repo_and_revision, AdoptedBlobReport, DownloadPlan,
    HubClient, HubConfig, HubCoreRef, HubReuseProgress, HubTreeEntry, ModelSearchQuery,
    PublishedCoreEntry, PullCoreReport, DEFAULT_SEARCH_LIMIT, HUB_CONFIG_FILENAME,
};
pub use session::{
    build_ingot_inspect_report, inspect_ingot_json, inspect_ingot_json_with_options,
    inspect_unverified_claim, sign_ingot_file, sign_ingot_file_with_passphrase,
    stage_cluster_ingot, ServingSession, SessionConfig,
};
pub use superalloy_flux::raise_nofile_limit;
pub use trust::{
    default_cache_dir, default_trust_path, encode_encrypted_signing_key_pem,
    encode_encrypted_signing_key_pem_with_params, encode_signing_key_pem, ensure_private_dir,
    generate_signing_key, is_encrypted_signing_key_file, is_encrypted_signing_key_pem,
    load_signing_key, load_signing_key_with_passphrase, parse_encrypted_signing_key_pem,
    parse_public_key, parse_signing_key_str, publisher_json_entry, read_passphrase_from_file,
    read_passphrase_interactive, save_encrypted_signing_key_file, set_private_file_perms,
    validate_passphrase, TrustManager, DEFAULT_SCRYPT_LOG_N, DEFAULT_SCRYPT_P, DEFAULT_SCRYPT_R,
    MIN_PASSPHRASE_BYTES,
};

#[cfg(test)]
mod tests;
