//! Serving session lifecycle, ingot inspection, and offline re-signing helpers.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use prost::Message;
use superalloy_flux::{align_up, DirectFile};
use superalloy_forge::frontend::{ChatTemplate, NativeTokenizer};
use superalloy_forge::server::{serve_with_config, ServerTransportConfig};
use superalloy_forge::{
    parse_pool_address_kind, EmbeddingTableRuntimeConfig, EmbeddingTableStorage,
    EngineConfig, EngineHandle, KvCacheLimit, MemoryLimit, ModelLoadConfig, NativeModel,
    PolicyConfig, PolicyPreset, PoolAddress, DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
    DEFAULT_OPS_PER_CB_SPLIT,
};
use superalloy_ingot::proto::{
    CoreBody, DeploymentBody, PayloadDescriptor, PublisherMetadata, RankBody,
};
use superalloy_ingot::safetensors::{
    resolve_safe_relative_path, ALIGN_TENSOR_PREFIX, TENSOR_LOCATIONS, TENSOR_MANIFEST,
};
use superalloy_ingot::{
    build_inspect_report_with_options, inspect_json, inspect_json_with_options,
    sign_protected_core, ContainerForm, CoreClaim, IngotContainer, InspectOptions, InspectReport,
    PublisherTrustStore, VerifiedCore, FORMAT_METADATA_VALUE, INGOT_ALIGNMENT, MAX_HEADER_BYTES,
    SUPPORTED_PAYLOAD_FORMAT_VERSION,
};
use superalloy_lattice::{
    connect_multinode_uc_transport, detect_routable_local_ip, plan_multinode_rdma_fabric,
    preopen_uc_links, CollectiveTransport, DEFAULT_CONTROL_TIMEOUT, DEFAULT_MULTI_RAIL_MIN_BYTES,
    FabricDiagnostics, GrantPolicy, LiveRdma, MAX_UC_QPS_PER_HOST, RankCoordinator, RankEndpoint,
    RankId, RdmaBackend, RendezvousConfig, RendezvousHello, TcpRailListeners, TcpRailTransport,
    TcpRankCoordinator, WorldTopology,
};
use superalloy_temper::{
    CacheGeometry as TemperCacheGeometry, DiskStoreConfig, HostStoreBuilder, OffloadIdentity,
    PagePlaneSpec, StateMode, StoreConfig,
};

use crate::cluster::{
    build_session_grants, discover_local_tb5_links, load_grant_from_path_or_stdin, parse_hosts,
    prepare_turnkey_cluster_launch, resolve_peer_staging_address, stage_ingot_to_peers,
    FollowerForwardOptions, FollowerProcessGuard, ResolvedPeerAddress, StagingReport,
    DEFAULT_GRANT_TTL_SECS,
};
use crate::error::SuperalloyError;
use crate::trust::load_signing_key_with_passphrase;

/// Complete configuration for starting a `superalloy run` serving session.
#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub ingot_path: PathBuf,
    pub trust_store: PublisherTrustStore,
    pub cache_dir: PathBuf,
    pub device_ordinal: u32,
    pub memory_limit: Option<MemoryLimit>,
    pub kv_cache_limit: KvCacheLimit,
    pub served_model_name: Option<String>,
    pub max_concurrency: Option<u32>,
    pub verify_weights: bool,
    pub prefix_cache_memory_bytes: u64,
    pub prefix_cache_disk: Option<PathBuf>,
    pub prefix_cache_disk_limit_bytes: u64,
    pub prefix_cache_max_age: Option<Duration>,
    pub prefix_cache_drain_on_shutdown: Option<Duration>,
    pub prefix_cache_pool: Option<String>,
    pub ops_per_cb_split: u32,
    pub poison_scratch: bool,
    pub max_context_override: Option<u64>,
    pub min_cached_tokens_per_active: u64,
    /// Opt into `DedicatedUnified` memory topology on a dedicated headless inference host
    /// (defaults to `false`, which uses fail-closed `InteractiveUnified` semantics).
    pub dedicated_host: bool,
    pub scheduler_policy: PolicyPreset,
    pub scheduler_terminal_value: Option<f64>,
    pub scheduler_terminal_age_price: Option<f64>,
    pub scheduler_checkpoint_extra_work_fraction: Option<f64>,
    pub max_prefill_chunk: Option<usize>,
    pub mtp_draft_tokens: Option<usize>,
    pub mtp_adaptive_verification: Option<bool>,
    pub mtp_adaptive_verification_alpha: Option<f64>,
    pub embedding_table_storage: Option<EmbeddingTableStorage>,
    pub embedding_table_cache_size: Option<u64>,
    pub embedding_table_resident_scales: Option<bool>,
    pub embedding_table_workers: Option<usize>,
    pub hosts: Vec<String>,
    pub rendezvous: Option<String>,
    pub rank: Option<usize>,
    pub agents_file: Option<PathBuf>,
    pub controller_key: Option<PathBuf>,
    pub stage_only: bool,
    pub trust_file: Option<PathBuf>,
    pub grant_file: Option<PathBuf>,
    pub api_key: Option<String>,
    pub allowed_origins: Vec<String>,
    pub core_parameters: BTreeMap<String, f32>,
    pub queue_capacity: usize,
    pub drain_timeout: Duration,
    /// Maximum time a generation request may wait for admission / first token (`504` on expiry).
    pub queue_timeout: Option<Duration>,
    /// Maximum wall-clock duration for a single HTTP generation request (`504` on expiry).
    pub request_timeout: Option<Duration>,
}

impl SessionConfig {
    pub fn new(ingot_path: PathBuf, trust_store: PublisherTrustStore, cache_dir: PathBuf) -> Self {
        Self {
            ingot_path,
            trust_store,
            cache_dir,
            device_ordinal: 0,
            memory_limit: None,
            kv_cache_limit: KvCacheLimit::Memory,
            served_model_name: None,
            max_concurrency: None,
            verify_weights: false,
            prefix_cache_memory_bytes: 0,
            prefix_cache_disk: None,
            prefix_cache_disk_limit_bytes: 16 * 1024 * 1024 * 1024, // 16 GiB default
            prefix_cache_max_age: None,
            prefix_cache_drain_on_shutdown: None,
            prefix_cache_pool: None,
            ops_per_cb_split: DEFAULT_OPS_PER_CB_SPLIT,
            poison_scratch: false,
            max_context_override: None,
            min_cached_tokens_per_active: DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
            dedicated_host: false,
            scheduler_policy: PolicyPreset::Balanced,
            scheduler_terminal_value: None,
            scheduler_terminal_age_price: None,
            scheduler_checkpoint_extra_work_fraction: None,
            max_prefill_chunk: None,
            mtp_draft_tokens: None,
            mtp_adaptive_verification: None,
            mtp_adaptive_verification_alpha: None,
            embedding_table_storage: None,
            embedding_table_cache_size: None,
            embedding_table_resident_scales: None,
            embedding_table_workers: None,
            hosts: Vec::new(),
            rendezvous: None,
            rank: None,
            agents_file: None,
            controller_key: None,
            stage_only: false,
            trust_file: None,
            grant_file: None,
            api_key: None,
            allowed_origins: Vec::new(),
            core_parameters: BTreeMap::new(),
            queue_capacity: 64,
            drain_timeout: Duration::from_secs(5),
            queue_timeout: None,
            request_timeout: None,
        }
    }

    /// Resolve effective Tier 2 embedding table runtime configuration and validate constraints.
    pub fn embedding_table_config(&self) -> Result<EmbeddingTableRuntimeConfig, SuperalloyError> {
        let mut cfg = EmbeddingTableRuntimeConfig::default();
        if let Some(s) = self.embedding_table_storage {
            cfg.storage = s;
        }
        if let Some(sz) = self.embedding_table_cache_size {
            cfg.cache_size_bytes = sz;
        }
        if let Some(rs) = self.embedding_table_resident_scales {
            cfg.resident_scales = rs;
        }
        if let Some(w) = self.embedding_table_workers {
            cfg.worker_threads = w;
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Active serving session wrapping a live [`EngineHandle`].
pub struct ServingSession {
    engine: EngineHandle,
    allowed_origins: Vec<String>,
    queue_timeout: Option<Duration>,
    request_timeout: Option<Duration>,
    _followers: Option<FollowerProcessGuard>,
}

/// Validate a multi-rank ingot locally and stage/verify it (plus `publisher.json`) on every
/// remote peer in `cfg.hosts` (`1..world_size`) before GPU initialization or rendezvous.
pub fn stage_cluster_ingot(cfg: &SessionConfig) -> Result<StagingReport, SuperalloyError> {
    if cfg.hosts.is_empty() {
        return Err(SuperalloyError::Config(
            "--stage-only requires --hosts <host0,host1,...>".to_string(),
        ));
    }
    let parsed_hosts = parse_hosts(&cfg.hosts)?;
    let verified = VerifiedCore::open(&cfg.ingot_path, &cfg.trust_store)?;
    let multi_dep = verified
        .deployments
        .iter()
        .find(|d| d.deployment.tensor_parallel > 1 || d.ranks.len() > 1)
        .ok_or_else(|| {
            SuperalloyError::Config(
                "multi-host lattice options (--hosts/--rank/--rendezvous/--stage-only) require a multi-rank deployment in the ingot (this ingot contains only single-rank deployments)".to_string(),
            )
        })?;
    let world_size = multi_dep
        .deployment
        .tensor_parallel
        .max(multi_dep.ranks.len() as u32);
    if parsed_hosts.len() != world_size as usize {
        return Err(SuperalloyError::Config(format!(
            "--hosts count ({}) must match deployment world_size ({world_size})",
            parsed_hosts.len()
        )));
    }
    let claimed_ns = verified
        .core_body
        .publisher
        .as_ref()
        .map(|p| p.namespace.clone())
        .unwrap_or_default();
    let _authorized = verified.authorize(&claimed_ns, false)?;

    let local_tb5 = discover_local_tb5_links();
    let resolved_peers: Vec<ResolvedPeerAddress> = parsed_hosts
        .iter()
        .enumerate()
        .map(|(idx, spec)| {
            if idx == 0 {
                ResolvedPeerAddress {
                    spec: spec.clone(),
                    staging_ip_override: None,
                    local_tb5_ip: None,
                }
            } else {
                resolve_peer_staging_address(spec, &local_tb5)
            }
        })
        .collect();

    stage_ingot_to_peers(
        &cfg.ingot_path,
        cfg.trust_file.as_deref(),
        &resolved_peers,
        world_size,
    )
}

impl ServingSession {
    /// Open, cryptographically verify, load zero-JIT onto Metal 4, and start the P-core worker.
    pub fn start(cfg: SessionConfig) -> Result<Self, SuperalloyError> {
        if cfg.max_prefill_chunk == Some(0) {
            return Err(SuperalloyError::Config(
                "max_prefill_chunk must be >= 1".to_string(),
            ));
        }
        // Resolve & validate Tier 2 embedding table runtime configuration upfront.
        let embedding_cfg = cfg.embedding_table_config()?;

        // Validate prefix-cache pool address (and probe local Unix broker socket when `unix:PATH`).
        if let Some(ref pool_addr) = cfg.prefix_cache_pool {
            match parse_pool_address_kind(pool_addr).map_err(SuperalloyError::Config)? {
                PoolAddress::Unix(sock_path) => {
                    #[cfg(unix)]
                    {
                        std::os::unix::net::UnixStream::connect(&sock_path).map_err(|e| {
                            SuperalloyError::Config(format!(
                                "failed to connect to temper prefix-cache pool at unix:{}: {e}",
                                sock_path.display()
                            ))
                        })?;
                    }
                    #[cfg(not(unix))]
                    {
                        return Err(SuperalloyError::Config(format!(
                            "unix prefix-cache pool `{}` is not supported on this OS",
                            sock_path.display()
                        )));
                    }
                }
                PoolAddress::TcpPlaintext(addr) => {
                    return Err(SuperalloyError::Config(format!(
                        "remote TCP prefix-cache pool `{addr}` is not yet implemented; only local unix:PATH pools are supported"
                    )));
                }
                PoolAddress::TcpTls(addr) => {
                    return Err(SuperalloyError::Config(format!(
                        "remote TLS prefix-cache pool `tls:{addr}` is not yet implemented; only local unix:PATH pools are supported"
                    )));
                }
            }
        }

        // Validate multi-Mac `lattice` flag dependencies before opening the core.
        if (cfg.agents_file.is_some() || cfg.controller_key.is_some()) && cfg.hosts.is_empty() {
            return Err(SuperalloyError::Config(
                "--agents-file and --controller-key require --hosts".to_string(),
            ));
        }

        let verified = VerifiedCore::open(&cfg.ingot_path, &cfg.trust_store)?;

        // Validate multi-Mac lattice flags locally against the ingot BEFORE authorizing or opening
        // any network sockets so local config/authorization errors never stall peer ranks.
        let requested_multi_rank = !cfg.hosts.is_empty()
            || cfg.rank.is_some()
            || cfg.rendezvous.is_some()
            || cfg.stage_only;
        let multi_rank_launch: Option<(u32, u32, MultiRankLaunchMode<'_>)> = if requested_multi_rank {
            let multi_dep = verified
                .deployments
                .iter()
                .find(|d| d.deployment.tensor_parallel > 1 || d.ranks.len() > 1);
            let Some(multi_dep) = multi_dep else {
                return Err(SuperalloyError::Config(
                    "multi-host lattice options (--hosts/--rank/--rendezvous/--stage-only) require a multi-rank deployment in the ingot (this ingot contains only single-rank deployments)".to_string(),
                ));
            };
            if let Some(rank_idx) = cfg.rank {
                let rank_exists = verified
                    .deployments
                    .iter()
                    .any(|d| d.ranks.iter().any(|r| r.rank as usize == rank_idx));
                if !rank_exists {
                    return Err(SuperalloyError::Config(format!(
                        "requested --rank {rank_idx} does not exist in any deployment of this ingot"
                    )));
                }
            }
            let world_size = multi_dep
                .deployment
                .tensor_parallel
                .max(multi_dep.ranks.len() as u32);
            if !cfg.hosts.is_empty() {
                let parsed_hosts = parse_hosts(&cfg.hosts)?;
                if parsed_hosts.len() != world_size as usize {
                    return Err(SuperalloyError::Config(format!(
                        "--hosts count ({}) must match deployment world_size ({world_size})",
                        parsed_hosts.len()
                    )));
                }
            }
            let launch_mode = validate_multi_rank_launch_args(
                cfg.stage_only,
                cfg.rank,
                !cfg.hosts.is_empty(),
                cfg.rendezvous.as_deref(),
            )?;
            let local_rank = cfg.rank.unwrap_or(0) as u32;
            Some((world_size, local_rank, launch_mode))
        } else {
            None
        };

        let claimed_ns = verified
            .core_body
            .publisher
            .as_ref()
            .map(|p| p.namespace.clone())
            .unwrap_or_default();
        let core_id_hex = hex::encode(&verified.core_body.core_id);
        // Authorize the core BEFORE rendezvous bootstrap so an authorization error fails locally
        // without stalling peer ranks waiting on the control channel.
        // Full streaming payload SHA-256 verification runs inside `NativeModel::load` when
        // `cfg.verify_weights == true` (even if `.verified` cache already exists).
        let authorized = verified.authorize(&claimed_ns, false)?;

        let is_distributed_follower = multi_rank_launch
            .as_ref()
            .is_some_and(|&(world_size, local_rank, _)| world_size > 1 && local_rank > 0);
        let mut distributed_runtime: Option<(
            Box<dyn RankCoordinator>,
            Arc<dyn CollectiveTransport>,
            u64,
        )> = None;
        let mut distributed_capacity: Option<(u64, u64)> = None;
        let mut follower_guard: Option<FollowerProcessGuard> = None;
        if let Some((world_size, local_rank, launch_mode)) = multi_rank_launch {
            // Only rank 0 hosts auxiliary embedding tables locally; followers skip opening
            // `EmbeddingTableStore` (`0 B`) and receive gathered rows via data-plane broadcast.
            // Subtract local embedding host RAM before rendezvous so heterogeneous hosts (e.g.,
            // 256 GB leader hosting RAM embeddings + 96 GB follower) converge on the shared
            // post-embedding budget (`fixed_bytes + KV + state + headroom`).
            let local_embed_ram = if local_rank == 0 {
                authorized
                    .deployments()
                    .first()
                    .and_then(|dep| {
                        let serving = dep.deployment.contract.as_ref()?;
                        let rank_body = dep.ranks.iter().find(|r| r.rank == local_rank)?;
                        Some(superalloy_forge::estimate_embedding_host_ram_bytes_with_assets(
                            serving,
                            &rank_body.allocations,
                            &authorized.core_body().assets,
                            &embedding_cfg,
                        ))
                    })
                    .unwrap_or(0)
            } else {
                0
            };
            let base_proposed_cap =
                resolve_proposed_capacity_bytes(cfg.device_ordinal, cfg.memory_limit)?;
            let proposed_cap =
                compute_non_embedding_proposal_bytes(base_proposed_cap, local_embed_ram)?;
            distributed_capacity = Some((base_proposed_cap, local_embed_ram));
            match launch_mode {
                MultiRankLaunchMode::Turnkey {
                    explicit_rendezvous,
                } => {
                    let diag = FabricDiagnostics::probe();
                    if diag.bridge0.loop_hazard {
                        return Err(SuperalloyError::Config(format!(
                            "refusing to start multi-Mac serving session while bridge0 L2 loop hazard is active \
                             (members: {}). Run `superalloy lattice setup --hosts ... --apply --persist` first.",
                            diag.bridge0.members.join(", ")
                        )));
                    }
                    let forward_opts = FollowerForwardOptions {
                        memory_limit: cfg.memory_limit,
                        kv_cache_limit: cfg.kv_cache_limit,
                        max_concurrency: cfg.max_concurrency,
                        trust_file: None,
                        dedicated_host: cfg.dedicated_host,
                        verify_weights: cfg.verify_weights,
                        max_context_override: cfg.max_context_override,
                        ops_per_cb_split: cfg.ops_per_cb_split,
                        poison_scratch: cfg.poison_scratch,
                        device_ordinal: cfg.device_ordinal,
                        core_parameters: cfg.core_parameters.clone(),
                    };
                    let launch_ctx = prepare_turnkey_cluster_launch(
                        &cfg.ingot_path,
                        cfg.trust_file.as_deref(),
                        &cfg.hosts,
                        explicit_rendezvous,
                        cfg.controller_key.as_deref(),
                        &claimed_ns,
                        &core_id_hex,
                        world_size,
                        &forward_opts,
                    )?;
                    eprintln!(
                        "superalloy turnkey cluster: world_size={world_size}, rendezvous={}, staged {} peer(s)",
                        launch_ctx.rendezvous_addr,
                        launch_ctx.staging_report.peers.len()
                    );
                    follower_guard = Some(launch_ctx.followers);
                    let rdv_str = launch_ctx.rendezvous_addr.to_string();
                    let (coord, transport, agreed_cap) = bootstrap_distributed_session(
                        world_size,
                        0,
                        &rdv_str,
                        &cfg.hosts,
                        cfg.device_ordinal,
                        proposed_cap,
                        launch_ctx.grant_policy,
                        Some(launch_ctx.rank0_grant),
                    )?;
                    distributed_runtime = Some((coord, transport, agreed_cap));
                }
                MultiRankLaunchMode::Manual { rendezvous } => {
                    let (grant_policy, local_grant) = if local_rank == 0
                        && cfg.controller_key.is_some()
                    {
                        let (policy, mut grants) = build_session_grants(
                            cfg.controller_key.as_deref(),
                            &claimed_ns,
                            &core_id_hex,
                            world_size,
                            DEFAULT_GRANT_TTL_SECS,
                        )?;
                        let grant = match cfg.grant_file.as_deref() {
                            Some(gf) => load_grant_from_path_or_stdin(gf)?,
                            None => grants.swap_remove(0),
                        };
                        (policy, Some(grant))
                    } else if let Some(ref gf) = cfg.grant_file {
                        let grant = load_grant_from_path_or_stdin(gf)?;
                        (GrantPolicy::Disabled, Some(grant))
                    } else {
                        (GrantPolicy::Disabled, None)
                    };
                    let (coord, transport, agreed_cap) = bootstrap_distributed_session(
                        world_size,
                        local_rank,
                        rendezvous,
                        &cfg.hosts,
                        cfg.device_ordinal,
                        proposed_cap,
                        grant_policy,
                        local_grant,
                    )?;
                    distributed_runtime = Some((coord, transport, agreed_cap));
                }
            }
        }

        let embedding_shard_dir = if cfg.ingot_path.is_dir() {
            Some(cfg.ingot_path.clone())
        } else {
            cfg.ingot_path.parent().map(Path::to_path_buf)
        };
        // Distributed sessions converge across asymmetric hosts on the shared post-embedding
        // budget (`agreed_non_embed_cap`), then re-add each rank's local embedding host RAM
        // (clamped to its own `base_proposed_cap`) so `plan_dynamic_sizing` subtracts local
        // embedding RAM and leaves bit-identical KV/state capacity on every rank.
        let effective_memory_limit = match (
            cfg.memory_limit,
            distributed_runtime.as_ref(),
            distributed_capacity,
        ) {
            (_, Some((_, _, agreed)), Some((base_cap, local_embed_ram))) if *agreed > 0 => Some(
                resolve_distributed_effective_memory_limit(base_cap, *agreed, local_embed_ram),
            ),
            (local_lim, _, _) => local_lim,
        };
        let load_cfg = ModelLoadConfig {
            device_ordinal: cfg.device_ordinal,
            deployment_id: None,
            rank: cfg.rank.unwrap_or(0) as u32,
            cache_dir: cfg.cache_dir.clone(),
            reserve_bytes_override: None,
            memory_limit: effective_memory_limit,
            kv_cache_limit: cfg.kv_cache_limit,
            max_concurrency_override: cfg.max_concurrency,
            verify_weights: cfg.verify_weights,
            max_context_override: cfg.max_context_override,
            min_cached_tokens_per_active: cfg.min_cached_tokens_per_active,
            dedicated_host: cfg.dedicated_host,
            kv_pages_override: None,
            state_rows_override: None,
            ops_per_cb_split: cfg.ops_per_cb_split,
            poison_scratch: cfg.poison_scratch,
            embedding_table_config: embedding_cfg,
            embedding_shard_dir,
            skip_embedding_store: is_distributed_follower,
            ..ModelLoadConfig::default()
        };
        let (model, tokenizer, chat_template) = match (|| -> Result<_, SuperalloyError> {
            let model = NativeModel::load(&authorized, load_cfg)?;
            if let Some(warn) = &model.fallback_cache_warning {
                eprintln!("superalloy: warning: {warn}");
            }
            let serving = model.serving_contract();
            let vocab_size = serving
                .vocab
                .as_ref()
                .map(|v| v.vocabulary as usize)
                .unwrap_or(32_000);
            let eos_ids = serving
                .vocab
                .as_ref()
                .map(|v| v.eos_token_ids.clone())
                .unwrap_or_default();
            let tokenizer = NativeTokenizer::from_authorized_core(&authorized, vocab_size, eos_ids)?;
            let chat_template = ChatTemplate::from_authorized_core(&authorized)?;
            Ok((model, tokenizer, chat_template))
        })() {
            Ok(loaded) => loaded,
            Err(e) => {
                if let Some((coord, _, _)) = &distributed_runtime {
                    coord.poison(&format!("rank load failed: {e}"));
                }
                return Err(e);
            }
        };
        let serving = model.serving_contract();

        // Optional `temper` F_NOCACHE NVMe DiskStore (UMA-native: memory_bytes == 0; non-zero
        // `prefix_cache_memory_bytes` triggers the explicit UMA MemoryStore safety refusal).
        let disk_cfg = if cfg.prefix_cache_disk_limit_bytes > 0 {
            cfg.prefix_cache_disk.clone().map(|base_dir| DiskStoreConfig {
                base_dir,
                disk_limit_bytes: cfg.prefix_cache_disk_limit_bytes,
                max_wave_pages: 64,
                max_inflight_writes: 8,
            })
        } else {
            None
        };
        let host_store = if cfg.prefix_cache_memory_bytes > 0 || disk_cfg.is_some() {
            let cache_geo = serving.cache_geometry.as_ref().ok_or_else(|| {
                SuperalloyError::Forge(superalloy_forge::ForgeError::Contract(
                    "missing CacheGeometry for temper DiskStore".to_string(),
                ))
            })?;
            let temper_geo = TemperCacheGeometry {
                ranks: 1,
                page_tokens: cache_geo.page_tokens,
                planes: cache_geo
                    .planes
                    .iter()
                    .map(|p| PagePlaneSpec {
                        name: p.name.clone(),
                        unit_bytes: p.unit_bytes,
                    })
                    .collect(),
                row_plane_name: cache_geo.row_plane_name.clone(),
                row_bytes: cache_geo.row_bytes.max(model.effective_cache_row_bytes()),
            };
            let has_spec = cfg.mtp_draft_tokens != Some(0)
                && serving.graphs.iter().any(|g| {
                    superalloy_ingot::proto::ProgramKind::try_from(g.kind)
                        == Ok(superalloy_ingot::proto::ProgramKind::Speculative)
                });
            let state_mode = if has_spec {
                StateMode::LearnedSpeculation
            } else {
                StateMode::Ordinary
            };
            let offload_id = OffloadIdentity::derive(&serving.model_id, state_mode);
            HostStoreBuilder::build(
                StoreConfig {
                    memory_bytes: cfg.prefix_cache_memory_bytes,
                    allow_non_uma_memory_store: false,
                    disk: disk_cfg,
                },
                offload_id,
                temper_geo,
            )?
        } else {
            None
        };

        let policy = PolicyConfig::for_preset(cfg.scheduler_policy).with_overrides(
            cfg.scheduler_terminal_value,
            cfg.scheduler_terminal_age_price,
            cfg.scheduler_checkpoint_extra_work_fraction,
            cfg.mtp_draft_tokens,
            cfg.mtp_adaptive_verification,
            cfg.mtp_adaptive_verification_alpha,
            cfg.max_prefill_chunk,
        );

        let (dist_coord, dist_transport) = match distributed_runtime {
            Some((coord, transport, _)) => (Some(coord), Some(transport)),
            None => (None, None),
        };
        let engine = EngineHandle::start_with_distributed(
            model,
            tokenizer,
            chat_template,
            host_store,
            EngineConfig {
                queue_capacity: cfg.queue_capacity,
                policy,
                api_key: cfg.api_key,
                drain_timeout: cfg
                    .prefix_cache_drain_on_shutdown
                    .unwrap_or(cfg.drain_timeout),
                served_model_name: cfg.served_model_name,
                mtp_draft_tokens: cfg.mtp_draft_tokens,
                mtp_adaptive_verification: cfg.mtp_adaptive_verification,
                mtp_adaptive_verification_alpha: cfg.mtp_adaptive_verification_alpha,
                prefix_cache_memory_bytes: cfg.prefix_cache_memory_bytes,
                prefix_cache_disk_limit_bytes: cfg.prefix_cache_disk_limit_bytes,
                prefix_cache_max_age: cfg.prefix_cache_max_age,
                prefix_cache_drain_on_shutdown: cfg.prefix_cache_drain_on_shutdown,
                prefix_cache_pool: cfg.prefix_cache_pool,
                default_core_parameters: cfg.core_parameters,
                gpu_timeout: EngineConfig::default().gpu_timeout,
            },
            dist_coord,
            dist_transport,
        )?;

        Ok(Self {
            engine,
            allowed_origins: cfg.allowed_origins,
            queue_timeout: cfg.queue_timeout,
            request_timeout: cfg.request_timeout,
            _followers: follower_guard,
        })
    }

    pub fn engine(&self) -> &EngineHandle {
        &self.engine
    }

    pub async fn serve(self, addr: SocketAddr) -> Result<(), SuperalloyError> {
        if self.engine.is_follower() {
            let wait_engine = self.engine.clone();
            let mut worker_done = tokio::task::spawn_blocking(move || {
                wait_engine.wait_worker_exit();
            });
            let shutdown_signal = async {
                #[cfg(unix)]
                {
                    let mut sigterm = tokio::signal::unix::signal(
                        tokio::signal::unix::SignalKind::terminate(),
                    )
                    .ok();
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = async {
                            if let Some(ref mut s) = sigterm {
                                s.recv().await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        } => {}
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = tokio::signal::ctrl_c().await;
                }
            };
            tokio::select! {
                _ = &mut worker_done => {}
                _ = shutdown_signal => {
                    let stop_engine = self.engine.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        stop_engine.shutdown_drain();
                    })
                    .await;
                    let _ = worker_done.await;
                }
            }
            if let Some(reason) = self.engine.poison_reason() {
                return Err(SuperalloyError::Forge(
                    superalloy_forge::ForgeError::Poisoned(reason),
                ));
            }
            return Ok(());
        }
        let res = serve_with_config(
            self.engine,
            addr,
            ServerTransportConfig {
                allowed_origins: self.allowed_origins,
                queue_timeout: self.queue_timeout,
                request_timeout: self.request_timeout,
                ..Default::default()
            },
        )
        .await;
        drop(self._followers);
        res?;
        Ok(())
    }

    pub fn shutdown(self) {
        self.engine.shutdown_drain();
        drop(self._followers);
    }
}

/// Inspect a signed ingot container. If `trust` verifies it, emits the full verified report;
/// otherwise fails with cryptographic signature error.
pub fn inspect_ingot_json(
    path: impl AsRef<Path>,
    trust: &PublisherTrustStore,
) -> Result<String, SuperalloyError> {
    let verified = VerifiedCore::open(path, trust)?;
    Ok(inspect_json(&verified)?)
}

/// Inspect a signed ingot container with optional Tier 2 detail sections (`--memory-map`,
/// `--graphs`, `--frontend`, `--all`) as JSON.
pub fn inspect_ingot_json_with_options(
    path: impl AsRef<Path>,
    trust: &PublisherTrustStore,
    options: InspectOptions,
) -> Result<String, SuperalloyError> {
    let verified = VerifiedCore::open(path, trust)?;
    Ok(inspect_json_with_options(&verified, options)?)
}

/// Build a structured [`InspectReport`] for a verified ingot with optional Tier 2 sections.
pub fn build_ingot_inspect_report(
    path: impl AsRef<Path>,
    trust: &PublisherTrustStore,
    options: InspectOptions,
) -> Result<InspectReport, SuperalloyError> {
    let verified = VerifiedCore::open(path, trust)?;
    Ok(build_inspect_report_with_options(&verified, options)?)
}

/// Read unverified claims from an ingot without requiring trust (useful before adding a key).
pub fn inspect_unverified_claim(path: impl AsRef<Path>) -> Result<CoreClaim, SuperalloyError> {
    let container = IngotContainer::open(path)?;
    Ok(CoreClaim::read(container.protected_core())?)
}

const STREAM_COPY_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Sign or re-sign an existing ingot container using an Ed25519 private key file (legacy plaintext
/// PEM or 64-char hex seed). Use [`sign_ingot_file_with_passphrase`] for encrypted keys.
pub fn sign_ingot_file(
    input_path: impl AsRef<Path>,
    key_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    namespace_override: Option<&str>,
    development: Option<bool>,
) -> Result<String, SuperalloyError> {
    let (fp, _legacy) = sign_ingot_file_with_passphrase(
        input_path,
        key_path,
        None,
        output_path,
        namespace_override,
        development,
    )?;
    Ok(fp)
}

/// Sign or re-sign an existing ingot container in streaming, zero-OOM, atomic fashion:
/// - Verifies every source payload's SHA-256 digest in 4 MiB chunks before re-signing.
/// - Matches deployments and ranks explicitly by `SignedDeployment.index`.
/// - Generates a fresh random 32-byte `core_id` on every re-sign.
/// - Writes 16 KiB-aligned outputs atomically via temp file/dir + `sync_all` + `rename`.
/// - Hard-links (or stream-copies preserving permissions) directory companion files.
///
/// Returns `(signer_fingerprint_hex, used_legacy_plaintext_key)`.
pub fn sign_ingot_file_with_passphrase(
    input_path: impl AsRef<Path>,
    key_path: impl AsRef<Path>,
    passphrase: Option<&str>,
    output_path: impl AsRef<Path>,
    namespace_override: Option<&str>,
    development: Option<bool>,
) -> Result<(String, bool), SuperalloyError> {
    let (signing_key, is_legacy_key) = load_signing_key_with_passphrase(key_path, passphrase)?;
    let container = IngotContainer::open(input_path.as_ref())?;
    let protected_in = container.protected_core();

    if protected_in.version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
        return Err(SuperalloyError::Ingot(
            superalloy_ingot::IngotError::Signature(format!(
                "unsupported ProtectedCore version {} (expected {SUPPORTED_PAYLOAD_FORMAT_VERSION})",
                protected_in.version
            )),
        ));
    }

    let mut core_body = CoreBody::decode(protected_in.core_body.as_slice())
        .map_err(|e| SuperalloyError::Ingot(superalloy_ingot::IngotError::ProtobufDecode(e)))?;
    if core_body.format_version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
        return Err(SuperalloyError::Ingot(
            superalloy_ingot::IngotError::Signature(format!(
                "unsupported CoreBody format_version {} (expected {SUPPORTED_PAYLOAD_FORMAT_VERSION})",
                core_body.format_version
            )),
        ));
    }

    // Generate a fresh random 32-byte core_id on every sign/re-sign.
    let mut fresh_core_id = [0u8; 32];
    getrandom::getrandom(&mut fresh_core_id)
        .map_err(|e| SuperalloyError::SigningKey(format!("failed to generate core_id: {e}")))?;
    core_body.core_id = fresh_core_id.to_vec();

    if let Some(ns) = namespace_override {
        let meta = core_body.publisher.get_or_insert(PublisherMetadata {
            namespace: ns.to_string(),
            official_source: String::new(),
            development: development.unwrap_or(false),
            license_name: String::new(),
            license_link: String::new(),
            ranks: 1,
        });
        meta.namespace = ns.to_string();
    }
    if let Some(dev) = development {
        if let Some(meta) = core_body.publisher.as_mut() {
            meta.development = dev;
        }
    }

    // Match deployments and ranks explicitly by `sd.index` (never blind enumeration).
    let mut seen_dep_indices: HashSet<u32> = HashSet::with_capacity(protected_in.deployments.len());
    let mut indexed_deps: Vec<(u32, DeploymentBody, Vec<RankBody>)> =
        Vec::with_capacity(protected_in.deployments.len());
    let mut matched_rank_count = 0usize;

    for sd in &protected_in.deployments {
        if !seen_dep_indices.insert(sd.index) {
            return Err(SuperalloyError::Ingot(
                superalloy_ingot::IngotError::Signature(format!(
                    "duplicate SignedDeployment index {} in source ingot",
                    sd.index
                )),
            ));
        }
        let dep_body = DeploymentBody::decode(sd.body.as_slice())
            .map_err(|e| SuperalloyError::Ingot(superalloy_ingot::IngotError::ProtobufDecode(e)))?;
        let mut ranks = Vec::new();
        for sr in protected_in.ranks.iter().filter(|r| r.deployment == sd.index) {
            let rb = RankBody::decode(sr.body.as_slice()).map_err(|e| {
                SuperalloyError::Ingot(superalloy_ingot::IngotError::ProtobufDecode(e))
            })?;
            ranks.push(rb);
            matched_rank_count += 1;
        }
        indexed_deps.push((sd.index, dep_body, ranks));
    }
    if matched_rank_count != protected_in.ranks.len() {
        return Err(SuperalloyError::Ingot(
            superalloy_ingot::IngotError::Signature(format!(
                "source ingot contains orphan SignedRank entries ({} matched, {} total)",
                matched_rank_count,
                protected_in.ranks.len()
            )),
        ));
    }
    indexed_deps.sort_by_key(|(idx, _, _)| *idx);
    for (expected_idx, (actual_idx, _, _)) in indexed_deps.iter().enumerate() {
        if *actual_idx as usize != expected_idx {
            return Err(SuperalloyError::Ingot(
                superalloy_ingot::IngotError::Signature(format!(
                    "non-contiguous SignedDeployment index {actual_idx} (expected {expected_idx})"
                )),
            ));
        }
    }

    // Fail closed: verify every source payload's length and streaming SHA-256 before re-signing.
    let mut verified_pids: HashSet<[u8; 32]> = HashSet::new();
    let mut verify_desc = |descs: &[PayloadDescriptor]| -> Result<(), SuperalloyError> {
        for desc in descs {
            let pid: [u8; 32] = desc.id.as_slice().try_into().map_err(|_| {
                SuperalloyError::Ingot(superalloy_ingot::IngotError::Signature(
                    "PayloadDescriptor.id must be 32 bytes".to_string(),
                ))
            })?;
            let actual_len = container.payload_len(&pid)?;
            if actual_len != desc.nbytes {
                return Err(SuperalloyError::Ingot(
                    superalloy_ingot::IngotError::Signature(format!(
                        "source payload {} length mismatch: container has {actual_len}, descriptor expects {}",
                        hex::encode(pid),
                        desc.nbytes
                    )),
                ));
            }
            if verified_pids.insert(pid) {
                let actual_hash = container.hash_payload(&pid)?;
                if actual_hash != pid {
                    return Err(SuperalloyError::Ingot(
                        superalloy_ingot::IngotError::Signature(format!(
                            "source payload {} SHA-256 mismatch (corrupted or tampered source)",
                            hex::encode(pid)
                        )),
                    ));
                }
            }
        }
        Ok(())
    };
    verify_desc(&core_body.payloads)?;
    for (_, dep, ranks) in &indexed_deps {
        verify_desc(&dep.payloads)?;
        for rb in ranks {
            verify_desc(&rb.payloads)?;
        }
    }
    // Also verify any payloads listed in location_set even if not referenced in a body descriptor.
    for loc in &container.location_set().locations {
        let pid: [u8; 32] = loc.payload_id.as_slice().try_into().map_err(|_| {
            SuperalloyError::Ingot(superalloy_ingot::IngotError::Safetensors(
                "invalid payload_id length in location_set".to_string(),
            ))
        })?;
        if verified_pids.insert(pid) {
            let actual_hash = container.hash_payload(&pid)?;
            if actual_hash != pid {
                return Err(SuperalloyError::Ingot(
                    superalloy_ingot::IngotError::Signature(format!(
                        "source payload {} SHA-256 mismatch (corrupted or tampered source)",
                        hex::encode(pid)
                    )),
                ));
            }
        }
    }

    let deps: Vec<(DeploymentBody, Vec<RankBody>)> = indexed_deps
        .into_iter()
        .map(|(_, dep, ranks)| (dep, ranks))
        .collect();
    let new_protected = sign_protected_core(&signing_key, core_body, deps)?;
    let new_manifest_bytes = new_protected.encode_to_vec();
    let loc_bytes = container.location_set().encode_to_vec();

    match container.form() {
        ContainerForm::Packed => {
            stream_rewrite_primary_atomic(
                container.primary().path(),
                container.primary().header(),
                output_path.as_ref(),
                "packed",
                &new_manifest_bytes,
                &loc_bytes,
            )?;
        }
        ContainerForm::Directory => {
            let src_dir = fs::canonicalize(container.root_dir())?;
            let out_ref = output_path.as_ref();
            let dst_dir_path = if out_ref.file_name().and_then(|n| n.to_str()) == Some("model.safetensors") {
                out_ref.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."))
            } else {
                out_ref
            };
            let in_place = fs::canonicalize(dst_dir_path)
                .map(|c| c == src_dir)
                .unwrap_or(false);

            if in_place {
                let target_primary = dst_dir_path.join("model.safetensors");
                stream_rewrite_primary_atomic(
                    container.primary().path(),
                    container.primary().header(),
                    &target_primary,
                    "directory",
                    &new_manifest_bytes,
                    &loc_bytes,
                )?;
            } else {
                stream_write_directory_atomic(
                    &src_dir,
                    container.primary().path(),
                    container.primary().header(),
                    container.location_set(),
                    dst_dir_path,
                    &new_manifest_bytes,
                    &loc_bytes,
                )?;
            }
        }
    }

    Ok((
        hex::encode(superalloy_ingot::key_fingerprint(
            &signing_key.verifying_key(),
        )),
        is_legacy_key,
    ))
}

fn random_suffix() -> Result<String, SuperalloyError> {
    let mut b = [0u8; 8];
    getrandom::getrandom(&mut b)
        .map_err(|e| SuperalloyError::SigningKey(format!("CSPRNG failed: {e}")))?;
    Ok(format!("{}.{}", std::process::id(), hex::encode(b)))
}

struct TempFileCleanup(Option<PathBuf>);
impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_file(p);
        }
    }
}

struct TempDirCleanup(Option<PathBuf>);
impl Drop for TempDirCleanup {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_dir_all(p);
        }
    }
}

fn insert_tensor_meta_json(
    map: &mut serde_json::Map<String, serde_json::Value>,
    name: &str,
    begin: u64,
    end: u64,
) {
    let mut entry = serde_json::Map::new();
    entry.insert("dtype".to_string(), serde_json::Value::String("U8".to_string()));
    entry.insert(
        "shape".to_string(),
        serde_json::Value::Array(vec![serde_json::Value::from(end - begin)]),
    );
    entry.insert(
        "data_offsets".to_string(),
        serde_json::Value::Array(vec![
            serde_json::Value::from(begin),
            serde_json::Value::from(end),
        ]),
    );
    map.insert(name.to_string(), serde_json::Value::Object(entry));
}

#[inline]
const fn align_up_u64(n: u64, align: u64) -> u64 {
    (n + (align - 1)) & !(align - 1)
}

fn stream_copy_file_range(
    src: &DirectFile,
    mut src_off: u64,
    dst: &DirectFile,
    mut dst_off: u64,
    mut remaining: u64,
    buf: &mut [u8],
) -> Result<u64, SuperalloyError> {
    while remaining > 0 {
        let take = (remaining as usize).min(buf.len());
        src.pread_exact(src_off, &mut buf[..take])?;
        dst.pwrite_exact(dst_off, &buf[..take])?;
        src_off += take as u64;
        dst_off += take as u64;
        remaining -= take as u64;
    }
    Ok(dst_off)
}

fn write_zero_padding(
    dst: &DirectFile,
    mut dst_off: u64,
    mut pad_len: usize,
) -> Result<u64, SuperalloyError> {
    let zero_block = [0u8; INGOT_ALIGNMENT];
    while pad_len > 0 {
        let chunk = pad_len.min(zero_block.len());
        dst.pwrite_exact(dst_off, &zero_block[..chunk])?;
        dst_off += chunk as u64;
        pad_len -= chunk;
    }
    Ok(dst_off)
}

/// Stream-rewrite a 16 KiB-aligned primary `.safetensors` file (packed or `model.safetensors`),
/// replacing `ingot.manifest` and `ingot.locations` and copying every other non-`align.*` tensor
/// verbatim in 4 MiB `F_NOCACHE` chunks into a same-directory temp file, then `sync_all` + atomic `rename`.
fn stream_rewrite_primary_atomic(
    src_path: &Path,
    src_header: &superalloy_ingot::SafetensorsHeader,
    dst_path: &Path,
    form_label: &str,
    manifest_bytes: &[u8],
    locations_bytes: &[u8],
) -> Result<(), SuperalloyError> {
    let parent = dst_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let fname = dst_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.safetensors");
    let tmp_path = parent.join(format!(".{fname}.sign-tmp.{}", random_suffix()?));
    let mut cleanup = TempFileCleanup(Some(tmp_path.clone()));

    enum StreamSeg<'a> {
        Mem(&'a [u8]),
        Copy { src_off: u64, len: u64 },
        Pad(usize),
    }

    let mut meta_obj = serde_json::Map::new();
    for (k, v) in &src_header.metadata {
        meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    meta_obj.insert(
        "format".to_string(),
        serde_json::Value::String(FORMAT_METADATA_VALUE.to_string()),
    );
    meta_obj.insert(
        "form".to_string(),
        serde_json::Value::String(form_label.to_string()),
    );

    let mut header_map = serde_json::Map::new();
    header_map.insert("__metadata__".to_string(), serde_json::Value::Object(meta_obj));

    let mut segments: Vec<StreamSeg<'_>> = Vec::new();
    let mut cursor: u64 = 0;
    let mut pad_idx: usize = 0;

    // 1. Place new manifest & locations tensors first.
    for (name, bytes) in [
        (TENSOR_MANIFEST, manifest_bytes),
        (TENSOR_LOCATIONS, locations_bytes),
    ] {
        let aligned = align_up_u64(cursor, INGOT_ALIGNMENT as u64);
        if aligned > cursor {
            let pad_len = (aligned - cursor) as usize;
            insert_tensor_meta_json(
                &mut header_map,
                &format!("{ALIGN_TENSOR_PREFIX}{pad_idx}"),
                cursor,
                aligned,
            );
            pad_idx += 1;
            segments.push(StreamSeg::Pad(pad_len));
            cursor = aligned;
        }
        let end = cursor + bytes.len() as u64;
        insert_tensor_meta_json(&mut header_map, name, cursor, end);
        segments.push(StreamSeg::Mem(bytes));
        cursor = end;
    }

    // 2. Preserve every non-manifest, non-location, non-align tensor in original offset order.
    let mut preserved: Vec<(&str, u64, u64)> = src_header
        .tensors
        .values()
        .filter(|e| {
            e.name != TENSOR_MANIFEST
                && e.name != TENSOR_LOCATIONS
                && !e.name.starts_with(ALIGN_TENSOR_PREFIX)
        })
        .map(|e| (e.name.as_str(), src_header.data_start + e.offset, e.len))
        .collect();
    preserved.sort_unstable_by_key(|(_, off, _)| *off);

    for (name, abs_src_off, len) in preserved {
        let aligned = align_up_u64(cursor, INGOT_ALIGNMENT as u64);
        if aligned > cursor {
            let pad_len = (aligned - cursor) as usize;
            insert_tensor_meta_json(
                &mut header_map,
                &format!("{ALIGN_TENSOR_PREFIX}{pad_idx}"),
                cursor,
                aligned,
            );
            pad_idx += 1;
            segments.push(StreamSeg::Pad(pad_len));
            cursor = aligned;
        }
        let end = cursor.checked_add(len).ok_or_else(|| {
            SuperalloyError::Ingot(superalloy_ingot::IngotError::Safetensors(
                "payload offset overflow".to_string(),
            ))
        })?;
        insert_tensor_meta_json(&mut header_map, name, cursor, end);
        segments.push(StreamSeg::Copy {
            src_off: abs_src_off,
            len,
        });
        cursor = end;
    }

    // 3. Pad trailing extent to 16 KiB boundary.
    let final_aligned = align_up_u64(cursor.max(1), INGOT_ALIGNMENT as u64);
    if final_aligned > cursor {
        let pad_len = (final_aligned - cursor) as usize;
        insert_tensor_meta_json(
            &mut header_map,
            &format!("{ALIGN_TENSOR_PREFIX}{pad_idx}"),
            cursor,
            final_aligned,
        );
        segments.push(StreamSeg::Pad(pad_len));
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    let total_header_span = align_up(8 + header_bytes.len(), INGOT_ALIGNMENT);
    let padded_header_len = total_header_span - 8;
    if padded_header_len > MAX_HEADER_BYTES {
        return Err(SuperalloyError::Ingot(
            superalloy_ingot::IngotError::Safetensors(format!(
                "safetensors header length {padded_header_len} exceeds 128 MiB cap ({MAX_HEADER_BYTES})"
            )),
        ));
    }
    header_bytes.resize(padded_header_len, b' ');

    let src_df = DirectFile::open_readonly(src_path)?;
    let dst_df = DirectFile::create_readwrite(&tmp_path)?;
    let mut write_off = 0u64;
    let header_len_le = (padded_header_len as u64).to_le_bytes();
    dst_df.pwrite_exact(write_off, &header_len_le)?;
    write_off += header_len_le.len() as u64;
    dst_df.pwrite_exact(write_off, &header_bytes)?;
    write_off += header_bytes.len() as u64;

    let mut copy_buf = vec![0u8; STREAM_COPY_CHUNK_BYTES];
    for seg in segments {
        match seg {
            StreamSeg::Mem(bytes) => {
                if !bytes.is_empty() {
                    dst_df.pwrite_exact(write_off, bytes)?;
                    write_off += bytes.len() as u64;
                }
            }
            StreamSeg::Copy { src_off, len } => {
                write_off = stream_copy_file_range(&src_df, src_off, &dst_df, write_off, len, &mut copy_buf)?;
            }
            StreamSeg::Pad(pad_len) => {
                write_off = write_zero_padding(&dst_df, write_off, pad_len)?;
            }
        }
    }
    dst_df.as_file().sync_all()?;
    drop(dst_df);
    drop(src_df);

    fs::rename(&tmp_path, dst_path)?;
    cleanup.0 = None;
    Ok(())
}

fn hard_link_or_stream_copy(src: &Path, dst: &Path) -> Result<(), SuperalloyError> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if fs::hard_link(src, dst).is_ok() {
        return Ok(());
    }
    let src_meta = fs::metadata(src)?;
    let src_df = DirectFile::open_readonly(src)?;
    let dst_df = DirectFile::create_readwrite(dst)?;
    let mut buf = vec![0u8; STREAM_COPY_CHUNK_BYTES];
    let _ = stream_copy_file_range(&src_df, 0, &dst_df, 0, src_meta.len(), &mut buf)?;
    dst_df.as_file().sync_all()?;
    drop(dst_df);
    fs::set_permissions(dst, src_meta.permissions())?;
    Ok(())
}

fn copy_extra_dir_files(
    src_root: &Path,
    cur_src: &Path,
    dst_root: &Path,
    already_placed: &mut HashSet<PathBuf>,
) -> Result<(), SuperalloyError> {
    for entry in fs::read_dir(cur_src)? {
        let entry = entry?;
        let src_path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            copy_extra_dir_files(src_root, &src_path, dst_root, already_placed)?;
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        let rel = src_path.strip_prefix(src_root).map_err(|_| {
            SuperalloyError::Ingot(superalloy_ingot::IngotError::PathSecurity {
                path: src_path.clone(),
                detail: "failed to strip source directory prefix".to_string(),
            })
        })?;
        if rel == Path::new("model.safetensors") || already_placed.contains(rel) {
            continue;
        }
        let dst_path = dst_root.join(rel);
        hard_link_or_stream_copy(&src_path, &dst_path)?;
        already_placed.insert(rel.to_path_buf());
    }
    Ok(())
}

fn stream_write_directory_atomic(
    src_dir: &Path,
    src_primary: &Path,
    src_header: &superalloy_ingot::SafetensorsHeader,
    location_set: &superalloy_ingot::proto::LocationSet,
    dst_dir: &Path,
    manifest_bytes: &[u8],
    locations_bytes: &[u8],
) -> Result<(), SuperalloyError> {
    let parent = dst_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let dname = dst_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ingot");
    let suffix = random_suffix()?;
    let staging = parent.join(format!(".{dname}.sign-tmp.{suffix}"));
    fs::create_dir_all(&staging)?;
    let mut cleanup = TempDirCleanup(Some(staging.clone()));

    let mut placed: HashSet<PathBuf> = HashSet::new();
    for loc in &location_set.locations {
        if loc.file.is_empty() {
            continue;
        }
        let src_comp = resolve_safe_relative_path(src_dir, &loc.file)?;
        let dst_comp = resolve_safe_relative_path(&staging, &loc.file)?;
        let rel = dst_comp
            .strip_prefix(&staging)
            .unwrap_or(Path::new(&loc.file))
            .to_path_buf();
        if placed.insert(rel) {
            hard_link_or_stream_copy(&src_comp, &dst_comp)?;
        }
    }

    // Preserve any additional companion files (including executable companions) from source dir.
    copy_extra_dir_files(src_dir, src_dir, &staging, &mut placed)?;

    // Write re-signed model.safetensors inside staging directory.
    let staged_primary = staging.join("model.safetensors");
    stream_rewrite_primary_atomic(
        src_primary,
        src_header,
        &staged_primary,
        "directory",
        manifest_bytes,
        locations_bytes,
    )?;

    // Atomic directory swap (with rollback backup if dst_dir already exists).
    if dst_dir.exists() {
        let backup = parent.join(format!(".{dname}.sign-bak.{suffix}"));
        fs::rename(dst_dir, &backup)?;
        if let Err(e) = fs::rename(&staging, dst_dir) {
            let _ = fs::rename(&backup, dst_dir);
            return Err(e.into());
        }
        cleanup.0 = None;
        let _ = fs::remove_dir_all(&backup);
    } else {
        fs::rename(&staging, dst_dir)?;
        cleanup.0 = None;
    }

    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MultiRankLaunchMode<'a> {
    /// Manual per-rank launch (`--rank N` or explicit `--rendezvous` without `--hosts`).
    Manual { rendezvous: &'a str },
    /// 1-command turnkey multi-Mac launch (`--hosts ...` without `--rank`).
    Turnkey { explicit_rendezvous: Option<&'a str> },
}

fn validate_multi_rank_launch_args<'a>(
    stage_only: bool,
    rank: Option<usize>,
    has_hosts: bool,
    rendezvous: Option<&'a str>,
) -> Result<MultiRankLaunchMode<'a>, SuperalloyError> {
    if stage_only {
        return Err(SuperalloyError::Config(
            "--stage-only stages ingots without starting a serving session; invoke stage_cluster_ingot before GPU initialization"
                .to_string(),
        ));
    }
    if rank.is_none() && has_hosts {
        return Ok(MultiRankLaunchMode::Turnkey {
            explicit_rendezvous: rendezvous,
        });
    }
    let rdv = rendezvous.ok_or_else(|| {
        SuperalloyError::Config(
            "multi-rank serving (--hosts / --rank) requires --rendezvous <IP:PORT>; refusing to fall back to single-rank execution"
                .to_string(),
        )
    })?;
    Ok(MultiRankLaunchMode::Manual { rendezvous: rdv })
}

/// Compute the gross byte ceiling this rank proposes to rendezvous downward convergence.
///
/// Distributed sessions always converge across asymmetric hosts as `MemoryLimit::Bytes(min_cap)`
/// (the strictest rank's ceiling). Because `plan_serving_capacity` already subtracts
/// `UMA_RUNTIME_HEADROOM_BYTES.max(METAL_DRIVER_MARGIN_BYTES)` when applying `MemoryLimit::Bytes`,
/// proposing `rec - reserve` / `rec * fraction` / `rec` yields exact parity with single-rank
/// `MemoryLimit` semantics without double-counting UMA headroom.
fn compute_proposed_capacity_bytes(
    recommended_working_set: u64,
    memory_limit: Option<MemoryLimit>,
) -> u64 {
    match memory_limit {
        Some(MemoryLimit::Bytes(b)) => b,
        Some(MemoryLimit::Reserve(r)) => recommended_working_set.saturating_sub(r),
        Some(MemoryLimit::Fraction(f)) => {
            ((recommended_working_set as f64) * f).round().max(0.0) as u64
        }
        None => recommended_working_set,
    }
}

fn resolve_proposed_capacity_bytes(
    device_ordinal: u32,
    memory_limit: Option<MemoryLimit>,
) -> Result<u64, SuperalloyError> {
    if let Some(MemoryLimit::Bytes(b)) = memory_limit {
        return Ok(b);
    }
    let dev = superalloy_quench::Device::open(device_ordinal)
        .map_err(|e| SuperalloyError::Forge(superalloy_forge::ForgeError::Quench(e)))?;
    let rec = dev
        .info()
        .map_err(|e| SuperalloyError::Forge(superalloy_forge::ForgeError::Quench(e)))?
        .recommended_max_working_set_bytes;
    Ok(compute_proposed_capacity_bytes(rec, memory_limit))
}

/// Subtract local auxiliary embedding host RAM from this rank's gross working-set budget before
/// rendezvous downward convergence. Fails fast locally if local embedding host RAM consumes or
/// exceeds the rank's entire serving budget.
fn compute_non_embedding_proposal_bytes(
    base_proposed_cap: u64,
    local_embedding_ram_bytes: u64,
) -> Result<u64, SuperalloyError> {
    if local_embedding_ram_bytes > 0 && base_proposed_cap <= local_embedding_ram_bytes {
        return Err(SuperalloyError::Forge(
            superalloy_forge::ForgeError::Capacity(format!(
                "local serving memory budget ({base_proposed_cap} B) is insufficient to host \
                 auxiliary embedding tables in host RAM ({local_embedding_ram_bytes} B); \
                 use --embedding-table-storage disk or a larger host for rank 0"
            )),
        ));
    }
    Ok(base_proposed_cap.saturating_sub(local_embedding_ram_bytes))
}

/// Reconstruct this rank's effective `MemoryLimit::Bytes` from the converged post-embedding
/// ceiling (`agreed_non_embedding_cap`) plus its own local embedding host RAM, clamped to
/// `base_proposed_cap` so `plan_dynamic_sizing` yields identical KV/state sizing on every rank.
fn resolve_distributed_effective_memory_limit(
    base_proposed_cap: u64,
    agreed_non_embedding_cap: u64,
    local_embedding_ram_bytes: u64,
) -> MemoryLimit {
    MemoryLimit::Bytes(
        agreed_non_embedding_cap
            .saturating_add(local_embedding_ram_bytes)
            .min(base_proposed_cap),
    )
}

#[allow(clippy::too_many_arguments)]
fn bootstrap_distributed_session(
    world_size: u32,
    local_rank: u32,
    rendezvous_raw: &str,
    hosts: &[String],
    device_ordinal: u32,
    proposed_capacity_bytes: u64,
    grant_policy: GrantPolicy,
    local_grant: Option<superalloy_lattice::SignedGrant>,
) -> Result<(Box<dyn RankCoordinator>, Arc<dyn CollectiveTransport>, u64), SuperalloyError> {
    let rdv_addr: SocketAddr = rendezvous_raw.parse().map_err(|e| {
        SuperalloyError::Config(format!(
            "invalid --rendezvous address '{rendezvous_raw}' (expected IP:PORT): {e}"
        ))
    })?;
    if !hosts.is_empty() && hosts.len() != world_size as usize {
        return Err(SuperalloyError::Config(format!(
            "--hosts count ({}) must match deployment world_size ({world_size})",
            hosts.len()
        )));
    }
    let diag = FabricDiagnostics::probe();
    if diag.bridge0.loop_hazard {
        return Err(SuperalloyError::Config(format!(
            "refusing to start multi-Mac serving session while bridge0 L2 loop hazard is active \
             (members: {}). Run `superalloy lattice setup --hosts ... --apply --persist` first.",
            diag.bridge0.members.join(", ")
        )));
    }

    let endpoints: Vec<RankEndpoint> = (0..world_size)
        .map(|r| RankEndpoint {
            rank: RankId(r),
            host: if let Some(h) = hosts.get(r as usize) {
                h.clone()
            } else if r == 0 {
                rdv_addr.ip().to_string()
            } else {
                format!("rank-{r}")
            },
            port: rdv_addr.port(),
            device_ordinal,
        })
        .collect();
    let topology = WorldTopology::new(world_size, RankId(local_rank), endpoints)
        .map_err(|e| SuperalloyError::Config(format!("invalid multi-rank topology: {e}")))?;
    let fp = topology.fingerprint();
    let rdv_cfg = RendezvousConfig {
        bind_or_connect: rdv_addr,
        timeout: DEFAULT_CONTROL_TIMEOUT,
        grant_policy,
    };

    // Prefer native TB5 UC RDMA on non-loopback deployments (2..=16 ranks: PointToPoint,
    // FullMesh, or 2x Bidirectional Ring) whenever active IPv4-mapped RDMA ports exist.
    let mut active_rdma_devs: Vec<String> = if world_size >= 2 && !rdv_addr.ip().is_loopback() {
        superalloy_lattice::list_live_rdma_devices()
            .unwrap_or_default()
            .into_iter()
            .filter(|dev_name| {
                if let Ok((dev, _)) = LiveRdma.open_device(dev_name) {
                    LiveRdma.close_device(dev);
                    true
                } else {
                    false
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    active_rdma_devs.sort();
    active_rdma_devs.truncate(MAX_UC_QPS_PER_HOST);

    let mut rdma_preopen_error: Option<String> = None;
    let (preopened_links, rdma_destinations) = if !active_rdma_devs.is_empty() {
        match preopen_uc_links(LiveRdma, local_rank, &active_rdma_devs, None) {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!(
                    "superalloy: warning: rank {local_rank}/{world_size} failed to pre-open TB5 UC RDMA links on [{}]: {e}; falling back to tcp-rails",
                    active_rdma_devs.join(", ")
                );
                rdma_preopen_error = Some(e.to_string());
                (Vec::new(), Vec::new())
            }
        }
    } else {
        (Vec::new(), Vec::new())
    };

    // Always bind a fallback TCP rail listener before rendezvous so all ranks can cleanly fall
    // back to `TcpRailTransport::connect_mesh` if the advertised RDMA ports do not form a valid
    // PointToPoint, FullMesh, or Ring fabric.
    let tcp_listener_res: Result<TcpRailListeners, SuperalloyError> = (|| {
        let local_ip = if local_rank == 0 && !rdv_addr.ip().is_unspecified() {
            rdv_addr.ip()
        } else {
            detect_routable_local_ip(rdv_addr).map_err(|e| {
                SuperalloyError::Config(format!("detect routable local IP failed: {e}"))
            })?
        };
        TcpRailListeners::bind(&[SocketAddr::new(local_ip, 0)])
            .map_err(|e| SuperalloyError::Config(format!("bind TCP rail listener: {e}")))
    })();
    let (tcp_listeners, rail_addrs, tcp_fallback_err) = match tcp_listener_res {
        Ok(listeners) => {
            let addrs = listeners.advertised_addrs().to_vec();
            (Some(listeners), addrs, None)
        }
        Err(e) if !rdma_destinations.is_empty() => (None, Vec::new(), Some(e)),
        Err(e) => return Err(e),
    };

    let hello = RendezvousHello {
        rank: local_rank,
        world_size,
        topology_fingerprint: fp,
        proposed_capacity_bytes,
        grant: local_grant,
        rail_addrs,
        rdma_destinations,
    };
    let coord = TcpRankCoordinator::bootstrap(topology, &rdv_cfg, hello)
        .map_err(|e| SuperalloyError::Config(format!("lattice rendezvous failed: {e}")))?;

    let transport: Arc<dyn CollectiveTransport> = if let Some(plan) =
        plan_multinode_rdma_fabric(world_size, &coord.welcome().all_rdma_destinations)
    {
        drop(tcp_listeners);
        let uc = connect_multinode_uc_transport(
            &plan,
            local_rank,
            preopened_links,
            &coord.welcome().all_rdma_destinations,
            DEFAULT_MULTI_RAIL_MIN_BYTES,
            DEFAULT_CONTROL_TIMEOUT,
            || coord.barrier(1),
        )
        .map_err(|e| SuperalloyError::Config(format!("UC transport bootstrap failed: {e}")))?;
        Arc::new(uc)
    } else {
        if !rdv_addr.ip().is_loopback() {
            let per_rank_counts: Vec<String> = coord
                .welcome()
                .all_rdma_destinations
                .iter()
                .enumerate()
                .map(|(r, d)| format!("rank{r}={}", d.len()))
                .collect();
            if !preopened_links.is_empty() {
                eprintln!(
                    "superalloy: warning: rank {local_rank}/{world_size} RDMA fabric plan returned None \
                     (advertised destinations: [{}]; dropping {} pre-opened UC link(s) on [{}]); \
                     falling back to tcp-rails",
                    per_rank_counts.join(", "),
                    preopened_links.len(),
                    active_rdma_devs.join(", "),
                );
            } else if let Some(ref err) = rdma_preopen_error {
                eprintln!(
                    "superalloy: warning: rank {local_rank}/{world_size} falling back to tcp-rails \
                     after RDMA pre-open error ({err}; advertised destinations: [{}])",
                    per_rank_counts.join(", "),
                );
            } else {
                eprintln!(
                    "superalloy: warning: rank {local_rank}/{world_size} RDMA fabric plan returned None \
                     (advertised destinations: [{}]); falling back to tcp-rails",
                    per_rank_counts.join(", "),
                );
            }
        }
        drop(preopened_links);
        let listeners = match tcp_listeners {
            Some(l) => l,
            None => {
                return Err(tcp_fallback_err.unwrap_or_else(|| {
                    SuperalloyError::Config(
                        "TCP fallback listener unavailable after RDMA topology mismatch".to_string(),
                    )
                }));
            }
        };
        let tcp = TcpRailTransport::connect_mesh(
            world_size,
            local_rank,
            listeners,
            &coord.welcome().all_rail_addrs,
            DEFAULT_MULTI_RAIL_MIN_BYTES,
            DEFAULT_CONTROL_TIMEOUT,
        )
        .map_err(|e| SuperalloyError::Config(format!("TCP rail connect failed: {e}")))?;
        Arc::new(tcp)
    };

    transport
        .fabric_check()
        .map_err(|e| SuperalloyError::Config(format!("lattice FABRIC_CHECK failed: {e}")))?;
    let agreed_cap = coord.welcome().agreed_capacity_bytes;
    Ok((Box::new(coord), transport, agreed_cap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, TcpListener};

    #[test]
    fn multi_rank_without_rendezvous_fails_closed() {
        // Manual per-rank launch (`--rank` explicitly provided) without `--rendezvous` must fail closed.
        let err = validate_multi_rank_launch_args(false, Some(0), true, None)
            .expect_err("manual multi-rank flags without --rendezvous must fail closed");
        assert!(err.to_string().contains("--rendezvous"), "got: {err}");

        assert_eq!(
            validate_multi_rank_launch_args(false, Some(0), true, Some("127.0.0.1:29500"))
                .unwrap(),
            MultiRankLaunchMode::Manual {
                rendezvous: "127.0.0.1:29500"
            }
        );

        // Turnkey `--hosts` without `--rank` allows omitted `--rendezvous` (auto-selected on rank 0).
        assert_eq!(
            validate_multi_rank_launch_args(false, None, true, None).unwrap(),
            MultiRankLaunchMode::Turnkey {
                explicit_rendezvous: None
            }
        );
        assert_eq!(
            validate_multi_rank_launch_args(false, None, true, Some("10.200.1.1:29500")).unwrap(),
            MultiRankLaunchMode::Turnkey {
                explicit_rendezvous: Some("10.200.1.1:29500")
            }
        );

        // `--stage-only` must not enter ServingSession GPU startup.
        assert!(validate_multi_rank_launch_args(true, None, true, None).is_err());
    }

    #[test]
    fn asymmetric_reserve_and_bytes_capacity_convergence_and_fast_poison() {
        let gib = 1024u64 * 1024 * 1024;

        // Rank 0 (64 GiB UMA) reserves 16 GiB -> 48 GiB gross ceiling (plan_serving_capacity
        // subtracts UMA_RUNTIME_HEADROOM_BYTES once when applying MemoryLimit::Bytes(48 GiB)).
        let r0_cap = compute_proposed_capacity_bytes(64 * gib, Some(MemoryLimit::Reserve(16 * gib)));
        assert_eq!(r0_cap, 48 * gib);
        // Rank 1 (96 GiB UMA) sets explicit Bytes(52 GiB).
        let r1_cap = compute_proposed_capacity_bytes(96 * gib, Some(MemoryLimit::Bytes(52 * gib)));
        assert_eq!(r1_cap, 52 * gib);

        // Bootstrap real 2-rank loopback rendezvous to verify downward convergence + fast poison.
        let probe = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);

        let endpoints = vec![
            RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".to_string(),
                port: addr.port(),
                device_ordinal: 0,
            },
            RankEndpoint {
                rank: RankId(1),
                host: "127.0.0.1".to_string(),
                port: addr.port() + 1,
                device_ordinal: 0,
            },
        ];
        let ep0 = endpoints.clone();
        let ep1 = endpoints;

        let t0 = std::thread::spawn(move || {
            let topo = WorldTopology::new(2, RankId(0), ep0).unwrap();
            let fp = topo.fingerprint();
            let hello = RendezvousHello {
                rank: 0,
                world_size: 2,
                topology_fingerprint: fp,
                proposed_capacity_bytes: r0_cap,
                grant: None,
                rail_addrs: vec![],
                rdma_destinations: vec![],
            };
            let cfg = RendezvousConfig {
                bind_or_connect: addr,
                timeout: Duration::from_secs(5),
                grant_policy: GrantPolicy::Disabled,
            };
            let coord = TcpRankCoordinator::bootstrap(topo, &cfg, hello).unwrap();
            assert_eq!(coord.welcome().agreed_capacity_bytes, r0_cap);
            // Simulate rank-0 load failure after bootstrap: poison must wake rank 1 fast (< 1s).
            coord.poison("simulated rank-0 model load failure");
        });

        let t1 = std::thread::spawn(move || {
            let topo = WorldTopology::new(2, RankId(1), ep1).unwrap();
            let fp = topo.fingerprint();
            let hello = RendezvousHello {
                rank: 1,
                world_size: 2,
                topology_fingerprint: fp,
                proposed_capacity_bytes: r1_cap,
                grant: None,
                rail_addrs: vec![],
                rdma_destinations: vec![],
            };
            let cfg = RendezvousConfig {
                bind_or_connect: addr,
                timeout: Duration::from_secs(5),
                grant_policy: GrantPolicy::Disabled,
            };
            let coord = TcpRankCoordinator::bootstrap(topo, &cfg, hello).unwrap();
            assert_eq!(coord.welcome().agreed_capacity_bytes, r0_cap);
            let started = std::time::Instant::now();
            let err = coord
                .barrier(1)
                .expect_err("poisoned peer must fail follower barrier immediately");
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "expected fast fail after peer poison, waited {:?} ({err})",
                started.elapsed()
            );
        });

        t0.join().unwrap();
        t1.join().unwrap();
    }

    #[test]
    fn four_rank_loopback_bootstrap_falls_back_cleanly_to_tcp_mesh() {
        let probe = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).unwrap();
        let rdv_addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let world = 4u32;
        let hosts: Vec<String> = (0..world).map(|_| "127.0.0.1".to_string()).collect();
        let caps = [
            48 * 1024 * 1024 * 1024u64,
            32 * 1024 * 1024 * 1024u64,
            64 * 1024 * 1024 * 1024u64,
            40 * 1024 * 1024 * 1024u64,
        ];

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for rank in 0..world {
                let rdv = rdv_addr.clone();
                let h = hosts.clone();
                let cap = caps[rank as usize];
                handles.push(s.spawn(move || {
                    let (_coord, transport, agreed_cap) = bootstrap_distributed_session(
                        world,
                        rank,
                        &rdv,
                        &h,
                        0,
                        cap,
                        GrantPolicy::Disabled,
                        None,
                    )
                    .expect("4-rank loopback TCP fallback bootstrap");
                    assert_eq!(agreed_cap, 32 * 1024 * 1024 * 1024);
                    assert_eq!(transport.telemetry().backend_name, "tcp-rails");
                    let src = vec![(rank + 1) as u8; 1024];
                    let mut dst = vec![0u8; 1024];
                    transport
                        .all_reduce_sum(superalloy_lattice::CollectiveDtype::U8, &src, &mut dst)
                        .expect("4-rank TCP all_reduce_sum");
                    assert!(dst.iter().all(|&b| b == 10));
                }));
            }
            for handle in handles {
                handle.join().unwrap();
            }
        });
    }

    #[test]
    fn heterogeneous_ram_embedding_capacity_convergence_and_rejection() {
        use superalloy_forge::limits::DeviceMemoryTopology;
        use superalloy_forge::model::plan_serving_capacity;
        use superalloy_ingot::proto::{
            Allocation, ContinuationLayout, DynamicCapacityGroup, DynamicSizing, ServingContract,
            StorageClass,
        };
        use superalloy_quench::DeviceInfo;

        let gib = 1024u64 * 1024 * 1024;
        // 94.4 GiB auxiliary RAM embedding table hosted solely on Rank 0 (256 GB host).
        let embed_ram_r0 = (944 * gib) / 10;
        let base_r0 = 248 * gib;
        let base_r1 = 88 * gib;

        // 1. Proposals subtract local embedding RAM before rendezvous `min`.
        let prop_r0 = compute_non_embedding_proposal_bytes(base_r0, embed_ram_r0).unwrap();
        let prop_r1 = compute_non_embedding_proposal_bytes(base_r1, 0).unwrap();
        assert_eq!(prop_r0, base_r0 - embed_ram_r0);
        assert_eq!(prop_r1, base_r1);

        let agreed = prop_r0.min(prop_r1);
        assert_eq!(agreed, base_r1);

        let eff_r0 = resolve_distributed_effective_memory_limit(base_r0, agreed, embed_ram_r0);
        let eff_r1 = resolve_distributed_effective_memory_limit(base_r1, agreed, 0);
        assert_eq!(eff_r0, MemoryLimit::Bytes(base_r1 + embed_ram_r0));
        assert_eq!(eff_r1, MemoryLimit::Bytes(base_r1));

        // 2. Feed both effective limits into `plan_serving_capacity` and verify both heterogeneous
        //    hosts converge to bit-identical `total_kv_pages`, `total_state_rows`, and concurrency.
        let serving = ServingContract {
            max_active: 8,
            max_sequence_tokens: 131_072,
            page_tokens: 64,
            continuation: Some(ContinuationLayout {
                row_bytes: 16 * 1024 * 1024,
                state_rows_per_request: 1,
                ..ContinuationLayout::default()
            }),
            ..ServingContract::default()
        };
        let state_alloc = Allocation {
            id: 1,
            name: "state.rows".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 16 * 1024 * 1024,
                maximum: 0,
            }),
            ..Allocation::default()
        };
        let kv_alloc = Allocation {
            id: 2,
            name: "kv.pages".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4 * 1024 * 1024,
                maximum: 0,
            }),
            ..Allocation::default()
        };
        let dyn_specs = vec![&state_alloc, &kv_alloc];
        let fixed_bytes = 40 * gib;

        let make_dev = |uma_bytes: u64| DeviceInfo {
            name: "Apple M5 Ultra".to_string(),
            recommended_max_working_set_bytes: uma_bytes,
            max_buffer_length: uma_bytes,
            current_allocated_bytes: 0,
            supports_metal4: true,
            supports_apple10_nax: true,
            supports_placement_sparse: true,
            timestamp_frequency_hz: 24_000_000,
        };
        let cfg_r0 = ModelLoadConfig {
            memory_limit: Some(eff_r0),
            ..ModelLoadConfig::default()
        };
        let cfg_r1 = ModelLoadConfig {
            memory_limit: Some(eff_r1),
            skip_embedding_store: true,
            ..ModelLoadConfig::default()
        };
        let plan_r0 = plan_serving_capacity(
            &serving,
            &dyn_specs,
            &make_dev(base_r0),
            fixed_bytes,
            embed_ram_r0,
            &cfg_r0,
            DeviceMemoryTopology::DedicatedUnified,
        )
        .expect("rank 0 with 94.4 GiB RAM embedding table must succeed on 256 GB host");
        let plan_r1 = plan_serving_capacity(
            &serving,
            &dyn_specs,
            &make_dev(base_r1),
            fixed_bytes,
            0,
            &cfg_r1,
            DeviceMemoryTopology::DedicatedUnified,
        )
        .expect("rank 1 follower with 0 B embedding RAM must succeed on 96 GB host");

        assert_eq!(plan_r0.available_memory_bytes, plan_r1.available_memory_bytes);
        assert_eq!(plan_r0.sizing.total_kv_pages, plan_r1.sizing.total_kv_pages);
        assert_eq!(
            plan_r0.sizing.total_state_rows,
            plan_r1.sizing.total_state_rows
        );
        assert_eq!(
            plan_r0.sizing.effective_max_active,
            plan_r1.sizing.effective_max_active
        );

        // 3. When Rank 0 is tighter post-embedding (e.g., 128 GB leader + 96 GB follower),
        //    follower shrinks cleanly to Rank 0's post-embedding ceiling.
        let base_r0_tight = 120 * gib;
        let prop_r0_tight =
            compute_non_embedding_proposal_bytes(base_r0_tight, embed_ram_r0).unwrap();
        let agreed_tight = prop_r0_tight.min(base_r1);
        assert_eq!(agreed_tight, base_r0_tight - embed_ram_r0);
        assert_eq!(
            resolve_distributed_effective_memory_limit(base_r0_tight, agreed_tight, embed_ram_r0),
            MemoryLimit::Bytes(base_r0_tight)
        );
        assert_eq!(
            resolve_distributed_effective_memory_limit(base_r1, agreed_tight, 0),
            MemoryLimit::Bytes(agreed_tight)
        );

        // 4. Impossible RAM embedding budgets on Rank 0 fail fast locally BEFORE rendezvous.
        let err_small = compute_non_embedding_proposal_bytes(base_r1, embed_ram_r0)
            .expect_err("88 GiB host cannot host 94.4 GiB RAM embedding table");
        assert!(
            matches!(err_small, SuperalloyError::Forge(superalloy_forge::ForgeError::Capacity(_))),
            "expected ForgeError::Capacity, got {err_small:?}"
        );
        let err_exact = compute_non_embedding_proposal_bytes(embed_ram_r0, embed_ram_r0)
            .expect_err("zero post-embedding headroom must fail fast locally");
        assert!(
            matches!(err_exact, SuperalloyError::Forge(superalloy_forge::ForgeError::Capacity(_))),
            "expected ForgeError::Capacity, got {err_exact:?}"
        );

        // 5. Verify exact canonical-LUT asset length accounting matches `host_ram_bytes()` when
        //    the signed FrontendAsset length differs from `vocab_size * 4`.
        use superalloy_ingot::proto::{
            EmbeddingTableDesc, FrontendAsset, PayloadSlice, PayloadUse, VocabContract,
        };
        let serving_with_lut = ServingContract {
            vocab: Some(VocabContract {
                vocabulary: 16,
                input_vocabulary: 16,
                eos_token_ids: vec![],
                rejected_tokens: vec![],
            }),
            embedding_tables: vec![EmbeddingTableDesc {
                id: 0,
                name: "aux.emb".to_string(),
                rows: 64,
                row_bytes: 160,
                canonical_map_asset: "canonical.i32".to_string(),
                ..EmbeddingTableDesc::default()
            }],
            ..ServingContract::default()
        };
        let exact_lut_bytes = 4096u64; // 1,024 i32 entries != 16 * 4 = 64 B vocab heuristic
        let assets = vec![FrontendAsset {
            name: "canonical.i32".to_string(),
            payload: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id: vec![0u8; 32],
                    offset: 0,
                    nbytes: exact_lut_bytes,
                }),
                ..PayloadUse::default()
            }),
            sha256: vec![0u8; 32],
        }];
        let ram_cfg = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Ram,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 1,
        };
        let est_exact = superalloy_forge::estimate_embedding_host_ram_bytes_with_assets(
            &serving_with_lut,
            &[],
            &assets,
            &ram_cfg,
        );
        // 64 KiB min staging + 64 * 160 B Ram table + 4,096 B exact canonical LUT asset.
        assert_eq!(est_exact, 64 * 1024 + 64 * 160 + exact_lut_bytes);
    }
}
