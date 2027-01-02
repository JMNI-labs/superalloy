//! Dedicated P-core-pinned OS model worker thread owning `ProgramExecutor` +
//! `UsefulWorkScheduler` + `SingleRankCoordinator`, bridged via bounded channels to Axum.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use image::{DynamicImage, ImageFormat, RgbImage, RgbaImage};
use sha2::{Digest, Sha256};
use superalloy_ingot::proto::{
    AudioPcmFormat, CoreParameterSpec, DefaultSamplingParameters, DiffusionContract,
    FrontendContract, GraphContract, InputIndexing, MediaBucketSpec, MediaPixelFormat, ProgramKind,
    StorageClass, ValueBinding, ValueSource, VisionCapacity,
};
use superalloy_ingot::ResolvedSamplingRequest;
use superalloy_lattice::{
    CollectiveTransport, LatticeError, RankConsensus, RankCoordinator, SingleRankCoordinator,
};
use superalloy_temper::HostStore;
use tokio::sync::mpsc as tokio_mpsc;

use crate::error::ForgeError;
use crate::executor::{
    CompletionRecord, PipeliningContext, PoisonState, ProgramExecutor, MAX_FRAME_STAGING_BYTES,
};
use crate::frontend::{
    ChatTemplate, CompiledGrammar, MessageCut, NativeTokenizer, OutputStart, ParsedToolCall,
    StopConfig, StreamingOutputParser, DEFAULT_PATCH_SIZE,
};
use crate::limits::{parse_pool_address, KvCacheLimit, MemoryLimit};
use crate::metrics::ForgeMetrics;
use crate::model::NativeModel;
use crate::ple_store::{EmbeddingTableStore, MultiTableGatherRequest, StoreTables};
use crate::scheduler::policy::{
    program_binds_host_decode_sync, PlannedLane, PlannedPhase, PolicyConfig, ScheduledPlan,
    SelectionReason,
};
use crate::scheduler::{
    ActiveRequestStageRef, FinishReason, SchedulerRequest, UsefulWorkScheduler,
};

/// Engine-level runtime configuration.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub queue_capacity: usize,
    pub policy: PolicyConfig,
    pub api_key: Option<String>,
    pub drain_timeout: Duration,
    /// GPU fence completion timeout (M8; default 60 s for long prefills).
    pub gpu_timeout: Duration,
    /// Optional primary serving alias advertised in `/v1/models` (canonical `model_id` remains accepted).
    pub served_model_name: Option<String>,
    /// Optional runtime draft-token cap (`Some(0)` disables speculation; `Some(k)` caps to `k`).
    pub mtp_draft_tokens: Option<usize>,
    /// Optional override for adaptive speculative verification (`Some(false)` disables fallback).
    pub mtp_adaptive_verification: Option<bool>,
    /// Optional survival exponent applied to speculative acceptance scoring (`< 1.0` favors longer drafts).
    pub mtp_adaptive_verification_alpha: Option<f64>,
    /// Configured prefix-cache warm host-RAM budget in bytes (`0` on Apple Silicon UMA).
    pub prefix_cache_memory_bytes: u64,
    /// Configured prefix-cache disk retention limit in bytes.
    pub prefix_cache_disk_limit_bytes: u64,
    /// Optional host prefix-cache record expiration since last use.
    pub prefix_cache_max_age: Option<Duration>,
    /// Optional shutdown drain budget for prefix-cache flush.
    pub prefix_cache_drain_on_shutdown: Option<Duration>,
    /// Optional shared prefix-cache pool address (`unix:PATH`, `HOST:PORT`, or `tls:HOST:PORT`).
    pub prefix_cache_pool: Option<String>,
    /// Optional server-wide default overrides for contract-declared `core_parameters`
    /// (validated against `ServingContract.core_parameters` at startup; overridden per request).
    pub default_core_parameters: BTreeMap<String, f32>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            queue_capacity: 64,
            policy: PolicyConfig::balanced(),
            api_key: None,
            drain_timeout: Duration::from_secs(5),
            gpu_timeout: Duration::from_secs(60),
            served_model_name: None,
            mtp_draft_tokens: None,
            mtp_adaptive_verification: None,
            mtp_adaptive_verification_alpha: None,
            prefix_cache_memory_bytes: 0,
            prefix_cache_disk_limit_bytes: 0,
            prefix_cache_max_age: None,
            prefix_cache_drain_on_shutdown: None,
            prefix_cache_pool: None,
            default_core_parameters: BTreeMap::new(),
        }
    }
}

/// Reserved staging headroom (1 MiB) below `MAX_FRAME_STAGING_BYTES` for non-image per-frame
/// inputs (`frame_index`, `submission_sequence`, prompt tokens, page tables, grammar masks)
/// so admitted vision requests can never overflow staging inside `executor.submit()`.
const IMAGE_STAGING_HEADROOM_BYTES: usize = 1024 * 1024;

/// Request submitted from an HTTP / SSE / WebSocket route into the P-core model worker.
#[derive(Debug)]
pub struct InferenceRequest {
    pub prompt_tokens: Vec<u32>,
    pub message_cuts: Vec<MessageCut>,
    pub initial_start: OutputStart,
    pub max_output_tokens: usize,
    pub sampling: ResolvedSamplingRequest,
    pub core_parameters: Vec<(String, f32)>,
    pub cache_salt: Option<String>,
    pub skip_prefix_cache_write: bool,
    pub thinking_token_budget: Option<usize>,
    pub disable_tool_parsing: bool,
    /// Optional registered tool names from the request's `tools` list for wire-format
    /// tool-name normalization (exact > `#1291` doubled > `#1313` bare-recipient suffix).
    pub registered_tool_names: Vec<String>,
    /// Optional prompt-opened tool recipient name (for `RecipientHeaders` prompts ending
    /// inside `<|start|>assistant to=<recipient><|message|>`).
    pub initial_recipient: Option<String>,
    pub seed: u64,
    pub verbatim: bool,
    pub stops: StopConfig,
    pub grammar: Option<CompiledGrammar>,
    /// Optional CPU-packed vision tensor bytes fed into `VALUE_SOURCE_IMAGE_TENSOR = 20`.
    pub image_tensor_bytes: Option<Vec<u8>>,
    /// Optional per-image `[t, grid_h, grid_w, patch_count]` geometry fed into
    /// `VALUE_SOURCE_VISION_GRID_THW = 47`.
    pub vision_grid_thw: Option<Vec<[u32; 4]>>,
}

/// Streamed event pushed from the P-core worker back to the Tokio HTTP/SSE/WS handler.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta {
        content: String,
        reasoning: String,
        tool_calls: Vec<ParsedToolCall>,
        token_ids: Vec<u32>,
        token_timestamps_ms: Vec<u64>,
    },
    Done {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error {
        message: String,
        poisoned: bool,
    },
}

/// Request submitted from an HTTP / SSE image route into the P-core worker for diffusion execution.
#[derive(Debug, Clone)]
pub struct DiffusionImageRequest {
    pub prompt: String,
    pub prompt_tokens: Vec<u32>,
    pub negative_prompt_tokens: Vec<u32>,
    pub size: Option<String>,
    pub bucket_index: u32,
    pub steps: u32,
    pub seed: u64,
    pub output_format: String,
    /// Optional raw reference image bytes (e.g. for `/v1/images/edits`).
    pub reference_images: Vec<Vec<u8>>,
    /// Optional pre-packed vision tensor bytes fed into `ProgramKind::Vision` before `DIFFUSION_ENCODE`.
    pub reference_image_tensor_bytes: Option<Vec<u8>>,
    /// Optional per-image `[t, grid_h, grid_w, patch_count]` geometry for `ProgramKind::Vision`.
    pub reference_vision_grid_thw: Option<Vec<[u32; 4]>>,
    /// Optional per-reference metadata rows `[kind, w, h, frames, timeline, slot, flags, reserved]`.
    pub reference_media_meta: Vec<[u32; 8]>,
    pub stream: bool,
    pub core_parameters: Vec<(String, f32)>,
}

/// Progress / completion event emitted by a diffusion execution request.
#[derive(Debug, Clone)]
pub enum DiffusionEvent {
    Progress {
        stage: &'static str,
        step: u32,
        total_steps: u32,
        elapsed_ms: u64,
    },
    Completed {
        mime_type: String,
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        frames: u32,
        fps: f64,
        has_audio: bool,
        steps: u32,
        seed: u64,
        encode_ms: u64,
        denoise_ms: u64,
        decode_ms: u64,
    },
    Error {
        message: String,
        poisoned: bool,
    },
}

/// Internal worker event carrying zero-copy UMA pixel (and optional PCM audio) bytes to Tokio's
/// blocking media encoder / MP4 muxer.
enum DiffusionWorkerEvent {
    Progress {
        stage: &'static str,
        step: u32,
        total_steps: u32,
        elapsed_ms: u64,
    },
    RawCompleted {
        pixel_format: MediaPixelFormat,
        pixels: Vec<u8>,
        audio_format: AudioPcmFormat,
        audio_bytes: Option<Vec<u8>>,
        audio_sample_rate_hz: u32,
        audio_channels: u32,
        output_format: String,
        width: u32,
        height: u32,
        frames: u32,
        fps_numerator: u32,
        fps_denominator: u32,
        steps: u32,
        seed: u64,
        encode_ms: u64,
        denoise_ms: u64,
        decode_ms: u64,
    },
    Error {
        message: String,
        poisoned: bool,
    },
}

/// Static model metadata cached in [`EngineHandle`] for zero-lock HTTP `/v1/models` and `/api/show`.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub model_id: String,
    pub served_model_name: Option<String>,
    pub identity: String,
    pub deployment_id: String,
    pub max_active: usize,
    pub max_sequence_tokens: usize,
    pub effective_max_context: usize,
    pub total_kv_pages: u32,
    pub kv_cache_limit: KvCacheLimit,
    pub memory_limit: Option<MemoryLimit>,
    pub prefill_chunk_size: usize,
    pub page_tokens: usize,
    pub vocab_size: usize,
    pub speculative_method: String,
    pub draft_tokens: u32,
    pub mtp_adaptive_verification: bool,
    pub vision_capacity: VisionCapacity,
    pub sampling_defaults: DefaultSamplingParameters,
    pub frontend_contract: Option<FrontendContract>,
    pub core_parameters: Vec<CoreParameterSpec>,
    pub default_core_parameters: BTreeMap<String, f32>,
    pub diffusion: Option<DiffusionContract>,
    pub is_diffusion_only: bool,
}

impl ModelInfo {
    /// Primary model identifier advertised in `/v1/models` (`served_model_name` if set, else canonical `model_id`).
    #[inline]
    pub fn primary_model_id(&self) -> &str {
        self.served_model_name.as_deref().unwrap_or(&self.model_id)
    }

    /// True if `requested` matches the served alias, the canonical `model_id`, or `identity`.
    #[inline]
    pub fn matches_model_name(&self, requested: &str) -> bool {
        requested == self.model_id
            || requested == self.identity
            || self.served_model_name.as_deref() == Some(requested)
    }
}

enum WorkerCommand {
    Submit {
        request_id: u64,
        req: InferenceRequest,
        tx: tokio_mpsc::UnboundedSender<StreamEvent>,
    },
    SubmitDiffusion {
        request_id: u64,
        req: DiffusionImageRequest,
        tx: tokio_mpsc::UnboundedSender<DiffusionWorkerEvent>,
    },
    Cancel {
        request_id: u64,
    },
    InjectFault {
        reason: String,
    },
    Shutdown {
        timeout: Duration,
    },
}

struct ActiveStreamState {
    parser: StreamingOutputParser,
    grammar: Option<CompiledGrammar>,
    sampling: ResolvedSamplingRequest,
    image_tensor_bytes: Option<Vec<u8>>,
    vision_grid_thw: Option<Vec<[u32; 4]>>,
    vision_encoded: bool,
    tx: tokio_mpsc::UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
    submitted_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    finished: bool,
}

/// Cloneable thread-safe handle passed into Axum routes & shutdown hooks.
#[derive(Clone)]
pub struct EngineHandle {
    cmd_tx: mpsc::Sender<WorkerCommand>,
    pub info: Arc<ModelInfo>,
    pub tokenizer: Arc<NativeTokenizer>,
    pub chat_template: Arc<ChatTemplate>,
    pub metrics: Arc<ForgeMetrics>,
    pub poison: Arc<PoisonState>,
    gpu_stall_reason: Arc<Mutex<Option<String>>>,
    draining: Arc<AtomicBool>,
    next_request_id: Arc<AtomicU64>,
    tracked_ingress: Arc<AtomicU64>,
    sampling_temperature_clamped_total: Arc<AtomicU64>,
    ingress_limit: usize,
    max_image_tensor_bytes: usize,
    max_vision_batch_bytes: usize,
    vision_patch_bytes: usize,
    api_key: Option<String>,
    coordinator: Arc<dyn RankCoordinator>,
    is_follower: bool,
    worker_join: Arc<Mutex<Option<JoinHandle<()>>>>,
    drain_timeout: Duration,
}

impl EngineHandle {
    /// Start the dedicated P-core model worker thread owning `model`, `host_store`, and `scheduler`.
    pub fn start(
        model: NativeModel,
        tokenizer: NativeTokenizer,
        chat_template: ChatTemplate,
        host_store: Option<Box<dyn HostStore>>,
        config: EngineConfig,
    ) -> Result<Self, ForgeError> {
        Self::start_with_distributed(model, tokenizer, chat_template, host_store, config, None, None)
    }

    /// Start the dedicated P-core model worker thread with an optional multi-rank
    /// [`RankCoordinator`] and [`CollectiveTransport`] (TB5 RDMA or multi-rail TCP).
    pub fn start_with_distributed(
        model: NativeModel,
        tokenizer: NativeTokenizer,
        chat_template: ChatTemplate,
        host_store: Option<Box<dyn HostStore>>,
        config: EngineConfig,
        coordinator: Option<Box<dyn RankCoordinator>>,
        collective_transport: Option<Arc<dyn CollectiveTransport>>,
    ) -> Result<Self, ForgeError> {
        if let Some(ref alias) = config.served_model_name {
            if alias.trim().is_empty() {
                return Err(ForgeError::InvalidRequest(
                    "served_model_name must not be empty".to_string(),
                ));
            }
        }
        if let Some(ref pool) = config.prefix_cache_pool {
            parse_pool_address(pool).map_err(ForgeError::InvalidRequest)?;
        }
        if let Some(max_age) = config.prefix_cache_max_age {
            if !max_age.is_zero() {
                return Err(ForgeError::InvalidRequest(format!(
                    "prefix_cache_max_age ({max_age:?}) is not yet wired to EngineHandle's HostStore; \
                     configure DiskStore::with_max_age directly or omit --prefix-cache-max-age"
                )));
            }
        }
        if let Some(alpha) = config.mtp_adaptive_verification_alpha {
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(ForgeError::InvalidRequest(
                    "mtp_adaptive_verification_alpha must be finite and > 0.0".to_string(),
                ));
            }
        }

        let effective_policy = config.policy.with_overrides(
            None,
            None,
            None,
            config.mtp_draft_tokens,
            config.mtp_adaptive_verification,
            config.mtp_adaptive_verification_alpha,
            None,
        );
        let effective_drain_timeout = config
            .prefix_cache_drain_on_shutdown
            .unwrap_or(config.drain_timeout);

        let serving = model.serving_contract().clone();
        validate_core_parameter_overrides(
            &serving.core_parameters,
            &config.default_core_parameters,
        )?;
        let effective_core_parameters: Vec<CoreParameterSpec> = serving
            .core_parameters
            .iter()
            .cloned()
            .map(|mut spec| {
                if let Some(&override_val) = config.default_core_parameters.get(&spec.name) {
                    spec.default_value = override_val;
                }
                spec
            })
            .collect();
        let max_active = model.sizing.effective_max_active as usize;
        let max_seq = serving.max_sequence_tokens as usize;
        let effective_max_ctx = model.sizing.effective_max_context as usize;
        let page_tokens = serving.page_tokens as usize;
        let vocab_size = serving
            .vocab
            .as_ref()
            .map(|v| v.vocabulary as usize)
            .unwrap_or(tokenizer.vocab_size());
        let eos_token_ids = serving
            .vocab
            .as_ref()
            .map(|v| v.eos_token_ids.clone())
            .unwrap_or_else(|| tokenizer.eos_token_ids().to_vec());
        let sampling_defaults = serving.sampling_defaults.unwrap_or(DefaultSamplingParameters {
            seed: None,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: None,
        });
        let (contract_spec_method, contract_draft_tokens) = match serving.speculative.as_ref() {
            Some(sc) => (sc.normalized_method().to_string(), sc.draft_tokens),
            None => {
                // Infer draft_tokens from any Speculative graph if SpeculativeContract was omitted.
                let inferred_k = serving
                    .graphs
                    .iter()
                    .filter(|g| ProgramKind::try_from(g.kind) == Ok(ProgramKind::Speculative))
                    .filter_map(|g| {
                        g.draft_tokens
                            .or_else(|| g.verify_tokens.map(|v| v.saturating_sub(1)))
                    })
                    .max()
                    .unwrap_or(0);
                if inferred_k > 0 {
                    ("mtp".to_string(), inferred_k)
                } else {
                    ("none".to_string(), 0)
                }
            }
        };
        let (speculative_method, draft_tokens) = match effective_policy.mtp_draft_tokens {
            Some(0) => ("none".to_string(), 0),
            Some(cap) => (
                contract_spec_method,
                contract_draft_tokens.min(cap as u32),
            ),
            None => (contract_spec_method, contract_draft_tokens),
        };
        let vision_capacity = serving
            .vision
            .clone()
            .unwrap_or_else(VisionCapacity::text_only);

        let is_diffusion_only = serving.is_diffusion_only();
        let info = Arc::new(ModelInfo {
            model_id: serving.model_id.clone(),
            served_model_name: config.served_model_name.clone(),
            identity: serving.identity.clone(),
            deployment_id: model.deployment_id.clone(),
            max_active,
            max_sequence_tokens: max_seq,
            effective_max_context: effective_max_ctx,
            total_kv_pages: model.sizing.total_kv_pages,
            kv_cache_limit: model.sizing.kv_cache_limit,
            memory_limit: model.config.memory_limit,
            prefill_chunk_size: serving.prefill_chunk_size as usize,
            page_tokens,
            vocab_size,
            speculative_method,
            draft_tokens,
            mtp_adaptive_verification: effective_policy.mtp_adaptive_verification,
            vision_capacity,
            sampling_defaults,
            frontend_contract: serving.frontend.clone(),
            core_parameters: serving.core_parameters.clone(),
            default_core_parameters: config.default_core_parameters.clone(),
            diffusion: serving.diffusion.clone(),
            is_diffusion_only,
        });

        let poison = PoisonState::new();
        let constrained_max_inflight = Arc::new(AtomicU64::new(0));
        let metrics = ForgeMetrics::new(
            Arc::clone(&constrained_max_inflight),
            model.sizing.total_kv_pages,
            model.post_load_residency_bytes,
        );

        let prefix_cache_enabled = !model.has_unpaged_local_kv() && model.sizing.snapshot_rows > 0;
        let scheduler = UsefulWorkScheduler::new(
            &serving.model_id,
            &serving.graphs,
            max_active,
            effective_max_ctx,
            page_tokens,
            model.sizing.page_bytes_total,
            model.sizing.state_row_bytes,
            model.sizing.total_kv_pages,
            model.sizing.first_snapshot_row,
            model.sizing.snapshot_rows,
            config.queue_capacity,
            effective_policy,
            host_store,
        )?
        .with_prefix_cache_enabled(prefix_cache_enabled)
        .with_core_parameter_specs(effective_core_parameters)
        .with_eos_token_ids(eos_token_ids)
        .with_max_ngram_order(model.max_ngram_order());
        let ingress_limit = scheduler.ingress_limit();
        // C5: bound admitted image tensor payload against the total request budget (`features_per_request * ppf`)
        // while keeping every individual micro-batch within the declared `abi.image_tensor` allocation
        // and `MAX_FRAME_STAGING_BYTES` ceiling so oversized inputs fail with HTTP 400 instead of poisoning.
        let declared_image_cap = model
            .programs()
            .iter()
            .flat_map(|p| p.contract.inputs.iter())
            .filter(|b| ValueSource::try_from(b.source) == Ok(ValueSource::ImageTensor))
            .filter_map(|b| {
                model
                    .allocation(b.allocation_id)
                    .map(|a| a.buffer.len().saturating_sub(b.byte_offset as usize))
            })
            .max();
        let staging_image_ceiling =
            MAX_FRAME_STAGING_BYTES.saturating_sub(IMAGE_STAGING_HEADROOM_BYTES);
        let max_vision_batch_bytes = declared_image_cap
            .map(|c| c.min(staging_image_ceiling))
            .unwrap_or(staging_image_ceiling);
        let vision_patch_bytes = vision_patch_bytes_for_capacity(&info.vision_capacity);
        let max_total_patches = vision_max_total_patches_for_capacity(&info.vision_capacity);
        let max_image_tensor_bytes = if vision_patch_bytes > 0 && max_total_patches > 0 {
            usize::try_from(max_total_patches)
                .unwrap_or(usize::MAX)
                .saturating_mul(vision_patch_bytes)
                .max(max_vision_batch_bytes)
        } else {
            max_vision_batch_bytes
        };
        let gpu_timeout_ms = (config.gpu_timeout.as_millis().max(1)) as u64;
        let device_ordinal = model.config.device_ordinal;
        let mut executor = ProgramExecutor::new(
            model,
            Arc::clone(&poison),
            Arc::clone(&constrained_max_inflight),
        )?
        .with_pipelining_metrics(
            Arc::clone(&metrics.max_inflight_observed),
            Arc::clone(&metrics.pipelined_frames_total),
        );
        if let Some(transport) = collective_transport {
            executor = executor.with_collective_transport(transport);
        }
        metrics.update_lattice_from_executor(&executor);

        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let tokenizer_arc = Arc::new(tokenizer);
        let chat_template_arc = Arc::new(chat_template);
        let tracked_ingress = Arc::new(AtomicU64::new(0));
        let draining = Arc::new(AtomicBool::new(false));
        let gpu_stall_reason: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let worker_poison = Arc::clone(&poison);
        let worker_gpu_stall_reason = Arc::clone(&gpu_stall_reason);
        let worker_metrics = Arc::clone(&metrics);
        let worker_tok = Arc::clone(&tokenizer_arc);
        let worker_info = Arc::clone(&info);
        let worker_tracked = Arc::clone(&tracked_ingress);

        let worker_coordinator: Arc<dyn RankCoordinator> = Arc::from(
            coordinator.unwrap_or_else(|| Box::new(SingleRankCoordinator::new(device_ordinal))),
        );
        if worker_coordinator.world_size() > 1
            && executor.model().programs().iter().any(|p| {
                p.fused_draft_ready_op.is_some() && p.fused_draft_tokens_binding.is_some()
            })
        {
            let msg = "multi-rank distributed serving does not yet support fused single-submission draft/embedding-pipelined speculative programs";
            worker_coordinator.poison(msg);
            return Err(ForgeError::Contract(msg.to_string()));
        }
        let is_follower = worker_coordinator.is_follower();
        let thread_coordinator = Arc::clone(&worker_coordinator);
        let panic_coordinator = Arc::clone(&worker_coordinator);

        let handle = thread::Builder::new()
            .name(if is_follower {
                "superalloy-forge-follower".to_string()
            } else {
                "superalloy-forge-pcore".to_string()
            })
            .spawn(move || {
                // Pin dedicated model worker thread to Apple Silicon P-core QoS (`flux`).
                let _ = superalloy_flux::pin_current_thread_pcore();

                let result = catch_unwind(AssertUnwindSafe(|| {
                    if is_follower {
                        run_follower_loop(
                            executor,
                            thread_coordinator,
                            worker_metrics,
                            gpu_timeout_ms,
                        );
                    } else {
                        run_worker_loop(
                            executor,
                            scheduler,
                            thread_coordinator,
                            cmd_rx,
                            worker_tok,
                            worker_info,
                            worker_metrics,
                            worker_tracked,
                            worker_gpu_stall_reason,
                            gpu_timeout_ms,
                        );
                    }
                }));
                if let Err(payload) = result {
                    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic in P-core model worker".to_string()
                    };
                    worker_poison.poison(format!("worker thread panicked: {msg}"));
                    panic_coordinator.poison(&format!("worker thread panicked: {msg}"));
                }
            })
            .map_err(ForgeError::Io)?;

        Ok(Self {
            cmd_tx,
            info,
            tokenizer: tokenizer_arc,
            chat_template: chat_template_arc,
            metrics,
            poison,
            gpu_stall_reason,
            draining,
            next_request_id: Arc::new(AtomicU64::new(1)),
            tracked_ingress,
            sampling_temperature_clamped_total: Arc::new(AtomicU64::new(0)),
            ingress_limit,
            max_image_tensor_bytes,
            max_vision_batch_bytes,
            vision_patch_bytes,
            api_key: config.api_key,
            coordinator: worker_coordinator,
            is_follower,
            worker_join: Arc::new(Mutex::new(Some(handle))),
            drain_timeout: effective_drain_timeout,
        })
    }

    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// True when this engine runs as a multi-rank follower (`world_size > 1 && rank > 0`).
    #[inline]
    pub fn is_follower(&self) -> bool {
        self.is_follower
    }

    /// Local rank ordinal (`0` for single-rank or distributed leader).
    #[inline]
    pub fn local_rank(&self) -> u32 {
        self.coordinator.local_rank().0
    }

    /// Total number of tensor-parallel ranks (`1` for single-Mac).
    #[inline]
    pub fn world_size(&self) -> u32 {
        self.coordinator.world_size()
    }

    /// Block the current thread until the P-core worker thread exits (used by follower ranks).
    pub fn wait_worker_exit(&self) {
        if let Ok(mut guard) = self.worker_join.lock() {
            if let Some(jh) = guard.take() {
                let _ = jh.join();
            }
        }
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poison.is_poisoned()
    }

    #[inline]
    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_gpu_stalled(&self) -> bool {
        self.gpu_stall_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn gpu_stall_reason(&self) -> Option<String> {
        self.gpu_stall_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[inline]
    pub fn is_healthy(&self) -> bool {
        !self.is_poisoned() && !self.is_draining() && !self.is_gpu_stalled()
    }

    pub fn poison_reason(&self) -> Option<String> {
        self.poison.reason().or_else(|| self.gpu_stall_reason())
    }

    /// Inject a permanent executor fault (for Gate G7 fail-stop verification).
    pub fn inject_fault(&self, reason: impl Into<String>) {
        let msg = reason.into();
        self.poison.poison(msg.clone());
        let _ = self.cmd_tx.send(WorkerCommand::InjectFault { reason: msg });
    }

    /// Total number of requests whose finite `temperature` was clamped into the core's
    /// declared inclusive range (or fixed default > 0.0 when range-free).
    #[inline]
    pub fn sampling_temperature_clamped_total(&self) -> u64 {
        self.sampling_temperature_clamped_total
            .load(Ordering::Relaxed)
    }

    /// Validate all float sampling parameters (`is_finite()`, `temperature >= 0.0`,
    /// valid `top_p`/`min_p`/`repetition_penalty`, returning `HTTP 400` on `NaN`/`Inf`/`< 0.0`).
    /// Finite `temperature == 0.0` (or any finite value outside the core's declared range)
    /// is clamped to the core's inclusive range (`min > 0.0`, or fixed default `> 0.0`).
    pub fn resolve_sampling(
        &self,
        temperature: Option<f32>,
        top_k: Option<i32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        repetition_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
    ) -> Result<ResolvedSamplingRequest, ForgeError> {
        validate_sampling_floats(
            temperature,
            top_p,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
        )?;
        let resolved = self.info.sampling_defaults.resolve_request(
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
        );
        if let Some(req_t) = temperature {
            if req_t != resolved.temperature {
                self.sampling_temperature_clamped_total
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(resolved)
    }

    /// Validate and resolve per-request `core_parameters` against the serving contract's
    /// declared [`CoreParameterSpec`] table and server-wide `default_core_parameters` baseline.
    pub fn resolve_core_parameters(
        &self,
        requested: Option<&BTreeMap<String, f32>>,
    ) -> Result<Vec<(String, f32)>, ForgeError> {
        resolve_core_parameters_with_defaults(
            &self.info.core_parameters,
            &self.info.default_core_parameters,
            requested,
        )
    }

    /// Admit a request onto the bounded ingress queue (`<= queue_capacity + max_active`).
    pub fn submit(
        &self,
        req: InferenceRequest,
    ) -> Result<(u64, tokio_mpsc::UnboundedReceiver<StreamEvent>), ForgeError> {
        if self.is_poisoned() {
            return Err(ForgeError::Poisoned(
                self.poison_reason()
                    .unwrap_or_else(|| "executor poisoned".to_string()),
            ));
        }
        if self.is_draining() {
            return Err(ForgeError::Draining);
        }
        if req.prompt_tokens.is_empty() {
            return Err(ForgeError::InvalidRequest(
                "prompt must not be empty".to_string(),
            ));
        }
        if req.prompt_tokens.len() > self.info.effective_max_context {
            return Err(ForgeError::InvalidRequest(format!(
                "prompt length {} exceeds max context {}",
                req.prompt_tokens.len(),
                self.info.effective_max_context
            )));
        }
        // C5: reject oversized vision staging payloads cleanly with HTTP 400 before the worker!
        if let Some(ref img_bytes) = req.image_tensor_bytes {
            if img_bytes.len() > self.max_image_tensor_bytes {
                return Err(ForgeError::InvalidRequest(format!(
                    "packed image tensor size {} B exceeds request vision limit {} B",
                    img_bytes.len(),
                    self.max_image_tensor_bytes
                )));
            }
            if let Some(ref grid) = req.vision_grid_thw {
                if self.vision_patch_bytes > 0 {
                    for (idx, g) in grid.iter().enumerate() {
                        let img_b = (g[3] as usize).saturating_mul(self.vision_patch_bytes);
                        if img_b > self.max_vision_batch_bytes {
                            return Err(ForgeError::InvalidRequest(format!(
                                "image {idx} packed size {img_b} B exceeds per-batch vision staging limit {} B",
                                self.max_vision_batch_bytes
                            )));
                        }
                    }
                }
            } else if img_bytes.len() > self.max_vision_batch_bytes {
                return Err(ForgeError::InvalidRequest(format!(
                    "packed image tensor size {} B exceeds staging limit {} B",
                    img_bytes.len(),
                    self.max_vision_batch_bytes
                )));
            }
        }

        // Atomic ingress bound check (`queue_capacity + max_active`).
        let prev = self.tracked_ingress.fetch_add(1, Ordering::AcqRel);
        if (prev as usize) >= self.ingress_limit {
            self.tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            return Err(ForgeError::Overloaded);
        }

        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        if self
            .cmd_tx
            .send(WorkerCommand::Submit {
                request_id,
                req,
                tx,
            })
            .is_err()
        {
            self.tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            return Err(ForgeError::Poisoned("model worker channel closed".to_string()));
        }
        Ok((request_id, rx))
    }

    /// Admit a diffusion image generation/editing request onto the P-core worker thread.
    ///
    /// Final PNG/JPEG/WebP encoding executes on `tokio::task::spawn_blocking` so the P-core
    /// GPU worker thread is never stalled by CPU image compression.
    pub fn submit_diffusion(
        &self,
        req: DiffusionImageRequest,
    ) -> Result<(u64, tokio_mpsc::UnboundedReceiver<DiffusionEvent>), ForgeError> {
        if self.is_poisoned() {
            return Err(ForgeError::Poisoned(
                self.poison_reason()
                    .unwrap_or_else(|| "executor poisoned".to_string()),
            ));
        }
        if self.is_draining() {
            return Err(ForgeError::Draining);
        }
        let Some(ref diff) = self.info.diffusion else {
            return Err(ForgeError::InvalidRequest(
                "loaded core does not declare a DiffusionContract".to_string(),
            ));
        };
        if (req.bucket_index as usize) >= diff.buckets.len() {
            return Err(ForgeError::InvalidRequest(format!(
                "diffusion bucket_index {} out of bounds (len {})",
                req.bucket_index,
                diff.buckets.len()
            )));
        }
        if let Some(it) = diff.iterations {
            if req.steps < it.min_steps || req.steps > it.max_steps {
                return Err(ForgeError::InvalidRequest(format!(
                    "diffusion steps {} outside allowed bounds [{}..={}]",
                    req.steps, it.min_steps, it.max_steps
                )));
            }
        }
        if !diff
            .supported_output_formats
            .iter()
            .any(|f| f.eq_ignore_ascii_case(&req.output_format))
        {
            return Err(ForgeError::InvalidRequest(format!(
                "unsupported output_format `{}` (supported: {})",
                req.output_format,
                diff.supported_output_formats.join(", ")
            )));
        }
        #[cfg(not(feature = "media-io"))]
        if req.output_format.trim().eq_ignore_ascii_case("mp4") {
            return Err(ForgeError::NotImplemented(
                "MP4 video muxing requires compiling superalloy-forge with `--features media-io`"
                    .to_string(),
            ));
        }
        if let Some(ref img_bytes) = req.reference_image_tensor_bytes {
            if img_bytes.len() > self.max_image_tensor_bytes {
                return Err(ForgeError::InvalidRequest(format!(
                    "reference image tensor size {} B exceeds vision limit {} B",
                    img_bytes.len(),
                    self.max_image_tensor_bytes
                )));
            }
        }

        let prev = self.tracked_ingress.fetch_add(1, Ordering::AcqRel);
        if (prev as usize) >= self.ingress_limit {
            self.tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            return Err(ForgeError::Overloaded);
        }

        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let (worker_tx, mut worker_rx) = tokio_mpsc::unbounded_channel::<DiffusionWorkerEvent>();
        let (out_tx, out_rx) = tokio_mpsc::unbounded_channel::<DiffusionEvent>();

        if self
            .cmd_tx
            .send(WorkerCommand::SubmitDiffusion {
                request_id,
                req,
                tx: worker_tx,
            })
            .is_err()
        {
            self.tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            return Err(ForgeError::Poisoned("model worker channel closed".to_string()));
        }

        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                while let Some(ev) = worker_rx.recv().await {
                    match ev {
                        DiffusionWorkerEvent::Progress {
                            stage,
                            step,
                            total_steps,
                            elapsed_ms,
                        } => {
                            if out_tx
                                .send(DiffusionEvent::Progress {
                                    stage,
                                    step,
                                    total_steps,
                                    elapsed_ms,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                        DiffusionWorkerEvent::RawCompleted {
                            pixel_format,
                            pixels,
                            audio_format,
                            audio_bytes,
                            audio_sample_rate_hz,
                            audio_channels,
                            output_format,
                            width,
                            height,
                            frames,
                            fps_numerator,
                            fps_denominator,
                            steps,
                            seed,
                            encode_ms,
                            denoise_ms,
                            decode_ms,
                        } => {
                            let has_audio = audio_bytes.as_ref().is_some_and(|b| !b.is_empty());
                            let fps = if fps_numerator > 0 && fps_denominator > 0 {
                                f64::from(fps_numerator) / f64::from(fps_denominator)
                            } else {
                                0.0
                            };
                            let enc_res = tokio::task::spawn_blocking(move || {
                                encode_diffusion_media_output(
                                    pixel_format,
                                    &pixels,
                                    width,
                                    height,
                                    frames,
                                    fps_numerator,
                                    fps_denominator,
                                    audio_format,
                                    audio_bytes.as_deref(),
                                    audio_sample_rate_hz,
                                    audio_channels,
                                    &output_format,
                                )
                            })
                            .await;
                            match enc_res {
                                Ok(Ok((bytes, mime_type))) => {
                                    let _ = out_tx.send(DiffusionEvent::Completed {
                                        mime_type: mime_type.to_string(),
                                        bytes,
                                        width,
                                        height,
                                        frames,
                                        fps,
                                        has_audio,
                                        steps,
                                        seed,
                                        encode_ms,
                                        denoise_ms,
                                        decode_ms,
                                    });
                                }
                                Ok(Err(e)) => {
                                    let _ = out_tx.send(DiffusionEvent::Error {
                                        message: e.to_string(),
                                        poisoned: false,
                                    });
                                }
                                Err(e) => {
                                    let _ = out_tx.send(DiffusionEvent::Error {
                                        message: format!("media encoding task failed: {e}"),
                                        poisoned: false,
                                    });
                                }
                            }
                            break;
                        }
                        DiffusionWorkerEvent::Error { message, poisoned } => {
                            let _ = out_tx.send(DiffusionEvent::Error { message, poisoned });
                            break;
                        }
                    }
                }
            });
        } else {
            thread::spawn(move || {
                while let Some(ev) = worker_rx.blocking_recv() {
                    match ev {
                        DiffusionWorkerEvent::Progress {
                            stage,
                            step,
                            total_steps,
                            elapsed_ms,
                        } => {
                            if out_tx
                                .send(DiffusionEvent::Progress {
                                    stage,
                                    step,
                                    total_steps,
                                    elapsed_ms,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                        DiffusionWorkerEvent::RawCompleted {
                            pixel_format,
                            pixels,
                            audio_format,
                            audio_bytes,
                            audio_sample_rate_hz,
                            audio_channels,
                            output_format,
                            width,
                            height,
                            frames,
                            fps_numerator,
                            fps_denominator,
                            steps,
                            seed,
                            encode_ms,
                            denoise_ms,
                            decode_ms,
                        } => {
                            let has_audio = audio_bytes.as_ref().is_some_and(|b| !b.is_empty());
                            let fps = if fps_numerator > 0 && fps_denominator > 0 {
                                f64::from(fps_numerator) / f64::from(fps_denominator)
                            } else {
                                0.0
                            };
                            match encode_diffusion_media_output(
                                pixel_format,
                                &pixels,
                                width,
                                height,
                                frames,
                                fps_numerator,
                                fps_denominator,
                                audio_format,
                                audio_bytes.as_deref(),
                                audio_sample_rate_hz,
                                audio_channels,
                                &output_format,
                            ) {
                                Ok((bytes, mime_type)) => {
                                    let _ = out_tx.send(DiffusionEvent::Completed {
                                        mime_type: mime_type.to_string(),
                                        bytes,
                                        width,
                                        height,
                                        frames,
                                        fps,
                                        has_audio,
                                        steps,
                                        seed,
                                        encode_ms,
                                        denoise_ms,
                                        decode_ms,
                                    });
                                }
                                Err(e) => {
                                    let _ = out_tx.send(DiffusionEvent::Error {
                                        message: e.to_string(),
                                        poisoned: false,
                                    });
                                }
                            }
                            break;
                        }
                        DiffusionWorkerEvent::Error { message, poisoned } => {
                            let _ = out_tx.send(DiffusionEvent::Error { message, poisoned });
                            break;
                        }
                    }
                }
            });
        }

        Ok((request_id, out_rx))
    }

    pub fn cancel(&self, request_id: u64) {
        let _ = self.cmd_tx.send(WorkerCommand::Cancel { request_id });
    }

    /// Construct a lightweight CPU-only `EngineHandle` with no Metal worker thread for Axum
    /// router-level HTTP validation / gating unit tests.
    #[cfg(test)]
    pub(crate) fn for_http_test(info: ModelInfo) -> Self {
        let (cmd_tx, _cmd_rx) = mpsc::channel();
        let vocab = info.vocab_size.max(257);
        Self {
            cmd_tx,
            info: Arc::new(info),
            tokenizer: Arc::new(NativeTokenizer::byte_fallback(vocab, vec![256])),
            chat_template: Arc::new(
                ChatTemplate::new("{% for m in messages %}{{ m.content }}{% endfor %}".to_string())
                    .expect("test template"),
            ),
            metrics: ForgeMetrics::new(Arc::new(AtomicU64::new(0)), 0, 0),
            poison: PoisonState::new(),
            gpu_stall_reason: Arc::new(Mutex::new(None)),
            draining: Arc::new(AtomicBool::new(false)),
            next_request_id: Arc::new(AtomicU64::new(1)),
            tracked_ingress: Arc::new(AtomicU64::new(0)),
            sampling_temperature_clamped_total: Arc::new(AtomicU64::new(0)),
            ingress_limit: 16,
            max_image_tensor_bytes: 16 * 1024 * 1024,
            max_vision_batch_bytes: 16 * 1024 * 1024,
            vision_patch_bytes: 0,
            api_key: None,
            coordinator: Arc::new(SingleRankCoordinator::new(0)),
            is_follower: false,
            worker_join: Arc::new(Mutex::new(None)),
            drain_timeout: Duration::from_secs(1),
        }
    }

    /// Initiate clean shutdown drain (`SIGTERM` handler): rejects new requests (`503`),
    /// drains active GPU fences and `temper` disk writes, and joins the P-core worker thread.
    pub fn shutdown_drain(&self) {
        self.draining.store(true, Ordering::Release);
        if self.is_follower {
            self.coordinator.shutdown();
        } else {
            let _ = self.cmd_tx.send(WorkerCommand::Shutdown {
                timeout: self.drain_timeout,
            });
        }
        self.wait_worker_exit();
    }
}

/// Validate all float sampling parameters for finiteness and domain bounds (M1).
pub fn validate_sampling_floats(
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
) -> Result<(), ForgeError> {
    if let Some(t) = temperature {
        if !t.is_finite() || t < 0.0 {
            return Err(ForgeError::InvalidRequest(format!(
                "temperature must be finite and >= 0.0 (got {t})"
            )));
        }
    }
    if let Some(p) = top_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(ForgeError::InvalidRequest(
                "top_p must be finite and in (0.0, 1.0]".to_string(),
            ));
        }
    }
    if let Some(p) = min_p {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(ForgeError::InvalidRequest(
                "min_p must be finite and in [0.0, 1.0]".to_string(),
            ));
        }
    }
    if let Some(rp) = repetition_penalty {
        if !rp.is_finite() || rp <= 0.0 {
            return Err(ForgeError::InvalidRequest(
                "repetition_penalty must be finite and > 0.0".to_string(),
            ));
        }
    }
    if let Some(pp) = presence_penalty {
        if !pp.is_finite() {
            return Err(ForgeError::InvalidRequest(
                "presence_penalty must be finite".to_string(),
            ));
        }
    }
    if let Some(fp) = frequency_penalty {
        if !fp.is_finite() {
            return Err(ForgeError::InvalidRequest(
                "frequency_penalty must be finite".to_string(),
            ));
        }
    }
    Ok(())
}

/// Validate a map of `core_parameters` overrides (startup server defaults or per-request values)
/// against `specs`:
/// - Unknown parameter names return [`ForgeError::InvalidRequest`] (`HTTP 400`).
/// - Non-finite or out-of-range (`< min_value || > max_value`) values return
///   [`ForgeError::InvalidRequest`] (`HTTP 400`).
pub fn validate_core_parameter_overrides(
    specs: &[CoreParameterSpec],
    overrides: &BTreeMap<String, f32>,
) -> Result<(), ForgeError> {
    for (name, &val) in overrides {
        let Some(spec) = specs.iter().find(|s| s.name == *name) else {
            return Err(ForgeError::InvalidRequest(format!(
                "unknown core parameter `{name}`"
            )));
        };
        if !val.is_finite() {
            return Err(ForgeError::InvalidRequest(format!(
                "core parameter `{name}` value must be finite"
            )));
        }
        if val < spec.min_value || val > spec.max_value {
            return Err(ForgeError::InvalidRequest(format!(
                "core parameter `{name}` value {val} out of allowed range [{}, {}]",
                spec.min_value, spec.max_value
            )));
        }
    }
    Ok(())
}

/// Validate and resolve `core_parameters` with precedence:
/// per-request `requested` > server-wide `server_defaults` > contract `spec.default_value`.
pub fn resolve_core_parameters_with_defaults(
    specs: &[CoreParameterSpec],
    server_defaults: &BTreeMap<String, f32>,
    requested: Option<&BTreeMap<String, f32>>,
) -> Result<Vec<(String, f32)>, ForgeError> {
    validate_core_parameter_overrides(specs, server_defaults)?;
    if let Some(req_map) = requested {
        validate_core_parameter_overrides(specs, req_map)?;
    }

    let mut resolved = Vec::with_capacity(specs.len());
    for spec in specs {
        let val = requested
            .and_then(|m| m.get(&spec.name).copied())
            .or_else(|| server_defaults.get(&spec.name).copied())
            .unwrap_or(spec.default_value);
        resolved.push((spec.name.clone(), val));
    }
    Ok(resolved)
}

/// Validate requested `core_parameters` against `specs`:
/// - Unknown parameter names return [`ForgeError::InvalidRequest`] (`HTTP 400`).
/// - Non-finite or out-of-range (`< min_value || > max_value`) values return
///   [`ForgeError::InvalidRequest`] (`HTTP 400`).
/// - Omitted declared parameters default to `spec.default_value`.
pub fn resolve_core_parameters(
    specs: &[CoreParameterSpec],
    requested: Option<&BTreeMap<String, f32>>,
) -> Result<Vec<(String, f32)>, ForgeError> {
    resolve_core_parameters_with_defaults(specs, &BTreeMap::new(), requested)
}

/// Compute a deterministic SHA-256 consensus digest over all validated ABI 6 completion records
/// for one execution fence so any single-bit divergence across ranks fails consensus immediately.
pub fn compute_completion_digest(sequence: u64, records: &[CompletionRecord]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"superalloy-abi6-completion-v1");
    h.update(sequence.to_le_bytes());
    h.update((records.len() as u64).to_le_bytes());
    for rec in records {
        h.update((rec.lane as u64).to_le_bytes());
        h.update(rec.generation.to_le_bytes());
        h.update(rec.submission_sequence.to_le_bytes());
        h.update(rec.consumed_tokens.to_le_bytes());
        h.update(rec.generated_tokens.to_le_bytes());
        h.update(rec.token_id.to_le_bytes());
        h.update((rec.status as i64).to_le_bytes());
        h.update(rec.error_code.to_le_bytes());
        h.update((rec.emitted_count as u64).to_le_bytes());
        h.update(rec.offered_drafts.to_le_bytes());
        h.update(rec.accepted_drafts.to_le_bytes());
        h.update(rec.copy_offered_mask.to_le_bytes());
        h.update(rec.draft_cache_consumed.to_le_bytes());
        h.update(rec.verification_width.to_le_bytes());
        for &tok in &rec.tokens {
            h.update(tok.to_le_bytes());
        }
    }
    h.finalize().into()
}

/// Compact binary control op broadcast from rank 0 (leader) to follower ranks over
/// [`RankCoordinator::broadcast_control`] so every rank executes identical GPU steps,
/// staged inputs, and UMA cache state mutations in strict lockstep.
#[derive(Debug, Clone, PartialEq, Eq)]
enum FollowerControlOp {
    ExecuteProgram {
        program_index: u32,
        writes: Vec<(u32, u64, Vec<u8>)>,
    },
    ExecuteAuxiliary {
        program_index: u32,
        writes: Vec<(u32, u64, Vec<u8>)>,
    },
    CopyStateRow {
        dst_row: u32,
        src_row: u32,
    },
    WriteStateRow {
        row: u32,
        bytes: Vec<u8>,
    },
    WriteKvPage {
        page_id: u32,
        bytes: Vec<u8>,
    },
    /// Append `num_features` rows from `state.vision_features` on each rank after a micro-batch
    /// `ProgramKind::Vision` execution, clearing any prior stale accumulator when `reset == true`
    /// and writing the concatenated buffer back when `commit == true`.
    VisionBatchCollect {
        num_features: u32,
        reset: bool,
        commit: bool,
    },
    /// Lockstep data-plane `CollectiveTransport::broadcast` of `[byte_offset .. byte_offset + byte_len)`
    /// inside a shared UMA Metal allocation from rank 0 to all follower ranks (21-byte control frame).
    BroadcastAllocation {
        allocation_id: u32,
        byte_offset: u64,
        byte_len: u64,
    },
}

/// Borrowed encoding view of [`FollowerControlOp`] avoiding redundant payload clones on
/// large state-row / KV-page restore broadcasts.
enum FollowerControlOpRef<'a> {
    ExecuteProgram {
        program_index: u32,
        writes: &'a [(u32, u64, Vec<u8>)],
    },
    ExecuteAuxiliary {
        program_index: u32,
        writes: &'a [(u32, u64, Vec<u8>)],
    },
    CopyStateRow {
        dst_row: u32,
        src_row: u32,
    },
    WriteStateRow {
        row: u32,
        bytes: &'a [u8],
    },
    WriteKvPage {
        page_id: u32,
        bytes: &'a [u8],
    },
    VisionBatchCollect {
        num_features: u32,
        reset: bool,
        commit: bool,
    },
    BroadcastAllocation {
        allocation_id: u32,
        byte_offset: u64,
        byte_len: u64,
    },
}

fn encode_program_op(
    out: &mut Vec<u8>,
    tag: u8,
    program_index: u32,
    writes: &[(u32, u64, Vec<u8>)],
) {
    out.push(tag);
    out.extend_from_slice(&program_index.to_le_bytes());
    out.extend_from_slice(&(writes.len() as u32).to_le_bytes());
    for (alloc_id, offset, data) in writes {
        out.extend_from_slice(&alloc_id.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
}

impl FollowerControlOpRef<'_> {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match *self {
            Self::ExecuteProgram {
                program_index,
                writes,
            } => encode_program_op(&mut out, 1, program_index, writes),
            Self::ExecuteAuxiliary {
                program_index,
                writes,
            } => encode_program_op(&mut out, 2, program_index, writes),
            Self::CopyStateRow { dst_row, src_row } => {
                out.push(3);
                out.extend_from_slice(&dst_row.to_le_bytes());
                out.extend_from_slice(&src_row.to_le_bytes());
            }
            Self::WriteStateRow { row, bytes } => {
                out.push(4);
                out.extend_from_slice(&row.to_le_bytes());
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            Self::WriteKvPage { page_id, bytes } => {
                out.push(5);
                out.extend_from_slice(&page_id.to_le_bytes());
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            Self::VisionBatchCollect {
                num_features,
                reset,
                commit,
            } => {
                out.push(6);
                out.extend_from_slice(&num_features.to_le_bytes());
                out.push((u8::from(reset) << 1) | u8::from(commit));
            }
            Self::BroadcastAllocation {
                allocation_id,
                byte_offset,
                byte_len,
            } => {
                out.reserve(21);
                out.push(7);
                out.extend_from_slice(&allocation_id.to_le_bytes());
                out.extend_from_slice(&byte_offset.to_le_bytes());
                out.extend_from_slice(&byte_len.to_le_bytes());
            }
        }
        out
    }
}

impl FollowerControlOp {
    #[cfg(test)]
    fn encode(&self) -> Vec<u8> {
        match self {
            Self::ExecuteProgram {
                program_index,
                writes,
            } => FollowerControlOpRef::ExecuteProgram {
                program_index: *program_index,
                writes,
            }
            .encode(),
            Self::ExecuteAuxiliary {
                program_index,
                writes,
            } => FollowerControlOpRef::ExecuteAuxiliary {
                program_index: *program_index,
                writes,
            }
            .encode(),
            Self::CopyStateRow { dst_row, src_row } => FollowerControlOpRef::CopyStateRow {
                dst_row: *dst_row,
                src_row: *src_row,
            }
            .encode(),
            Self::WriteStateRow { row, bytes } => FollowerControlOpRef::WriteStateRow {
                row: *row,
                bytes,
            }
            .encode(),
            Self::WriteKvPage { page_id, bytes } => FollowerControlOpRef::WriteKvPage {
                page_id: *page_id,
                bytes,
            }
            .encode(),
            Self::VisionBatchCollect {
                num_features,
                reset,
                commit,
            } => FollowerControlOpRef::VisionBatchCollect {
                num_features: *num_features,
                reset: *reset,
                commit: *commit,
            }
            .encode(),
            Self::BroadcastAllocation {
                allocation_id,
                byte_offset,
                byte_len,
            } => FollowerControlOpRef::BroadcastAllocation {
                allocation_id: *allocation_id,
                byte_offset: *byte_offset,
                byte_len: *byte_len,
            }
            .encode(),
        }
    }

    fn decode(buf: &[u8]) -> Result<Self, String> {
        let mut cursor = 0usize;
        let read_u8 = |c: &mut usize| -> Result<u8, String> {
            let b = *buf
                .get(*c)
                .ok_or_else(|| "truncated follower control tag".to_string())?;
            *c += 1;
            Ok(b)
        };
        let read_u32 = |c: &mut usize| -> Result<u32, String> {
            let end = c
                .checked_add(4)
                .ok_or_else(|| "follower control offset overflow".to_string())?;
            let slice = buf
                .get(*c..end)
                .ok_or_else(|| "truncated follower control u32".to_string())?;
            *c = end;
            Ok(u32::from_le_bytes(slice.try_into().unwrap()))
        };
        let read_u64 = |c: &mut usize| -> Result<u64, String> {
            let end = c
                .checked_add(8)
                .ok_or_else(|| "follower control offset overflow".to_string())?;
            let slice = buf
                .get(*c..end)
                .ok_or_else(|| "truncated follower control u64".to_string())?;
            *c = end;
            Ok(u64::from_le_bytes(slice.try_into().unwrap()))
        };
        let read_bytes = |c: &mut usize| -> Result<Vec<u8>, String> {
            let len = read_u32(c)? as usize;
            let end = c
                .checked_add(len)
                .ok_or_else(|| "follower control slice overflow".to_string())?;
            let slice = buf
                .get(*c..end)
                .ok_or_else(|| "truncated follower control payload".to_string())?;
            *c = end;
            Ok(slice.to_vec())
        };
        let read_writes = |c: &mut usize| -> Result<Vec<(u32, u64, Vec<u8>)>, String> {
            let count = read_u32(c)? as usize;
            let mut writes = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                let alloc_id = read_u32(c)?;
                let offset = read_u64(c)?;
                let data = read_bytes(c)?;
                writes.push((alloc_id, offset, data));
            }
            Ok(writes)
        };

        let tag = read_u8(&mut cursor)?;
        let op = match tag {
            1 => {
                let program_index = read_u32(&mut cursor)?;
                let writes = read_writes(&mut cursor)?;
                Self::ExecuteProgram {
                    program_index,
                    writes,
                }
            }
            2 => {
                let program_index = read_u32(&mut cursor)?;
                let writes = read_writes(&mut cursor)?;
                Self::ExecuteAuxiliary {
                    program_index,
                    writes,
                }
            }
            3 => {
                let dst_row = read_u32(&mut cursor)?;
                let src_row = read_u32(&mut cursor)?;
                Self::CopyStateRow { dst_row, src_row }
            }
            4 => {
                let row = read_u32(&mut cursor)?;
                let bytes = read_bytes(&mut cursor)?;
                Self::WriteStateRow { row, bytes }
            }
            5 => {
                let page_id = read_u32(&mut cursor)?;
                let bytes = read_bytes(&mut cursor)?;
                Self::WriteKvPage { page_id, bytes }
            }
            6 => {
                let num_features = read_u32(&mut cursor)?;
                let flags = read_u8(&mut cursor)?;
                if flags > 3 {
                    return Err(format!("invalid VisionBatchCollect flags {flags}"));
                }
                Self::VisionBatchCollect {
                    num_features,
                    reset: (flags & 0b10) != 0,
                    commit: (flags & 0b01) != 0,
                }
            }
            7 => {
                let allocation_id = read_u32(&mut cursor)?;
                let byte_offset = read_u64(&mut cursor)?;
                let byte_len = read_u64(&mut cursor)?;
                Self::BroadcastAllocation {
                    allocation_id,
                    byte_offset,
                    byte_len,
                }
            }
            other => {
                return Err(format!("unknown follower control op tag {other}"));
            }
        };
        if cursor != buf.len() {
            return Err(format!(
                "trailing {} bytes in follower control op",
                buf.len() - cursor
            ));
        }
        Ok(op)
    }
}

enum BroadcastError {
    /// A peer rank initiated a graceful shutdown (`SIGINT`/`SIGTERM`), not a fault.
    PeerShutDown,
    /// Transport, protocol, capacity, or peer crash error requiring permanent poison.
    Fault(String),
}

fn broadcast_follower_op(
    coordinator: &dyn RankCoordinator,
    op: FollowerControlOpRef<'_>,
) -> Result<(), BroadcastError> {
    if coordinator.world_size() <= 1 {
        return Ok(());
    }
    let encoded = op.encode();
    coordinator.broadcast_control(&encoded).map_err(|e| match e {
        LatticeError::ShutDown => BroadcastError::PeerShutDown,
        other => BroadcastError::Fault(format!("follower control broadcast failed: {other}")),
    })
}

fn broadcast_uma_allocations(
    coordinator: &dyn RankCoordinator,
    executor: &mut ProgramExecutor,
    spans: &[(u32, u64, usize)],
) -> Result<(), BroadcastError> {
    if coordinator.world_size() <= 1 || spans.is_empty() {
        return Ok(());
    }
    for &(allocation_id, byte_offset, byte_len) in spans {
        broadcast_follower_op(
            coordinator,
            FollowerControlOpRef::BroadcastAllocation {
                allocation_id,
                byte_offset,
                byte_len: byte_len as u64,
            },
        )?;
        let offset = usize::try_from(byte_offset).map_err(|_| {
            BroadcastError::Fault(format!(
                "broadcast allocation byte_offset {byte_offset} overflow"
            ))
        })?;
        executor
            .broadcast_allocation_slice(allocation_id, offset, byte_len)
            .map_err(|e| {
                BroadcastError::Fault(format!("rank 0 broadcast_allocation_slice failed: {e}"))
            })?;
    }
    Ok(())
}

fn broadcast_staged_program(
    coordinator: &dyn RankCoordinator,
    executor: &ProgramExecutor,
    auxiliary: bool,
    program_index: usize,
) -> Result<(), BroadcastError> {
    if coordinator.world_size() <= 1 {
        return Ok(());
    }
    let writes = executor
        .snapshot_pending_writes()
        .map_err(|e| BroadcastError::Fault(format!("staged write snapshot failed: {e}")))?;
    let op = if auxiliary {
        FollowerControlOpRef::ExecuteAuxiliary {
            program_index: program_index as u32,
            writes: &writes,
        }
    } else {
        FollowerControlOpRef::ExecuteProgram {
            program_index: program_index as u32,
            writes: &writes,
        }
    };
    broadcast_follower_op(coordinator, op)
}

fn record_broadcast_error(
    err: BroadcastError,
    executor: &ProgramExecutor,
    shutting_down: &mut bool,
    peer_shut_down: &mut bool,
) {
    match err {
        BroadcastError::PeerShutDown => {
            *shutting_down = true;
            *peer_shut_down = true;
        }
        BroadcastError::Fault(msg) => {
            executor.inject_fault(msg);
        }
    }
}

fn run_follower_loop(
    mut executor: ProgramExecutor,
    coordinator: Arc<dyn RankCoordinator>,
    metrics: Arc<ForgeMetrics>,
    gpu_timeout_ms: u64,
) {
    let mut follower_vision_features: Vec<u8> = Vec::new();
    loop {
        if executor.is_poisoned() {
            break;
        }
        let payload = match coordinator.recv_control() {
            Ok(Some(bytes)) => bytes,
            Ok(None) => break,
            Err(e) => {
                let msg = format!("follower control channel failed: {e}");
                executor.inject_fault(msg.clone());
                coordinator.poison(&msg);
                break;
            }
        };

        let op = match FollowerControlOp::decode(&payload) {
            Ok(op) => op,
            Err(e) => {
                let msg = format!("follower control decode failed: {e}");
                executor.inject_fault(msg.clone());
                coordinator.poison(&msg);
                break;
            }
        };

        let exec_res: Result<(), String> = match op {
            FollowerControlOp::ExecuteProgram {
                program_index,
                writes,
            } => (|| {
                for (alloc_id, offset, data) in writes {
                    executor
                        .stage_input_write(alloc_id, offset, &data)
                        .map_err(|e| format!("follower stage_input_write failed: {e}"))?;
                }
                let pipe_ctx = PipeliningContext {
                    cost_unknown_or_stale: true,
                    ..Default::default()
                };
                executor
                    .submit(program_index as usize, pipe_ctx)
                    .map_err(|e| format!("follower submit failed: {e}"))?;
                let mut logged_stall = false;
                let frame = loop {
                    match executor.wait_next_completion(gpu_timeout_ms) {
                        Ok(Some(frame)) => break frame,
                        Ok(None) => {
                            return Err("follower wait_next_completion returned None".to_string());
                        }
                        Err(ForgeError::GpuFenceTimeout { fence, timeout_ms }) => {
                            if !logged_stall {
                                logged_stall = true;
                                tracing::warn!(
                                    fence,
                                    timeout_ms,
                                    "follower GPU fence wait timed out without Metal error; continuing to wait"
                                );
                            }
                        }
                        Err(e) => return Err(format!("follower wait_next_completion failed: {e}")),
                    }
                };
                let vote = RankConsensus {
                    sequence: frame.fence,
                    status_code: 0,
                    completion_digest: compute_completion_digest(frame.fence, &frame.records),
                };
                match coordinator.exchange_consensus(vote) {
                    Ok(_) => Ok(()),
                    Err(LatticeError::ShutDown) => Ok(()),
                    Err(e) => Err(format!("follower rank consensus failed: {e}")),
                }
            })(),
            FollowerControlOp::ExecuteAuxiliary {
                program_index,
                writes,
            } => (|| {
                for (alloc_id, offset, data) in writes {
                    executor
                        .stage_input_write(alloc_id, offset, &data)
                        .map_err(|e| format!("follower aux stage_input_write failed: {e}"))?;
                }
                executor
                    .execute_auxiliary_program(program_index as usize, gpu_timeout_ms)
                    .map_err(|e| format!("follower auxiliary execution failed: {e}"))?;
                Ok(())
            })(),
            FollowerControlOp::CopyStateRow { dst_row, src_row } => executor
                .model_mut()
                .copy_state_row(dst_row, src_row)
                .map_err(|e| format!("follower copy_state_row failed: {e}")),
            FollowerControlOp::WriteStateRow { row, bytes } => executor
                .model_mut()
                .write_state_row_bytes(row, &bytes)
                .map_err(|e| format!("follower write_state_row_bytes failed: {e}")),
            FollowerControlOp::WriteKvPage { page_id, bytes } => executor
                .model_mut()
                .write_kv_page_bytes(page_id, &bytes)
                .map_err(|e| format!("follower write_kv_page_bytes failed: {e}")),
            FollowerControlOp::VisionBatchCollect {
                num_features,
                reset,
                commit,
            } => (|| {
                if reset {
                    follower_vision_features.clear();
                }
                if let Err(e) = executor
                    .model()
                    .read_vision_features_prefix(num_features as usize, &mut follower_vision_features)
                {
                    follower_vision_features.clear();
                    return Err(format!("follower read_vision_features_prefix failed: {e}"));
                }
                if commit {
                    let res = executor
                        .model_mut()
                        .write_vision_features_prefix(&follower_vision_features)
                        .map_err(|e| format!("follower write_vision_features_prefix failed: {e}"));
                    follower_vision_features.clear();
                    res?;
                }
                Ok(())
            })(),
            FollowerControlOp::BroadcastAllocation {
                allocation_id,
                byte_offset,
                byte_len,
            } => (|| {
                let offset = usize::try_from(byte_offset).map_err(|_| {
                    format!("follower broadcast byte_offset {byte_offset} overflow")
                })?;
                let len = usize::try_from(byte_len)
                    .map_err(|_| format!("follower broadcast byte_len {byte_len} overflow"))?;
                executor
                    .broadcast_allocation_slice(allocation_id, offset, len)
                    .map_err(|e| format!("follower broadcast_allocation_slice failed: {e}"))
            })(),
        };

        if let Err(msg) = exec_res {
            follower_vision_features.clear();
            executor.inject_fault(msg.clone());
            coordinator.poison(&msg);
            break;
        }
        metrics.update_lattice_from_executor(&executor);
    }

    coordinator.shutdown();
    let _ = executor.shutdown_drain(Duration::from_secs(5));
}

#[allow(clippy::too_many_arguments)]
fn run_worker_loop(
    mut executor: ProgramExecutor,
    mut scheduler: UsefulWorkScheduler,
    coordinator: Arc<dyn RankCoordinator>,
    cmd_rx: mpsc::Receiver<WorkerCommand>,
    tokenizer: Arc<NativeTokenizer>,
    info: Arc<ModelInfo>,
    metrics: Arc<ForgeMetrics>,
    tracked_ingress: Arc<AtomicU64>,
    gpu_stall_reason: Arc<Mutex<Option<String>>>,
    gpu_timeout_ms: u64,
) {
    let start_instant = Instant::now();
    let is_distributed = coordinator.world_size() > 1;
    let max_submit_inflight = if is_distributed { 1 } else { 2 };
    let mut poison_broadcasted = false;
    let mut peer_shut_down = false;
    let mut streams: HashMap<u64, ActiveStreamState> = HashMap::new();
    let mut diffusion_queue: VecDeque<PendingDiffusionRequest> = VecDeque::new();
    let mut active_diffusion: Option<ActiveDiffusionJob> = None;
    let mut cancelled_diffusion: HashSet<u64> = HashSet::new();
    let mut staging_scratch: Vec<u8> = Vec::with_capacity(64 * 1024);
    let default_grammar_mask: Vec<u8> = vec![0xFFu8; tokenizer.vocab_size().div_ceil(32) * 4];
    // Track which `(alloc_id, byte_offset)` grammar-mask buffers are already filled with all-0xFF
    // so unconstrained decode/prefill steps skip redundant 16–32 KiB CPU memcpy + GPU blit copies!
    let mut grammar_mask_is_default: Vec<(u32, u64, bool)> = Vec::with_capacity(4);
    // High-water written page counts per lane for each `(alloc_id, byte_offset)` PageTable
    // binding (initialized to 0 since GPU allocations start zeroed). Steady-state decode stages
    // only `used_pages * 4` bytes per active lane while shorter/reassigned plans zero stale tails
    // and previously populated inactive rows.
    let mut page_table_written_pages: HashMap<(u32, u64), Vec<usize>> = HashMap::new();
    // At most one overlapped background SSD embedding prefetch thread for Chunk `c + 1` while
    // GPU executes Chunk `c`. Joined cleanly before the next `upload_plan_inputs`, on poison,
    // on shutdown, and on Drop (including unwind).
    let mut inflight_embed_prefetch = InflightEmbedPrefetch::default();
    let mut deferred_cmds: VecDeque<WorkerCommand> = VecDeque::new();
    let mut gpu_stall: Option<(u64, Instant)> = None;
    let mut shutting_down = false;
    let mut shutdown_timeout = Duration::from_secs(5);

    loop {
        let now_ns = start_instant.elapsed().as_nanos() as u64;

        // 1. Drain incoming commands (block briefly only when idle).
        let is_idle = scheduler.total_tracked_requests() == 0
            && executor.inflight_count() == 0
            && diffusion_queue.is_empty()
            && active_diffusion.is_none()
            && deferred_cmds.is_empty();
        let first_cmd = if !deferred_cmds.is_empty() {
            deferred_cmds.pop_front()
        } else if is_idle && !shutting_down {
            match cmd_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(c) => Some(c),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    shutting_down = true;
                    None
                }
            }
        } else {
            match cmd_rx.try_recv() {
                Ok(c) => Some(c),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    shutting_down = true;
                    None
                }
            }
        };

        let mut cmds = Vec::new();
        if let Some(c) = first_cmd {
            cmds.push(c);
        }
        while let Some(c) = deferred_cmds.pop_front() {
            cmds.push(c);
        }
        while let Ok(c) = cmd_rx.try_recv() {
            cmds.push(c);
        }

        for cmd in cmds {
            match cmd {
                WorkerCommand::Submit {
                    request_id,
                    req,
                    tx,
                } => {
                    if executor.is_poisoned() {
                        let _ = tx.send(StreamEvent::Error {
                            message: executor
                                .poison_state()
                                .reason()
                                .unwrap_or_else(|| "executor poisoned".to_string()),
                            poisoned: true,
                        });
                        metrics
                            .requests_failed_total
                            .fetch_add(1, Ordering::Relaxed);
                        tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }
                    let prompt_len = req.prompt_tokens.len();
                    let constrained = req.grammar.is_some();
                    let has_host_stops = req.stops.has_stops();
                    let parser = StreamingOutputParser::from_contract(
                        info.frontend_contract.as_ref(),
                        req.verbatim,
                        req.stops,
                        req.initial_start,
                        Some(&tokenizer),
                    )
                    .with_thinking_token_budget(req.thinking_token_budget)
                    .with_tool_parsing_disabled(req.disable_tool_parsing)
                    .with_registered_tool_names(req.registered_tool_names)
                    .with_active_recipient(req.initial_recipient);
                    let sched_req = SchedulerRequest {
                        id: request_id,
                        prompt_tokens: req.prompt_tokens,
                        message_cuts: req.message_cuts,
                        max_output_tokens: req.max_output_tokens,
                        seed: req.seed,
                        sampling: Some(req.sampling),
                        core_parameters: req.core_parameters,
                        cache_salt: req.cache_salt,
                        skip_prefix_cache_write: req.skip_prefix_cache_write,
                        constrained,
                        has_host_stops,
                        arrival_ns: now_ns,
                    };
                    if let Err(e) = scheduler.enqueue_request(sched_req) {
                        let _ = tx.send(StreamEvent::Error {
                            message: e.to_string(),
                            poisoned: false,
                        });
                        metrics
                            .requests_failed_total
                            .fetch_add(1, Ordering::Relaxed);
                        tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }
                    metrics
                        .tokens_prompt_total
                        .fetch_add(prompt_len as u64, Ordering::Relaxed);
                    metrics.hist_prompt_tokens.observe(prompt_len as f64);
                    let vision_encoded = req.image_tensor_bytes.is_none();
                    streams.insert(
                        request_id,
                        ActiveStreamState {
                            parser,
                            grammar: req.grammar,
                            sampling: req.sampling,
                            image_tensor_bytes: req.image_tensor_bytes,
                            vision_grid_thw: req.vision_grid_thw,
                            vision_encoded,
                            tx,
                            prompt_tokens: prompt_len,
                            cached_prompt_tokens: 0,
                            completion_tokens: 0,
                            submitted_at: Instant::now(),
                            first_token_at: None,
                            last_token_at: None,
                            finished: false,
                        },
                    );
                }
                WorkerCommand::SubmitDiffusion {
                    request_id,
                    req,
                    tx,
                } => {
                    if executor.is_poisoned() {
                        let _ = tx.send(DiffusionWorkerEvent::Error {
                            message: executor
                                .poison_state()
                                .reason()
                                .unwrap_or_else(|| "executor poisoned".to_string()),
                            poisoned: true,
                        });
                        metrics
                            .requests_failed_total
                            .fetch_add(1, Ordering::Relaxed);
                        tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }
                    diffusion_queue.push_back(PendingDiffusionRequest {
                        request_id,
                        req,
                        tx,
                    });
                }
                WorkerCommand::Cancel { request_id } => {
                    // M3: `tracked_ingress` is decremented via `scheduler.take_released_count()`
                    // once the slot is actually released (never prematurely while in-flight!).
                    scheduler.cancel_request(request_id);
                    streams.remove(&request_id);
                    let before = diffusion_queue.len();
                    diffusion_queue.retain(|p| p.request_id != request_id);
                    let removed = (before - diffusion_queue.len()) as u64;
                    if removed > 0 {
                        tracked_ingress.fetch_sub(removed, Ordering::AcqRel);
                    } else if active_diffusion
                        .as_ref()
                        .is_some_and(|job| job.request_id == request_id)
                    {
                        cancelled_diffusion.insert(request_id);
                    }
                }
                WorkerCommand::InjectFault { reason } => {
                    executor.inject_fault(reason);
                }
                WorkerCommand::Shutdown { timeout } => {
                    shutting_down = true;
                    shutdown_timeout = timeout;
                }
            }
        }

        // 2. If permanently poisoned, fail every active stream cleanly and wait for shutdown.
        if executor.is_poisoned() {
            if gpu_stall.take().is_some() {
                *gpu_stall_reason.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            inflight_embed_prefetch.join_if_active();
            let reason = executor
                .poison_state()
                .reason()
                .unwrap_or_else(|| "executor poisoned".to_string());
            if is_distributed && !poison_broadcasted {
                poison_broadcasted = true;
                coordinator.poison(&reason);
            }
            for (req_id, st) in streams.drain() {
                let _ = st.tx.send(StreamEvent::Error {
                    message: reason.clone(),
                    poisoned: true,
                });
                scheduler.cancel_request(req_id);
                metrics
                    .requests_failed_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            if let Some(job) = active_diffusion.take() {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: reason.clone(),
                    poisoned: true,
                });
                metrics
                    .requests_failed_total
                    .fetch_add(1, Ordering::Relaxed);
                tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            }
            while let Some(pending) = diffusion_queue.pop_front() {
                let _ = pending.tx.send(DiffusionWorkerEvent::Error {
                    message: reason.clone(),
                    poisoned: true,
                });
                metrics
                    .requests_failed_total
                    .fetch_add(1, Ordering::Relaxed);
                tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            }
            let released = scheduler.take_released_count();
            if released > 0 {
                tracked_ingress.fetch_sub(released, Ordering::AcqRel);
            }
            metrics.update_scheduler_snapshot(scheduler.metrics_snapshot());
            if shutting_down {
                break;
            }
            thread::sleep(Duration::from_millis(5));
            continue;
        }

        // 2b. If a peer rank gracefully shut down, cancel active streams cleanly (non-poisoned)
        //     and exit once GPU drains.
        if peer_shut_down {
            inflight_embed_prefetch.join_if_active();
            for (req_id, st) in streams.drain() {
                let _ = st.tx.send(StreamEvent::Error {
                    message: "peer rank shut down cleanly".to_string(),
                    poisoned: false,
                });
                scheduler.cancel_request(req_id);
                metrics
                    .requests_failed_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            if let Some(job) = active_diffusion.take() {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: "peer rank shut down cleanly".to_string(),
                    poisoned: false,
                });
                metrics
                    .requests_failed_total
                    .fetch_add(1, Ordering::Relaxed);
                tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            }
            while let Some(pending) = diffusion_queue.pop_front() {
                let _ = pending.tx.send(DiffusionWorkerEvent::Error {
                    message: "peer rank shut down cleanly".to_string(),
                    poisoned: false,
                });
                metrics
                    .requests_failed_total
                    .fetch_add(1, Ordering::Relaxed);
                tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            }
            let released = scheduler.take_released_count();
            if released > 0 {
                tracked_ingress.fetch_sub(released, Ordering::AcqRel);
            }
            metrics.update_scheduler_snapshot(scheduler.metrics_snapshot());
            if executor.inflight_count() == 0 {
                break;
            }
        }

        // 3. Advance scheduler, write fetched NVMe checkpoints into UMA buffers BEFORE publishing
        //    to `prefix_tree` and admitting waiters (C7), then grow decode pages.
        if let Err(e) = scheduler.advance_to(now_ns) {
            executor.inject_fault(format!("scheduler advance failed: {e}"));
            continue;
        }
        let pending_restores = scheduler.drain_pending_temper_restores();
        if !pending_restores.is_empty() {
            for restore in pending_restores {
                let mut write_ok;
                if restore.pages.is_empty() {
                    // Zero-copy compacted-ancestor split: KV pages are already resident on the
                    // live heir, so skip all KV page-plane writes and materialize ONLY the
                    // restored continuation row into `ContinuationPool` at `SnapshotId`.
                    write_ok = restore.payload.pages.is_empty();
                    if write_ok {
                        match restore.payload.row.as_ref() {
                            Some(row_bytes) => {
                                if executor
                                    .model_mut()
                                    .write_state_row_bytes(restore.snapshot.0, row_bytes)
                                    .is_err()
                                {
                                    write_ok = false;
                                } else if let Err(e) = broadcast_follower_op(
                                    coordinator.as_ref(),
                                    FollowerControlOpRef::WriteStateRow {
                                        row: restore.snapshot.0,
                                        bytes: row_bytes,
                                    },
                                ) {
                                    record_broadcast_error(
                                        e,
                                        &executor,
                                        &mut shutting_down,
                                        &mut peer_shut_down,
                                    );
                                    write_ok = false;
                                }
                            }
                            None => write_ok = false,
                        }
                    }
                } else {
                    write_ok = restore.pages.len() == restore.payload.pages.len();
                    if write_ok {
                        for (pid, pbytes) in restore.pages.iter().zip(restore.payload.pages.iter())
                        {
                            if executor.model_mut().write_kv_page_bytes(pid.0, pbytes).is_err() {
                                write_ok = false;
                                break;
                            }
                            if let Err(e) = broadcast_follower_op(
                                coordinator.as_ref(),
                                FollowerControlOpRef::WriteKvPage {
                                    page_id: pid.0,
                                    bytes: pbytes,
                                },
                            ) {
                                record_broadcast_error(
                                    e,
                                    &executor,
                                    &mut shutting_down,
                                    &mut peer_shut_down,
                                );
                                write_ok = false;
                                break;
                            }
                        }
                    }
                    if write_ok {
                        if let Some(ref row_bytes) = restore.payload.row {
                            if executor
                                .model_mut()
                                .write_state_row_bytes(restore.snapshot.0, row_bytes)
                                .is_err()
                            {
                                write_ok = false;
                            } else if let Err(e) = broadcast_follower_op(
                                coordinator.as_ref(),
                                FollowerControlOpRef::WriteStateRow {
                                    row: restore.snapshot.0,
                                    bytes: row_bytes,
                                },
                            ) {
                                record_broadcast_error(
                                    e,
                                    &executor,
                                    &mut shutting_down,
                                    &mut peer_shut_down,
                                );
                                write_ok = false;
                            }
                        }
                    }
                }
                let _ = scheduler.finish_temper_restore(restore, write_ok);
            }
            if let Err(e) = scheduler.try_admit_waiting() {
                executor.inject_fault(format!("scheduler admit after restore failed: {e}"));
                continue;
            }
        }
        let _ = scheduler.ensure_decode_page_growth();

        // 3b. Execute any pending UMA prefix state-row restores cleanly once GPU pipeline is idle.
        let mut waiting_for_uma_restore = false;
        if scheduler.has_pending_uma_restores() {
            if executor.inflight_count() == 0 {
                let mut restore_failed = false;
                for (slot, snap) in scheduler.take_pending_uma_restores() {
                    if let Err(e) = executor.model_mut().copy_state_row(slot as u32, snap.0) {
                        executor.inject_fault(format!("UMA prefix restore failed: {e}"));
                        restore_failed = true;
                        break;
                    }
                    if let Err(e) = broadcast_follower_op(
                        coordinator.as_ref(),
                        FollowerControlOpRef::CopyStateRow {
                            dst_row: slot as u32,
                            src_row: snap.0,
                        },
                    ) {
                        record_broadcast_error(
                            e,
                            &executor,
                            &mut shutting_down,
                            &mut peer_shut_down,
                        );
                        restore_failed = true;
                        break;
                    }
                }
                if restore_failed {
                    continue;
                }
            } else {
                waiting_for_uma_restore = true;
            }
        }

        // 3c. Advance one stage/step of any active or queued diffusion request when the GPU
        //     pipeline is idle (1 denoise step = 1 execution round: watchdog-safe, instant
        //     between-step cancellation, and AR decode interleaving on omni cores).
        if !waiting_for_uma_restore
            && !peer_shut_down
            && !executor.is_poisoned()
            && executor.inflight_count() == 0
        {
            if active_diffusion.is_none() {
                if let Some(pending) = diffusion_queue.pop_front() {
                    if cancelled_diffusion.remove(&pending.request_id) || pending.tx.is_closed() {
                        tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                    } else {
                        active_diffusion = Some(ActiveDiffusionJob::new(pending));
                    }
                }
            }
            if let Some(mut job) = active_diffusion.take() {
                let cancelled =
                    cancelled_diffusion.remove(&job.request_id) || job.tx.is_closed();
                if cancelled {
                    tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                } else {
                    match step_active_diffusion_job(
                        &mut executor,
                        &info,
                        &mut job,
                        &mut staging_scratch,
                        gpu_timeout_ms,
                    ) {
                        DiffusionStepOutcome::Continue => {
                            active_diffusion = Some(job);
                        }
                        DiffusionStepOutcome::Completed => {
                            metrics
                                .requests_completed_total
                                .fetch_add(1, Ordering::Relaxed);
                            tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                        }
                        DiffusionStepOutcome::Failed => {
                            metrics
                                .requests_failed_total
                                .fetch_add(1, Ordering::Relaxed);
                            tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                }
            }
        }

        // 4. Plan & submit next GPU step(s) while pipeline slots are open (up to 2-frame overlap).
        if !waiting_for_uma_restore && !peer_shut_down && (!shutting_down || scheduler.active_count() > 0) {
            while executor.inflight_count() < max_submit_inflight
                && !executor.is_poisoned()
                && !peer_shut_down
            {
                if executor.inflight_count() > 0 {
                    // Proactively ensure KV pages cover the 2nd pipelined frame before staging!
                    let _ = scheduler.ensure_decode_page_growth();
                }
                let Some(plan) = scheduler.plan() else {
                    break;
                };
                let host_staged_decode = plan_binds_host_decode_tokens(&plan, executor.model());
                if host_staged_decode && executor.inflight_count() > 0 {
                    // A decode/speculative program whose host inputs depend on the in-flight frame's
                    // GPU output must wait for that frame to complete before staging the next step.
                    break;
                }
                // Join any overlapped Chunk `c + 1` SSD embedding prefetch BEFORE Phase 1 of
                // `upload_plan_inputs` probes `RowCache`, guaranteeing zero duplicate NVMe reads.
                // Only join when this plan runs the prefetched request (or the handle already
                // finished); Decode / other-request steps proceed without stalling on background I/O.
                inflight_embed_prefetch.join_if_needed_for_plan(&plan);
                let embed_upload_mode = if !is_distributed {
                    EmbedUploadMode::DirectUma
                } else if executor.collective_transport().is_some() {
                    EmbedUploadMode::BroadcastRdma
                } else {
                    EmbedUploadMode::Staged
                };
                // Auxiliary `ProgramKind::Vision` execution: for any multimodal lane entering its
                // first Prefill / TerminalPrefill / ScoredPrefill / Mixed step, partition its
                // images into greedy micro-batches fitting the declared ViT buffer capacity and
                // run the tightest Vision bucket per micro-batch on an empty GPU window before
                // staging text. Single-batch lanes take the zero-copy path; multi-batch lanes
                // stitch `state.vision_features` on UMA (with 6-byte lockstep control on TP > 1).
                if executor.model().has_vision_program() {
                    let pending_vision_lanes = pending_vision_lanes_for_plan(&plan, &streams);
                    if !pending_vision_lanes.is_empty() {
                        if executor.inflight_count() > 0 {
                            // Drain outstanding GPU frames before invoking auxiliary Vision.
                            break;
                        }
                        let mut vision_failed = false;
                        for lane in pending_vision_lanes {
                            let t0 = Instant::now();
                            let Some(largest_vis_idx) = executor.model().vision_program_index() else {
                                executor.inject_fault(
                                    "no ProgramKind::Vision program available for multimodal lane"
                                        .to_string(),
                                );
                                vision_failed = true;
                                break;
                            };
                            let (img_bytes, grid_opt) = match streams.get(&lane.request_id) {
                                Some(st) => (
                                    st.image_tensor_bytes.as_deref().unwrap_or(&[]),
                                    st.vision_grid_thw.as_deref(),
                                ),
                                None => (&[][..], None),
                            };
                            let batches = match build_lane_vision_batches(
                                executor.model(),
                                largest_vis_idx,
                                &info.vision_capacity,
                                img_bytes.len(),
                                grid_opt,
                            ) {
                                Ok(b) => b,
                                Err(e) => {
                                    executor.inject_fault(format!("vision batching failed: {e}"));
                                    vision_failed = true;
                                    break;
                                }
                            };
                            let multi_batch = batches.len() > 1;
                            let mut assembled_features: Vec<u8> = if multi_batch {
                                let Some((_, feature_slots, row_bytes)) =
                                    executor.model().vision_features_layout()
                                else {
                                    executor.inject_fault(
                                        "multi-batch vision requires declared state.vision_features allocation"
                                            .to_string(),
                                    );
                                    vision_failed = true;
                                    break;
                                };
                                let total_feats: usize =
                                    batches.iter().map(|b| b.feature_count).sum();
                                if total_feats > feature_slots {
                                    executor.inject_fault(format!(
                                        "multi-batch vision total features ({total_feats}) exceed feature_slots ({feature_slots})"
                                    ));
                                    vision_failed = true;
                                    break;
                                }
                                Vec::with_capacity(total_feats.saturating_mul(row_bytes))
                            } else {
                                Vec::new()
                            };

                            let mut total_vis_gpu_ns: u64 = 0;
                            let num_batches = batches.len();
                            for (b_idx, batch) in batches.iter().enumerate() {
                                let batch_patches = (batch.patch_count > 0)
                                    .then_some(batch.patch_count as u64);
                                let Some(vision_prog_idx) = executor
                                    .model()
                                    .vision_program_index_for_patches(batch_patches)
                                else {
                                    executor.inject_fault(
                                        "no ProgramKind::Vision program available for vision micro-batch"
                                            .to_string(),
                                    );
                                    vision_failed = true;
                                    break;
                                };
                                // R1-SF2 / R2-SF1: fail closed if the selected tightest vision
                                // bucket declares smaller `ImageTensor` bytes or `VisionGridThw`
                                // slots than this micro-batch requires.
                                let chosen_name =
                                    &executor.model().programs()[vision_prog_idx].contract.name;
                                if let Err(msg) = validate_vision_batch_for_program_caps(
                                    chosen_name,
                                    batch,
                                    declared_program_image_tensor_bytes(
                                        executor.model(),
                                        vision_prog_idx,
                                    ),
                                    declared_program_vision_grid_slots(
                                        executor.model(),
                                        vision_prog_idx,
                                    ),
                                ) {
                                    executor.inject_fault(msg);
                                    vision_failed = true;
                                    break;
                                }
                                let vision_plan =
                                    build_vision_lane_plan(vision_prog_idx, &plan, lane.clone());
                                let vision_override = multi_batch.then(|| VisionBatchOverride {
                                    image_bytes: &img_bytes[batch.byte_start..batch.byte_end],
                                    grid_thw: grid_opt
                                        .map(|g| &g[batch.grid_start..batch.grid_end])
                                        .unwrap_or(&[]),
                                });
                                let vision_upload = match upload_plan_inputs_with_vision_override(
                                    &mut executor,
                                    vision_prog_idx,
                                    &vision_plan,
                                    &scheduler,
                                    &streams,
                                    &tokenizer,
                                    &default_grammar_mask,
                                    &mut grammar_mask_is_default,
                                    &mut page_table_written_pages,
                                    &mut staging_scratch,
                                    None,
                                    None,
                                    vision_override,
                                    false,
                                    embed_upload_mode,
                                ) {
                                    Ok(u) => u,
                                    Err(e) => {
                                        executor.inject_fault(format!("vision input upload failed: {e}"));
                                        vision_failed = true;
                                        break;
                                    }
                                };
                                if let Err(e) = broadcast_uma_allocations(
                                    coordinator.as_ref(),
                                    &mut executor,
                                    &vision_upload.broadcast_allocations,
                                ) {
                                    record_broadcast_error(
                                        e,
                                        &executor,
                                        &mut shutting_down,
                                        &mut peer_shut_down,
                                    );
                                    vision_failed = true;
                                    break;
                                }
                                if let Err(e) = broadcast_staged_program(
                                    coordinator.as_ref(),
                                    &executor,
                                    true,
                                    vision_prog_idx,
                                ) {
                                    record_broadcast_error(
                                        e,
                                        &executor,
                                        &mut shutting_down,
                                        &mut peer_shut_down,
                                    );
                                    vision_failed = true;
                                    break;
                                }
                                let vis_gpu_ns = match executor
                                    .execute_auxiliary_program(vision_prog_idx, gpu_timeout_ms)
                                {
                                    Ok(ns) => ns,
                                    Err(e) => {
                                        executor.inject_fault(format!("vision execution failed: {e}"));
                                        vision_failed = true;
                                        break;
                                    }
                                };
                                total_vis_gpu_ns = total_vis_gpu_ns.saturating_add(vis_gpu_ns);
                                if multi_batch {
                                    let is_last = b_idx + 1 == num_batches;
                                    if let Err(e) = executor
                                        .model()
                                        .read_vision_features_prefix(
                                            batch.feature_count,
                                            &mut assembled_features,
                                        )
                                    {
                                        executor.inject_fault(format!(
                                            "vision micro-batch feature readback failed: {e}"
                                        ));
                                        vision_failed = true;
                                        break;
                                    }
                                    if is_last {
                                        if let Err(e) = executor
                                            .model_mut()
                                            .write_vision_features_prefix(&assembled_features)
                                        {
                                            executor.inject_fault(format!(
                                                "vision micro-batch feature commit failed: {e}"
                                            ));
                                            vision_failed = true;
                                            break;
                                        }
                                    }
                                    if let Err(e) = broadcast_follower_op(
                                        coordinator.as_ref(),
                                        FollowerControlOpRef::VisionBatchCollect {
                                            num_features: batch.feature_count as u32,
                                            reset: b_idx == 0,
                                            commit: is_last,
                                        },
                                    ) {
                                        record_broadcast_error(
                                            e,
                                            &executor,
                                            &mut shutting_down,
                                            &mut peer_shut_down,
                                        );
                                        vision_failed = true;
                                        break;
                                    }
                                }
                            }
                            if vision_failed {
                                break;
                            }
                            if let Some(st) = streams.get_mut(&lane.request_id) {
                                st.vision_encoded = true;
                                st.image_tensor_bytes = None;
                                st.vision_grid_thw = None;
                            }
                            executor.add_pending_auxiliary_timing(
                                total_vis_gpu_ns,
                                t0.elapsed().as_nanos() as u64,
                            );
                        }
                        if vision_failed {
                            break;
                        }
                    }
                }
                // Upload per-lane input bindings & optional grammar allowlist mask before dispatch
                // using zero-copy borrowed lane views and a single reusable staging scratch buffer.
                // For split-speculative pairs (`<name>__draft` + `<name>`), run Phase 1 GPU draft,
                // read `[batch_capacity, draft_k]` i32 drafted token IDs from UMA, gather Phase 1.5
                // host SSD embeddings for all `K + 1` tokens in parallel, and attach combined timing
                // to the Phase 2 verification submission.
                let (deferred_pipelined_embed, broadcast_allocations, fused_mailbox) = if let Some(draft_prog_idx) =
                    executor.model().speculative_draft_program(plan.program_index)
                {
                    let t0 = Instant::now();
                    let (draft_alloc_id, draft_byte_offset, draft_batch_cap, draft_k) = {
                        let verify_contract =
                            &executor.model().programs()[plan.program_index].contract;
                        let draft_contract = &executor.model().programs()[draft_prog_idx].contract;
                        let dk = match resolve_speculative_verify_draft_k(verify_contract) {
                            Ok(k) => k,
                            Err(e) => {
                                executor.inject_fault(e.to_string());
                                break;
                            }
                        };
                        let bcap = (draft_contract.batch_capacity as usize).max(1);
                        let Some(dt_binding) = draft_contract.inputs.iter().find(|b| {
                            ValueSource::try_from(b.source).unwrap_or(ValueSource::Unspecified)
                                == ValueSource::DraftTokens
                        }) else {
                            executor.inject_fault(format!(
                                "SpeculativeDraft program `{}` missing DraftTokens binding",
                                draft_contract.name
                            ));
                            break;
                        };
                        (dt_binding.allocation_id, dt_binding.byte_offset, bcap, dk)
                    };

                    let draft_upload = match upload_plan_inputs(
                        &mut executor,
                        draft_prog_idx,
                        &plan,
                        &scheduler,
                        &streams,
                        &tokenizer,
                        &default_grammar_mask,
                        &mut grammar_mask_is_default,
                        &mut page_table_written_pages,
                        &mut staging_scratch,
                        None,
                        None,
                        false,
                        embed_upload_mode,
                    ) {
                        Ok(u) => u,
                        Err(e) => {
                            executor.inject_fault(format!("draft input upload failed: {e}"));
                            break;
                        }
                    };
                    if let Err(e) = broadcast_uma_allocations(
                        coordinator.as_ref(),
                        &mut executor,
                        &draft_upload.broadcast_allocations,
                    ) {
                        record_broadcast_error(
                            e,
                            &executor,
                            &mut shutting_down,
                            &mut peer_shut_down,
                        );
                        break;
                    }
                    if let Err(e) = broadcast_staged_program(
                        coordinator.as_ref(),
                        &executor,
                        true,
                        draft_prog_idx,
                    ) {
                        record_broadcast_error(
                            e,
                            &executor,
                            &mut shutting_down,
                            &mut peer_shut_down,
                        );
                        break;
                    }
                    let draft_sub = match executor.submit_auxiliary_program(draft_prog_idx) {
                        Ok(sub) => sub,
                        Err(e) => {
                            executor.inject_fault(format!("draft submit failed: {e}"));
                            break;
                        }
                    };

                    // Overlap Phase 1 GPU `SpeculativeDraft` execution with Phase 1.5 anchor-token
                    // (slot 0) SSD embedding prefetch into `RowCache`: slot 0 is the newly emitted
                    // bonus/corrected token already known on CPU before drafting finishes.
                    if let Some(store) = executor.model().embedding_store() {
                        if store.has_row_cache() {
                            let verify_inputs = &executor.model().programs()[plan.program_index]
                                .contract
                                .inputs;
                            let lane_cap = executor.model().transport.lane_capacity;
                            let lane_views: Vec<Option<ActiveRequestStageRef<'_>>> = plan
                                .lanes
                                .iter()
                                .map(|l| {
                                    scheduler.active_request_stage_ref(
                                        l.slot,
                                        l.request_id,
                                        l.generation,
                                    )
                                })
                                .collect();
                            let _ = prefetch_speculative_anchor_embeddings(
                                store,
                                verify_inputs,
                                &plan,
                                &lane_views,
                                lane_cap,
                            );
                        }
                    }

                    let draft_gpu_ns =
                        match executor.wait_auxiliary_program(draft_sub, gpu_timeout_ms) {
                            Ok(ns) => ns,
                            Err(e) => {
                                executor.inject_fault(format!("draft execution failed: {e}"));
                                break;
                            }
                        };

                    let total_draft_elems = draft_batch_cap.saturating_mul(draft_k);
                    let mut stack_draft_ids = [0i32; 128];
                    let mut heap_draft_ids: Vec<i32>;
                    let draft_ids: &mut [i32] = if total_draft_elems <= stack_draft_ids.len() {
                        &mut stack_draft_ids[..total_draft_elems]
                    } else {
                        heap_draft_ids = vec![0i32; total_draft_elems];
                        &mut heap_draft_ids[..total_draft_elems]
                    };
                    if total_draft_elems > 0 {
                        let raw_bytes_len = total_draft_elems * 4;
                        if staging_scratch.len() < raw_bytes_len {
                            staging_scratch.resize(raw_bytes_len, 0);
                        }
                        if let Err(e) = executor.model().read_allocation_into(
                            draft_alloc_id,
                            draft_byte_offset,
                            &mut staging_scratch[..raw_bytes_len],
                        ) {
                            executor.inject_fault(format!("DraftTokens readback failed: {e}"));
                            break;
                        }
                        for (dst, chunk) in draft_ids
                            .iter_mut()
                            .zip(staging_scratch[..raw_bytes_len].chunks_exact(4))
                        {
                            *dst = i32::from_le_bytes(chunk.try_into().unwrap());
                        }
                    }

                    let allow_defer = executor.is_strictly_idle() && !is_distributed;
                    let upload = match upload_plan_inputs(
                        &mut executor,
                        plan.program_index,
                        &plan,
                        &scheduler,
                        &streams,
                        &tokenizer,
                        &default_grammar_mask,
                        &mut grammar_mask_is_default,
                        &mut page_table_written_pages,
                        &mut staging_scratch,
                        Some((draft_ids, draft_k)),
                        None,
                        allow_defer,
                        embed_upload_mode,
                    ) {
                        Ok(u) => u,
                        Err(e) => {
                            executor.inject_fault(format!("verify input upload failed: {e}"));
                            break;
                        }
                    };
                    let extra_wall_ns = t0.elapsed().as_nanos() as u64;
                    executor.add_pending_auxiliary_timing(draft_gpu_ns, extra_wall_ns);
                    (upload.deferred, upload.broadcast_allocations, None)
                } else if let Some((draft_ready_op, (draft_alloc_id, draft_byte_offset))) =
                    (plan.kind == ProgramKind::Speculative).then(|| {
                        let prog = &executor.model().programs()[plan.program_index];
                        prog.fused_draft_ready_op
                            .zip(prog.fused_draft_tokens_binding)
                    }).flatten()
                {
                    let (draft_k, spec_lanes) = {
                        let verify_contract =
                            &executor.model().programs()[plan.program_index].contract;
                        let dk = match resolve_speculative_verify_draft_k(verify_contract) {
                            Ok(k) => k,
                            Err(e) => {
                                executor.inject_fault(e.to_string());
                                break;
                            }
                        };
                        let lane_cap = executor.model().transport.lane_capacity;
                        let sl = speculative_spec_lanes(verify_contract, &plan, lane_cap);
                        (dk, sl)
                    };
                    let allow_defer = executor.is_strictly_idle() && !is_distributed;
                    let upload = match upload_plan_inputs(
                        &mut executor,
                        plan.program_index,
                        &plan,
                        &scheduler,
                        &streams,
                        &tokenizer,
                        &default_grammar_mask,
                        &mut grammar_mask_is_default,
                        &mut page_table_written_pages,
                        &mut staging_scratch,
                        None,
                        Some((spec_lanes, draft_k)),
                        allow_defer,
                        embed_upload_mode,
                    ) {
                        Ok(u) => u,
                        Err(e) => {
                            executor.inject_fault(format!("fused speculative input upload failed: {e}"));
                            break;
                        }
                    };
                    (
                        upload.deferred,
                        upload.broadcast_allocations,
                        Some((
                            draft_ready_op,
                            draft_alloc_id,
                            draft_byte_offset,
                            spec_lanes,
                            draft_k,
                        )),
                    )
                } else {
                    let allow_defer = executor.is_strictly_idle() && !is_distributed;
                    let upload = match upload_plan_inputs(
                        &mut executor,
                        plan.program_index,
                        &plan,
                        &scheduler,
                        &streams,
                        &tokenizer,
                        &default_grammar_mask,
                        &mut grammar_mask_is_default,
                        &mut page_table_written_pages,
                        &mut staging_scratch,
                        None,
                        None,
                        allow_defer,
                        embed_upload_mode,
                    ) {
                        Ok(u) => u,
                        Err(e) => {
                            executor.inject_fault(format!("input upload failed: {e}"));
                            break;
                        }
                    };
                    (upload.deferred, upload.broadcast_allocations, None)
                };

                let cost_unknown_or_stale = plan.estimated_duration_ns == 0
                    || plan.reason != SelectionReason::Ordinary
                    || (matches!(plan.kind, ProgramKind::Decode | ProgramKind::Speculative)
                        && plan.requires_empty_window
                        && !plan.constrained
                        && !plan.has_host_stops
                        && !plan.has_host_pending_tokens
                        && !host_staged_decode);
                let pipe_ctx = PipeliningContext {
                    program_kind: Some(plan.kind),
                    has_active_grammar: plan.constrained,
                    has_host_stops: plan.has_host_stops,
                    has_host_pending_tokens: plan.has_host_pending_tokens || host_staged_decode,
                    cost_unknown_or_stale,
                    is_phase_transition: false,
                };
                let submit_res = if let (
                    Some(deferred),
                    Some((draft_ready_op, draft_alloc_id, draft_byte_offset, spec_lanes, draft_k)),
                ) = (deferred_pipelined_embed.as_ref(), fused_mailbox)
                {
                    let lane_cap = executor.model().transport.lane_capacity;
                    let lane_views: Vec<Option<ActiveRequestStageRef<'_>>> = plan
                        .lanes
                        .iter()
                        .map(|l| {
                            scheduler.active_request_stage_ref(l.slot, l.request_id, l.generation)
                        })
                        .collect();
                    executor.submit_with_fused_draft_and_pipelined_embeddings(
                        plan.program_index,
                        pipe_ctx,
                        draft_ready_op,
                        &deferred.split_ops,
                        |model, draft_done_event, draft_seq, stage_guard| {
                            // 1. Overlap Segment 0 GPU Draft with CPU anchor-token (slot 0)
                            //    SSD embedding prefetch into RowCache!
                            if let Some(store) = model.embedding_store() {
                                if store.has_row_cache() {
                                    let verify_inputs =
                                        &model.programs()[plan.program_index].contract.inputs;
                                    let _ = prefetch_speculative_anchor_embeddings(
                                        store,
                                        verify_inputs,
                                        &plan,
                                        &lane_views,
                                        lane_cap,
                                    );
                                }
                            }
                            // 2. Wait for Segment 0 GPU Draft to signal `draft_done_event`,
                            //    while GPU immediately launches Segment 1 (Layer 0)!
                            draft_done_event.wait(draft_seq, gpu_timeout_ms)?;
                            std::sync::atomic::fence(Ordering::Acquire);

                            // 3. Read `[spec_lanes, draft_k]` i32 drafted token IDs from UMA.
                            let total_draft_elems = spec_lanes.saturating_mul(draft_k);
                            let mut stack_draft_ids = [0i32; 128];
                            let mut heap_draft_ids: Vec<i32>;
                            let draft_ids: &mut [i32] = if total_draft_elems <= stack_draft_ids.len()
                            {
                                &mut stack_draft_ids[..total_draft_elems]
                            } else {
                                heap_draft_ids = vec![0i32; total_draft_elems];
                                &mut heap_draft_ids[..total_draft_elems]
                            };
                            if total_draft_elems > 0 {
                                let raw_bytes_len = total_draft_elems * 4;
                                if staging_scratch.len() < raw_bytes_len {
                                    staging_scratch.resize(raw_bytes_len, 0);
                                }
                                model.read_allocation_into(
                                    draft_alloc_id,
                                    draft_byte_offset,
                                    &mut staging_scratch[..raw_bytes_len],
                                )?;
                                for (dst, chunk) in draft_ids
                                    .iter_mut()
                                    .zip(staging_scratch[..raw_bytes_len].chunks_exact(4))
                                {
                                    *dst = i32::from_le_bytes(chunk.try_into().unwrap());
                                }
                            }

                            // 4. Gather each embedding table stage directly into UMA, signaling
                            //    `stage_guard.signal_next()` before deferred `RowCache::put`!
                            execute_pipelined_embedding_stages(
                                model,
                                deferred,
                                Some((draft_ids, draft_k, spec_lanes)),
                                &plan,
                                &lane_views,
                                lane_cap,
                                stage_guard,
                            )
                        },
                    )
                } else if let Some(deferred) = deferred_pipelined_embed {
                    let lane_cap = executor.model().transport.lane_capacity;
                    let lane_views: Vec<Option<ActiveRequestStageRef<'_>>> = plan
                        .lanes
                        .iter()
                        .map(|l| {
                            scheduler.active_request_stage_ref(l.slot, l.request_id, l.generation)
                        })
                        .collect();
                    executor.submit_with_pipelined_embeddings(
                        plan.program_index,
                        pipe_ctx,
                        &deferred.split_ops,
                        |model, stage_guard| {
                            execute_pipelined_embedding_stages(
                                model,
                                &deferred,
                                None,
                                &plan,
                                &lane_views,
                                lane_cap,
                                stage_guard,
                            )
                        },
                    )
                } else {
                    if let Err(e) = broadcast_uma_allocations(
                        coordinator.as_ref(),
                        &mut executor,
                        &broadcast_allocations,
                    ) {
                        record_broadcast_error(
                            e,
                            &executor,
                            &mut shutting_down,
                            &mut peer_shut_down,
                        );
                        break;
                    }
                    if let Err(e) = broadcast_staged_program(
                        coordinator.as_ref(),
                        &executor,
                        false,
                        plan.program_index,
                    ) {
                        record_broadcast_error(
                            e,
                            &executor,
                            &mut shutting_down,
                            &mut peer_shut_down,
                        );
                        break;
                    }
                    executor.submit(plan.program_index, pipe_ctx)
                };
                match submit_res {
                    Ok(fence) => {
                        if let Err(e) = scheduler.commit(&plan, fence) {
                            executor.inject_fault(format!("scheduler commit failed: {e}"));
                            break;
                        }
                        // Overlap Chunk `c + 1`'s SSD `EmbeddingRows` gather with GPU execution
                        // of Chunk `c` before blocking on `wait_next_completion()`.
                        if !inflight_embed_prefetch.is_active()
                            && plan.kind == ProgramKind::Prefill
                            && plan.lanes.len() == 1
                        {
                            if let Some(store) = executor.model().embedding_store() {
                                if store.has_row_cache() {
                                    let lane = &plan.lanes[0];
                                    if let Some(view) = scheduler.active_request_stage_ref(
                                        lane.slot,
                                        lane.request_id,
                                        lane.generation,
                                    ) {
                                        let inputs = &executor.model().programs()
                                            [plan.program_index]
                                            .contract
                                            .inputs;
                                        if let Some(job) = build_next_chunk_prefetch_plan(
                                            &plan, &view, inputs, store,
                                        ) {
                                            let shared_tables = store.clone_shared_tables();
                                            if let Some(handle) = spawn_next_chunk_embed_prefetch(
                                                shared_tables,
                                                job,
                                            ) {
                                                inflight_embed_prefetch.set(lane.request_id, handle);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        executor.inject_fault(format!("executor submit failed: {e}"));
                        break;
                    }
                }
            }
            if executor.is_poisoned() {
                continue;
            }
        }

        // 5. Reap oldest completed GPU frame and deliver parsed UTF-8 / reasoning / tool deltas.
        // Because Step 4 already filled every eligible pipeline slot (up to 2 frames), whenever
        // `inflight_count > 0` we can immediately block on the oldest frame while GPU overlaps
        // execution of frame 1 (if pipelined).
        let completed_res = if executor.inflight_count() > 0 {
            loop {
                let wait_ms = if gpu_stall.is_some() {
                    100
                } else {
                    gpu_timeout_ms
                };
                match executor.wait_next_completion(wait_ms) {
                    Err(ForgeError::GpuFenceTimeout { fence, timeout_ms }) => {
                        if gpu_stall.is_none() {
                            gpu_stall = Some((fence, Instant::now()));
                            *gpu_stall_reason.lock().unwrap_or_else(|e| e.into_inner()) = Some(
                                format!(
                                    "GPU fence {fence} delayed past {timeout_ms} ms; waiting for completion"
                                ),
                            );
                            tracing::warn!(
                                fence,
                                timeout_ms,
                                "GPU fence wait timed out without Metal error; entering recoverable stall wait"
                            );
                        }
                        // Keep control channel responsive while waiting for the delayed GPU frame
                        // without submitting any new GPU work or reusing in-flight allocators.
                        loop {
                            match cmd_rx.try_recv() {
                                Ok(WorkerCommand::Shutdown { timeout }) => {
                                    shutting_down = true;
                                    shutdown_timeout = timeout;
                                }
                                Ok(WorkerCommand::InjectFault { reason }) => {
                                    executor.inject_fault(reason);
                                }
                                Ok(WorkerCommand::Cancel { request_id }) => {
                                    let deferred_removed =
                                        cancel_deferred_command(&mut deferred_cmds, request_id);
                                    if deferred_removed > 0 {
                                        tracked_ingress.fetch_sub(deferred_removed, Ordering::AcqRel);
                                    }
                                    scheduler.cancel_request(request_id);
                                    streams.remove(&request_id);
                                    let before = diffusion_queue.len();
                                    diffusion_queue.retain(|p| p.request_id != request_id);
                                    let removed = (before - diffusion_queue.len()) as u64;
                                    if removed > 0 {
                                        tracked_ingress.fetch_sub(removed, Ordering::AcqRel);
                                    } else if active_diffusion
                                        .as_ref()
                                        .is_some_and(|job| job.request_id == request_id)
                                    {
                                        cancelled_diffusion.insert(request_id);
                                    }
                                }
                                Ok(other) => deferred_cmds.push_back(other),
                                Err(mpsc::TryRecvError::Empty) => break,
                                Err(mpsc::TryRecvError::Disconnected) => {
                                    shutting_down = true;
                                    break;
                                }
                            }
                        }
                        if shutting_down || executor.is_poisoned() {
                            break Err(ForgeError::GpuFenceTimeout { fence, timeout_ms });
                        }
                    }
                    other => {
                        if let Some((stalled_fence, stalled_since)) = gpu_stall.take() {
                            *gpu_stall_reason.lock().unwrap_or_else(|e| e.into_inner()) = None;
                            if matches!(other, Ok(Some(_))) {
                                tracing::warn!(
                                    fence = stalled_fence,
                                    recovered_after_ms =
                                        stalled_since.elapsed().as_millis() as u64,
                                    "GPU fence recovered after host wait timeout"
                                );
                            }
                        }
                        break other;
                    }
                }
            }
        } else {
            executor.try_poll_completion()
        };

        match completed_res {
            Ok(Some(frame)) => {
                // Single-rank (M1) / multi-rank (M5) SHA-256 consensus vote check over ABI 6 records.
                let vote = RankConsensus {
                    sequence: frame.fence,
                    status_code: 0,
                    completion_digest: compute_completion_digest(frame.fence, &frame.records),
                };
                if let Err(e) = coordinator.exchange_consensus(vote) {
                    if matches!(e, LatticeError::ShutDown) {
                        shutting_down = true;
                        peer_shut_down = true;
                    } else {
                        executor.inject_fault(format!("rank consensus failed: {e}"));
                    }
                    continue;
                }

                let done_ns = start_instant.elapsed().as_nanos() as u64;
                let now_epoch_ms = unix_timestamp_ms();
                let plan_reason = scheduler
                    .complete(frame.fence, &frame.records, frame.timing, done_ns);
                match plan_reason {
                    Ok(bursts) => {
                        // Execute any UMA prefix state-row snapshots queued by `complete()`
                        // immediately after frame completion and before any next step mutates `slot`.
                        let pending_snaps = scheduler.drain_pending_uma_snapshots();
                        let mut snap_failed = false;
                        for snap_req in pending_snaps {
                            if let Err(e) = executor
                                .model_mut()
                                .copy_state_row(snap_req.dst_snapshot.0, snap_req.src_slot as u32)
                            {
                                executor.inject_fault(format!("UMA prefix snapshot failed: {e}"));
                                snap_failed = true;
                                break;
                            }
                            if let Err(e) = broadcast_follower_op(
                                coordinator.as_ref(),
                                FollowerControlOpRef::CopyStateRow {
                                    dst_row: snap_req.dst_snapshot.0,
                                    src_row: snap_req.src_slot as u32,
                                },
                            ) {
                                record_broadcast_error(
                                    e,
                                    &executor,
                                    &mut shutting_down,
                                    &mut peer_shut_down,
                                );
                                snap_failed = true;
                                break;
                            }
                            if !snap_req.full_pages.is_empty() {
                                let mut full_page_bytes =
                                    Vec::with_capacity(snap_req.full_pages.len());
                                let mut pages_ok = true;
                                for pid in &snap_req.full_pages {
                                    match executor.model().read_kv_page_bytes(pid.0) {
                                        Ok(b) => full_page_bytes.push(b),
                                        Err(_) => {
                                            pages_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if pages_ok {
                                    if let Ok(row_bytes) = executor
                                        .model()
                                        .read_state_row_bytes(snap_req.dst_snapshot.0)
                                    {
                                        let _ = scheduler
                                            .offer_checkpoint_to_host_with_core_parameters(
                                                &snap_req.tokens,
                                                &snap_req.core_parameters,
                                                full_page_bytes,
                                                row_bytes,
                                            );
                                    }
                                }
                            }
                        }
                        if snap_failed {
                            continue;
                        }

                        metrics.record_execution(
                            scheduler.last_completed_reason(),
                            frame.timing.gpu_duration_ns.max(1),
                        );
                        if is_distributed {
                            metrics.update_lattice_from_executor(&executor);
                        }

                        let step_now = Instant::now();
                        for burst in bursts {
                            let req_id = burst.handle.id;
                            let mut stream_finished = burst.finished;
                            let mut finish_reason = burst.finish_reason;

                            if let Some(st) = streams.get_mut(&req_id) {
                                st.cached_prompt_tokens = burst.cached_prompt_tokens;
                                let mut out_content = String::new();
                                let mut out_reasoning = String::new();
                                let mut out_tools = Vec::new();
                                let mut emitted_ids = Vec::with_capacity(burst.tokens.len());
                                let mut emitted_ts = Vec::with_capacity(burst.tokens.len());

                                for &tok in &burst.tokens {
                                    let tok_bytes = tokenizer.decode_token_bytes(tok);
                                    // C3: never ignore grammar advance errors — terminate cleanly!
                                    if let Some(g) = st.grammar.as_mut() {
                                        if let Err(e) = g.advance_bytes(tok_bytes) {
                                            let _ = st.tx.send(StreamEvent::Error {
                                                message: e.to_string(),
                                                poisoned: false,
                                            });
                                            st.finished = true;
                                            scheduler.cancel_request(req_id);
                                            metrics
                                                .requests_failed_total
                                                .fetch_add(1, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                    match st.parser.push_token(tok, tok_bytes) {
                                        Ok(delta) => {
                                            // `#548`: observe TTFT, prefill time, and ITL histograms.
                                            if st.first_token_at.is_none() {
                                                let ttft_s = step_now
                                                    .saturating_duration_since(st.submitted_at)
                                                    .as_secs_f64();
                                                metrics.hist_ttft_seconds.observe(ttft_s);
                                                metrics.hist_prefill_time_seconds.observe(ttft_s);
                                                st.first_token_at = Some(step_now);
                                            } else if let Some(prev) = st.last_token_at {
                                                let itl_s = step_now
                                                    .saturating_duration_since(prev)
                                                    .as_secs_f64();
                                                metrics.hist_itl_seconds.observe(itl_s);
                                            }
                                            st.last_token_at = Some(step_now);

                                            emitted_ids.push(tok);
                                            emitted_ts.push(now_epoch_ms);
                                            st.completion_tokens += 1;
                                            metrics
                                                .tokens_generated_total
                                                .fetch_add(1, Ordering::Relaxed);
                                            out_content.push_str(&delta.content);
                                            out_reasoning.push_str(&delta.reasoning);
                                            out_tools.extend(delta.tool_calls);
                                            if delta.matched_stop {
                                                stream_finished = true;
                                                finish_reason = Some(FinishReason::Stop);
                                                scheduler.cancel_request(req_id);
                                                break;
                                            }
                                            if st
                                                .grammar
                                                .as_ref()
                                                .map(CompiledGrammar::is_complete)
                                                .unwrap_or(false)
                                            {
                                                stream_finished = true;
                                                finish_reason = Some(FinishReason::Stop);
                                                scheduler.cancel_request(req_id);
                                                break;
                                            }
                                        }
                                        Err(e) => {
                                            let _ = st.tx.send(StreamEvent::Error {
                                                message: e.to_string(),
                                                poisoned: false,
                                            });
                                            st.finished = true;
                                            scheduler.cancel_request(req_id);
                                            metrics
                                                .requests_failed_total
                                                .fetch_add(1, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                }

                                if stream_finished && !st.finished {
                                    if let Ok(tail) = st.parser.finish() {
                                        out_content.push_str(&tail.content);
                                        out_reasoning.push_str(&tail.reasoning);
                                        out_tools.extend(tail.tool_calls);
                                    }
                                }

                                if !st.finished
                                    && (!out_content.is_empty()
                                        || !out_reasoning.is_empty()
                                        || !out_tools.is_empty()
                                        || !emitted_ids.is_empty())
                                {
                                    scheduler.published_output(burst.handle, burst.fence, done_ns);
                                    // H8: cancel immediately if receiver dropped!
                                    if st
                                        .tx
                                        .send(StreamEvent::Delta {
                                            content: out_content,
                                            reasoning: out_reasoning,
                                            tool_calls: out_tools,
                                            token_ids: emitted_ids,
                                            token_timestamps_ms: emitted_ts,
                                        })
                                        .is_err()
                                    {
                                        st.finished = true;
                                        scheduler.cancel_request(req_id);
                                    }
                                }

                                if stream_finished && !st.finished {
                                    st.finished = true;
                                    // `#548`: record decode time, TPOT, and output token count histograms.
                                    metrics
                                        .hist_output_tokens
                                        .observe(st.completion_tokens as f64);
                                    if let Some(t_first) = st.first_token_at {
                                        let decode_s = step_now
                                            .saturating_duration_since(t_first)
                                            .as_secs_f64();
                                        metrics.hist_decode_time_seconds.observe(decode_s);
                                        if st.completion_tokens > 1 {
                                            let tpot_s =
                                                decode_s / ((st.completion_tokens - 1) as f64);
                                            metrics.hist_tpot_seconds.observe(tpot_s);
                                        }
                                    }
                                    let _ = st.tx.send(StreamEvent::Done {
                                        finish_reason: finish_reason.unwrap_or(FinishReason::Stop),
                                        prompt_tokens: st.prompt_tokens,
                                        cached_prompt_tokens: st.cached_prompt_tokens,
                                        completion_tokens: st.completion_tokens,
                                    });
                                    metrics
                                        .requests_completed_total
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }

                        // Prune completed streams in place; `tracked_ingress` is released strictly
                        // in sync with actual scheduler slot retirement below (M3).
                        streams.retain(|_, s| !s.finished);
                    }
                    Err(e) => {
                        executor.inject_fault(format!("scheduler complete failed: {e}"));
                        continue;
                    }
                }
            }
            Ok(None) => {}
            Err(ForgeError::GpuFenceTimeout { .. }) => {
                if gpu_stall.take().is_some() {
                    *gpu_stall_reason.lock().unwrap_or_else(|e| e.into_inner()) = None;
                }
                if shutting_down {
                    for (_req_id, st) in streams.drain() {
                        let _ = st.tx.send(StreamEvent::Error {
                            message: "service draining".to_string(),
                            poisoned: false,
                        });
                    }
                    if let Some(job) = active_diffusion.take() {
                        let _ = job.tx.send(DiffusionWorkerEvent::Error {
                            message: "service draining".to_string(),
                            poisoned: false,
                        });
                        tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                    }
                    while let Some(pending) = diffusion_queue.pop_front() {
                        let _ = pending.tx.send(DiffusionWorkerEvent::Error {
                            message: "service draining".to_string(),
                            poisoned: false,
                        });
                        tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                    }
                    while let Some(cmd) = deferred_cmds.pop_front() {
                        match cmd {
                            WorkerCommand::Submit { tx, .. } => {
                                let _ = tx.send(StreamEvent::Error {
                                    message: "service draining".to_string(),
                                    poisoned: false,
                                });
                                tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                            }
                            WorkerCommand::SubmitDiffusion { tx, .. } => {
                                let _ = tx.send(DiffusionWorkerEvent::Error {
                                    message: "service draining".to_string(),
                                    poisoned: false,
                                });
                                tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                            }
                            _ => {}
                        }
                    }
                    break;
                }
                // Poisoned while waiting on the delayed fence; Step 2 drains all streams cleanly.
                continue;
            }
            Err(e) => {
                executor.inject_fault(format!("executor completion failed: {e}"));
                continue;
            }
        }

        let released = scheduler.take_released_count();
        if released > 0 {
            tracked_ingress.fetch_sub(released, Ordering::AcqRel);
        }
        metrics.update_scheduler_snapshot(scheduler.metrics_snapshot());

        if shutting_down
            && scheduler.active_count() == 0
            && executor.inflight_count() == 0
            && active_diffusion.is_none()
            && diffusion_queue.is_empty()
        {
            break;
        }
    }

    // Clean Gate G7 shutdown: join any overlapped embedding prefetch thread, then drain
    // `temper` NVMe writes and GPU fences before exiting.
    inflight_embed_prefetch.join_if_active();
    let _ = scheduler.drain_temper(shutdown_timeout);
    coordinator.shutdown();
    let _ = executor.shutdown_drain(shutdown_timeout);
}

/// Remove any deferred `Submit` / `SubmitDiffusion` matching `request_id` queued during a
/// recoverable GPU stall and return the number of ingress slots to release.
fn cancel_deferred_command(deferred: &mut VecDeque<WorkerCommand>, request_id: u64) -> u64 {
    let before = deferred.len();
    deferred.retain(|cmd| match cmd {
        WorkerCommand::Submit { request_id: id, .. }
        | WorkerCommand::SubmitDiffusion { request_id: id, .. } => *id != request_id,
        _ => true,
    });
    (before - deferred.len()) as u64
}

/// RAII guard for at most one active background next-chunk SSD embedding prefetch thread.
/// Guarantees clean thread join before the prefetched request's next input upload, on poison,
/// on shutdown, and on unwind, while allowing unrelated Decode / other-request steps to execute
/// on the GPU without waiting for background I/O to finish.
#[derive(Default)]
struct InflightEmbedPrefetch(Option<(u64, JoinHandle<()>)>);

impl InflightEmbedPrefetch {
    #[inline]
    fn is_active(&self) -> bool {
        self.0.is_some()
    }

    #[inline]
    fn active_request_id(&self) -> Option<u64> {
        self.0.as_ref().map(|(request_id, _)| *request_id)
    }

    #[inline]
    fn join_if_active(&mut self) {
        if let Some((_, handle)) = self.0.take() {
            let _ = handle.join();
        }
    }

    /// Reap a finished prefetch immediately; otherwise join only when `plan` actually runs the
    /// request whose next chunk is being prefetched. Decode / Speculative / other-request plans
    /// return without blocking so the GPU keeps streaming while `ple-prefetch` completes.
    #[inline]
    fn join_if_needed_for_plan(&mut self, plan: &ScheduledPlan) {
        let Some(req_id) = self.active_request_id() else {
            return;
        };
        let finished = self
            .0
            .as_ref()
            .is_some_and(|(_, handle)| handle.is_finished());
        if finished || plan.lanes.iter().any(|l| l.request_id == req_id) {
            self.join_if_active();
        }
    }

    #[inline]
    fn set(&mut self, request_id: u64, handle: JoinHandle<()>) {
        self.join_if_active();
        self.0 = Some((request_id, handle));
    }
}

impl Drop for InflightEmbedPrefetch {
    fn drop(&mut self) {
        self.join_if_active();
    }
}

/// Owned, self-contained specification for asynchronously prefetching Chunk `c + 1`'s
/// `EmbeddingRows` into `RowCache` while GPU executes Chunk `c`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct NextChunkPrefetchPlan {
    next_tokens: Vec<u32>,
    trailing_prefix: Vec<u32>,
    /// Unique `(table_id, pad_token_id)` bindings backed by an active `RowCache`.
    tables: Vec<(u32, u32)>,
}

/// Compute the next-chunk SSD embedding prefetch window for a non-terminal `ProgramKind::Prefill`
/// step. Preserves exact `trailing_prefix` continuity (`next_start - (max_ngram_order - 1) ..
/// next_start`) across the chunk boundary so multi-head n-gram row IDs match Chunk `c + 1`
/// bit-for-bit.
fn build_next_chunk_prefetch_plan(
    plan: &ScheduledPlan,
    view: &ActiveRequestStageRef<'_>,
    program_inputs: &[ValueBinding],
    store: &EmbeddingTableStore,
) -> Option<NextChunkPrefetchPlan> {
    if plan.kind != ProgramKind::Prefill || plan.lanes.len() != 1 || !store.has_row_cache() {
        return None;
    }
    let lane = &plan.lanes[0];
    let query_len = lane_query_len(lane, view);
    if query_len == 0 {
        return None;
    }
    let next_start = view.consumed_tokens.checked_add(query_len)?;
    if next_start >= view.prompt_tokens.len() {
        return None;
    }
    let next_len = (view.prompt_tokens.len() - next_start).min(query_len);
    if next_len == 0 {
        return None;
    }

    let mut tables: Vec<(u32, u32)> = Vec::new();
    for binding in program_inputs {
        if ValueSource::try_from(binding.source).unwrap_or(ValueSource::Unspecified)
            != ValueSource::EmbeddingRows
        {
            continue;
        }
        let table_id = binding.embedding_table_id;
        if !store.has_row_cache_for(table_id) {
            continue;
        }
        let entry = (table_id, binding.padding.max(0) as u32);
        if !tables.contains(&entry) {
            tables.push(entry);
        }
    }
    if tables.is_empty() {
        return None;
    }

    let need_prefix = view.max_ngram_order.saturating_sub(1);
    let prefix_start = next_start.saturating_sub(need_prefix);
    let trailing_prefix = view.prompt_tokens[prefix_start..next_start].to_vec();
    let next_tokens = view.prompt_tokens[next_start..next_start + next_len].to_vec();

    Some(NextChunkPrefetchPlan {
        next_tokens,
        trailing_prefix,
        tables,
    })
}

fn execute_next_chunk_embed_prefetch(tables: &StoreTables, job: &NextChunkPrefetchPlan) {
    if job.next_tokens.is_empty() || job.tables.is_empty() {
        return;
    }
    let mut table_ids: Vec<u32> = Vec::with_capacity(job.tables.len());
    let mut all_row_ids: Vec<u64> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(job.tables.len());

    for &(table_id, pad_token_id) in &job.tables {
        let Ok(per_token) = tables.row_ids_per_token(table_id) else {
            continue;
        };
        let Some(row_count) = job.next_tokens.len().checked_mul(per_token) else {
            continue;
        };
        if row_count == 0 {
            continue;
        }
        let start = all_row_ids.len();
        all_row_ids.resize(start + row_count, 0);
        match tables.compute_row_ids_into_slice(
            table_id,
            &job.next_tokens,
            &job.trailing_prefix,
            pad_token_id,
            &[],
            &mut all_row_ids[start..start + row_count],
        ) {
            Ok(written) => {
                all_row_ids.truncate(start + written);
                table_ids.push(table_id);
                spans.push((start, written));
            }
            Err(_) => {
                all_row_ids.truncate(start);
            }
        }
    }
    if table_ids.is_empty() {
        return;
    }
    let reqs: Vec<(u32, &[u64])> = table_ids
        .iter()
        .zip(spans.iter())
        .map(|(&tid, &(off, len))| (tid, &all_row_ids[off..off + len]))
        .collect();
    let _ = tables.prefetch_multi_background(&reqs);
}

/// Resolve `draft_k = verify_tokens - 1` for a `ProgramKind::Speculative` verify program
/// (paired with a `ProgramKind::SpeculativeDraft` auxiliary program or using a fused single-CB
/// Draft<->Verify mailbox), failing closed on missing or `<= 1` `verify_tokens` instead of
/// silently degrading to `draft_k = 0`.
fn resolve_speculative_verify_draft_k(
    verify_contract: &GraphContract,
) -> Result<usize, ForgeError> {
    match verify_contract.verify_tokens {
        Some(vt) if vt > 1 => Ok((vt - 1) as usize),
        other => Err(ForgeError::Contract(format!(
            "Speculative verify program `{}` must declare verify_tokens > 1 (got {:?})",
            verify_contract.name, other
        ))),
    }
}

/// Resolve the canonical speculative verify lane count shared across the fused single-CB
/// `DraftTokens` mailbox readback path and speculative embedding gather planning so host-read
/// draft slots and `[spec_lanes, draft_k + 1]` packed embedding buffers stay in lockstep.
#[inline]
fn speculative_spec_lanes(
    contract: &GraphContract,
    plan: &ScheduledPlan,
    lane_cap: usize,
) -> usize {
    (contract.batch_capacity as usize)
        .max(plan.lanes.len())
        .max(1)
        .min(lane_cap)
}

/// Warm `RowCache` for the anchor token (slot 0 = `view.last_token`) of every active lane across
/// all `EmbeddingRows` tables bound by a split-speculative verify program while GPU executes
/// Phase 1 `SpeculativeDraft` in parallel.
///
/// Returns the total number of unique rows newly fetched into `RowCache`.
fn prefetch_speculative_anchor_embeddings(
    store: &EmbeddingTableStore,
    verify_inputs: &[ValueBinding],
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    lane_cap: usize,
) -> Result<usize, ForgeError> {
    if !store.has_row_cache() {
        return Ok(0);
    }
    let active_lanes = (0..plan.lanes.len().min(lane_cap))
        .filter(|&i| lane_views.get(i).and_then(|v| v.as_ref()).is_some())
        .count();
    if active_lanes == 0 {
        return Ok(0);
    }

    let mut tables: Vec<(u32, u32, usize)> = Vec::new();
    let mut total_rows = 0usize;
    for binding in verify_inputs {
        if ValueSource::try_from(binding.source).unwrap_or(ValueSource::Unspecified)
            != ValueSource::EmbeddingRows
        {
            continue;
        }
        let table_id = binding.embedding_table_id;
        if !store.has_row_cache_for(table_id) {
            continue;
        }
        let pad_token_id = binding.padding.max(0) as u32;
        if tables.iter().any(|&(tid, pad, _)| tid == table_id && pad == pad_token_id) {
            continue;
        }
        let per_token = store.row_ids_per_token(table_id)?;
        let rows = active_lanes
            .checked_mul(per_token)
            .ok_or_else(|| ForgeError::Capacity("anchor prefetch row count overflow".to_string()))?;
        if rows > 0 {
            total_rows = total_rows.checked_add(rows).ok_or_else(|| {
                ForgeError::Capacity("anchor prefetch total row count overflow".to_string())
            })?;
            tables.push((table_id, pad_token_id, rows));
        }
    }
    if tables.is_empty() || total_rows == 0 {
        return Ok(0);
    }

    const STACK_IDS: usize = 256;
    let mut stack_ids = [0u64; STACK_IDS];
    let mut heap_ids: Vec<u64>;
    let all_ids: &mut [u64] = if total_rows <= STACK_IDS {
        &mut stack_ids[..total_rows]
    } else {
        heap_ids = vec![0u64; total_rows];
        &mut heap_ids[..total_rows]
    };

    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(tables.len());
    let mut offset = 0usize;
    let mut heap_tbuf = Vec::new();
    for &(table_id, pad_token_id, row_count) in &tables {
        let mut cursor = offset;
        for i in 0..plan.lanes.len().min(lane_cap) {
            if let Some(view) = lane_views.get(i).and_then(|v| v.as_ref()) {
                let tok = view.last_token.unwrap_or(pad_token_id);
                let written = if view.max_ngram_order <= 9 {
                    let mut tbuf = [0u32; 8];
                    let tlen = view.fill_trailing_tokens_slice(&mut tbuf);
                    store.compute_row_ids_into_slice(
                        table_id,
                        &[tok],
                        &tbuf[..tlen],
                        pad_token_id,
                        &[],
                        &mut all_ids[cursor..offset + row_count],
                    )?
                } else {
                    view.fill_trailing_tokens(&mut heap_tbuf);
                    store.compute_row_ids_into_slice(
                        table_id,
                        &[tok],
                        &heap_tbuf,
                        pad_token_id,
                        &[],
                        &mut all_ids[cursor..offset + row_count],
                    )?
                };
                cursor += written;
            }
        }
        spans.push((offset, cursor - offset));
        offset += row_count;
    }

    let reqs: Vec<(u32, &[u64])> = tables
        .iter()
        .zip(spans.iter())
        .map(|(&(tid, _, _), &(off, len))| (tid, &all_ids[off..off + len]))
        .collect();
    store.prefetch_multi(&reqs)
}

fn spawn_next_chunk_embed_prefetch(
    tables: Arc<StoreTables>,
    job: NextChunkPrefetchPlan,
) -> Option<JoinHandle<()>> {
    thread::Builder::new()
        .name("ple-prefetch".to_string())
        .spawn(move || {
            let _ = superalloy_flux::set_current_thread_qos(
                superalloy_flux::ThreadQosClass::UserInitiated,
                0,
            );
            execute_next_chunk_embed_prefetch(&tables, &job);
        })
        .ok()
}

/// Collect every lane in `plan` that still requires auxiliary `ProgramKind::Vision` encoding
/// before entering its first `Prefill` / `TerminalPrefill` / `ScoredPrefill` / `Mixed` step.
fn pending_vision_lanes_for_plan(
    plan: &ScheduledPlan,
    streams: &HashMap<u64, ActiveStreamState>,
) -> Vec<PlannedLane> {
    if !matches!(
        plan.kind,
        ProgramKind::Prefill
            | ProgramKind::TerminalPrefill
            | ProgramKind::ScoredPrefill
            | ProgramKind::Mixed
    ) {
        return Vec::new();
    }
    plan.lanes
        .iter()
        .filter(|lane| {
            streams
                .get(&lane.request_id)
                .is_some_and(|st| st.image_tensor_bytes.is_some() && !st.vision_encoded)
        })
        .cloned()
        .collect()
}

/// Byte size of one f32 RGB patch (`3 * patch_size^2 * 4`) for a vision-enabled capacity, or 0.
#[inline]
pub(crate) fn vision_patch_bytes_for_capacity(capacity: &VisionCapacity) -> usize {
    if !capacity.is_vision_enabled() {
        return 0;
    }
    let ps = if capacity.patch_size > 0 {
        capacity.patch_size as usize
    } else {
        DEFAULT_PATCH_SIZE as usize
    };
    3usize
        .saturating_mul(ps)
        .saturating_mul(ps)
        .saturating_mul(4)
}

/// Total per-request patch budget derived from `VisionCapacity` (`max(features_per_request * ppf,
/// largest patch_capacity)`), or 0 for text-only cores.
#[inline]
pub(crate) fn vision_max_total_patches_for_capacity(capacity: &VisionCapacity) -> u64 {
    if !capacity.is_vision_enabled() {
        return 0;
    }
    let ppf = capacity.patches_per_feature.max(1);
    let max_per_call = capacity.patch_capacities.last().copied().unwrap_or(0);
    if capacity.features_per_request > 0 {
        capacity
            .features_per_request
            .saturating_mul(ppf)
            .max(max_per_call)
    } else {
        max_per_call
    }
}

/// Available bytes in a program's declared `ValueSource::ImageTensor` allocation, if bound.
fn declared_program_image_tensor_bytes(model: &NativeModel, program_index: usize) -> Option<usize> {
    model.programs()[program_index]
        .contract
        .inputs
        .iter()
        .find(|b| ValueSource::try_from(b.source) == Ok(ValueSource::ImageTensor))
        .and_then(|b| {
            model
                .allocation(b.allocation_id)
                .map(|a| a.buffer.len().saturating_sub(b.byte_offset as usize))
        })
}

/// Available 16-byte image-grid slots in a program's declared `ValueSource::VisionGridThw`
/// allocation, if bound.
fn declared_program_vision_grid_slots(model: &NativeModel, program_index: usize) -> Option<usize> {
    model.programs()[program_index]
        .contract
        .inputs
        .iter()
        .find(|b| ValueSource::try_from(b.source) == Ok(ValueSource::VisionGridThw))
        .and_then(|b| {
            model
                .allocation(b.allocation_id)
                .map(|a| a.buffer.len().saturating_sub(b.byte_offset as usize) / 16)
        })
}

/// Fail closed if a routed micro-batch exceeds the selected vision bucket's declared
/// `ImageTensor` byte capacity or `VisionGridThw` slot count.
fn validate_vision_batch_for_program_caps(
    program_name: &str,
    batch: &VisionMicroBatch,
    declared_img_bytes: Option<usize>,
    declared_grid_slots: Option<usize>,
) -> Result<(), String> {
    let batch_img_len = batch.byte_end.saturating_sub(batch.byte_start);
    if let Some(chosen_img_cap) = declared_img_bytes {
        if batch_img_len > chosen_img_cap {
            return Err(format!(
                "vision micro-batch ({batch_img_len} B) exceeds selected program `{program_name}` ImageTensor allocation ({chosen_img_cap} B)"
            ));
        }
    }
    let batch_grid_rows = batch.grid_end.saturating_sub(batch.grid_start);
    if let Some(chosen_grid_slots) = declared_grid_slots {
        if batch_grid_rows > chosen_grid_slots {
            return Err(format!(
                "vision micro-batch ({batch_grid_rows} grid rows) exceeds selected program `{program_name}` VisionGridThw capacity ({chosen_grid_slots} slots)"
            ));
        }
    }
    Ok(())
}

/// Pack `[t, gh, gw, patch_count]` rows into zero-padded `i32` little-endian `VisionGridThw` bytes.
fn encode_vision_grid_thw(grid: &[[u32; 4]], avail_bytes: usize, out: &mut Vec<u8>) {
    out.clear();
    out.resize(avail_bytes, 0);
    let max_slots = avail_bytes / 16;
    for (i, &[t, gh, gw, patch_count]) in grid.iter().take(max_slots).enumerate() {
        let base = i * 16;
        out[base..base + 4].copy_from_slice(&(t as i32).to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&(gh as i32).to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&(gw as i32).to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&(patch_count as i32).to_le_bytes());
    }
}

/// Slice override staged into `ValueSource::ImageTensor` and `ValueSource::VisionGridThw`
/// during multi-batch auxiliary `ProgramKind::Vision` execution (zero payload cloning).
#[derive(Debug, Clone, Copy)]
struct VisionBatchOverride<'a> {
    image_bytes: &'a [u8],
    grid_thw: &'a [[u32; 4]],
}

/// One contiguous range of images packed into a single auxiliary `ProgramKind::Vision` pass.
#[derive(Debug, Clone, PartialEq, Eq)]
struct VisionMicroBatch {
    byte_start: usize,
    byte_end: usize,
    grid_start: usize,
    grid_end: usize,
    patch_count: usize,
    feature_count: usize,
}

/// Greedily partition a multimodal request's images into contiguous micro-batches respecting
/// per-pass patch, byte, and image-slot capacities.
fn partition_vision_batches(
    total_image_bytes: usize,
    grid_thw: Option<&[[u32; 4]]>,
    patch_bytes: usize,
    patches_per_feature: usize,
    max_batch_bytes: usize,
    max_batch_patches: usize,
    max_batch_images: usize,
) -> Result<Vec<VisionMicroBatch>, ForgeError> {
    let Some(grid) = grid_thw else {
        return Ok(vec![VisionMicroBatch {
            byte_start: 0,
            byte_end: total_image_bytes,
            grid_start: 0,
            grid_end: 0,
            patch_count: 0,
            feature_count: 0,
        }]);
    };
    if grid.is_empty() {
        return Ok(vec![VisionMicroBatch {
            byte_start: 0,
            byte_end: total_image_bytes,
            grid_start: 0,
            grid_end: 0,
            patch_count: 0,
            feature_count: 0,
        }]);
    }
    if patch_bytes == 0 || patches_per_feature == 0 || max_batch_images == 0 {
        return Err(ForgeError::Contract(
            "invalid vision micro-batch geometry (zero patch_bytes/ppf/max_batch_images)"
                .to_string(),
        ));
    }

    // Validate every image's patch count alignment before taking either the single-batch fast path
    // or the multi-batch splitting loop so malformed/misaligned `grid_thw` always fails closed.
    let mut total_patches = 0usize;
    for (idx, g) in grid.iter().enumerate() {
        let pc = g[3] as usize;
        if pc == 0 || pc % patches_per_feature != 0 {
            return Err(ForgeError::InvalidRequest(format!(
                "image {idx} patch_count {pc} must be a positive multiple of patches_per_feature ({patches_per_feature})"
            )));
        }
        total_patches = total_patches.saturating_add(pc);
    }

    // Fast path: when all images already fit inside a single Vision pass (patch count, byte
    // capacity, and grid slots), avoid slicing `image_tensor_bytes` altogether so both
    // single-batch production requests and synthetic tests run with zero copy overhead.
    if total_patches <= max_batch_patches
        && total_image_bytes <= max_batch_bytes
        && grid.len() <= max_batch_images
    {
        return Ok(vec![VisionMicroBatch {
            byte_start: 0,
            byte_end: total_image_bytes,
            grid_start: 0,
            grid_end: grid.len(),
            patch_count: total_patches,
            feature_count: total_patches / patches_per_feature,
        }]);
    }

    let mut batches: Vec<VisionMicroBatch> = Vec::new();
    let mut byte_cursor = 0usize;
    let mut cur_byte_start = 0usize;
    let mut cur_grid_start = 0usize;
    let mut cur_patches = 0usize;
    let mut cur_features = 0usize;
    let mut cur_images = 0usize;

    for (idx, g) in grid.iter().enumerate() {
        let pc = g[3] as usize;
        let img_bytes = pc
            .checked_mul(patch_bytes)
            .ok_or_else(|| ForgeError::Capacity("image byte size overflow".to_string()))?;
        let img_feats = pc / patches_per_feature;
        if pc > max_batch_patches || img_bytes > max_batch_bytes {
            return Err(ForgeError::InvalidRequest(format!(
                "image {idx} ({pc} patches, {img_bytes} B) exceeds per-batch vision capacity ({max_batch_patches} patches, {max_batch_bytes} B)"
            )));
        }
        if byte_cursor.saturating_add(img_bytes) > total_image_bytes {
            return Err(ForgeError::InvalidRequest(format!(
                "image {idx} byte range exceeds packed image_tensor payload ({total_image_bytes} B)"
            )));
        }

        let cur_bytes = byte_cursor - cur_byte_start;
        if cur_images > 0
            && (cur_patches.saturating_add(pc) > max_batch_patches
                || cur_bytes.saturating_add(img_bytes) > max_batch_bytes
                || cur_images >= max_batch_images)
        {
            batches.push(VisionMicroBatch {
                byte_start: cur_byte_start,
                byte_end: byte_cursor,
                grid_start: cur_grid_start,
                grid_end: idx,
                patch_count: cur_patches,
                feature_count: cur_features,
            });
            cur_byte_start = byte_cursor;
            cur_grid_start = idx;
            cur_patches = 0;
            cur_features = 0;
            cur_images = 0;
        }

        byte_cursor += img_bytes;
        cur_patches += pc;
        cur_features += img_feats;
        cur_images += 1;
    }

    if cur_images > 0 {
        batches.push(VisionMicroBatch {
            byte_start: cur_byte_start,
            byte_end: byte_cursor,
            grid_start: cur_grid_start,
            grid_end: grid.len(),
            patch_count: cur_patches,
            feature_count: cur_features,
        });
    }
    Ok(batches)
}

/// Resolve per-pass Vision capacity from `model` + `vision_capacity` and partition a lane's images.
fn build_lane_vision_batches(
    model: &NativeModel,
    largest_vision_prog_idx: usize,
    vision_capacity: &VisionCapacity,
    total_image_bytes: usize,
    grid_thw: Option<&[[u32; 4]]>,
) -> Result<Vec<VisionMicroBatch>, ForgeError> {
    let patch_bytes = vision_patch_bytes_for_capacity(vision_capacity);
    let ppf = usize::try_from(vision_capacity.patches_per_feature)
        .unwrap_or(1)
        .max(1);
    let contract = &model.programs()[largest_vision_prog_idx].contract;
    let staging_ceiling = MAX_FRAME_STAGING_BYTES.saturating_sub(IMAGE_STAGING_HEADROOM_BYTES);
    let declared_img_bytes =
        declared_program_image_tensor_bytes(model, largest_vision_prog_idx).unwrap_or(staging_ceiling);
    let max_batch_bytes = declared_img_bytes.min(staging_ceiling);
    let declared_grid_slots =
        declared_program_vision_grid_slots(model, largest_vision_prog_idx).unwrap_or(1);
    let max_images_cap = usize::try_from(vision_capacity.max_images)
        .unwrap_or(1)
        .max(1);
    let max_batch_images = declared_grid_slots.min(max_images_cap).max(1);

    let prog_patch_cap = usize::try_from(contract.token_capacity).unwrap_or(0);
    let contract_patch_cap = vision_capacity
        .patch_capacities
        .last()
        .and_then(|&v| usize::try_from(v).ok())
        .unwrap_or(0);
    let mut max_batch_patches = usize::MAX;
    if prog_patch_cap > 0 {
        max_batch_patches = max_batch_patches.min(prog_patch_cap);
    }
    if contract_patch_cap > 0 {
        max_batch_patches = max_batch_patches.min(contract_patch_cap);
    }

    partition_vision_batches(
        total_image_bytes,
        grid_thw,
        patch_bytes,
        ppf,
        max_batch_bytes,
        max_batch_patches,
        max_batch_images,
    )
}

/// Construct a 1-lane [`ScheduledPlan`] targeting `vision_prog_idx` so `upload_plan_inputs`
/// stages `RequestSlot`, `QueryLength`, `ImageTensor`, etc. for the exact multimodal lane at
/// index `0` (even when extracted from a multi-lane `Mixed` plan).
fn build_vision_lane_plan(
    vision_prog_idx: usize,
    parent_plan: &ScheduledPlan,
    lane: PlannedLane,
) -> ScheduledPlan {
    let mut vision_plan = parent_plan.clone();
    vision_plan.program_index = vision_prog_idx;
    vision_plan.kind = if parent_plan.kind == ProgramKind::Mixed {
        ProgramKind::Prefill
    } else {
        parent_plan.kind
    };
    vision_plan.lanes = vec![lane];
    vision_plan.prefill_row = 0;
    vision_plan
}

/// Returns true when a `Decode` or `Speculative` program consumes host-staged inputs whose
/// values depend on the previous GPU frame's unknown output (cannot safely run `inflight == 2`),
/// or when a `Speculative` program is paired with a `SpeculativeDraft` auxiliary program.
#[inline]
fn plan_binds_host_decode_tokens(plan: &ScheduledPlan, model: &NativeModel) -> bool {
    if !matches!(plan.kind, ProgramKind::Decode | ProgramKind::Speculative) {
        return false;
    }
    if plan.kind == ProgramKind::Speculative
        && model.speculative_draft_program(plan.program_index).is_some()
    {
        return true;
    }
    model
        .programs()
        .get(plan.program_index)
        .map(|prog| {
            prog.fused_draft_ready_op.is_some() || program_binds_host_decode_sync(&prog.contract)
        })
        .unwrap_or(false)
}

#[inline]
fn lane_query_len(lane: &PlannedLane, view: &ActiveRequestStageRef<'_>) -> usize {
    match lane.phase {
        PlannedPhase::Prefill { tokens, .. } => {
            let rem = view.prompt_tokens.len().saturating_sub(view.consumed_tokens);
            tokens.min(rem)
        }
        PlannedPhase::Decode { width } => width.max(1),
        PlannedPhase::Resume => 1,
        PlannedPhase::Init | PlannedPhase::Restore | PlannedPhase::Snapshot => 0,
    }
}

/// Number of tokens already written into KV cache prior to executing the upcoming step.
///
/// - During `Prefill` / `TerminalPrefill`, `generated_len == 0` and `consumed_tokens`
///   holds the prefix already in KV cache (`0` on the first chunk).
/// - Once `TerminalPrefill` finishes prompt length `P` and emits `tok_0`, the scheduler holds
///   `consumed_tokens == P` and `generated_len == 1`. `Decode` step 1 feeds `tok_0`
///   at position `P` and writes KV slot `P`, so `P` tokens are already cached (`P + 1 - 1`).
/// - On `Decode` step `k`, `generated_len == k` and `tok_{k-1}` is the pending
///   input token at position `P + k - 1`, with `P + k - 1` tokens already in KV cache.
#[inline]
fn kv_consumed_before_step(view: &ActiveRequestStageRef<'_>) -> usize {
    view.consumed_tokens
        + view.generated_len.saturating_sub(1)
        + view.inflight_decode_tokens
}

/// Encode the host-to-GPU staging payload for a single `ValueSource` binding directly into
/// `out` (zero intermediate `Vec<i32>`/`Vec<u8>` allocations, zero `prompt_tokens` clones!).
/// Returns `Ok(true)` when `out` has been populated with non-empty bytes to stage, or `Ok(false)`
/// for buffer-slot / GPU-owned sources (such as `ValueSource::TieredSlabSlot`, which is bound via
/// `ProgramExecutor::bind_tiered_slab_slots`).
#[allow(clippy::too_many_arguments)]
fn encode_value_source_into(
    src: ValueSource,
    core_parameter_index: u32,
    avail_bytes: usize,
    lane_cap: usize,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    streams: &HashMap<u64, ActiveStreamState>,
    tokenizer: &NativeTokenizer,
    default_grammar_mask: &[u8],
    out: &mut Vec<u8>,
) -> Result<bool, ForgeError> {
    out.clear();
    if src == ValueSource::TieredSlabSlot {
        return Ok(false);
    }
    Ok(encode_value_source_into_inner(
        src,
        core_parameter_index,
        avail_bytes,
        lane_cap,
        plan,
        lane_views,
        streams,
        tokenizer,
        default_grammar_mask,
        out,
    ))
}

#[allow(clippy::too_many_arguments)]
fn encode_value_source_into_inner(
    src: ValueSource,
    core_parameter_index: u32,
    avail_bytes: usize,
    lane_cap: usize,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    streams: &HashMap<u64, ActiveStreamState>,
    tokenizer: &NativeTokenizer,
    default_grammar_mask: &[u8],
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    match src {
        ValueSource::RequestSlot => {
            if lane_cap == 0 {
                return false;
            }
            out.reserve(lane_cap * 4);
            for i in 0..lane_cap {
                let slot = plan.lanes.get(i).map(|l| l.slot as i32).unwrap_or(0);
                out.extend_from_slice(&slot.to_le_bytes());
            }
            !out.is_empty()
        }
        ValueSource::RequestGeneration => {
            if lane_cap == 0 {
                return false;
            }
            out.reserve(lane_cap * 8);
            for i in 0..lane_cap {
                let generation = plan.lanes.get(i).map(|l| l.generation as i64).unwrap_or(0);
                out.extend_from_slice(&generation.to_le_bytes());
            }
            !out.is_empty()
        }
        ValueSource::PrefillRow => {
            out.extend_from_slice(&plan.prefill_row.to_le_bytes());
            true
        }
        ValueSource::PromptToken | ValueSource::PendingToken => {
            let max_elems = avail_bytes / 4;
            if max_elems == 0 {
                return false;
            }
            let prefill_idx = if src == ValueSource::PromptToken {
                if matches!(
                    plan.kind,
                    ProgramKind::Prefill
                        | ProgramKind::TerminalPrefill
                        | ProgramKind::ScoredPrefill
                ) && plan.lanes.len() == 1
                {
                    Some(0usize)
                } else if plan.kind == ProgramKind::Mixed && plan.prefill_row >= 0 {
                    let idx = plan.prefill_row as usize;
                    plan.lanes
                        .get(idx)
                        .filter(|l| matches!(l.phase, PlannedPhase::Prefill { .. }))
                        .map(|_| idx)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(idx) = prefill_idx {
                if let (Some(lane), Some(view)) = (
                    plan.lanes.get(idx),
                    lane_views.get(idx).and_then(|v| v.as_ref()),
                ) {
                    let query_len = lane_query_len(lane, view);
                    if max_elems >= query_len {
                        out.reserve(max_elems * 4);
                        let slice = &view.prompt_tokens
                            [view.consumed_tokens..view.consumed_tokens + query_len];
                        for &tok in slice {
                            out.extend_from_slice(&(tok as i32).to_le_bytes());
                        }
                        out.resize(max_elems * 4, 0);
                        return !out.is_empty();
                    }
                }
            }
            let n = lane_cap.min(max_elems);
            out.reserve(n * 4);
            for i in 0..n {
                let tok = lane_views
                    .get(i)
                    .and_then(|v| v.as_ref())
                    .and_then(|v| v.last_token)
                    .unwrap_or(0) as i32;
                out.extend_from_slice(&tok.to_le_bytes());
            }
            !out.is_empty()
        }
        ValueSource::PromptPosition => {
            let max_elems = avail_bytes / 4;
            if max_elems == 0 {
                return false;
            }
            let prefill_idx = if matches!(
                plan.kind,
                ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
            ) && plan.lanes.len() == 1
            {
                Some(0usize)
            } else if plan.kind == ProgramKind::Mixed && plan.prefill_row >= 0 {
                let idx = plan.prefill_row as usize;
                plan.lanes
                    .get(idx)
                    .filter(|l| matches!(l.phase, PlannedPhase::Prefill { .. }))
                    .map(|_| idx)
            } else {
                None
            };
            if let Some(idx) = prefill_idx {
                if let (Some(lane), Some(view)) = (
                    plan.lanes.get(idx),
                    lane_views.get(idx).and_then(|v| v.as_ref()),
                ) {
                    let query_len = lane_query_len(lane, view);
                    if max_elems >= query_len {
                        out.reserve(max_elems * 4);
                        for i in 0..query_len {
                            out.extend_from_slice(&((view.consumed_tokens + i) as i32).to_le_bytes());
                        }
                        for _ in query_len..max_elems {
                            out.extend_from_slice(&(-1i32).to_le_bytes());
                        }
                        return !out.is_empty();
                    }
                }
            }
            let n = lane_cap.min(max_elems);
            out.reserve(n * 4);
            for i in 0..n {
                let pos = lane_views
                    .get(i)
                    .and_then(|v| v.as_ref())
                    .map(|v| kv_consumed_before_step(v) as i32)
                    .unwrap_or(-1);
                out.extend_from_slice(&pos.to_le_bytes());
            }
            !out.is_empty()
        }
        ValueSource::QueryLength => {
            let n = lane_cap.min(avail_bytes / 4);
            if n == 0 {
                return false;
            }
            out.reserve(n * 4);
            for i in 0..n {
                let q = if let Some(lane) = plan.lanes.get(i) {
                    if let Some(view) = lane_views.get(i).and_then(|v| v.as_ref()) {
                        lane_query_len(lane, view) as i32
                    } else {
                        lane.expected_tokens as i32
                    }
                } else {
                    0
                };
                out.extend_from_slice(&q.to_le_bytes());
            }
            true
        }
        ValueSource::ConsumedTokens => {
            let n = lane_cap.min(avail_bytes / 8);
            if n == 0 {
                return false;
            }
            out.reserve(n * 8);
            for i in 0..n {
                let c = lane_views
                    .get(i)
                    .and_then(|v| v.as_ref())
                    .map(|v| kv_consumed_before_step(v) as i64)
                    .unwrap_or(0);
                out.extend_from_slice(&c.to_le_bytes());
            }
            true
        }
        ValueSource::PageTable => {
            if lane_cap == 0 {
                return false;
            }
            let max_pages_per_seq = avail_bytes / (4 * lane_cap);
            if max_pages_per_seq == 0 {
                return false;
            }
            let total_bytes = lane_cap * max_pages_per_seq * 4;
            out.resize(total_bytes, 0);
            for i in 0..plan.lanes.len().min(lane_cap) {
                if let Some(view) = lane_views.get(i).and_then(|v| v.as_ref()) {
                    let row_byte_base = i * max_pages_per_seq * 4;
                    let mut p = 0usize;
                    for &phys in view.pinned_pages {
                        if p >= max_pages_per_seq {
                            break;
                        }
                        let off = row_byte_base + p * 4;
                        out[off..off + 4].copy_from_slice(&(phys as i32).to_le_bytes());
                        p += 1;
                    }
                    for &pid in view.owned_pages {
                        if p >= max_pages_per_seq {
                            break;
                        }
                        let off = row_byte_base + p * 4;
                        out[off..off + 4].copy_from_slice(&(pid.0 as i32).to_le_bytes());
                        p += 1;
                    }
                }
            }
            !out.is_empty()
        }
        ValueSource::SamplingSeed => {
            let n = lane_cap.min(avail_bytes / 8);
            if n == 0 {
                return false;
            }
            out.reserve(n * 8);
            for i in 0..n {
                let seed = lane_views
                    .get(i)
                    .and_then(|v| v.as_ref())
                    .map(|v| v.seed)
                    .unwrap_or(0);
                out.extend_from_slice(&seed.to_le_bytes());
            }
            true
        }
        ValueSource::SamplingParameters => {
            if avail_bytes == 0 || lane_cap == 0 {
                return false;
            }
            out.resize(32 * lane_cap, 0);
            for (i, lane) in plan.lanes.iter().enumerate().take(lane_cap) {
                if let Some(view) = lane_views.get(i).and_then(|v| v.as_ref()) {
                    let stream_sampling = streams.get(&lane.request_id).map(|st| st.sampling);
                    let temperature = stream_sampling
                        .map(|s| s.temperature)
                        .unwrap_or(view.temperature);
                    let top_p = stream_sampling.map(|s| s.top_p).unwrap_or(view.top_p);
                    let min_p = stream_sampling.map(|s| s.min_p).unwrap_or(0.0);
                    let repetition_penalty = stream_sampling
                        .map(|s| s.repetition_penalty)
                        .unwrap_or(1.0);
                    let presence_penalty =
                        stream_sampling.map(|s| s.presence_penalty).unwrap_or(0.0);
                    let frequency_penalty =
                        stream_sampling.map(|s| s.frequency_penalty).unwrap_or(0.0);
                    let top_k = stream_sampling
                        .map(|s| s.top_k.max(0) as u32)
                        .unwrap_or(view.top_k);
                    let max_output_tokens = view.max_output_tokens as u32;

                    let off = i * 32;
                    out[off..off + 4].copy_from_slice(&temperature.to_le_bytes());
                    out[off + 4..off + 8].copy_from_slice(&top_p.to_le_bytes());
                    out[off + 8..off + 12].copy_from_slice(&min_p.to_le_bytes());
                    out[off + 12..off + 16].copy_from_slice(&repetition_penalty.to_le_bytes());
                    out[off + 16..off + 20].copy_from_slice(&presence_penalty.to_le_bytes());
                    out[off + 20..off + 24].copy_from_slice(&frequency_penalty.to_le_bytes());
                    out[off + 24..off + 28].copy_from_slice(&top_k.to_le_bytes());
                    out[off + 28..off + 32].copy_from_slice(&max_output_tokens.to_le_bytes());
                }
            }
            out.truncate(avail_bytes);
            !out.is_empty()
        }
        ValueSource::GrammarMask => {
            if avail_bytes == 0 {
                return false;
            }
            if let Some(grammar) = plan
                .lanes
                .first()
                .and_then(|l| streams.get(&l.request_id))
                .and_then(|st| st.grammar.as_ref())
            {
                let words = grammar.compute_token_mask(tokenizer);
                out.reserve(words.len() * 4);
                for w in words {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                out.truncate(avail_bytes);
            } else {
                let n = default_grammar_mask.len().min(avail_bytes);
                out.extend_from_slice(&default_grammar_mask[..n]);
            }
            !out.is_empty()
        }
        ValueSource::SpeculativePrefixLimit => {
            let n = lane_cap.min(avail_bytes / 4);
            if n == 0 {
                return false;
            }
            out.reserve(n * 4);
            for i in 0..n {
                let lim = if let Some(lane) = plan.lanes.get(i) {
                    let width = match lane.phase {
                        PlannedPhase::Decode { width } => width.max(1),
                        _ => 0,
                    };
                    if let Some(view) = lane_views.get(i).and_then(|v| v.as_ref()) {
                        let rem = view
                            .max_output_tokens
                            .saturating_sub(view.generated_len + view.inflight_decode_tokens);
                        width.min(rem.max(1)) as i32
                    } else {
                        width as i32
                    }
                } else {
                    0
                };
                out.extend_from_slice(&lim.to_le_bytes());
            }
            true
        }
        ValueSource::ImageTensor => {
            if avail_bytes == 0 {
                return false;
            }
            let Some(first_img) = plan.lanes.iter().find_map(|l| {
                streams
                    .get(&l.request_id)
                    .and_then(|st| st.image_tensor_bytes.as_ref())
            }) else {
                return false;
            };
            let copy_len = first_img.len().min(avail_bytes);
            if copy_len == 0 {
                return false;
            }
            out.extend_from_slice(&first_img[..copy_len]);
            true
        }
        ValueSource::VisionGridThw => {
            if avail_bytes == 0 {
                return false;
            }
            if let Some(grid) = plan.lanes.iter().find_map(|l| {
                streams
                    .get(&l.request_id)
                    .and_then(|st| st.vision_grid_thw.as_deref())
            }) {
                encode_vision_grid_thw(grid, avail_bytes, out);
            } else {
                out.resize(avail_bytes, 0);
            }
            true
        }
        ValueSource::LiveStateRows
        | ValueSource::PrefixStateRow
        | ValueSource::SnapshotStateRow => {
            let n = lane_cap.min(avail_bytes / 4);
            if n == 0 {
                return false;
            }
            out.reserve(n * 4);
            for i in 0..n {
                let row = match src {
                    ValueSource::LiveStateRows => {
                        plan.lanes.get(i).map(|l| l.slot as u32).unwrap_or(0u32)
                    }
                    ValueSource::PrefixStateRow => lane_views
                        .get(i)
                        .and_then(|v| v.as_ref())
                        .map(|v| v.prefix_state_row)
                        .unwrap_or(0u32),
                    ValueSource::SnapshotStateRow => lane_views
                        .get(i)
                        .and_then(|v| v.as_ref())
                        .map(|v| v.snapshot_state_row)
                        .unwrap_or(0u32),
                    _ => unreachable!(),
                };
                out.extend_from_slice(&row.to_le_bytes());
            }
            true
        }
        ValueSource::CoreParameter => {
            let n = lane_cap.min(avail_bytes / 4);
            if n == 0 {
                return false;
            }
            let param_idx = core_parameter_index as usize;
            out.reserve(n * 4);
            for i in 0..n {
                let val = lane_views
                    .get(i)
                    .and_then(|v| v.as_ref())
                    .and_then(|v| v.core_parameters.get(param_idx).copied())
                    .unwrap_or(0.0f32);
                out.extend_from_slice(&val.to_le_bytes());
            }
            true
        }
        _ => false,
    }
}

/// Encode the host-to-GPU staging payload for a single `ValueSource` binding.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn encode_value_source_bytes(
    src: ValueSource,
    core_parameter_index: u32,
    avail_bytes: usize,
    lane_cap: usize,
    plan: &ScheduledPlan,
    scheduler: &UsefulWorkScheduler,
    streams: &HashMap<u64, ActiveStreamState>,
    tokenizer: &NativeTokenizer,
) -> Option<Vec<u8>> {
    let lane_views: Vec<Option<ActiveRequestStageRef<'_>>> = plan
        .lanes
        .iter()
        .map(|l| scheduler.active_request_stage_ref(l.slot, l.request_id, l.generation))
        .collect();
    let default_mask = vec![0xFFu8; tokenizer.vocab_size().div_ceil(32) * 4];
    let mut out = Vec::new();
    if encode_value_source_into(
        src,
        core_parameter_index,
        avail_bytes,
        lane_cap,
        plan,
        &lane_views,
        streams,
        tokenizer,
        &default_mask,
        &mut out,
    )
    .expect("encode_value_source_into")
    {
        Some(out)
    } else {
        None
    }
}

#[inline]
fn is_grammar_mask_default(
    cache: &[(u32, u64, bool)],
    alloc_id: u32,
    byte_offset: u64,
) -> bool {
    cache
        .iter()
        .find(|entry| entry.0 == alloc_id && entry.1 == byte_offset)
        .map(|entry| entry.2)
        .unwrap_or(false)
}

#[inline]
fn set_grammar_mask_default_state(
    cache: &mut Vec<(u32, u64, bool)>,
    alloc_id: u32,
    byte_offset: u64,
    is_default: bool,
) {
    for entry in cache.iter_mut() {
        if entry.0 == alloc_id && entry.1 == byte_offset {
            entry.2 = is_default;
            return;
        }
    }
    cache.push((alloc_id, byte_offset, is_default));
}

trait InputStageSink {
    fn stage_write_with<F>(
        &mut self,
        allocation_id: u32,
        byte_offset: u64,
        len: usize,
        fill: F,
    ) -> Result<(), ForgeError>
    where
        F: FnOnce(&mut [u8]);
}

impl InputStageSink for ProgramExecutor {
    #[inline]
    fn stage_write_with<F>(
        &mut self,
        allocation_id: u32,
        byte_offset: u64,
        len: usize,
        fill: F,
    ) -> Result<(), ForgeError>
    where
        F: FnOnce(&mut [u8]),
    {
        self.stage_input_write_with(allocation_id, byte_offset, len, fill)
    }
}

/// Fast path for `ValueSource::PageTable`: write only active lanes' populated page entries
/// directly into the frame staging buffer while tracking per-lane high-water written page counts
/// so shrinking active lanes and newly inactive lanes always zero any stale page IDs.
#[allow(clippy::too_many_arguments)]
fn stage_page_table_fast(
    sink: &mut impl InputStageSink,
    allocation_id: u32,
    byte_offset: u64,
    avail_bytes: usize,
    lane_cap: usize,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    page_table_written_pages: &mut HashMap<(u32, u64), Vec<usize>>,
) -> Result<bool, ForgeError> {
    if lane_cap == 0 {
        return Ok(false);
    }
    let max_pages_per_seq = avail_bytes / (4 * lane_cap);
    if max_pages_per_seq == 0 {
        return Ok(false);
    }
    let row_stride_bytes = max_pages_per_seq * 4;
    let active_lanes = plan.lanes.len().min(lane_cap);
    let written = page_table_written_pages
        .entry((allocation_id, byte_offset))
        .or_insert_with(|| vec![0usize; lane_cap]);
    if written.len() < lane_cap {
        written.resize(lane_cap, 0);
    }

    for lane_idx in 0..lane_cap {
        let active_view = if lane_idx < active_lanes {
            lane_views.get(lane_idx).and_then(|v| v.as_ref())
        } else {
            None
        };
        let used_pages = active_view.map_or(0, |v| {
            (v.pinned_pages.len() + v.owned_pages.len()).min(max_pages_per_seq)
        });
        let prev_written = written[lane_idx].min(max_pages_per_seq);
        let write_pages = used_pages.max(prev_written);
        if write_pages == 0 {
            continue;
        }
        let dst_offset = byte_offset + (lane_idx * row_stride_bytes) as u64;
        sink.stage_write_with(allocation_id, dst_offset, write_pages * 4, |dst| {
            if let Some(view) = active_view {
                let mut p = 0usize;
                for &phys in view.pinned_pages {
                    if p >= used_pages {
                        break;
                    }
                    let off = p * 4;
                    dst[off..off + 4].copy_from_slice(&(phys as i32).to_le_bytes());
                    p += 1;
                }
                for &pid in view.owned_pages {
                    if p >= used_pages {
                        break;
                    }
                    let off = p * 4;
                    dst[off..off + 4].copy_from_slice(&(pid.0 as i32).to_le_bytes());
                    p += 1;
                }
            }
            if used_pages < write_pages {
                dst[used_pages * 4..write_pages * 4].fill(0);
            }
        })?;
    }

    // Update high-water written counts only after every lane staged cleanly so a staging
    // error never understates stale entries left in the retained GPU allocation.
    for lane_idx in 0..lane_cap {
        let active_view = if lane_idx < active_lanes {
            lane_views.get(lane_idx).and_then(|v| v.as_ref())
        } else {
            None
        };
        written[lane_idx] = active_view.map_or(0, |v| {
            (v.pinned_pages.len() + v.owned_pages.len()).min(max_pages_per_seq)
        });
    }
    Ok(true)
}

/// Fast path for prefill `ValueSource::PromptToken`: write exact little-endian token IDs and
/// trailing zero padding directly into the frame staging buffer with zero scratch copy.
fn stage_prefill_prompt_tokens_fast(
    sink: &mut impl InputStageSink,
    allocation_id: u32,
    byte_offset: u64,
    avail_bytes: usize,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
) -> Result<bool, ForgeError> {
    if avail_bytes < 4 {
        return Ok(false);
    }
    let prefill_idx = if matches!(
        plan.kind,
        ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
    ) && plan.lanes.len() == 1
    {
        Some(0usize)
    } else if plan.kind == ProgramKind::Mixed && plan.prefill_row >= 0 {
        let idx = plan.prefill_row as usize;
        plan.lanes
            .get(idx)
            .filter(|l| matches!(l.phase, PlannedPhase::Prefill { .. }))
            .map(|_| idx)
    } else {
        None
    };
    let Some(pidx) = prefill_idx else {
        return Ok(false);
    };
    let (Some(lane), Some(view)) = (
        plan.lanes.get(pidx),
        lane_views.get(pidx).and_then(|v| v.as_ref()),
    ) else {
        return Ok(false);
    };
    let max_elems = avail_bytes / 4;
    let query_len = lane_query_len(lane, view);
    if max_elems < query_len {
        return Ok(false);
    }
    let slice = &view.prompt_tokens[view.consumed_tokens..view.consumed_tokens + query_len];
    let active_bytes = query_len * 4;
    let total_bytes = max_elems * 4;
    sink.stage_write_with(allocation_id, byte_offset, total_bytes, |dst| {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `u32` has identical little-endian byte layout to `i32`.
            let src_bytes = unsafe {
                std::slice::from_raw_parts(slice.as_ptr() as *const u8, active_bytes)
            };
            dst[..active_bytes].copy_from_slice(src_bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (k, &tok) in slice.iter().enumerate() {
                dst[k * 4..(k + 1) * 4].copy_from_slice(&(tok as i32).to_le_bytes());
            }
        }
        if active_bytes < total_bytes {
            dst[active_bytes..total_bytes].fill(0);
        }
    })?;
    Ok(true)
}

#[derive(Debug, Clone, Copy)]
struct EmbeddingGatherTask {
    allocation_id: u32,
    byte_offset: u64,
    avail_bytes: usize,
    table_id: u32,
    pad_token_id: u32,
    is_scales: bool,
    src: ValueSource,
}

#[derive(Debug, Clone, Copy)]
struct EmbeddingTaskSpan {
    row_count: usize,
    offset: usize,
    len: usize,
}

#[allow(clippy::too_many_arguments)]
fn compute_task_row_ids_into(
    store: &EmbeddingTableStore,
    task: &EmbeddingGatherTask,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    lane_cap: usize,
    prefill_idx: Option<usize>,
    spec_draft_tokens: Option<(&[i32], usize, usize)>,
    row_count: usize,
    ids_buf: &mut [u64],
) -> Result<(), ForgeError> {
    if row_count == 0 {
        return Ok(());
    }
    debug_assert_eq!(ids_buf.len(), row_count);

    if let Some(idx) = prefill_idx {
        if let (Some(lane), Some(view)) = (
            plan.lanes.get(idx),
            lane_views.get(idx).and_then(|v| v.as_ref()),
        ) {
            let qlen = lane_query_len(lane, view);
            let step_tokens =
                &view.prompt_tokens[view.consumed_tokens..view.consumed_tokens + qlen];
            let written = if view.max_ngram_order <= 9 {
                let mut tbuf = [0u32; 8];
                let tlen = view.fill_trailing_tokens_slice(&mut tbuf);
                store.compute_row_ids_into_slice(
                    task.table_id,
                    step_tokens,
                    &tbuf[..tlen],
                    task.pad_token_id,
                    &[],
                    ids_buf,
                )?
            } else {
                let mut tbuf = Vec::new();
                view.fill_trailing_tokens(&mut tbuf);
                store.compute_row_ids_into_slice(
                    task.table_id,
                    step_tokens,
                    &tbuf,
                    task.pad_token_id,
                    &[],
                    ids_buf,
                )?
            };
            debug_assert_eq!(written, row_count);
        }
    } else if let Some((draft_ids, draft_k, spec_lanes)) = spec_draft_tokens {
        let width = draft_k + 1;
        let mut stack_toks = [0u32; 32];
        let mut heap_toks: Vec<u32>;
        let step_toks: &mut [u32] = if width <= stack_toks.len() {
            &mut stack_toks[..width]
        } else {
            heap_toks = vec![0u32; width];
            &mut heap_toks[..width]
        };
        let mut cursor = 0usize;
        let mut heap_tbuf = Vec::new();
        for i in 0..spec_lanes {
            if let Some(view) = lane_views.get(i).and_then(|v| v.as_ref()) {
                step_toks[0] = view.last_token.unwrap_or(task.pad_token_id);
                let row_drafts = &draft_ids[i * draft_k..(i + 1) * draft_k];
                for k in 0..draft_k {
                    let raw = row_drafts[k];
                    step_toks[1 + k] = if raw < 0 {
                        task.pad_token_id
                    } else {
                        raw as u32
                    };
                }
                let written = if view.max_ngram_order <= 9 {
                    let mut tbuf = [0u32; 8];
                    let tlen = view.fill_trailing_tokens_slice(&mut tbuf);
                    store.compute_row_ids_into_slice(
                        task.table_id,
                        step_toks,
                        &tbuf[..tlen],
                        task.pad_token_id,
                        &[],
                        &mut ids_buf[cursor..],
                    )?
                } else {
                    view.fill_trailing_tokens(&mut heap_tbuf);
                    store.compute_row_ids_into_slice(
                        task.table_id,
                        step_toks,
                        &heap_tbuf,
                        task.pad_token_id,
                        &[],
                        &mut ids_buf[cursor..],
                    )?
                };
                cursor += written;
            } else {
                step_toks.fill(task.pad_token_id);
                let written = store.compute_row_ids_into_slice(
                    task.table_id,
                    step_toks,
                    &[],
                    task.pad_token_id,
                    &[],
                    &mut ids_buf[cursor..],
                )?;
                cursor += written;
            }
        }
        debug_assert_eq!(cursor, row_count);
    } else {
        let mut cursor = 0usize;
        let mut heap_tbuf = Vec::new();
        for i in 0..plan.lanes.len().min(lane_cap) {
            if let Some(view) = lane_views.get(i).and_then(|v| v.as_ref()) {
                let tok = view.last_token.unwrap_or(task.pad_token_id);
                let written = if view.max_ngram_order <= 9 {
                    let mut tbuf = [0u32; 8];
                    let tlen = view.fill_trailing_tokens_slice(&mut tbuf);
                    store.compute_row_ids_into_slice(
                        task.table_id,
                        &[tok],
                        &tbuf[..tlen],
                        task.pad_token_id,
                        &[],
                        &mut ids_buf[cursor..],
                    )?
                } else {
                    view.fill_trailing_tokens(&mut heap_tbuf);
                    store.compute_row_ids_into_slice(
                        task.table_id,
                        &[tok],
                        &heap_tbuf,
                        task.pad_token_id,
                        &[],
                        &mut ids_buf[cursor..],
                    )?
                };
                cursor += written;
            }
        }
        debug_assert_eq!(cursor, row_count);
    }
    Ok(())
}

/// Recipe-free gating rule deciding whether `upload_plan_inputs` defers multi-table embedding
/// gathering into `DeferredPipelinedEmbeddings` (for `submit_with_pipelined_embeddings` or
/// `submit_with_fused_draft_and_pipelined_embeddings`):
/// - Requires `allow_pipelined_defer && direct_uma` (strictly idle GPU, disjoint UMA targets);
/// - Always activates for fused single-submission Draft<->Verify (`is_fused_spec_draft`);
/// - Activates for non-fused steps only when `total_rows >= LAYER_PIPELINED_MIN_TOTAL_ROWS`
///   (prefill chunks where SSD gather is 100+ ms; keeps small Decode / 2-phase Speculative on
///   the zero-`waitForEvent` single-CB `gather_embedding_tasks_direct_uma` path!).
#[inline]
fn should_defer_pipelined_embeddings(
    allow_pipelined_defer: bool,
    direct_uma: bool,
    total_rows: usize,
    is_fused_spec_draft: bool,
) -> bool {
    allow_pipelined_defer
        && direct_uma
        && (is_fused_spec_draft || total_rows >= LAYER_PIPELINED_MIN_TOTAL_ROWS)
}

/// Minimum total embedding rows gathered across all tables to activate multi-stage
/// layer-pipelined `MTLSharedEvent` gather (keeps small Decode / 2-phase Speculative on the
/// fast single-CB direct-UMA path with zero `waitForEvent` cross-die command-processor drains,
/// and collapses small fused Draft<->Verify into 1 single `waitForEvent` stage at table 0's
/// `first_use_op`).
const LAYER_PIPELINED_MIN_TOTAL_ROWS: usize = 4096;

struct DeferredPipelinedStage {
    tasks: Vec<(EmbeddingGatherTask, EmbeddingTaskSpan)>,
}

/// Deferred multi-table embedding gather plan executed on CPU concurrently with non-blocking
/// GPU segments gated by `MTLSharedEvent` right before each table's `first_use_op`.
struct DeferredPipelinedEmbeddings {
    stages: Vec<DeferredPipelinedStage>,
    split_ops: Vec<usize>,
    prefill_idx: Option<usize>,
    spec_draft: Option<(Vec<i32>, usize, usize)>,
}

struct ResolvedEmbeddingGatherPlan<'a> {
    prefill_idx: Option<usize>,
    resolved_spec_draft: Option<(&'a [i32], usize, usize)>,
    spans: Vec<EmbeddingTaskSpan>,
    total_rows: usize,
    total_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn resolve_embedding_gather_plan<'a>(
    store: &EmbeddingTableStore,
    tasks: &[EmbeddingGatherTask],
    contract: &GraphContract,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    lane_cap: usize,
    spec_draft_tokens: Option<(&'a [i32], usize)>,
    fused_spec_draft_shape: Option<(usize, usize)>,
) -> Result<ResolvedEmbeddingGatherPlan<'a>, ForgeError> {
    let prefill_idx = if matches!(
        plan.kind,
        ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
    ) && plan.lanes.len() == 1
    {
        Some(0usize)
    } else if plan.kind == ProgramKind::Mixed && plan.prefill_row >= 0 {
        let idx = plan.prefill_row as usize;
        plan.lanes
            .get(idx)
            .filter(|l| matches!(l.phase, PlannedPhase::Prefill { .. }))
            .map(|_| idx)
    } else {
        None
    };

    let resolved_spec_draft: Option<(&[i32], usize, usize)> = if prefill_idx.is_none() {
        match spec_draft_tokens {
            Some((draft_ids, draft_k)) if draft_k > 0 => {
                let spec_lanes = speculative_spec_lanes(contract, plan, lane_cap);
                let needed_drafts = spec_lanes
                    .checked_mul(draft_k)
                    .ok_or_else(|| {
                        ForgeError::Capacity("spec draft token count overflow".to_string())
                    })?;
                if draft_ids.len() < needed_drafts {
                    return Err(ForgeError::Capacity(format!(
                        "spec_draft_tokens slice length ({}) < required spec_lanes ({spec_lanes}) * draft_k ({draft_k}) = {needed_drafts}",
                        draft_ids.len()
                    )));
                }
                Some((draft_ids, draft_k, spec_lanes))
            }
            _ => None,
        }
    } else {
        None
    };

    let step_token_count: usize = if let Some(idx) = prefill_idx {
        if let (Some(lane), Some(view)) = (
            plan.lanes.get(idx),
            lane_views.get(idx).and_then(|v| v.as_ref()),
        ) {
            lane_query_len(lane, view)
        } else {
            0
        }
    } else if let Some((_, draft_k, spec_lanes)) = resolved_spec_draft {
        spec_lanes
            .checked_mul(draft_k + 1)
            .ok_or_else(|| {
                ForgeError::Capacity("speculative embedding token count overflow".to_string())
            })?
    } else if let Some((spec_lanes, draft_k)) = fused_spec_draft_shape.filter(|&(_, k)| k > 0) {
        spec_lanes
            .checked_mul(draft_k + 1)
            .ok_or_else(|| {
                ForgeError::Capacity("fused speculative embedding token count overflow".to_string())
            })?
    } else {
        (0..plan.lanes.len().min(lane_cap))
            .filter(|&i| lane_views.get(i).and_then(|v| v.as_ref()).is_some())
            .count()
    };

    let mut spans = Vec::with_capacity(tasks.len());
    let mut total_bytes = 0usize;
    let mut total_rows = 0usize;
    for task in tasks {
        let per_token = store.row_ids_per_token(task.table_id)?;
        let row_count = step_token_count
            .checked_mul(per_token)
            .ok_or_else(|| ForgeError::Capacity("embedding row_id count overflow".to_string()))?;
        let out_bytes = if row_count == 0 {
            0
        } else {
            let elem_bytes = store.gather_row_bytes(task.table_id, task.is_scales)?;
            let bytes = row_count
                .checked_mul(elem_bytes)
                .ok_or_else(|| ForgeError::Capacity("embedding gather byte overflow".to_string()))?;
            if bytes > task.avail_bytes {
                return Err(ForgeError::Capacity(format!(
                    "{:?} gather ({bytes} B) exceeds target allocation {} available bytes ({} B)",
                    task.src, task.allocation_id, task.avail_bytes
                )));
            }
            bytes
        };
        let offset = total_bytes;
        total_bytes = total_bytes
            .checked_add(out_bytes)
            .ok_or_else(|| ForgeError::Capacity("embedding staging total overflow".to_string()))?;
        total_rows = total_rows
            .checked_add(row_count)
            .ok_or_else(|| ForgeError::Capacity("embedding total row_id overflow".to_string()))?;
        spans.push(EmbeddingTaskSpan {
            row_count,
            offset,
            len: out_bytes,
        });
    }

    Ok(ResolvedEmbeddingGatherPlan {
        prefill_idx,
        resolved_spec_draft,
        spans,
        total_rows,
        total_bytes,
    })
}

/// Compute row IDs for all `tasks` into `all_ids` (parallelized across tables when `tasks.len() > 1`
/// and `total_rows >= 512`).
#[allow(clippy::too_many_arguments)]
fn compute_all_task_row_ids_into(
    store: &EmbeddingTableStore,
    tasks: &[EmbeddingGatherTask],
    spans: &[EmbeddingTaskSpan],
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    lane_cap: usize,
    prefill_idx: Option<usize>,
    resolved_spec_draft: Option<(&[i32], usize, usize)>,
    all_ids: &mut [u64],
) -> Result<(), ForgeError> {
    if tasks.len() > 1 && all_ids.len() >= 512 {
        let mut results: Vec<Result<(), ForgeError>> = Vec::with_capacity(tasks.len());
        thread::scope(|scope| {
            let mut rem_ids = &mut *all_ids;
            let mut handles = Vec::with_capacity(tasks.len());
            for (task, span) in tasks.iter().zip(spans.iter()) {
                let (part_ids, rest_ids) = rem_ids.split_at_mut(span.row_count);
                rem_ids = rest_ids;
                let row_count = span.row_count;
                handles.push(scope.spawn(move || {
                    compute_task_row_ids_into(
                        store,
                        task,
                        plan,
                        lane_views,
                        lane_cap,
                        prefill_idx,
                        resolved_spec_draft,
                        row_count,
                        part_ids,
                    )
                }));
            }
            for h in handles {
                results.push(h.join().unwrap_or_else(|_| {
                    Err(ForgeError::Io(std::io::Error::other(
                        "embedding row_id worker panicked",
                    )))
                }));
            }
        });
        for r in results {
            r?;
        }
        return Ok(());
    }

    let mut id_cursor = 0usize;
    for (task, span) in tasks.iter().zip(spans.iter()) {
        let next_cursor = id_cursor + span.row_count;
        compute_task_row_ids_into(
            store,
            task,
            plan,
            lane_views,
            lane_cap,
            prefill_idx,
            resolved_spec_draft,
            span.row_count,
            &mut all_ids[id_cursor..next_cursor],
        )?;
        id_cursor = next_cursor;
    }
    Ok(())
}

/// Zero-copy direct-to-UMA gather into pairwise-disjoint shared `MTLBuffer` slices of
/// `EmbeddingRows`/`EmbeddingScales` allocations (zero `staging_scratch` growth and zero
/// 48 MiB double-copy!).
#[allow(clippy::too_many_arguments)]
fn gather_embedding_tasks_direct_uma(
    model: &mut NativeModel,
    tasks: &[EmbeddingGatherTask],
    resolved: &ResolvedEmbeddingGatherPlan<'_>,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    lane_cap: usize,
) -> Result<(), ForgeError> {
    if resolved.total_bytes == 0 {
        return Ok(());
    }
    const STACK_TOTAL_ROW_IDS: usize = 512;
    let mut stack_ids = [0u64; STACK_TOTAL_ROW_IDS];
    let mut heap_ids: Vec<u64>;
    let all_ids: &mut [u64] = if resolved.total_rows <= STACK_TOTAL_ROW_IDS {
        &mut stack_ids[..resolved.total_rows]
    } else {
        heap_ids = vec![0u64; resolved.total_rows];
        &mut heap_ids[..resolved.total_rows]
    };

    let uma_spans: Vec<(u32, u64, usize)> = tasks
        .iter()
        .zip(resolved.spans.iter())
        .map(|(t, s)| (t.allocation_id, t.byte_offset, s.len))
        .collect();

    model.with_embedding_store_and_disjoint_alloc_slices_mut(&uma_spans, |store, dst_slices| {
        compute_all_task_row_ids_into(
            store,
            tasks,
            &resolved.spans,
            plan,
            lane_views,
            lane_cap,
            resolved.prefill_idx,
            resolved.resolved_spec_draft,
            all_ids,
        )?;
        let mut reqs: Vec<MultiTableGatherRequest<'_>> = Vec::with_capacity(tasks.len());
        let mut id_off = 0usize;
        for ((task, span), dst_slice) in tasks
            .iter()
            .zip(resolved.spans.iter())
            .zip(dst_slices.iter_mut())
        {
            let ids_slice = &all_ids[id_off..id_off + span.row_count];
            id_off += span.row_count;
            reqs.push(MultiTableGatherRequest {
                table_id: task.table_id,
                row_ids: ids_slice,
                is_scales: task.is_scales,
                dst: dst_slice,
            });
        }
        store.gather_multi_into(&mut reqs)
    })
}

/// Sequentially gather each recipe-free pipelined embedding table stage `0..N` directly into its
/// UMA `MTLBuffer`(s) using the full `GatherWorkerPool`, signaling `stage_guard.signal_next()`
/// immediately once UMA writes complete (BEFORE deferred `RowCache::put`) so GPU executes earlier
/// layers concurrently with both SSD reads and cache insertions!
fn execute_pipelined_embedding_stages(
    model: &mut NativeModel,
    deferred: &DeferredPipelinedEmbeddings,
    spec_draft_override: Option<(&[i32], usize, usize)>,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    lane_cap: usize,
    stage_guard: &mut crate::executor::EventStageGuard<'_>,
) -> Result<(), ForgeError> {
    let spec_ref = spec_draft_override.or_else(|| {
        deferred
            .spec_draft
            .as_ref()
            .map(|(ids, k, lanes)| (ids.as_slice(), *k, *lanes))
    });
    let mut stage_ids: Vec<u64> = Vec::new();
    let mut uma_spans: Vec<(u32, u64, usize)> = Vec::new();

    for stage in &deferred.stages {
        let stage_total_rows: usize = stage.tasks.iter().map(|(_, s)| s.row_count).sum();
        let stage_total_bytes: usize = stage.tasks.iter().map(|(_, s)| s.len).sum();
        if stage_total_bytes > 0 {
            stage_ids.resize(stage_total_rows, 0);
            uma_spans.clear();
            for (t, s) in &stage.tasks {
                uma_spans.push((t.allocation_id, t.byte_offset, s.len));
            }
            let tasks_only: Vec<EmbeddingGatherTask> =
                stage.tasks.iter().map(|(t, _)| *t).collect();
            let spans_only: Vec<EmbeddingTaskSpan> =
                stage.tasks.iter().map(|(_, s)| *s).collect();
            model.with_embedding_store_and_disjoint_alloc_slices_mut(
                &uma_spans,
                |store, dst_slices| {
                    compute_all_task_row_ids_into(
                        store,
                        &tasks_only,
                        &spans_only,
                        plan,
                        lane_views,
                        lane_cap,
                        deferred.prefill_idx,
                        spec_ref,
                        &mut stage_ids[..stage_total_rows],
                    )?;
                    let mut reqs: Vec<MultiTableGatherRequest<'_>> =
                        Vec::with_capacity(stage.tasks.len());
                    let mut id_off = 0usize;
                    for ((task, span), dst_slice) in
                        stage.tasks.iter().zip(dst_slices.iter_mut())
                    {
                        let ids_slice = &stage_ids[id_off..id_off + span.row_count];
                        id_off += span.row_count;
                        reqs.push(MultiTableGatherRequest {
                            table_id: task.table_id,
                            row_ids: ids_slice,
                            is_scales: task.is_scales,
                            dst: dst_slice,
                        });
                    }
                    store.gather_multi_into_with_ready_hook(&mut reqs, || stage_guard.signal_next())
                },
            )?;
        } else {
            stage_guard.signal_next()?;
        }
    }
    Ok(())
}

/// Check whether all non-empty embedding targets are eligible for zero-copy direct-to-UMA write:
/// strictly idle GPU, no `ScratchArena` targets when `--poison-scratch` is active, and pairwise
/// non-overlapping `(allocation_id, byte_offset..byte_offset+len)` ranges.
fn embedding_tasks_can_direct_uma(
    executor: &ProgramExecutor,
    tasks: &[EmbeddingGatherTask],
    spans: &[EmbeddingTaskSpan],
) -> bool {
    if !executor.is_strictly_idle() {
        return false;
    }
    let model = executor.model();
    let poison_scratch = model.config.poison_scratch;
    let mut ranges: Vec<(u32, u64, u64)> = Vec::with_capacity(tasks.len());
    for (task, span) in tasks.iter().zip(spans.iter()) {
        if span.len == 0 {
            continue;
        }
        let Some(alloc) = model.allocation(task.allocation_id) else {
            return false;
        };
        if poison_scratch && alloc.storage_class == StorageClass::ScratchArena {
            return false;
        }
        let Some(end) = task.byte_offset.checked_add(span.len as u64) else {
            return false;
        };
        if end > alloc.buffer.len() as u64 {
            return false;
        }
        for &(pid, pstart, pend) in &ranges {
            if pid == task.allocation_id && task.byte_offset < pend && pstart < end {
                return false;
            }
        }
        ranges.push((task.allocation_id, task.byte_offset, end));
    }
    true
}

/// Gather all bound `EmbeddingRows` / `EmbeddingScales` inputs for the current step into
/// disjoint slices of `scratch_bytes`, returning each task's byte span.
///
/// Computes row IDs inline (stack-allocated up to 512 total rows across all tables) and issues
/// a single unified cross-table [`EmbeddingTableStore::gather_multi_into`] batch on the persistent
/// `GatherWorkerPool` (zero per-step OS thread spawns, 4 KiB-aligned direct DMA, full cross-table
/// NVMe queue-depth sharing).
/// - When `spec_draft_tokens` is `Some((flat_draft_ids, draft_k))` on a non-prefill step,
///   builds `[last_token, d_0, ..., d_{draft_k - 1}]` per lane (padding inactive lanes up to
///   `batch_capacity` with `pad_token_id`) so every verify slot `lane * (K + 1) + k` gets
///   exact rolling n-gram embedding rows in parallel.
#[allow(clippy::too_many_arguments)]
fn gather_embedding_tasks_into_scratch(
    store: &EmbeddingTableStore,
    tasks: &[EmbeddingGatherTask],
    contract: &GraphContract,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    lane_cap: usize,
    spec_draft_tokens: Option<(&[i32], usize)>,
    scratch_bytes: &mut Vec<u8>,
) -> Result<Vec<EmbeddingTaskSpan>, ForgeError> {
    let resolved = resolve_embedding_gather_plan(
        store,
        tasks,
        contract,
        plan,
        lane_views,
        lane_cap,
        spec_draft_tokens,
        None,
    )?;

    if resolved.total_bytes == 0 {
        return Ok(resolved.spans);
    }

    if scratch_bytes.len() < resolved.total_bytes {
        scratch_bytes.resize(resolved.total_bytes, 0);
    }
    let out_buf = &mut scratch_bytes[..resolved.total_bytes];

    const STACK_TOTAL_ROW_IDS: usize = 512;
    let mut stack_ids = [0u64; STACK_TOTAL_ROW_IDS];
    let mut heap_ids: Vec<u64>;
    let all_ids: &mut [u64] = if resolved.total_rows <= STACK_TOTAL_ROW_IDS {
        &mut stack_ids[..resolved.total_rows]
    } else {
        heap_ids = vec![0u64; resolved.total_rows];
        &mut heap_ids[..resolved.total_rows]
    };

    compute_all_task_row_ids_into(
        store,
        tasks,
        &resolved.spans,
        plan,
        lane_views,
        lane_cap,
        resolved.prefill_idx,
        resolved.resolved_spec_draft,
        all_ids,
    )?;

    let mut reqs: Vec<MultiTableGatherRequest<'_>> = Vec::with_capacity(tasks.len());
    let mut rem_dst = out_buf;
    let mut id_off = 0usize;
    for (task, span) in tasks.iter().zip(resolved.spans.iter()) {
        let (part_dst, rest_dst) = rem_dst.split_at_mut(span.len);
        rem_dst = rest_dst;
        let ids_slice = &all_ids[id_off..id_off + span.row_count];
        id_off += span.row_count;
        reqs.push(MultiTableGatherRequest {
            table_id: task.table_id,
            row_ids: ids_slice,
            is_scales: task.is_scales,
            dst: part_dst,
        });
    }
    store.gather_multi_into(&mut reqs)?;
    Ok(resolved.spans)
}

/// Encode `ValueSource::PromptPosition` with `InputIndexing::PackedToken` for `ProgramKind::Speculative`:
/// - For fixed-grid `[batch_capacity, verify_tokens]` graphs (`max_elems >= batch_capacity * verify_tokens`),
///   each active lane `i` occupies exact stride `[i * verify_tokens .. (i + 1) * verify_tokens)` with
///   monotonic positions `base_pos + 0..verify_tokens` (staying aligned with `EmbeddingRows` and `DraftTokens`
///   even if an individual lane's `SpeculativePrefixLimit` is smaller than `verify_tokens`).
/// - For ragged `packed_token_capacity < batch_capacity * verify_tokens` graphs, lanes pack contiguously
///   by each lane's planned `width`.
/// - Trailing / inactive slots up to `max_elems` are padded with `-1i32`.
fn encode_speculative_packed_positions_into(
    verify_tokens: Option<u32>,
    batch_capacity: u64,
    avail_bytes: usize,
    lane_cap: usize,
    plan: &ScheduledPlan,
    lane_views: &[Option<ActiveRequestStageRef<'_>>],
    out: &mut Vec<u8>,
) -> bool {
    let max_elems = avail_bytes / 4;
    out.clear();
    if max_elems == 0 {
        return false;
    }
    let fixed_stride = verify_tokens
        .filter(|&vt| vt > 1)
        .map(|vt| vt as usize)
        .filter(|&vt| {
            let bcap = (batch_capacity as usize).max(plan.lanes.len()).max(1);
            bcap.checked_mul(vt).is_some_and(|need| max_elems >= need)
        });

    out.reserve(max_elems * 4);
    let mut cursor = 0usize;
    for (i, lane) in plan.lanes.iter().enumerate().take(lane_cap) {
        let width = match lane.phase {
            PlannedPhase::Decode { width } => width.max(1),
            _ => 1,
        };
        let stride = fixed_stride.map_or(width, |vt| vt.max(width));
        if let Some(view) = lane_views.get(i).and_then(|v| v.as_ref()) {
            let base_pos = kv_consumed_before_step(view);
            for k in 0..stride {
                if cursor >= max_elems {
                    break;
                }
                out.extend_from_slice(&((base_pos + k) as i32).to_le_bytes());
                cursor += 1;
            }
        } else {
            for _ in 0..stride {
                if cursor >= max_elems {
                    break;
                }
                out.extend_from_slice(&(-1i32).to_le_bytes());
                cursor += 1;
            }
        }
    }
    for _ in cursor..max_elems {
        out.extend_from_slice(&(-1i32).to_le_bytes());
    }
    !out.is_empty()
}

/// Strategy controlling how gathered `EmbeddingRows` / `EmbeddingScales` payloads are
/// delivered to the GPU allocation(s) on the current step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbedUploadMode {
    /// Single-rank execution: write directly into shared UMA Metal buffers when idle.
    DirectUma,
    /// Multi-rank execution with an attached data-plane [`CollectiveTransport`]: gather directly
    /// into Rank 0's shared UMA Metal buffers and broadcast each span to followers over the data
    /// plane (`BroadcastAllocation` + zero-copy RDMA) instead of serializing over TCP control.
    BroadcastRdma,
    /// Multi-rank execution without a data-plane transport: stage into `ExecuteProgram` writes.
    Staged,
}

/// Outcome of [`upload_plan_inputs`].
#[derive(Default)]
struct UploadPlanOutcome {
    deferred: Option<DeferredPipelinedEmbeddings>,
    broadcast_allocations: Vec<(u32, u64, usize)>,
}

/// Stage per-lane host input bindings (`RequestSlot`, `RequestGeneration`, `QueryLength`,
/// `PromptToken`, `PendingToken`, `PromptPosition`, `PageTable`, `ConsumedTokens`, `PrefillRow`,
/// `SamplingSeed`, `SamplingParameters`, `GrammarMask`, `CoreParameter`, `EmbeddingRows`,
/// `EmbeddingScales`) for `program_index` into the upcoming frame's disjoint staging buffer with
/// zero per-step prompt/page-chain cloning and zero redundant full-table copies.
///
/// Output-only `ValueSource::DraftTokens` bindings on `ProgramKind::SpeculativeDraft` and fused
/// `ProgramKind::Speculative` graphs are skipped cleanly (the GPU writes drafted token IDs into
/// that buffer for host readback).
///
/// Returns deferred pipelined stages (single-rank) or direct-UMA `(allocation_id, offset, len)`
/// spans to broadcast over the data-plane `CollectiveTransport` (multi-rank).
#[allow(clippy::too_many_arguments)]
fn upload_plan_inputs(
    executor: &mut ProgramExecutor,
    program_index: usize,
    plan: &ScheduledPlan,
    scheduler: &UsefulWorkScheduler,
    streams: &HashMap<u64, ActiveStreamState>,
    tokenizer: &NativeTokenizer,
    default_grammar_mask: &[u8],
    grammar_mask_is_default: &mut Vec<(u32, u64, bool)>,
    page_table_written_pages: &mut HashMap<(u32, u64), Vec<usize>>,
    scratch_bytes: &mut Vec<u8>,
    spec_draft_tokens: Option<(&[i32], usize)>,
    fused_spec_draft_shape: Option<(usize, usize)>,
    allow_pipelined_defer: bool,
    embed_upload_mode: EmbedUploadMode,
) -> Result<UploadPlanOutcome, ForgeError> {
    upload_plan_inputs_with_vision_override(
        executor,
        program_index,
        plan,
        scheduler,
        streams,
        tokenizer,
        default_grammar_mask,
        grammar_mask_is_default,
        page_table_written_pages,
        scratch_bytes,
        spec_draft_tokens,
        fused_spec_draft_shape,
        None,
        allow_pipelined_defer,
        embed_upload_mode,
    )
}

#[allow(clippy::too_many_arguments)]
fn upload_plan_inputs_with_vision_override(
    executor: &mut ProgramExecutor,
    program_index: usize,
    plan: &ScheduledPlan,
    scheduler: &UsefulWorkScheduler,
    streams: &HashMap<u64, ActiveStreamState>,
    tokenizer: &NativeTokenizer,
    default_grammar_mask: &[u8],
    grammar_mask_is_default: &mut Vec<(u32, u64, bool)>,
    page_table_written_pages: &mut HashMap<(u32, u64), Vec<usize>>,
    scratch_bytes: &mut Vec<u8>,
    spec_draft_tokens: Option<(&[i32], usize)>,
    fused_spec_draft_shape: Option<(usize, usize)>,
    vision_override: Option<VisionBatchOverride<'_>>,
    allow_pipelined_defer: bool,
    embed_upload_mode: EmbedUploadMode,
) -> Result<UploadPlanOutcome, ForgeError> {
    let mut has_tiered_slab_slot = false;
    let outcome = upload_plan_inputs_inner(
        executor,
        program_index,
        plan,
        scheduler,
        streams,
        tokenizer,
        default_grammar_mask,
        grammar_mask_is_default,
        page_table_written_pages,
        scratch_bytes,
        spec_draft_tokens,
        fused_spec_draft_shape,
        vision_override,
        allow_pipelined_defer,
        embed_upload_mode,
        &mut has_tiered_slab_slot,
    )?;
    if has_tiered_slab_slot {
        executor.bind_tiered_slab_slots(program_index)?;
    }
    Ok(outcome)
}

#[allow(clippy::too_many_arguments)]
fn upload_plan_inputs_inner(
    executor: &mut ProgramExecutor,
    program_index: usize,
    plan: &ScheduledPlan,
    scheduler: &UsefulWorkScheduler,
    streams: &HashMap<u64, ActiveStreamState>,
    tokenizer: &NativeTokenizer,
    default_grammar_mask: &[u8],
    grammar_mask_is_default: &mut Vec<(u32, u64, bool)>,
    page_table_written_pages: &mut HashMap<(u32, u64), Vec<usize>>,
    scratch_bytes: &mut Vec<u8>,
    spec_draft_tokens: Option<(&[i32], usize)>,
    fused_spec_draft_shape: Option<(usize, usize)>,
    vision_override: Option<VisionBatchOverride<'_>>,
    allow_pipelined_defer: bool,
    embed_upload_mode: EmbedUploadMode,
    has_tiered_slab_slot: &mut bool,
) -> Result<UploadPlanOutcome, ForgeError> {
    let (num_inputs, contract_verify_tokens, contract_batch_cap) = {
        let contract = &executor.model().programs()[program_index].contract;
        (
            contract.inputs.len(),
            contract.verify_tokens,
            contract.batch_capacity,
        )
    };
    let lane_cap = executor.model().transport.lane_capacity;
    let lane_views: Vec<Option<ActiveRequestStageRef<'_>>> = plan
        .lanes
        .iter()
        .map(|l| scheduler.active_request_stage_ref(l.slot, l.request_id, l.generation))
        .collect();
    let mut embedding_tasks: Vec<EmbeddingGatherTask> = Vec::new();

    for idx in 0..num_inputs {
        let binding = executor.model().programs()[program_index]
            .contract
            .inputs[idx];
        let src = ValueSource::try_from(binding.source).unwrap_or(ValueSource::Unspecified);
        if src == ValueSource::DraftTokens {
            continue;
        }
        if src == ValueSource::TieredSlabSlot {
            *has_tiered_slab_slot = true;
            continue;
        }
        let indexing = InputIndexing::try_from(binding.indexing).unwrap_or(InputIndexing::Unspecified);
        let avail_bytes = executor
            .model()
            .allocation(binding.allocation_id)
            .map(|a| a.buffer.len().saturating_sub(binding.byte_offset as usize))
            .unwrap_or(0);
        // Fast path 1: GrammarMask — skip redundant 16–32 KiB all-0xFF staging on unconstrained
        // steps once the GPU buffer has already been initialized to all-0xFF.
        if src == ValueSource::GrammarMask && avail_bytes > 0 {
            let has_grammar = plan
                .lanes
                .first()
                .and_then(|l| streams.get(&l.request_id))
                .and_then(|st| st.grammar.as_ref())
                .is_some();
            if !has_grammar {
                if !is_grammar_mask_default(
                    grammar_mask_is_default,
                    binding.allocation_id,
                    binding.byte_offset,
                ) {
                    let n = default_grammar_mask.len().min(avail_bytes);
                    if n > 0 {
                        executor.stage_input_write(
                            binding.allocation_id,
                            binding.byte_offset,
                            &default_grammar_mask[..n],
                        )?;
                    }
                    set_grammar_mask_default_state(
                        grammar_mask_is_default,
                        binding.allocation_id,
                        binding.byte_offset,
                        true,
                    );
                }
                continue;
            }
            set_grammar_mask_default_state(
                grammar_mask_is_default,
                binding.allocation_id,
                binding.byte_offset,
                false,
            );
        } else if src == ValueSource::ImageTensor && avail_bytes > 0 {
            let img_slice = vision_override.map(|ov| ov.image_bytes).or_else(|| {
                plan.lanes.iter().find_map(|l| {
                    streams
                        .get(&l.request_id)
                        .and_then(|st| st.image_tensor_bytes.as_deref())
                })
            });
            if let Some(first_img) = img_slice {
                let copy_len = first_img.len().min(avail_bytes);
                if copy_len > 0 {
                    executor.stage_input_write(
                        binding.allocation_id,
                        binding.byte_offset,
                        &first_img[..copy_len],
                    )?;
                }
            }
            continue;
        } else if src == ValueSource::VisionGridThw && avail_bytes > 0 && vision_override.is_some()
        {
            encode_vision_grid_thw(vision_override.unwrap().grid_thw, avail_bytes, scratch_bytes);
            executor.stage_input_write(
                binding.allocation_id,
                binding.byte_offset,
                scratch_bytes,
            )?;
            continue;
        } else if src == ValueSource::PageTable
            && stage_page_table_fast(
                executor,
                binding.allocation_id,
                binding.byte_offset,
                avail_bytes,
                lane_cap,
                plan,
                &lane_views,
                page_table_written_pages,
            )?
        {
            continue;
        } else if src == ValueSource::PromptToken
            && stage_prefill_prompt_tokens_fast(
                executor,
                binding.allocation_id,
                binding.byte_offset,
                avail_bytes,
                plan,
                &lane_views,
            )?
        {
            continue;
        } else if matches!(src, ValueSource::EmbeddingRows | ValueSource::EmbeddingScales) {
            if avail_bytes > 0 {
                embedding_tasks.push(EmbeddingGatherTask {
                    allocation_id: binding.allocation_id,
                    byte_offset: binding.byte_offset,
                    avail_bytes,
                    table_id: binding.embedding_table_id,
                    pad_token_id: binding.padding.max(0) as u32,
                    is_scales: src == ValueSource::EmbeddingScales,
                    src,
                });
            }
            continue;
        }

        let has_bytes = if src == ValueSource::PromptPosition
            && plan.kind == ProgramKind::Speculative
            && indexing == InputIndexing::PackedToken
        {
            encode_speculative_packed_positions_into(
                contract_verify_tokens,
                contract_batch_cap,
                avail_bytes,
                lane_cap,
                plan,
                &lane_views,
                scratch_bytes,
            )
        } else {
            encode_value_source_into(
                src,
                binding.core_parameter_index,
                avail_bytes,
                lane_cap,
                plan,
                &lane_views,
                streams,
                tokenizer,
                default_grammar_mask,
                scratch_bytes,
            )?
        };
        if has_bytes && !scratch_bytes.is_empty() {
            executor.stage_input_write(
                binding.allocation_id,
                binding.byte_offset,
                scratch_bytes,
            )?;
        }
    }

    if !embedding_tasks.is_empty() {
        let resolved = {
            let model = executor.model();
            let store = model.embedding_store().ok_or_else(|| {
                let first = embedding_tasks[0];
                ForgeError::Contract(format!(
                    "graph binds {:?} for embedding_table_id {}, but EmbeddingTableStore is not open",
                    first.src, first.table_id
                ))
            })?;
            let contract = &model.programs()[program_index].contract;
            resolve_embedding_gather_plan(
                store,
                &embedding_tasks,
                contract,
                plan,
                &lane_views,
                lane_cap,
                spec_draft_tokens,
                fused_spec_draft_shape,
            )?
        };

        if resolved.total_bytes > 0 {
            let direct_uma = matches!(
                embed_upload_mode,
                EmbedUploadMode::DirectUma | EmbedUploadMode::BroadcastRdma
            ) && embedding_tasks_can_direct_uma(
                executor,
                &embedding_tasks,
                &resolved.spans,
            );

            // Recipe-free Layer-Pipelined `MTLSharedEvent` Gather:
            // - For small fused Draft<->Verify (`total_rows < LAYER_PIPELINED_MIN_TOTAL_ROWS`),
            //   collapse ALL tables into 1 single `waitForEvent` stage at `stages[0].first_use_op`
            //   (all tables gathered together in 1 parallel `GatherWorkerPool` batch during Layer 0,
            //   signaling 1 `embed_ready` event before deferred `RowCache::put`, followed by ONE
            //   uninterrupted CB for all remaining layers + commit!).
            // - For large batches (`total_rows >= LAYER_PIPELINED_MIN_TOTAL_ROWS`, e.g. prefill),
            //   keep full multi-stage `N >= 2` pipelining.
            // - For small non-fused Decode / 2-phase Speculative (`total_rows < 4096`), stay on
            //   the zero-`waitForEvent` single-CB `gather_embedding_tasks_direct_uma` path!
            let is_fused_spec_draft = fused_spec_draft_shape.is_some();
            let wants_pipelined_defer = should_defer_pipelined_embeddings(
                allow_pipelined_defer,
                direct_uma && embed_upload_mode == EmbedUploadMode::DirectUma,
                resolved.total_rows,
                is_fused_spec_draft,
            );
            if wants_pipelined_defer {
                let prog = &executor.model().programs()[program_index];
                if !prog.quench_program.is_empty() && !prog.embedding_pipeline_stages.is_empty() {
                    if is_fused_spec_draft && resolved.total_rows < LAYER_PIPELINED_MIN_TOTAL_ROWS {
                        let all_active_tasks: Vec<(EmbeddingGatherTask, EmbeddingTaskSpan)> =
                            embedding_tasks
                                .iter()
                                .zip(resolved.spans.iter())
                                .filter(|(_, s)| s.len > 0)
                                .map(|(&t, &s)| (t, s))
                                .collect();
                        if !all_active_tasks.is_empty() {
                            return Ok(UploadPlanOutcome {
                                deferred: Some(DeferredPipelinedEmbeddings {
                                    stages: vec![DeferredPipelinedStage {
                                        tasks: all_active_tasks,
                                    }],
                                    split_ops: vec![prog.embedding_pipeline_stages[0].first_use_op],
                                    prefill_idx: resolved.prefill_idx,
                                    spec_draft: None,
                                }),
                                broadcast_allocations: Vec::new(),
                            });
                        }
                    } else if prog.embedding_pipeline_stages.len() >= 2 {
                        let mut stage_buckets: Vec<DeferredPipelinedStage> =
                            Vec::with_capacity(prog.embedding_pipeline_stages.len());
                        let mut split_ops: Vec<usize> =
                            Vec::with_capacity(prog.embedding_pipeline_stages.len());
                        let mut matched_tasks = 0usize;
                        let active_task_count = resolved.spans.iter().filter(|s| s.len > 0).count();

                        for st in &prog.embedding_pipeline_stages {
                            let mut tasks_for_stage = Vec::new();
                            for (task, span) in embedding_tasks.iter().zip(resolved.spans.iter()) {
                                if span.len > 0 && task.table_id == st.table_id {
                                    tasks_for_stage.push((*task, *span));
                                    matched_tasks += 1;
                                }
                            }
                            if !tasks_for_stage.is_empty() {
                                stage_buckets.push(DeferredPipelinedStage {
                                    tasks: tasks_for_stage,
                                });
                                split_ops.push(st.first_use_op);
                            }
                        }

                        if matched_tasks == active_task_count && stage_buckets.len() >= 2 {
                            return Ok(UploadPlanOutcome {
                                deferred: Some(DeferredPipelinedEmbeddings {
                                    stages: stage_buckets,
                                    split_ops,
                                    prefill_idx: resolved.prefill_idx,
                                    spec_draft: resolved
                                        .resolved_spec_draft
                                        .map(|(ids, k, lanes)| (ids.to_vec(), k, lanes)),
                                }),
                                broadcast_allocations: Vec::new(),
                            });
                        }
                    }
                }
            }

            if is_fused_spec_draft {
                return Err(ForgeError::Contract(
                    "fused Draft<->Verify speculative program requires idle direct-UMA layer-pipelined embedding deferral"
                        .to_string(),
                ));
            }

            if direct_uma {
                // Zero-copy Direct-to-UMA gather: writes straight into shared UMA `MTLBuffer`
                // slices with zero `staging_scratch` growth and zero 48 MiB+ double-copy!
                gather_embedding_tasks_direct_uma(
                    executor.model_mut(),
                    &embedding_tasks,
                    &resolved,
                    plan,
                    &lane_views,
                    lane_cap,
                )?;
                if embed_upload_mode == EmbedUploadMode::BroadcastRdma {
                    let broadcast_allocations = embedding_tasks
                        .iter()
                        .zip(resolved.spans.iter())
                        .filter(|(_, span)| span.len > 0)
                        .map(|(task, span)| (task.allocation_id, task.byte_offset, span.len))
                        .collect();
                    return Ok(UploadPlanOutcome {
                        deferred: None,
                        broadcast_allocations,
                    });
                }
            } else {
                // Fallback staged path when GPU has in-flight frames, `--poison-scratch`
                // targets a `ScratchArena` allocation, or no data-plane transport is attached.
                let spans = {
                    let model = executor.model();
                    let store = model.embedding_store().unwrap();
                    let contract = &model.programs()[program_index].contract;
                    gather_embedding_tasks_into_scratch(
                        store,
                        &embedding_tasks,
                        contract,
                        plan,
                        &lane_views,
                        lane_cap,
                        spec_draft_tokens,
                        scratch_bytes,
                    )?
                };
                for (task, span) in embedding_tasks.iter().zip(spans.iter()) {
                    if span.len > 0 {
                        let payload = &scratch_bytes[span.offset..span.offset + span.len];
                        executor.stage_input_write(
                            task.allocation_id,
                            task.byte_offset,
                            payload,
                        )?;
                    }
                }
            }
        }
    }
    Ok(UploadPlanOutcome::default())
}

fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ============================================================================
// Diffusion Iterative Runner (Zero Domain Math; Pure ValueSource Staging + Replay)
// ============================================================================

/// Parse an OpenAI-style `"WxH"` resolution string (e.g. `"1024x1024"`).
pub fn parse_size_string(size: &str) -> Result<(u32, u32), ForgeError> {
    let trimmed = size.trim();
    let (w_str, h_str) = trimmed
        .split_once('x')
        .or_else(|| trimmed.split_once('X'))
        .ok_or_else(|| {
            ForgeError::InvalidRequest(format!(
                "invalid size `{size}` (expected \"WxH\" or \"auto\")"
            ))
        })?;
    let w: u32 = w_str.trim().parse().map_err(|_| {
        ForgeError::InvalidRequest(format!("invalid width in size `{size}`"))
    })?;
    let h: u32 = h_str.trim().parse().map_err(|_| {
        ForgeError::InvalidRequest(format!("invalid height in size `{size}`"))
    })?;
    if w == 0 || h == 0 {
        return Err(ForgeError::InvalidRequest(format!(
            "size `{size}` dimensions must be > 0"
        )));
    }
    Ok((w, h))
}

/// Resolve the target prepared [`MediaBucketSpec`] for a diffusion request.
///
/// - When `requested_size` is `None` or `Some("auto")`:
///   - If `reference_dims` is `Some((rw, rh))` (image editing), snaps to the nearest prepared
///     bucket by aspect-ratio and log-area distance.
///   - Otherwise returns `buckets[default_bucket_index]`.
/// - When `requested_size` is `Some("WxH")`:
///   - Returns an exact `(width, height)` match if present, otherwise snaps to the nearest
///     prepared bucket by aspect ratio + area distance (tie-broken by `bucket_index`).
pub fn snap_media_bucket<'a>(
    diff: &'a DiffusionContract,
    requested_size: Option<&str>,
    reference_dims: Option<(u32, u32)>,
) -> Result<&'a MediaBucketSpec, ForgeError> {
    if diff.buckets.is_empty() {
        return Err(ForgeError::Contract(
            "DiffusionContract declares no MediaBucketSpec entries".to_string(),
        ));
    }
    let normalized = requested_size.map(str::trim).filter(|s| !s.is_empty());
    let target_dims = match normalized {
        None => match reference_dims {
            Some(dims) => Some(dims),
            None => {
                return diff
                    .buckets
                    .get(diff.default_bucket_index as usize)
                    .or_else(|| diff.buckets.first())
                    .ok_or_else(|| {
                        ForgeError::Contract("DiffusionContract default_bucket_index out of bounds".to_string())
                    });
            }
        },
        Some(s) if s.eq_ignore_ascii_case("auto") => match reference_dims {
            Some(dims) => Some(dims),
            None => {
                return diff
                    .buckets
                    .get(diff.default_bucket_index as usize)
                    .or_else(|| diff.buckets.first())
                    .ok_or_else(|| {
                        ForgeError::Contract("DiffusionContract default_bucket_index out of bounds".to_string())
                    });
            }
        },
        Some(s) => Some(parse_size_string(s)?),
    };

    let (tw, th) = target_dims.expect("target_dims is Some");
    if let Some(exact) = diff
        .buckets
        .iter()
        .find(|b| b.width == tw && b.height == th)
    {
        return Ok(exact);
    }

    let req_ar = f64::from(tw) / f64::from(th);
    let req_area = f64::from(tw) * f64::from(th);
    let mut best: Option<(&MediaBucketSpec, f64)> = None;
    for b in &diff.buckets {
        if b.width == 0 || b.height == 0 {
            continue;
        }
        let b_ar = f64::from(b.width) / f64::from(b.height);
        let b_area = f64::from(b.width) * f64::from(b.height);
        let ar_dist = (b_ar / req_ar).ln().abs();
        let area_dist = (b_area / req_area).ln().abs();
        let score = ar_dist * 4.0 + area_dist;
        match best {
            None => best = Some((b, score)),
            Some((cur_b, cur_score)) => {
                if score < cur_score
                    || ((score - cur_score).abs() < 1e-12 && b.bucket_index < cur_b.bucket_index)
                {
                    best = Some((b, score));
                }
            }
        }
    }
    best.map(|(b, _)| b).ok_or_else(|| {
        ForgeError::InvalidRequest("no visual MediaBucketSpec available for resolution snap".to_string())
    })
}

/// Resolve the target prepared [`MediaBucketSpec`] for a video or audio-video diffusion request
/// across spatial `(width, height)`, frame count / duration, and frame rate.
///
/// - When all of `requested_size` (`None` or `"auto"`), `requested_frames`, `requested_seconds`,
///   and `requested_fps` are omitted, selects `buckets[default_bucket_index]`.
/// - Otherwise scores every visual bucket (`width > 0 && height > 0 && frames > 0`) by weighted
///   log-distance across every requested dimension (exact matches score `0.0`), tie-broken
///   deterministically by ascending `bucket_index`.
pub fn snap_video_media_bucket<'a>(
    diff: &'a DiffusionContract,
    requested_size: Option<&str>,
    requested_frames: Option<u32>,
    requested_seconds: Option<f64>,
    requested_fps: Option<f64>,
) -> Result<&'a MediaBucketSpec, ForgeError> {
    if diff.buckets.is_empty() {
        return Err(ForgeError::Contract(
            "DiffusionContract declares no MediaBucketSpec entries".to_string(),
        ));
    }
    if requested_frames == Some(0) {
        return Err(ForgeError::InvalidRequest(
            "video `frames` must be >= 1".to_string(),
        ));
    }
    if let Some(secs) = requested_seconds {
        if !secs.is_finite() || secs <= 0.0 {
            return Err(ForgeError::InvalidRequest(
                "video `seconds` must be finite and > 0".to_string(),
            ));
        }
    }
    if let Some(fps) = requested_fps {
        if !fps.is_finite() || fps <= 0.0 {
            return Err(ForgeError::InvalidRequest(
                "video `fps` must be finite and > 0".to_string(),
            ));
        }
    }
    let normalized_size = requested_size
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
    let target_dims = match normalized_size {
        Some(s) => Some(parse_size_string(s)?),
        None => None,
    };

    if target_dims.is_none()
        && requested_frames.is_none()
        && requested_seconds.is_none()
        && requested_fps.is_none()
    {
        return diff
            .buckets
            .get(diff.default_bucket_index as usize)
            .or_else(|| diff.buckets.first())
            .ok_or_else(|| {
                ForgeError::Contract(
                    "DiffusionContract default_bucket_index out of bounds".to_string(),
                )
            });
    }

    let mut best: Option<(&MediaBucketSpec, f64)> = None;
    for b in &diff.buckets {
        if b.width == 0 || b.height == 0 || b.frames == 0 {
            continue;
        }
        let mut score = 0.0f64;
        if let Some((tw, th)) = target_dims {
            let req_ar = f64::from(tw) / f64::from(th);
            let req_area = f64::from(tw) * f64::from(th);
            let b_ar = f64::from(b.width) / f64::from(b.height);
            let b_area = f64::from(b.width) * f64::from(b.height);
            let ar_dist = (b_ar / req_ar).ln().abs();
            let area_dist = (b_area / req_area).ln().abs();
            score += ar_dist * 4.0 + area_dist;
        }
        let b_fps = if b.fps_numerator > 0 && b.fps_denominator > 0 {
            Some(f64::from(b.fps_numerator) / f64::from(b.fps_denominator))
        } else {
            None
        };
        if let Some(tf) = requested_frames {
            score += (f64::from(b.frames) / f64::from(tf)).ln().abs() * 3.0;
        } else if let Some(ts) = requested_seconds {
            if let Some(fps) = b_fps {
                let b_secs = f64::from(b.frames) / fps;
                score += (b_secs / ts).ln().abs() * 3.0;
            } else {
                score += 1e3;
            }
        }
        if let Some(rf) = requested_fps {
            if let Some(fps) = b_fps {
                score += (fps / rf).ln().abs() * 2.0;
            } else {
                score += 1e3;
            }
        }
        match best {
            None => best = Some((b, score)),
            Some((cur_b, cur_score)) => {
                if score < cur_score
                    || ((score - cur_score).abs() < 1e-12 && b.bucket_index < cur_b.bucket_index)
                {
                    best = Some((b, score));
                }
            }
        }
    }
    best.map(|(b, _)| b).ok_or_else(|| {
        ForgeError::InvalidRequest("no video MediaBucketSpec available for bucket selection".to_string())
    })
}

#[cfg(feature = "media-io")]
struct TempMp4DirGuard {
    dir: std::path::PathBuf,
    file: std::path::PathBuf,
}

#[cfg(feature = "media-io")]
impl TempMp4DirGuard {
    /// Create a private `0o700` per-request temporary directory with a 128-bit CSPRNG name
    /// (failing on `EEXIST` and retrying up to 8 times) and return `out.mp4` inside it.
    ///
    /// macOS `AVAssetWriter` requires a file URL and fails if the destination `.mp4` already
    /// exists, so isolating `out.mp4` inside an exclusively-created `0o700` random directory
    /// eliminates predictable-path symlink/TOCTOU races while remaining compatible with
    /// `AVAssetWriter`.
    fn create() -> Result<Self, ForgeError> {
        #[cfg(unix)]
        use std::os::unix::fs::DirBuilderExt;
        let base = std::env::temp_dir();
        let mut last_err = None;
        for _ in 0..8 {
            let token = crate::server_transport::random_hex(16);
            let dir = base.join(format!("superalloy_mp4_{token}"));
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            builder.mode(0o700);
            match builder.create(&dir) {
                Ok(()) => {
                    let file = dir.join("out.mp4");
                    return Ok(Self { dir, file });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some(e);
                    continue;
                }
                Err(e) => return Err(ForgeError::Io(e)),
            }
        }
        Err(ForgeError::Io(last_err.unwrap_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "failed to create unique private temp directory for MP4 muxing",
            )
        })))
    }
}

#[cfg(feature = "media-io")]
impl Drop for TempMp4DirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.file);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Convert raw UMA pixel frames (`RGB8` or `RGBA8`) plus optional PCM audio (`PcmF32le` or
/// `PcmS16le`, mono or stereo) into an H.264 + AAC `.mp4` container byte buffer via
/// `superalloy_quench::media::write_mp4_h264_aac`.
///
/// Fails closed with [`ForgeError::NotImplemented`] when compiled without `--features media-io`
/// so default builds carry zero multimedia framework linkage.
#[allow(clippy::too_many_arguments)]
pub fn encode_video_mp4(
    pixel_format: MediaPixelFormat,
    pixels: &[u8],
    width: u32,
    height: u32,
    frames: u32,
    fps_numerator: u32,
    fps_denominator: u32,
    audio_format: AudioPcmFormat,
    audio_bytes: Option<&[u8]>,
    audio_sample_rate_hz: u32,
    audio_channels: u32,
    output_format: &str,
) -> Result<(Vec<u8>, &'static str), ForgeError> {
    let fmt_lower = output_format.trim().to_ascii_lowercase();
    if fmt_lower != "mp4" {
        return Err(ForgeError::InvalidRequest(format!(
            "unsupported video output_format `{fmt_lower}` (supported: mp4)"
        )));
    }
    if width < 16 || width % 2 != 0 || height < 16 || height % 2 != 0 {
        return Err(ForgeError::InvalidRequest(format!(
            "video dimensions must be even and >= 16 for H.264 muxing (got {width}x{height})"
        )));
    }
    if frames == 0 {
        return Err(ForgeError::InvalidRequest(
            "video frame count must be >= 1".to_string(),
        ));
    }
    if fps_numerator == 0 || fps_denominator == 0 {
        return Err(ForgeError::Contract(format!(
            "video bucket requires positive fps_numerator/fps_denominator (got {fps_numerator}/{fps_denominator})"
        )));
    }
    let fps = f64::from(fps_numerator) / f64::from(fps_denominator);
    if !fps.is_finite() || fps <= 0.0 {
        return Err(ForgeError::Contract(format!(
            "video fps must be finite and > 0 (got {fps})"
        )));
    }

    let total_pixels = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(frames as usize))
        .ok_or_else(|| ForgeError::InvalidRequest("video frame dimensions overflow".to_string()))?;

    let rgb_frames: Cow<'_, [u8]> = match pixel_format {
        MediaPixelFormat::Rgb8 => {
            let expected = total_pixels
                .checked_mul(3)
                .ok_or_else(|| ForgeError::InvalidRequest("RGB8 byte size overflow".to_string()))?;
            if pixels.len() != expected {
                return Err(ForgeError::Contract(format!(
                    "RGB8 video buffer length {} != expected {expected} ({width}x{height}x{frames}x3)",
                    pixels.len()
                )));
            }
            Cow::Borrowed(pixels)
        }
        MediaPixelFormat::Rgba8 => {
            let expected = total_pixels
                .checked_mul(4)
                .ok_or_else(|| ForgeError::InvalidRequest("RGBA8 byte size overflow".to_string()))?;
            if pixels.len() != expected {
                return Err(ForgeError::Contract(format!(
                    "RGBA8 video buffer length {} != expected {expected} ({width}x{height}x{frames}x4)",
                    pixels.len()
                )));
            }
            let mut rgb = Vec::with_capacity(total_pixels * 3);
            for px in pixels.chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
            Cow::Owned(rgb)
        }
        other => {
            return Err(ForgeError::InvalidRequest(format!(
                "pixel format {other:?} is not supported for MP4 video muxing"
            )));
        }
    };

    let audio_pcm: Option<Vec<f32>> = match audio_bytes {
        None | Some(&[]) => None,
        Some(raw) => {
            if audio_sample_rate_hz == 0 {
                return Err(ForgeError::Contract(
                    "audio_sample_rate_hz must be > 0 when audio_bytes is present".to_string(),
                ));
            }
            if audio_channels != 1 && audio_channels != 2 {
                return Err(ForgeError::Contract(format!(
                    "audio_channels must be 1 (mono) or 2 (stereo) for AAC muxing (got {audio_channels})"
                )));
            }
            let ch = audio_channels as usize;
            match audio_format {
                AudioPcmFormat::PcmF32le => {
                    let frame_stride = ch * 4;
                    if raw.len() % frame_stride != 0 {
                        return Err(ForgeError::Contract(format!(
                            "PcmF32le audio byte length {} is not a multiple of {frame_stride} ({audio_channels} ch x 4 B)",
                            raw.len()
                        )));
                    }
                    let num_frames = raw.len() / frame_stride;
                    let mut stereo = Vec::with_capacity(num_frames * 2);
                    if ch == 2 {
                        for chunk in raw.chunks_exact(4) {
                            stereo.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                        }
                    } else {
                        for chunk in raw.chunks_exact(4) {
                            let s = f32::from_le_bytes(chunk.try_into().unwrap());
                            stereo.push(s);
                            stereo.push(s);
                        }
                    }
                    Some(stereo)
                }
                AudioPcmFormat::PcmS16le => {
                    let frame_stride = ch * 2;
                    if raw.len() % frame_stride != 0 {
                        return Err(ForgeError::Contract(format!(
                            "PcmS16le audio byte length {} is not a multiple of {frame_stride} ({audio_channels} ch x 2 B)",
                            raw.len()
                        )));
                    }
                    let num_frames = raw.len() / frame_stride;
                    let mut stereo = Vec::with_capacity(num_frames * 2);
                    if ch == 2 {
                        for chunk in raw.chunks_exact(2) {
                            let s = (f32::from(i16::from_le_bytes(chunk.try_into().unwrap()))
                                / 32768.0)
                                .clamp(-1.0, 1.0);
                            stereo.push(s);
                        }
                    } else {
                        for chunk in raw.chunks_exact(2) {
                            let s = (f32::from(i16::from_le_bytes(chunk.try_into().unwrap()))
                                / 32768.0)
                                .clamp(-1.0, 1.0);
                            stereo.push(s);
                            stereo.push(s);
                        }
                    }
                    Some(stereo)
                }
                AudioPcmFormat::Unspecified => {
                    return Err(ForgeError::Contract(
                        "AudioPcmFormat::Unspecified cannot be muxed when audio_bytes is present"
                            .to_string(),
                    ));
                }
            }
        }
    };

    #[cfg(feature = "media-io")]
    {
        let mut cfg = superalloy_quench::media::Mp4MuxConfig::new(width, height, fps);
        if audio_pcm.is_some() {
            cfg.audio_sample_rate = audio_sample_rate_hz;
        }
        // AVAssetWriter requires a file URL on macOS; isolate output inside a 0o700 CSPRNG dir.
        let guard = TempMp4DirGuard::create()?;
        superalloy_quench::media::write_mp4_h264_aac(
            &guard.file,
            &rgb_frames,
            audio_pcm.as_deref(),
            &cfg,
        )?;
        let mp4_bytes = std::fs::read(&guard.file)?;
        drop(guard);
        Ok((mp4_bytes, "video/mp4"))
    }

    #[cfg(not(feature = "media-io"))]
    {
        let _ = (&rgb_frames, &audio_pcm, fps);
        Err(ForgeError::NotImplemented(
            "MP4 video muxing requires compiling superalloy-forge with `--features media-io`"
                .to_string(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_diffusion_media_output(
    pixel_format: MediaPixelFormat,
    pixels: &[u8],
    width: u32,
    height: u32,
    frames: u32,
    fps_numerator: u32,
    fps_denominator: u32,
    audio_format: AudioPcmFormat,
    audio_bytes: Option<&[u8]>,
    audio_sample_rate_hz: u32,
    audio_channels: u32,
    output_format: &str,
) -> Result<(Vec<u8>, &'static str), ForgeError> {
    if output_format.trim().eq_ignore_ascii_case("mp4") {
        encode_video_mp4(
            pixel_format,
            pixels,
            width,
            height,
            frames,
            fps_numerator,
            fps_denominator,
            audio_format,
            audio_bytes,
            audio_sample_rate_hz,
            audio_channels,
            output_format,
        )
    } else {
        encode_media_pixels(pixel_format, pixels, width, height, output_format)
    }
}

/// Encode raw UMA pixel bytes (`RGB8` or `RGBA8`) into PNG, JPEG, or WebP via the `image` crate.
pub fn encode_media_pixels(
    pixel_format: MediaPixelFormat,
    pixels: &[u8],
    width: u32,
    height: u32,
    output_format: &str,
) -> Result<(Vec<u8>, &'static str), ForgeError> {
    if width == 0 || height == 0 {
        return Err(ForgeError::InvalidRequest(
            "image dimensions must be > 0".to_string(),
        ));
    }
    let dyn_img = match pixel_format {
        MediaPixelFormat::Rgb8 => {
            let expected = (width as usize)
                .checked_mul(height as usize)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| ForgeError::InvalidRequest("RGB8 size overflow".to_string()))?;
            if pixels.len() != expected {
                return Err(ForgeError::Contract(format!(
                    "RGB8 pixel buffer length {} != expected {} ({}x{}x3)",
                    pixels.len(),
                    expected,
                    width,
                    height
                )));
            }
            let img = RgbImage::from_raw(width, height, pixels.to_vec()).ok_or_else(|| {
                ForgeError::Contract("failed to construct RgbImage from UMA slice".to_string())
            })?;
            DynamicImage::ImageRgb8(img)
        }
        MediaPixelFormat::Rgba8 => {
            let expected = (width as usize)
                .checked_mul(height as usize)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| ForgeError::InvalidRequest("RGBA8 size overflow".to_string()))?;
            if pixels.len() != expected {
                return Err(ForgeError::Contract(format!(
                    "RGBA8 pixel buffer length {} != expected {} ({}x{}x4)",
                    pixels.len(),
                    expected,
                    width,
                    height
                )));
            }
            let img = RgbaImage::from_raw(width, height, pixels.to_vec()).ok_or_else(|| {
                ForgeError::Contract("failed to construct RgbaImage from UMA slice".to_string())
            })?;
            DynamicImage::ImageRgba8(img)
        }
        other => {
            return Err(ForgeError::InvalidRequest(format!(
                "pixel format {other:?} is not supported for still-image encoding"
            )));
        }
    };

    let fmt_lower = output_format.trim().to_ascii_lowercase();
    let (img_fmt, mime, img_for_encode) = match fmt_lower.as_str() {
        "png" => (ImageFormat::Png, "image/png", dyn_img),
        "jpeg" | "jpg" => (
            ImageFormat::Jpeg,
            "image/jpeg",
            DynamicImage::ImageRgb8(dyn_img.to_rgb8()),
        ),
        "webp" => (ImageFormat::WebP, "image/webp", dyn_img),
        other => {
            return Err(ForgeError::InvalidRequest(format!(
                "unsupported image output_format `{other}` (supported: png, jpeg, webp)"
            )));
        }
    };

    let mut out = Vec::new();
    let mut cursor = Cursor::new(&mut out);
    img_for_encode.write_to(&mut cursor, img_fmt).map_err(|e| {
        ForgeError::Contract(format!("failed to encode {fmt_lower} image: {e}"))
    })?;
    Ok((out, mime))
}

struct PendingDiffusionRequest {
    request_id: u64,
    req: DiffusionImageRequest,
    tx: tokio_mpsc::UnboundedSender<DiffusionWorkerEvent>,
}

enum DiffusionPhase {
    Vision,
    Encode,
    Denoise { next_step: u32 },
    Decode,
}

struct ActiveDiffusionJob {
    request_id: u64,
    req: DiffusionImageRequest,
    tx: tokio_mpsc::UnboundedSender<DiffusionWorkerEvent>,
    phase: DiffusionPhase,
    started_at: Instant,
    encode_ms: u64,
    denoise_ms: u64,
    decode_ms: u64,
    state_slot: u32,
    vision_feature_slots: Vec<u32>,
}

impl ActiveDiffusionJob {
    fn new(pending: PendingDiffusionRequest) -> Self {
        let initial_phase = if pending.req.reference_image_tensor_bytes.is_some() {
            DiffusionPhase::Vision
        } else {
            DiffusionPhase::Encode
        };
        let num_refs = pending.req.reference_images.len();
        let vision_feature_slots: Vec<u32> = (0..num_refs as u32).collect();
        Self {
            request_id: pending.request_id,
            req: pending.req,
            tx: pending.tx,
            phase: initial_phase,
            started_at: Instant::now(),
            encode_ms: 0,
            denoise_ms: 0,
            decode_ms: 0,
            state_slot: 1, // Row 0 is the immutable zeroed null row.
            vision_feature_slots,
        }
    }
}

enum DiffusionStepOutcome {
    Continue,
    Completed,
    Failed,
}

/// Encode a single diffusion `ValueSource` binding into `out` (zero domain math).
///
/// Returns `Ok(false)` for GPU-owned buffer-slot / readback bindings (`TieredSlabSlot`,
/// `MediaOutputBytes`, `AudioOutputBytes`) which are bound via
/// [`ProgramExecutor::bind_tiered_slab_slots`] or read back after `DiffusionDecode`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_diffusion_value_source(
    src: ValueSource,
    core_parameter_index: u32,
    avail_bytes: usize,
    step_index: u32,
    step_count: u32,
    state_slot: u32,
    bucket: &MediaBucketSpec,
    req: &DiffusionImageRequest,
    core_param_specs: &[CoreParameterSpec],
    vision_feature_slots: &[u32],
    out: &mut Vec<u8>,
) -> Result<bool, ForgeError> {
    out.clear();
    if src == ValueSource::TieredSlabSlot {
        return Ok(false);
    }
    Ok(encode_diffusion_value_source_inner(
        src,
        core_parameter_index,
        avail_bytes,
        step_index,
        step_count,
        state_slot,
        bucket,
        req,
        core_param_specs,
        vision_feature_slots,
        out,
    ))
}

#[allow(clippy::too_many_arguments)]
fn encode_diffusion_value_source_inner(
    src: ValueSource,
    core_parameter_index: u32,
    avail_bytes: usize,
    step_index: u32,
    step_count: u32,
    state_slot: u32,
    bucket: &MediaBucketSpec,
    req: &DiffusionImageRequest,
    core_param_specs: &[CoreParameterSpec],
    vision_feature_slots: &[u32],
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    if avail_bytes == 0 {
        return false;
    }
    match src {
        ValueSource::DiffusionStepIndex => {
            if avail_bytes < 4 {
                return false;
            }
            out.extend_from_slice(&step_index.to_le_bytes());
            true
        }
        ValueSource::DiffusionStepCount => {
            if avail_bytes < 4 {
                return false;
            }
            out.extend_from_slice(&step_count.to_le_bytes());
            true
        }
        ValueSource::DiffusionSeed => {
            if avail_bytes < 8 {
                return false;
            }
            out.extend_from_slice(&req.seed.to_le_bytes());
            true
        }
        ValueSource::DiffusionBucketIndex => {
            if avail_bytes < 4 {
                return false;
            }
            out.extend_from_slice(&bucket.bucket_index.to_le_bytes());
            true
        }
        ValueSource::DiffusionDims => {
            if avail_bytes < 16 {
                return false;
            }
            out.extend_from_slice(&bucket.width.to_le_bytes());
            out.extend_from_slice(&bucket.height.to_le_bytes());
            out.extend_from_slice(&bucket.frames.to_le_bytes());
            let audio_samples_u32 = u32::try_from(bucket.audio_samples).unwrap_or(u32::MAX);
            out.extend_from_slice(&audio_samples_u32.to_le_bytes());
            true
        }
        ValueSource::ImageFeatureSlot => {
            let max_slots = avail_bytes / 4;
            if max_slots == 0 {
                return false;
            }
            let count = vision_feature_slots.len().min(max_slots);
            for &slot in &vision_feature_slots[..count] {
                out.extend_from_slice(&slot.to_le_bytes());
            }
            if out.is_empty() {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            true
        }
        ValueSource::ReferenceMediaMeta => {
            let max_rows = avail_bytes / 32;
            if max_rows == 0 {
                return false;
            }
            for row in req.reference_media_meta.iter().take(max_rows) {
                for &word in row {
                    out.extend_from_slice(&word.to_le_bytes());
                }
            }
            if out.is_empty() {
                out.resize(32.min(avail_bytes), 0);
            }
            true
        }
        ValueSource::PromptToken => {
            let max_toks = avail_bytes / 4;
            if max_toks == 0 {
                return false;
            }
            for &tok in req.prompt_tokens.iter().take(max_toks) {
                out.extend_from_slice(&tok.to_le_bytes());
            }
            true
        }
        ValueSource::QueryLength => {
            if avail_bytes < 4 {
                return false;
            }
            let len = u32::try_from(req.prompt_tokens.len()).unwrap_or(u32::MAX);
            out.extend_from_slice(&len.to_le_bytes());
            true
        }
        ValueSource::NegativePromptToken => {
            let max_toks = avail_bytes / 4;
            if max_toks == 0 {
                return false;
            }
            for &tok in req.negative_prompt_tokens.iter().take(max_toks) {
                out.extend_from_slice(&tok.to_le_bytes());
            }
            true
        }
        ValueSource::NegativeQueryLength => {
            if avail_bytes < 4 {
                return false;
            }
            let len = u32::try_from(req.negative_prompt_tokens.len()).unwrap_or(u32::MAX);
            out.extend_from_slice(&len.to_le_bytes());
            true
        }
        ValueSource::LiveStateRows | ValueSource::RequestSlot => {
            if avail_bytes < 4 {
                return false;
            }
            out.extend_from_slice(&state_slot.to_le_bytes());
            true
        }
        ValueSource::CoreParameter => {
            if avail_bytes < 4 {
                return false;
            }
            let val = core_param_specs
                .iter()
                .find(|s| s.parameter_index == core_parameter_index)
                .map(|spec| {
                    req.core_parameters
                        .iter()
                        .find(|(k, _)| k == &spec.name)
                        .map(|(_, v)| *v)
                        .unwrap_or(spec.default_value)
                })
                .unwrap_or(0.0f32);
            out.extend_from_slice(&val.to_le_bytes());
            true
        }
        ValueSource::ImageTensor => {
            let Some(ref bytes) = req.reference_image_tensor_bytes else {
                return false;
            };
            let n = bytes.len().min(avail_bytes);
            if n == 0 {
                return false;
            }
            out.extend_from_slice(&bytes[..n]);
            true
        }
        ValueSource::VisionGridThw => {
            if let Some(ref grid) = req.reference_vision_grid_thw {
                encode_vision_grid_thw(grid, avail_bytes, out);
            } else {
                out.resize(avail_bytes.min(16), 0);
            }
            true
        }
        // Output buffers (`MediaOutputBytes`, `AudioOutputBytes`) are read back after `DiffusionDecode`.
        ValueSource::MediaOutputBytes | ValueSource::AudioOutputBytes => false,
        _ => false,
    }
}

fn stage_diffusion_program_inputs(
    executor: &mut ProgramExecutor,
    program_index: usize,
    step_index: u32,
    bucket: &MediaBucketSpec,
    job: &ActiveDiffusionJob,
    core_param_specs: &[CoreParameterSpec],
    staging_scratch: &mut Vec<u8>,
) -> Result<(), ForgeError> {
    let inputs: Vec<ValueBinding> = executor.model().programs()[program_index]
        .contract
        .inputs
        .clone();
    let mut has_tiered_slab_slot = false;
    for b in &inputs {
        let src = ValueSource::try_from(b.source).unwrap_or(ValueSource::Unspecified);
        if src == ValueSource::TieredSlabSlot {
            has_tiered_slab_slot = true;
            continue;
        }
        let avail = executor
            .model()
            .allocation(b.allocation_id)
            .map(|a| a.buffer.len().saturating_sub(b.byte_offset as usize))
            .unwrap_or(0);
        if encode_diffusion_value_source(
            src,
            b.core_parameter_index,
            avail,
            step_index,
            job.req.steps,
            job.state_slot,
            bucket,
            &job.req,
            core_param_specs,
            &job.vision_feature_slots,
            staging_scratch,
        )? && !staging_scratch.is_empty()
        {
            executor.model_mut().write_allocation_bytes(
                b.allocation_id,
                b.byte_offset,
                staging_scratch,
            )?;
        }
    }
    if has_tiered_slab_slot {
        executor.bind_tiered_slab_slots(program_index)?;
    }
    Ok(())
}

fn step_active_diffusion_job(
    executor: &mut ProgramExecutor,
    info: &ModelInfo,
    job: &mut ActiveDiffusionJob,
    staging_scratch: &mut Vec<u8>,
    gpu_timeout_ms: u64,
) -> DiffusionStepOutcome {
    let Some(ref diff) = info.diffusion else {
        let _ = job.tx.send(DiffusionWorkerEvent::Error {
            message: "loaded core has no DiffusionContract".to_string(),
            poisoned: false,
        });
        return DiffusionStepOutcome::Failed;
    };
    let Some(bucket) = diff.buckets.get(job.req.bucket_index as usize) else {
        let _ = job.tx.send(DiffusionWorkerEvent::Error {
            message: format!("diffusion bucket {} out of bounds", job.req.bucket_index),
            poisoned: false,
        });
        return DiffusionStepOutcome::Failed;
    };

    match job.phase {
        DiffusionPhase::Vision => {
            let total_patches = job
                .req
                .reference_vision_grid_thw
                .as_ref()
                .map(|g| g.iter().map(|r| u64::from(r[3])).sum::<u64>())
                .filter(|&p| p > 0);
            let Some(vis_idx) = executor
                .model()
                .vision_program_index_for_patches(total_patches)
            else {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: "no ProgramKind::Vision program available for reference image encoding"
                        .to_string(),
                    poisoned: false,
                });
                return DiffusionStepOutcome::Failed;
            };
            if let Err(e) = stage_diffusion_program_inputs(
                executor,
                vis_idx,
                0,
                bucket,
                job,
                &info.core_parameters,
                staging_scratch,
            ) {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!("diffusion vision staging failed: {e}"),
                    poisoned: false,
                });
                return DiffusionStepOutcome::Failed;
            }
            if let Err(e) = executor.execute_auxiliary_program(vis_idx, gpu_timeout_ms) {
                let poisoned = executor.is_poisoned();
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!("diffusion vision execution failed: {e}"),
                    poisoned,
                });
                return DiffusionStepOutcome::Failed;
            }
            job.phase = DiffusionPhase::Encode;
            DiffusionStepOutcome::Continue
        }
        DiffusionPhase::Encode => {
            let Some(enc_idx) = executor
                .model()
                .diffusion_program_index(ProgramKind::DiffusionEncode, bucket.bucket_index)
            else {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!(
                        "no DiffusionEncode program covers bucket {}",
                        bucket.bucket_index
                    ),
                    poisoned: false,
                });
                return DiffusionStepOutcome::Failed;
            };
            let t0 = Instant::now();
            if let Err(e) = stage_diffusion_program_inputs(
                executor,
                enc_idx,
                0,
                bucket,
                job,
                &info.core_parameters,
                staging_scratch,
            ) {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!("diffusion encode staging failed: {e}"),
                    poisoned: false,
                });
                return DiffusionStepOutcome::Failed;
            }
            if let Err(e) = executor.execute_auxiliary_program(enc_idx, gpu_timeout_ms) {
                let poisoned = executor.is_poisoned();
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!("diffusion encode execution failed: {e}"),
                    poisoned,
                });
                return DiffusionStepOutcome::Failed;
            }
            job.encode_ms = job
                .encode_ms
                .saturating_add(t0.elapsed().as_millis() as u64);
            let _ = job.tx.send(DiffusionWorkerEvent::Progress {
                stage: "encode",
                step: 0,
                total_steps: job.req.steps,
                elapsed_ms: job.started_at.elapsed().as_millis() as u64,
            });
            job.phase = DiffusionPhase::Denoise { next_step: 0 };
            DiffusionStepOutcome::Continue
        }
        DiffusionPhase::Denoise { next_step } => {
            if next_step >= job.req.steps {
                job.phase = DiffusionPhase::Decode;
                return DiffusionStepOutcome::Continue;
            }
            let Some(den_idx) = executor
                .model()
                .diffusion_program_index(ProgramKind::DiffusionDenoise, bucket.bucket_index)
            else {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!(
                        "no DiffusionDenoise program covers bucket {}",
                        bucket.bucket_index
                    ),
                    poisoned: false,
                });
                return DiffusionStepOutcome::Failed;
            };
            let t0 = Instant::now();
            if let Err(e) = stage_diffusion_program_inputs(
                executor,
                den_idx,
                next_step,
                bucket,
                job,
                &info.core_parameters,
                staging_scratch,
            ) {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!("diffusion denoise step {next_step} staging failed: {e}"),
                    poisoned: false,
                });
                return DiffusionStepOutcome::Failed;
            }
            if let Err(e) = executor.execute_auxiliary_program(den_idx, gpu_timeout_ms) {
                let poisoned = executor.is_poisoned();
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!("diffusion denoise step {next_step} execution failed: {e}"),
                    poisoned,
                });
                return DiffusionStepOutcome::Failed;
            }
            job.denoise_ms = job
                .denoise_ms
                .saturating_add(t0.elapsed().as_millis() as u64);
            let done_steps = next_step + 1;
            let _ = job.tx.send(DiffusionWorkerEvent::Progress {
                stage: "denoise",
                step: done_steps,
                total_steps: job.req.steps,
                elapsed_ms: job.started_at.elapsed().as_millis() as u64,
            });
            job.phase = if done_steps < job.req.steps {
                DiffusionPhase::Denoise {
                    next_step: done_steps,
                }
            } else {
                DiffusionPhase::Decode
            };
            DiffusionStepOutcome::Continue
        }
        DiffusionPhase::Decode => {
            let Some(dec_idx) = executor
                .model()
                .diffusion_program_index(ProgramKind::DiffusionDecode, bucket.bucket_index)
            else {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!(
                        "no DiffusionDecode program covers bucket {}",
                        bucket.bucket_index
                    ),
                    poisoned: false,
                });
                return DiffusionStepOutcome::Failed;
            };
            let t0 = Instant::now();
            if let Err(e) = stage_diffusion_program_inputs(
                executor,
                dec_idx,
                job.req.steps,
                bucket,
                job,
                &info.core_parameters,
                staging_scratch,
            ) {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!("diffusion decode staging failed: {e}"),
                    poisoned: false,
                });
                return DiffusionStepOutcome::Failed;
            }
            if let Err(e) = executor.execute_auxiliary_program(dec_idx, gpu_timeout_ms) {
                let poisoned = executor.is_poisoned();
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: format!("diffusion decode execution failed: {e}"),
                    poisoned,
                });
                return DiffusionStepOutcome::Failed;
            }
            job.decode_ms = job
                .decode_ms
                .saturating_add(t0.elapsed().as_millis() as u64);
            let _ = job.tx.send(DiffusionWorkerEvent::Progress {
                stage: "decode",
                step: job.req.steps,
                total_steps: job.req.steps,
                elapsed_ms: job.started_at.elapsed().as_millis() as u64,
            });

            // Copy decoded pixel bytes out of the bound UMA `MediaOutputBytes` allocation.
            let out_binding = executor.model().programs()[dec_idx]
                .contract
                .inputs
                .iter()
                .find(|inp| ValueSource::try_from(inp.source) == Ok(ValueSource::MediaOutputBytes))
                .copied();
            let Some(out_binding) = out_binding else {
                let _ = job.tx.send(DiffusionWorkerEvent::Error {
                    message: "DiffusionDecode program missing MediaOutputBytes binding".to_string(),
                    poisoned: false,
                });
                return DiffusionStepOutcome::Failed;
            };
            let visual_len = match usize::try_from(bucket.visual_output_bytes) {
                Ok(n) => n,
                Err(_) => {
                    let _ = job.tx.send(DiffusionWorkerEvent::Error {
                        message: "visual_output_bytes overflows usize".to_string(),
                        poisoned: false,
                    });
                    return DiffusionStepOutcome::Failed;
                }
            };
            let pixel_format =
                MediaPixelFormat::try_from(diff.pixel_format).unwrap_or(MediaPixelFormat::Rgb8);
            let pixel_bytes = match executor.model().read_allocation_bytes(
                out_binding.allocation_id,
                out_binding.byte_offset,
                visual_len,
            ) {
                Ok(bytes) => bytes,
                Err(e) => {
                    let _ = job.tx.send(DiffusionWorkerEvent::Error {
                        message: format!("UMA MediaOutputBytes readback failed: {e}"),
                        poisoned: false,
                    });
                    return DiffusionStepOutcome::Failed;
                }
            };

            // Optionally copy decoded PCM audio bytes out of the bound UMA `AudioOutputBytes`
            // allocation for `MediaModality::AudioVideo` buckets.
            let audio_format =
                AudioPcmFormat::try_from(diff.audio_format).unwrap_or(AudioPcmFormat::Unspecified);
            let audio_bytes = if bucket.audio_output_bytes > 0 {
                let audio_binding = executor.model().programs()[dec_idx]
                    .contract
                    .inputs
                    .iter()
                    .find(|inp| {
                        ValueSource::try_from(inp.source) == Ok(ValueSource::AudioOutputBytes)
                    })
                    .copied();
                let Some(audio_binding) = audio_binding else {
                    let _ = job.tx.send(DiffusionWorkerEvent::Error {
                        message:
                            "DiffusionDecode program missing AudioOutputBytes binding for audio bucket"
                                .to_string(),
                        poisoned: false,
                    });
                    return DiffusionStepOutcome::Failed;
                };
                let audio_len = match usize::try_from(bucket.audio_output_bytes) {
                    Ok(n) => n,
                    Err(_) => {
                        let _ = job.tx.send(DiffusionWorkerEvent::Error {
                            message: "audio_output_bytes overflows usize".to_string(),
                            poisoned: false,
                        });
                        return DiffusionStepOutcome::Failed;
                    }
                };
                match executor.model().read_allocation_bytes(
                    audio_binding.allocation_id,
                    audio_binding.byte_offset,
                    audio_len,
                ) {
                    Ok(bytes) => Some(bytes),
                    Err(e) => {
                        let _ = job.tx.send(DiffusionWorkerEvent::Error {
                            message: format!("UMA AudioOutputBytes readback failed: {e}"),
                            poisoned: false,
                        });
                        return DiffusionStepOutcome::Failed;
                    }
                }
            } else {
                None
            };

            let _ = job.tx.send(DiffusionWorkerEvent::RawCompleted {
                pixel_format,
                pixels: pixel_bytes,
                audio_format,
                audio_bytes,
                audio_sample_rate_hz: bucket.audio_sample_rate_hz,
                audio_channels: bucket.audio_channels,
                output_format: job.req.output_format.clone(),
                width: bucket.width,
                height: bucket.height,
                frames: bucket.frames,
                fps_numerator: bucket.fps_numerator,
                fps_denominator: bucket.fps_denominator,
                steps: job.req.steps,
                seed: job.req.seed,
                encode_ms: job.encode_ms,
                denoise_ms: job.denoise_ms,
                decode_ms: job.decode_ms,
            });
            DiffusionStepOutcome::Completed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::{CompletionRecord, CompletionStatus, FrameTiming};
    use superalloy_ingot::proto::GraphContract;

    fn make_graph(name: &str, kind: ProgramKind, batch_cap: u64, token_cap: u64) -> GraphContract {
        GraphContract {
            name: name.to_string(),
            kind: kind as i32,
            batch_capacity: batch_cap,
            token_capacity: token_cap,
            prefill_capacity: if matches!(
                kind,
                ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
            ) {
                token_cap
            } else {
                0
            },
            packed_token_capacity: token_cap,
            state_rows_per_request: 1,
            ..GraphContract::default()
        }
    }

    fn decode_i32s(bytes: &[u8]) -> Vec<i32> {
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn decode_i64s(bytes: &[u8]) -> Vec<i64> {
        bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn decode_u64s(bytes: &[u8]) -> Vec<u64> {
        bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn value_source_staging_terminal_prefill_to_decode_lifecycle() {
        let graphs = vec![
            make_graph("prefill_4", ProgramKind::Prefill, 1, 4),
            make_graph("terminal_prefill_8", ProgramKind::TerminalPrefill, 1, 8),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-model",
            &graphs,
            4,
            128,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        let sampling = ResolvedSamplingRequest {
            temperature: 0.75,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.1,
            presence_penalty: 0.2,
            frequency_penalty: 0.15,
        };
        sched
            .enqueue_request(SchedulerRequest {
                id: 101,
                prompt_tokens: vec![11, 22, 33, 44, 55],
                message_cuts: Vec::new(),
                max_output_tokens: 16,
                seed: 0xDEAD_BEEF_1234_5678,
                sampling: Some(sampling),
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(1_000).unwrap();

        let view0 = sched.active_request_stage_view(101).expect("active view");
        assert_eq!(view0.prompt_tokens, vec![11, 22, 33, 44, 55]);
        assert_eq!(view0.consumed_tokens, 0);
        assert!(view0.generated_tokens.is_empty());
        assert_eq!(view0.physical_pages.len(), 2); // ceil(5/64)=1 prompt page + 1 output page
        assert_eq!(view0.max_output_tokens, 16);
        assert_eq!(view0.temperature, 0.75);
        assert_eq!(view0.top_p, 0.9);
        assert_eq!(view0.top_k, 40);
        assert_eq!(view0.seed, 0xDEAD_BEEF_1234_5678);

        let (tx, _rx) = tokio_mpsc::unbounded_channel();
        let mut streams = HashMap::new();
        streams.insert(
            101,
            ActiveStreamState {
                parser: StreamingOutputParser::from_contract(
                    None,
                    true,
                    StopConfig::default(),
                    OutputStart::Content,
                    None,
                ),
                grammar: None,
                sampling,
                image_tensor_bytes: None,
                vision_grid_thw: None,
                vision_encoded: true,
                tx,
                prompt_tokens: 5,
                cached_prompt_tokens: 0,
                completion_tokens: 0,
                submitted_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                finished: false,
            },
        );
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let lane_cap = 4usize;

        // 1. TerminalPrefill step: prompt length 5 inside 8-token buffer.
        let plan_tp = sched.plan().expect("TerminalPrefill plan");
        assert_eq!(plan_tp.kind, ProgramKind::TerminalPrefill);

        let pt_bytes = encode_value_source_bytes(
            ValueSource::PromptToken,
            0,
            8 * 4,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&pt_bytes), vec![11, 22, 33, 44, 55, 0, 0, 0]);

        let pos_bytes = encode_value_source_bytes(
            ValueSource::PromptPosition,
            0,
            8 * 4,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&pos_bytes), vec![0, 1, 2, 3, 4, -1, -1, -1]);

        let qlen_bytes = encode_value_source_bytes(
            ValueSource::QueryLength,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&qlen_bytes), vec![5, 0, 0, 0]);

        let cons_bytes = encode_value_source_bytes(
            ValueSource::ConsumedTokens,
            0,
            lane_cap * 8,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i64s(&cons_bytes), vec![0, 0, 0, 0]);

        let ptab_bytes = encode_value_source_bytes(
            ValueSource::PageTable,
            0,
            lane_cap * 4 * 4, // 4 pages per seq
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        let ptab = decode_i32s(&ptab_bytes);
        assert_eq!(ptab.len(), lane_cap * 4);
        assert_eq!(ptab[0], view0.physical_pages[0] as i32);
        assert_eq!(ptab[1], view0.physical_pages[1] as i32);
        assert_eq!(ptab[2], 0);
        assert_eq!(ptab[3], 0);
        assert!(ptab[4..].iter().all(|&x| x == 0));

        let seed_bytes = encode_value_source_bytes(
            ValueSource::SamplingSeed,
            0,
            lane_cap * 8,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_u64s(&seed_bytes), vec![0xDEAD_BEEF_1234_5678, 0, 0, 0]);

        let sp_bytes = encode_value_source_bytes(
            ValueSource::SamplingParameters,
            0,
            lane_cap * 32,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(sp_bytes.len(), lane_cap * 32);
        assert_eq!(f32::from_le_bytes(sp_bytes[0..4].try_into().unwrap()), 0.75);
        assert_eq!(f32::from_le_bytes(sp_bytes[4..8].try_into().unwrap()), 0.9);
        assert_eq!(f32::from_le_bytes(sp_bytes[8..12].try_into().unwrap()), 0.05);
        assert_eq!(f32::from_le_bytes(sp_bytes[12..16].try_into().unwrap()), 1.1);
        assert_eq!(f32::from_le_bytes(sp_bytes[16..20].try_into().unwrap()), 0.2);
        assert_eq!(f32::from_le_bytes(sp_bytes[20..24].try_into().unwrap()), 0.15);
        assert_eq!(u32::from_le_bytes(sp_bytes[24..28].try_into().unwrap()), 40);
        assert_eq!(u32::from_le_bytes(sp_bytes[28..32].try_into().unwrap()), 16);
        assert!(sp_bytes[32..].iter().all(|&b| b == 0));

        // Commit & complete TerminalPrefill emitting first generated token `77`.
        sched.commit(&plan_tp, 1).unwrap();
        let tp_rec = CompletionRecord {
            lane: 0,
            generation: plan_tp.lanes[0].generation as i64,
            submission_sequence: 1,
            consumed_tokens: 5,
            generated_tokens: 1,
            token_id: 77,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![77],
        };
        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 1_000_000,
            wall_duration_ns: 1_000_000,
            was_isolated: true,
        };
        let bursts = sched.complete(1, &[tp_rec], timing, 2_000).unwrap();
        assert_eq!(bursts.len(), 1);
        assert_eq!(bursts[0].tokens, vec![77]);

        // 2. Decode step 1: must feed `77` at position `5` (`prompt_len`) with `ConsumedTokens = 5`!
        let plan_d1 = sched.plan().expect("Decode step 1 plan");
        assert_eq!(plan_d1.kind, ProgramKind::Decode);

        let d1_toks = encode_value_source_bytes(
            ValueSource::PromptToken,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d1,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d1_toks), vec![77, 0, 0, 0]);

        let d1_pos = encode_value_source_bytes(
            ValueSource::PromptPosition,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d1,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d1_pos), vec![5, -1, -1, -1]);

        let d1_qlen = encode_value_source_bytes(
            ValueSource::QueryLength,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d1,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d1_qlen), vec![1, 0, 0, 0]);

        let d1_cons = encode_value_source_bytes(
            ValueSource::ConsumedTokens,
            0,
            lane_cap * 8,
            lane_cap,
            &plan_d1,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i64s(&d1_cons), vec![5, 0, 0, 0]);

        // Complete Decode step 1 emitting `88`.
        sched.commit(&plan_d1, 2).unwrap();
        let d1_rec = CompletionRecord {
            lane: 0,
            generation: plan_d1.lanes[0].generation as i64,
            submission_sequence: 2,
            consumed_tokens: 6,
            generated_tokens: 2,
            token_id: 88,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![88],
        };
        sched.complete(2, &[d1_rec], timing, 3_000).unwrap();

        // 3. Decode step 2: must feed `88` at position `6` with `ConsumedTokens = 6`!
        let plan_d2 = sched.plan().expect("Decode step 2 plan");
        assert_eq!(plan_d2.kind, ProgramKind::Decode);
        let d2_toks = encode_value_source_bytes(
            ValueSource::PendingToken,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d2,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d2_toks), vec![88, 0, 0, 0]);
        let d2_pos = encode_value_source_bytes(
            ValueSource::PromptPosition,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d2,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d2_pos), vec![6, -1, -1, -1]);
        let d2_cons = encode_value_source_bytes(
            ValueSource::ConsumedTokens,
            0,
            lane_cap * 8,
            lane_cap,
            &plan_d2,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i64s(&d2_cons), vec![6, 0, 0, 0]);
    }

    #[test]
    fn value_source_staging_chunked_prefill_advances_slice_and_consumed_tokens() {
        let graphs = vec![
            make_graph("prefill_4", ProgramKind::Prefill, 1, 4),
            make_graph("terminal_prefill_4", ProgramKind::TerminalPrefill, 1, 4),
            make_graph("decode_b2", ProgramKind::Decode, 2, 2),
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-chunked",
            &graphs,
            2,
            64,
            64,
            1024,
            256,
            16,
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        sched
            .enqueue_request(SchedulerRequest {
                id: 7,
                prompt_tokens: vec![10, 20, 30, 40, 50, 60],
                message_cuts: Vec::new(),
                max_output_tokens: 8,
                seed: 99,
                sampling: None,
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(100).unwrap();

        let streams = HashMap::new();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 500_000,
            wall_duration_ns: 500_000,
            was_isolated: true,
        };

        // Chunk 1: non-terminal Prefill of 4 tokens (indices 0..4).
        let p1 = sched.plan().expect("chunk 1 prefill");
        assert_eq!(p1.kind, ProgramKind::Prefill);
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptToken, 0, 4 * 4, 2, &p1, &sched, &streams, &tok).unwrap()
            ),
            vec![10, 20, 30, 40]
        );
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptPosition, 0, 4 * 4, 2, &p1, &sched, &streams, &tok).unwrap()
            ),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::QueryLength, 0, 2 * 4, 2, &p1, &sched, &streams, &tok).unwrap()
            ),
            vec![4, 0]
        );
        assert_eq!(
            decode_i64s(
                &encode_value_source_bytes(ValueSource::ConsumedTokens, 0, 2 * 8, 2, &p1, &sched, &streams, &tok).unwrap()
            ),
            vec![0, 0]
        );

        sched.commit(&p1, 1).unwrap();
        sched.complete(1, &[], timing, 200).unwrap();

        // Chunk 2: TerminalPrefill of remaining 2 tokens (indices 4..6) with consumed=4.
        let p2 = sched.plan().expect("chunk 2 terminal prefill");
        assert_eq!(p2.kind, ProgramKind::TerminalPrefill);
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptToken, 0, 4 * 4, 2, &p2, &sched, &streams, &tok).unwrap()
            ),
            vec![50, 60, 0, 0]
        );
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptPosition, 0, 4 * 4, 2, &p2, &sched, &streams, &tok).unwrap()
            ),
            vec![4, 5, -1, -1]
        );
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::QueryLength, 0, 2 * 4, 2, &p2, &sched, &streams, &tok).unwrap()
            ),
            vec![2, 0]
        );
        assert_eq!(
            decode_i64s(
                &encode_value_source_bytes(ValueSource::ConsumedTokens, 0, 2 * 8, 2, &p2, &sched, &streams, &tok).unwrap()
            ),
            vec![4, 0]
        );
    }

    #[test]
    fn value_source_staging_multi_lane_decode_batch() {
        let graphs = vec![
            make_graph("terminal_prefill_8", ProgramKind::TerminalPrefill, 1, 8),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-multilane",
            &graphs,
            4,
            128,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        let s1 = ResolvedSamplingRequest {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.85,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        };
        let s2 = ResolvedSamplingRequest {
            temperature: 1.2,
            top_k: 50,
            top_p: 0.95,
            min_p: 0.02,
            repetition_penalty: 1.05,
            presence_penalty: 0.1,
            frequency_penalty: 0.05,
        };
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: vec![1, 2, 3],
                message_cuts: Vec::new(),
                max_output_tokens: 10,
                seed: 111,
                sampling: Some(s1),
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched
            .enqueue_request(SchedulerRequest {
                id: 2,
                prompt_tokens: vec![4, 5, 6, 7, 8],
                message_cuts: Vec::new(),
                max_output_tokens: 12,
                seed: 222,
                sampling: Some(s2),
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 1,
            })
            .unwrap();
        sched.advance_to(100).unwrap();

        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 500_000,
            wall_duration_ns: 500_000,
            was_isolated: true,
        };

        // Advance until both requests have finished prefill and enter a 2-lane Decode batch.
        let mut fence = 0u64;
        let plan = loop {
            let plan = sched.plan().expect("plan");
            if plan.kind == ProgramKind::Decode && plan.lanes.len() == 2 {
                break plan;
            }
            fence += 1;
            assert!(fence <= 8, "did not reach 2-lane Decode batch");
            sched.commit(&plan, fence).unwrap();
            let recs: Vec<CompletionRecord> = plan
                .lanes
                .iter()
                .enumerate()
                .map(|(idx, lane)| {
                    let v = sched.active_request_stage_view(lane.request_id).unwrap();
                    let next_tok = if lane.request_id == 1 {
                        101u32 + v.generated_tokens.len() as u32
                    } else {
                        202u32 + v.generated_tokens.len() as u32
                    };
                    CompletionRecord {
                        lane: idx,
                        generation: lane.generation as i64,
                        submission_sequence: fence as i64,
                        consumed_tokens: (v.consumed_tokens + v.generated_tokens.len() + 1) as i64,
                        generated_tokens: (v.generated_tokens.len() + 1) as i64,
                        token_id: next_tok as i64,
                        status: CompletionStatus::Running,
                        error_code: 0,
                        emitted_count: 1,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        draft_cache_consumed: -1,
                        verification_width: 1,
                        tokens: vec![next_tok],
                    }
                })
                .collect();
            sched.complete(fence, &recs, timing, fence * 1_000).unwrap();
        };

        assert_eq!(plan.kind, ProgramKind::Decode);
        assert_eq!(plan.lanes.len(), 2);

        let streams = HashMap::new();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let lane_cap = 4usize;

        let toks = decode_i32s(
            &encode_value_source_bytes(ValueSource::PromptToken, 0, lane_cap * 4, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let poss = decode_i32s(
            &encode_value_source_bytes(ValueSource::PromptPosition, 0, lane_cap * 4, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let qlens = decode_i32s(
            &encode_value_source_bytes(ValueSource::QueryLength, 0, lane_cap * 4, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let conss = decode_i64s(
            &encode_value_source_bytes(ValueSource::ConsumedTokens, 0, lane_cap * 8, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let seeds = decode_u64s(
            &encode_value_source_bytes(ValueSource::SamplingSeed, 0, lane_cap * 8, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let ptab = decode_i32s(
            &encode_value_source_bytes(ValueSource::PageTable, 0, lane_cap * 4 * 4, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );

        for (i, lane) in plan.lanes.iter().enumerate() {
            let v = sched.active_request_stage_view(lane.request_id).unwrap();
            let exp_tok = *v.generated_tokens.last().unwrap() as i32;
            let exp_pos = (v.consumed_tokens + v.generated_tokens.len() - 1) as i32;
            let exp_seed = if lane.request_id == 1 { 111u64 } else { 222u64 };
            assert_eq!(toks[i], exp_tok);
            assert_eq!(poss[i], exp_pos);
            assert_eq!(qlens[i], 1);
            assert_eq!(conss[i], exp_pos as i64);
            assert_eq!(seeds[i], exp_seed);
            for (p, &phys) in v.physical_pages.iter().enumerate() {
                assert_eq!(ptab[i * 4 + p], phys as i32);
            }
        }
        // Inactive lanes 2 & 3 are properly zeroed / -1 for positions.
        assert_eq!(&toks[2..], &[0, 0]);
        assert_eq!(&poss[2..], &[-1, -1]);
        assert_eq!(&qlens[2..], &[0, 0]);
        assert_eq!(&conss[2..], &[0, 0]);
        assert_eq!(&seeds[2..], &[0, 0]);
        assert!(ptab[8..].iter().all(|&x| x == 0));
    }

    fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn core_parameters_validation_ranges_defaults_and_unknown_rejection() {
        let specs = vec![
            CoreParameterSpec {
                name: "steering_scale".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 1.0,
                affects_prefix_cache: true,
                parameter_index: 0,
            },
            CoreParameterSpec {
                name: "alpha".to_string(),
                default_value: 0.25,
                min_value: -1.0,
                max_value: 2.0,
                affects_prefix_cache: false,
                parameter_index: 1,
            },
        ];

        // Omitted -> declared defaults.
        let defaults = resolve_core_parameters(&specs, None).unwrap();
        assert_eq!(
            defaults,
            vec![
                ("steering_scale".to_string(), 0.0),
                ("alpha".to_string(), 0.25),
            ]
        );

        // Valid values 0.0 / 0.5 / 1.0 accepted.
        for val in [0.0f32, 0.5, 1.0] {
            let mut map = BTreeMap::new();
            map.insert("steering_scale".to_string(), val);
            let res = resolve_core_parameters(&specs, Some(&map)).unwrap();
            assert_eq!(res[0], ("steering_scale".to_string(), val));
            assert_eq!(res[1], ("alpha".to_string(), 0.25));
        }

        // Out-of-range (1.5 > max 1.0, -0.1 < min 0.0) -> InvalidRequest (HTTP 400).
        for bad in [1.5f32, -0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut map = BTreeMap::new();
            map.insert("steering_scale".to_string(), bad);
            let err = resolve_core_parameters(&specs, Some(&map)).unwrap_err();
            assert!(matches!(err, ForgeError::InvalidRequest(_)), "got {err:?}");
        }

        // Unknown parameter name -> InvalidRequest (HTTP 400).
        let mut unknown = BTreeMap::new();
        unknown.insert("nonexistent_param".to_string(), 0.5);
        let err = resolve_core_parameters(&specs, Some(&unknown)).unwrap_err();
        assert!(matches!(err, ForgeError::InvalidRequest(_)), "got {err:?}");
    }

    #[test]
    fn server_default_core_parameters_startup_validation_override_and_prefix_isolation() {
        let specs = vec![
            CoreParameterSpec {
                name: "steering_scale".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 1.0,
                affects_prefix_cache: true,
                parameter_index: 0,
            },
            CoreParameterSpec {
                name: "alpha".to_string(),
                default_value: 0.25,
                min_value: -1.0,
                max_value: 2.0,
                affects_prefix_cache: false,
                parameter_index: 1,
            },
        ];

        // 1. Startup validation rejects unknown, non-finite, and out-of-range overrides.
        let mut bad_unknown = BTreeMap::new();
        bad_unknown.insert("missing_param".to_string(), 1.0);
        assert!(validate_core_parameter_overrides(&specs, &bad_unknown).is_err());
        assert!(validate_core_parameter_overrides(&[], &bad_unknown).is_err());

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
            let mut bad_val = BTreeMap::new();
            bad_val.insert("steering_scale".to_string(), bad);
            let err = validate_core_parameter_overrides(&specs, &bad_val).unwrap_err();
            assert!(matches!(err, ForgeError::InvalidRequest(_)), "got {err:?}");
        }

        // 2. Valid server-wide defaults apply when request omits `core_parameters`.
        let mut server_defaults = BTreeMap::new();
        server_defaults.insert("steering_scale".to_string(), 1.0);
        server_defaults.insert("alpha".to_string(), 0.75);
        validate_core_parameter_overrides(&specs, &server_defaults).unwrap();

        let omitted = resolve_core_parameters_with_defaults(&specs, &server_defaults, None).unwrap();
        assert_eq!(
            omitted,
            vec![
                ("steering_scale".to_string(), 1.0),
                ("alpha".to_string(), 0.75),
            ]
        );

        // 3. Per-request override replaces only the specified key; other keys keep server default.
        let mut req_override = BTreeMap::new();
        req_override.insert("steering_scale".to_string(), 0.0);
        let overridden =
            resolve_core_parameters_with_defaults(&specs, &server_defaults, Some(&req_override))
                .unwrap();
        assert_eq!(
            overridden,
            vec![
                ("steering_scale".to_string(), 0.0),
                ("alpha".to_string(), 0.75),
            ]
        );

        // 4. Prefix-cache isolation between server-default (1.0) and per-request override (0.0).
        let graphs = vec![
            make_graph("terminal_prefill_128", ProgramKind::TerminalPrefill, 1, 128),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        let effective_specs: Vec<CoreParameterSpec> = specs
            .iter()
            .cloned()
            .map(|mut s| {
                if let Some(&v) = server_defaults.get(&s.name) {
                    s.default_value = v;
                }
                s
            })
            .collect();
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-server-default-cache-isolation",
            &graphs,
            4,
            256,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap()
        .with_core_parameter_specs(effective_specs);

        let prompt: Vec<u32> = (20..84).collect(); // 64 tokens = 1 full page
        let pages = sched.prefix_tree.pages.alloc(1).unwrap();
        let snap = sched.prefix_tree.snapshots.alloc().unwrap();
        // Publish checkpoint at server default (`steering_scale = 1.0`).
        sched
            .publish_checkpoint(
                None,
                &prompt,
                &omitted,
                pages,
                snap,
                superalloy_temper::RetentionRole::Message,
            )
            .unwrap();

        let mut extended_prompt = prompt.clone();
        extended_prompt.push(123);

        // Request 1 omits `core_parameters` (resolved to server default 1.0) -> MUST HIT!
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: extended_prompt.clone(),
                message_cuts: Vec::new(),
                max_output_tokens: 8,
                seed: 1,
                sampling: None,
                core_parameters: omitted,
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();

        // Request 2 overrides `steering_scale = 0.0` -> MUST MISS (isolated from 1.0 checkpoint)!
        sched
            .enqueue_request(SchedulerRequest {
                id: 2,
                prompt_tokens: extended_prompt,
                message_cuts: Vec::new(),
                max_output_tokens: 8,
                seed: 2,
                sampling: None,
                core_parameters: overridden,
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 1,
            })
            .unwrap();

        sched.advance_to(100).unwrap();
        let snap_metrics = sched.metrics_snapshot();
        assert_eq!(snap_metrics.prefix_hits_total, 1);
        assert_eq!(snap_metrics.prefix_misses_total, 1);
        assert_eq!(sched.active_request_stage_view(1).unwrap().consumed_tokens, 64);
        assert_eq!(sched.active_request_stage_view(2).unwrap().consumed_tokens, 0);
        assert_eq!(
            sched.active_request_stage_view(1).unwrap().core_parameters,
            vec![1.0, 0.75]
        );
        assert_eq!(
            sched.active_request_stage_view(2).unwrap().core_parameters,
            vec![0.0, 0.75]
        );
    }

    #[test]
    fn scheduler_prefix_cache_isolates_core_parameters_0_vs_1() {
        let graphs = vec![
            make_graph("terminal_prefill_128", ProgramKind::TerminalPrefill, 1, 128),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        let specs = vec![
            CoreParameterSpec {
                name: "steering_scale".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 1.0,
                affects_prefix_cache: true,
                parameter_index: 0,
            },
            CoreParameterSpec {
                name: "alpha".to_string(),
                default_value: 0.5,
                min_value: 0.0,
                max_value: 2.0,
                affects_prefix_cache: false,
                parameter_index: 1,
            },
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-core-params-cache",
            &graphs,
            4,
            256,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap()
        .with_core_parameter_specs(specs);

        let prompt: Vec<u32> = (10..74).collect(); // 64 tokens = 1 full page
        let pages = sched.prefix_tree.pages.alloc(1).unwrap();
        let snap = sched.prefix_tree.snapshots.alloc().unwrap();
        sched
            .publish_checkpoint(
                None,
                &prompt,
                &[
                    ("steering_scale".to_string(), 0.0),
                    ("alpha".to_string(), 0.5),
                ],
                pages,
                snap,
                superalloy_temper::RetentionRole::Message,
            )
            .unwrap();

        let mut extended_prompt = prompt.clone();
        extended_prompt.push(99);

        // Request 1: steering_scale=0.0, different non-prefix-affecting alpha=1.5 -> MUST HIT!
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: extended_prompt.clone(),
                message_cuts: Vec::new(),
                max_output_tokens: 8,
                seed: 1,
                sampling: None,
                core_parameters: vec![
                    ("steering_scale".to_string(), 0.0),
                    ("alpha".to_string(), 1.5),
                ],
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();

        // Request 2: steering_scale=1.0 -> MUST MISS (never shares checkpoint with 0.0)!
        sched
            .enqueue_request(SchedulerRequest {
                id: 2,
                prompt_tokens: extended_prompt,
                message_cuts: Vec::new(),
                max_output_tokens: 8,
                seed: 2,
                sampling: None,
                core_parameters: vec![
                    ("steering_scale".to_string(), 1.0),
                    ("alpha".to_string(), 0.5),
                ],
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 1,
            })
            .unwrap();

        sched.advance_to(100).unwrap();
        let snap_metrics = sched.metrics_snapshot();
        assert_eq!(snap_metrics.prefix_hits_total, 1);
        assert_eq!(snap_metrics.prefix_misses_total, 1);

        let v1 = sched.active_request_stage_view(1).unwrap();
        let v2 = sched.active_request_stage_view(2).unwrap();
        assert_eq!(v1.consumed_tokens, 64);
        assert_eq!(v2.consumed_tokens, 0);
        assert_eq!(v1.core_parameters, vec![0.0, 1.5]);
        assert_eq!(v2.core_parameters, vec![1.0, 0.5]);
    }

    #[test]
    fn value_source_staging_core_parameter_mixed_batch() {
        let graphs = vec![
            make_graph("terminal_prefill_8", ProgramKind::TerminalPrefill, 1, 8),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        let specs = vec![
            CoreParameterSpec {
                name: "steering_scale".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 1.0,
                affects_prefix_cache: true,
                parameter_index: 0,
            },
            CoreParameterSpec {
                name: "alpha".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 2.0,
                affects_prefix_cache: false,
                parameter_index: 1,
            },
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-mixed-core-param",
            &graphs,
            4,
            128,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap()
        .with_core_parameter_specs(specs);

        // Request 1: steering_scale = 0.0, alpha = 0.25
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: vec![1, 2, 3],
                message_cuts: Vec::new(),
                max_output_tokens: 10,
                seed: 10,
                sampling: None,
                core_parameters: vec![
                    ("steering_scale".to_string(), 0.0),
                    ("alpha".to_string(), 0.25),
                ],
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        // Request 2: steering_scale = 1.0, alpha = 1.75
        sched
            .enqueue_request(SchedulerRequest {
                id: 2,
                prompt_tokens: vec![4, 5, 6, 7],
                message_cuts: Vec::new(),
                max_output_tokens: 10,
                seed: 20,
                sampling: None,
                core_parameters: vec![
                    ("steering_scale".to_string(), 1.0),
                    ("alpha".to_string(), 1.75),
                ],
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 1,
            })
            .unwrap();
        sched.advance_to(100).unwrap();

        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 500_000,
            wall_duration_ns: 500_000,
            was_isolated: true,
        };

        // Drive both requests through prefill into the SAME 2-lane Decode batch!
        let mut fence = 0u64;
        let plan = loop {
            let plan = sched.plan().expect("plan");
            if plan.kind == ProgramKind::Decode && plan.lanes.len() == 2 {
                break plan;
            }
            fence += 1;
            assert!(fence <= 8, "did not reach 2-lane mixed-parameter Decode batch");
            sched.commit(&plan, fence).unwrap();
            let recs: Vec<CompletionRecord> = plan
                .lanes
                .iter()
                .enumerate()
                .map(|(idx, lane)| {
                    let v = sched.active_request_stage_view(lane.request_id).unwrap();
                    CompletionRecord {
                        lane: idx,
                        generation: lane.generation as i64,
                        submission_sequence: fence as i64,
                        consumed_tokens: (v.consumed_tokens + v.generated_tokens.len() + 1) as i64,
                        generated_tokens: (v.generated_tokens.len() + 1) as i64,
                        token_id: 42,
                        status: CompletionStatus::Running,
                        error_code: 0,
                        emitted_count: 1,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        draft_cache_consumed: -1,
                        verification_width: 1,
                        tokens: vec![42],
                    }
                })
                .collect();
            sched.complete(fence, &recs, timing, fence * 1_000).unwrap();
        };

        let streams = HashMap::new();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let lane_cap = 4usize;

        // Parameter index 0 (steering_scale): [lane0=0.0, lane1=1.0, inactive=0.0, inactive=0.0]
        let cp0_bytes = encode_value_source_bytes(
            ValueSource::CoreParameter,
            0,
            lane_cap * 4,
            lane_cap,
            &plan,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        let cp0 = decode_f32s(&cp0_bytes);
        let expected_p0: Vec<f32> = plan
            .lanes
            .iter()
            .map(|l| if l.request_id == 1 { 0.0 } else { 1.0 })
            .chain(std::iter::repeat_n(0.0, lane_cap - plan.lanes.len()))
            .collect();
        assert_eq!(cp0, expected_p0);
        // Verify both 0.0 and 1.0 are concurrently present in the same GPU decode step!
        assert!(cp0[..2].contains(&0.0) && cp0[..2].contains(&1.0));
        assert_eq!(&cp0[2..], &[0.0, 0.0]);

        // Parameter index 1 (alpha): [lane0=0.25, lane1=1.75, inactive=0.0, inactive=0.0]
        let cp1_bytes = encode_value_source_bytes(
            ValueSource::CoreParameter,
            1,
            lane_cap * 4,
            lane_cap,
            &plan,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        let cp1 = decode_f32s(&cp1_bytes);
        let expected_p1: Vec<f32> = plan
            .lanes
            .iter()
            .map(|l| if l.request_id == 1 { 0.25 } else { 1.75 })
            .chain(std::iter::repeat_n(0.0, lane_cap - plan.lanes.len()))
            .collect();
        assert_eq!(cp1, expected_p1);
        assert_eq!(&cp1[2..], &[0.0, 0.0]);
    }

    #[test]
    fn h4_mixed_prefill_row_stages_full_take_token_slice_and_positions() {
        let mut mixed = make_graph("mixed_b2_p8", ProgramKind::Mixed, 2, 1);
        mixed.prefill_capacity = 8;
        let graphs = vec![mixed];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-mixed-h4",
            &graphs,
            2,
            128,
            64,
            1024,
            256,
            16,
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: vec![101, 102, 103, 104, 105],
                message_cuts: Vec::new(),
                max_output_tokens: 8,
                seed: 1,
                sampling: None,
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(100).unwrap();
        let plan = sched.plan().expect("Mixed plan");
        assert_eq!(plan.kind, ProgramKind::Mixed);
        assert_eq!(plan.prefill_row, 0);

        let streams = HashMap::new();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let pt = decode_i32s(
            &encode_value_source_bytes(ValueSource::PromptToken, 0, 8 * 4, 2, &plan, &sched, &streams, &tok)
                .unwrap(),
        );
        assert_eq!(pt, vec![101, 102, 103, 104, 105, 0, 0, 0]);
        let pos = decode_i32s(
            &encode_value_source_bytes(ValueSource::PromptPosition, 0, 8 * 4, 2, &plan, &sched, &streams, &tok)
                .unwrap(),
        );
        assert_eq!(pos, vec![0, 1, 2, 3, 4, -1, -1, -1]);
    }

    #[test]
    fn m1_validate_sampling_floats_rejects_nan_inf_and_oob() {
        assert!(validate_sampling_floats(Some(0.7), Some(0.9), Some(0.05), Some(1.1), Some(0.0), Some(0.0)).is_ok());
        // Finite temperature == 0.0 is accepted so resolve_sampling clamps it into the core's positive range.
        assert!(validate_sampling_floats(Some(0.0), Some(0.9), Some(0.05), Some(1.1), Some(0.0), Some(0.0)).is_ok());
        assert!(validate_sampling_floats(Some(-0.1), None, None, None, None, None).is_err());
        assert!(validate_sampling_floats(Some(f32::NAN), None, None, None, None, None).is_err());
        assert!(validate_sampling_floats(Some(f32::INFINITY), None, None, None, None, None).is_err());
        assert!(validate_sampling_floats(None, Some(f32::NAN), None, None, None, None).is_err());
        assert!(validate_sampling_floats(None, Some(1.5), None, None, None, None).is_err());
        assert!(validate_sampling_floats(None, None, Some(f32::NEG_INFINITY), None, None, None).is_err());
        assert!(validate_sampling_floats(None, None, None, Some(f32::NAN), None, None).is_err());
        assert!(validate_sampling_floats(None, None, None, None, Some(f32::INFINITY), None).is_err());
        assert!(validate_sampling_floats(None, None, None, None, None, Some(f32::NAN)).is_err());
    }

    #[test]
    fn pipelined_decode_projects_position_and_consumed_tokens_across_inflight_frame() {
        let graphs = vec![
            make_graph("terminal_prefill_8", ProgramKind::TerminalPrefill, 1, 8),
            make_graph("decode_b4", ProgramKind::Decode, 4, 1),
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-pipelined-pos",
            &graphs,
            4,
            128,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: vec![11, 22, 33, 44, 55],
                message_cuts: Vec::new(),
                max_output_tokens: 10,
                seed: 7,
                sampling: None,
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(100).unwrap();

        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 500_000,
            wall_duration_ns: 500_000,
            was_isolated: true,
        };
        // Complete TerminalPrefill (prompt len 5, emits tok_0 = 77).
        let p_tp = sched.plan().unwrap();
        sched.commit(&p_tp, 1).unwrap();
        sched
            .complete(
                1,
                &[CompletionRecord {
                    lane: 0,
                    generation: p_tp.lanes[0].generation as i64,
                    submission_sequence: 1,
                    consumed_tokens: 5,
                    generated_tokens: 1,
                    token_id: 77,
                    status: CompletionStatus::Running,
                    error_code: 0,
                    emitted_count: 1,
                    offered_drafts: 0,
                    accepted_drafts: 0,
                    copy_offered_mask: 0,
                    draft_cache_consumed: -1,
                    verification_width: 1,
                    tokens: vec![77],
                }],
                timing,
                1_000,
            )
            .unwrap();

        // Complete Discovery decode step (fence 2, emits tok_1 = 88) so decode_b4 has Fresh cost.
        let p_disc = sched.plan().unwrap();
        sched.commit(&p_disc, 2).unwrap();
        sched
            .complete(
                2,
                &[CompletionRecord {
                    lane: 0,
                    generation: p_disc.lanes[0].generation as i64,
                    submission_sequence: 2,
                    consumed_tokens: 6,
                    generated_tokens: 2,
                    token_id: 88,
                    status: CompletionStatus::Running,
                    error_code: 0,
                    emitted_count: 1,
                    offered_drafts: 0,
                    accepted_drafts: 0,
                    copy_offered_mask: 0,
                    draft_cache_consumed: -1,
                    verification_width: 1,
                    tokens: vec![88],
                }],
                timing,
                2_000,
            )
            .unwrap();

        let streams = HashMap::new();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);

        // Frame 0 (inflight == 0): position == 6, consumed_tokens == 6.
        let p_f0 = sched.plan().expect("frame 0 decode");
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptPosition, 0, 16, 4, &p_f0, &sched, &streams, &tok).unwrap()
            ),
            vec![6, -1, -1, -1]
        );
        assert_eq!(
            decode_i64s(
                &encode_value_source_bytes(ValueSource::ConsumedTokens, 0, 32, 4, &p_f0, &sched, &streams, &tok).unwrap()
            ),
            vec![6, 0, 0, 0]
        );
        sched.commit(&p_f0, 3).unwrap();

        // Frame 1 (inflight == 1 -> overlapping 2nd frame!): MUST project position == 7 and consumed_tokens == 7!
        let p_f1 = sched.plan().expect("frame 1 pipelined decode");
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptPosition, 0, 16, 4, &p_f1, &sched, &streams, &tok).unwrap()
            ),
            vec![7, -1, -1, -1]
        );
        assert_eq!(
            decode_i64s(
                &encode_value_source_bytes(ValueSource::ConsumedTokens, 0, 32, 4, &p_f1, &sched, &streams, &tok).unwrap()
            ),
            vec![7, 0, 0, 0]
        );
        sched.commit(&p_f1, 4).unwrap();
        assert_eq!(sched.inflight_count(), 2);
        // 3rd frame MUST be blocked while 2 frames are in flight!
        assert!(sched.plan().is_none());
    }

    struct MockStageSink {
        gpu_buf: Vec<u8>,
        writes: Vec<(u64, usize)>,
        fail_on_write_index: Option<usize>,
    }

    impl MockStageSink {
        fn new(len: usize, fill: u8) -> Self {
            Self {
                gpu_buf: vec![fill; len],
                writes: Vec::new(),
                fail_on_write_index: None,
            }
        }

        fn reset_writes(&mut self) {
            self.writes.clear();
        }
    }

    impl InputStageSink for MockStageSink {
        fn stage_write_with<F>(
            &mut self,
            _allocation_id: u32,
            byte_offset: u64,
            len: usize,
            fill: F,
        ) -> Result<(), ForgeError>
        where
            F: FnOnce(&mut [u8]),
        {
            if self.fail_on_write_index == Some(self.writes.len()) {
                return Err(ForgeError::Capacity("injected staging overflow".to_string()));
            }
            let start = byte_offset as usize;
            let end = start + len;
            fill(&mut self.gpu_buf[start..end]);
            self.writes.push((byte_offset, len));
            Ok(())
        }
    }

    fn make_stage_ref<'a>(
        prompt_tokens: &'a [u32],
        consumed_tokens: usize,
        pinned_pages: &'a [u32],
        owned_pages: &'a [superalloy_temper::PageId],
    ) -> ActiveRequestStageRef<'a> {
        ActiveRequestStageRef {
            prompt_tokens,
            consumed_tokens,
            generated_tokens: &[],
            generated_len: 0,
            last_token: None,
            inflight_decode_tokens: 0,
            pinned_pages,
            owned_pages,
            max_output_tokens: 16,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            core_parameters: &[],
            max_ngram_order: 1,
            prefix_state_row: 0,
            snapshot_state_row: 0,
        }
    }

    fn make_plan_for_staging(
        kind: ProgramKind,
        prefill_row: i32,
        lanes: Vec<crate::scheduler::policy::PlannedLane>,
    ) -> ScheduledPlan {
        ScheduledPlan::test_stub(kind, prefill_row, lanes)
    }

    fn make_planned_lane(
        slot: usize,
        request_id: u64,
        phase: PlannedPhase,
    ) -> crate::scheduler::policy::PlannedLane {
        let expected_tokens = match phase {
            PlannedPhase::Prefill { tokens, .. } => tokens as u32,
            PlannedPhase::Decode { width } => width as u32,
            _ => 1,
        };
        crate::scheduler::policy::PlannedLane {
            slot,
            request_id,
            generation: 1,
            phase,
            expected_tokens,
        }
    }

    #[test]
    fn r1_sf1_active_only_page_table_staging_zeroes_shrinking_tails_and_inactive_lanes() {
        use superalloy_temper::PageId;

        let lane_cap = 4usize;
        let max_pages_per_seq = 8usize;
        let row_bytes = max_pages_per_seq * 4;
        let total_bytes = lane_cap * row_bytes;
        let alloc_id = 7u32;
        let base_offset = 16u64;

        let mut sink = MockStageSink::new(base_offset as usize + total_bytes, 0);
        let mut written_pages: HashMap<(u32, u64), Vec<usize>> = HashMap::new();

        // Step 1: 2 active lanes (lane 0: 5 pages, lane 1: 4 pages; lanes 2..4 inactive).
        let plan1 = make_plan_for_staging(
            ProgramKind::Decode,
            -1,
            vec![
                make_planned_lane(0, 1, PlannedPhase::Decode { width: 1 }),
                make_planned_lane(1, 2, PlannedPhase::Decode { width: 1 }),
            ],
        );
        let pinned0 = [10u32, 11u32];
        let owned0 = [PageId(20), PageId(21), PageId(22)];
        let owned1 = [PageId(30), PageId(31), PageId(32), PageId(33)];
        let views1 = vec![
            Some(make_stage_ref(&[], 0, &pinned0, &owned0)),
            Some(make_stage_ref(&[], 0, &[], &owned1)),
        ];
        assert!(
            stage_page_table_fast(
                &mut sink,
                alloc_id,
                base_offset,
                total_bytes,
                lane_cap,
                &plan1,
                &views1,
                &mut written_pages,
            )
            .unwrap()
        );
        // Only active populated entries were staged (5*4 + 4*4 = 36 bytes, NOT 128 bytes).
        assert_eq!(
            sink.writes,
            vec![(base_offset, 20), (base_offset + row_bytes as u64, 16)]
        );
        let table = decode_i32s(&sink.gpu_buf[base_offset as usize..]);
        assert_eq!(&table[0..8], &[10, 11, 20, 21, 22, 0, 0, 0]);
        assert_eq!(&table[8..16], &[30, 31, 32, 33, 0, 0, 0, 0]);
        assert_eq!(&table[16..32], &[0; 16]);

        // Step 2: steady-state growing decode (lane 0 grows to 6 pages, lane 1 stays 4 pages).
        sink.reset_writes();
        let owned0_grow = [PageId(20), PageId(21), PageId(22), PageId(23)];
        let views2 = vec![
            Some(make_stage_ref(&[], 0, &pinned0, &owned0_grow)),
            Some(make_stage_ref(&[], 0, &[], &owned1)),
        ];
        assert!(
            stage_page_table_fast(
                &mut sink,
                alloc_id,
                base_offset,
                total_bytes,
                lane_cap,
                &plan1,
                &views2,
                &mut written_pages,
            )
            .unwrap()
        );
        assert_eq!(
            sink.writes,
            vec![(base_offset, 24), (base_offset + row_bytes as u64, 16)]
        );
        let table = decode_i32s(&sink.gpu_buf[base_offset as usize..]);
        assert_eq!(&table[0..8], &[10, 11, 20, 21, 22, 23, 0, 0]);
        assert_eq!(&table[8..16], &[30, 31, 32, 33, 0, 0, 0, 0]);

        // Step 3: error path — fail while staging lane 1; tracking state MUST remain [6, 4, 0, 0].
        sink.reset_writes();
        sink.fail_on_write_index = Some(1);
        let plan_short = make_plan_for_staging(
            ProgramKind::Decode,
            -1,
            vec![make_planned_lane(0, 3, PlannedPhase::Decode { width: 1 })],
        );
        let owned0_short = [PageId(91), PageId(92)];
        let views_short = vec![Some(make_stage_ref(&[], 0, &[], &owned0_short))];
        assert!(
            stage_page_table_fast(
                &mut sink,
                alloc_id,
                base_offset,
                total_bytes,
                lane_cap,
                &plan_short,
                &views_short,
                &mut written_pages,
            )
            .is_err()
        );
        assert_eq!(written_pages[&(alloc_id, base_offset)], vec![6, 4, 0, 0]);

        // Step 4: retry shorter/reassigned plan cleanly — lane 0 shrinks 6 -> 2, lane 1 becomes inactive.
        sink.reset_writes();
        sink.fail_on_write_index = None;
        assert!(
            stage_page_table_fast(
                &mut sink,
                alloc_id,
                base_offset,
                total_bytes,
                lane_cap,
                &plan_short,
                &views_short,
                &mut written_pages,
            )
            .unwrap()
        );
        // Lane 0 wrote 6 pages (2 new + 4 zeroes); lane 1 zeroed its 4 stale pages; lanes 2..4 skipped!
        assert_eq!(
            sink.writes,
            vec![(base_offset, 24), (base_offset + row_bytes as u64, 16)]
        );
        assert_eq!(written_pages[&(alloc_id, base_offset)], vec![2, 0, 0, 0]);
        let table = decode_i32s(&sink.gpu_buf[base_offset as usize..]);
        assert_eq!(&table[0..8], &[91, 92, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&table[8..16], &[0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&table[16..32], &[0; 16]);

        // Step 5: next steady-state step (1 active lane, 3 pages) stages ONLY 12 bytes total.
        sink.reset_writes();
        let owned0_next = [PageId(91), PageId(92), PageId(93)];
        let views_next = vec![Some(make_stage_ref(&[], 0, &[], &owned0_next))];
        assert!(
            stage_page_table_fast(
                &mut sink,
                alloc_id,
                base_offset,
                total_bytes,
                lane_cap,
                &plan_short,
                &views_next,
                &mut written_pages,
            )
            .unwrap()
        );
        assert_eq!(sink.writes, vec![(base_offset, 12)]);
        let table = decode_i32s(&sink.gpu_buf[base_offset as usize..]);
        assert_eq!(&table[0..8], &[91, 92, 93, 0, 0, 0, 0, 0]);
        assert_eq!(&table[8..32], &[0; 24]);
    }

    #[test]
    fn direct_prefill_prompt_token_staging_writes_exact_le_u32_and_padding() {
        let base_offset = 8u64;
        let max_elems = 8usize;
        let avail_bytes = max_elems * 4;
        let mut sink = MockStageSink::new(base_offset as usize + avail_bytes, 0xAB);

        let prompt = [10u32, 20u32, 0x1234_5678u32, 0x00FE_DCBAu32, 42u32, 99u32];
        let plan_prefill = make_plan_for_staging(
            ProgramKind::TerminalPrefill,
            -1,
            vec![make_planned_lane(
                0,
                1,
                PlannedPhase::Prefill {
                    tokens: 4,
                    terminal: true,
                },
            )],
        );
        let views_prefill = vec![Some(make_stage_ref(&prompt, 2, &[], &[]))];

        assert!(
            stage_prefill_prompt_tokens_fast(
                &mut sink,
                3,
                base_offset,
                avail_bytes,
                &plan_prefill,
                &views_prefill,
            )
            .unwrap()
        );
        assert_eq!(sink.writes, vec![(base_offset, avail_bytes)]);
        // Leading guard bytes before `base_offset` untouched.
        assert_eq!(&sink.gpu_buf[..base_offset as usize], &[0xAB; 8]);
        let actual = &sink.gpu_buf[base_offset as usize..];
        let expected_words: [u32; 8] = [0x1234_5678, 0x00FE_DCBA, 42, 99, 0, 0, 0, 0];
        let mut expected_bytes = Vec::with_capacity(avail_bytes);
        for w in expected_words {
            expected_bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(actual, expected_bytes.as_slice());

        // Also verify Mixed plan with `prefill_row == 1` writes lane 1's prefill slice + zero pad.
        let mut sink_mixed = MockStageSink::new(avail_bytes, 0xCD);
        let prompt_mixed = [700u32, 800u32, 900u32];
        let plan_mixed = make_plan_for_staging(
            ProgramKind::Mixed,
            1,
            vec![
                make_planned_lane(0, 1, PlannedPhase::Decode { width: 1 }),
                make_planned_lane(
                    1,
                    2,
                    PlannedPhase::Prefill {
                        tokens: 3,
                        terminal: false,
                    },
                ),
            ],
        );
        let views_mixed = vec![
            Some(make_stage_ref(&[1], 1, &[], &[])),
            Some(make_stage_ref(&prompt_mixed, 0, &[], &[])),
        ];
        assert!(
            stage_prefill_prompt_tokens_fast(
                &mut sink_mixed,
                3,
                0,
                avail_bytes,
                &plan_mixed,
                &views_mixed,
            )
            .unwrap()
        );
        assert_eq!(
            decode_i32s(&sink_mixed.gpu_buf),
            vec![700, 800, 900, 0, 0, 0, 0, 0]
        );

        // Pure Decode plan must decline the prefill fast path cleanly.
        let plan_decode = make_plan_for_staging(
            ProgramKind::Decode,
            -1,
            vec![make_planned_lane(0, 1, PlannedPhase::Decode { width: 1 })],
        );
        let mut sink_decode = MockStageSink::new(avail_bytes, 0xEE);
        assert!(
            !stage_prefill_prompt_tokens_fast(
                &mut sink_decode,
                3,
                0,
                avail_bytes,
                &plan_decode,
                &[Some(make_stage_ref(&[1], 1, &[], &[]))],
            )
            .unwrap()
        );
        assert!(sink_decode.writes.is_empty());
    }

    #[test]
    fn active_request_stage_view_carries_exact_trailing_tokens_across_prefill_and_decode() {
        let graphs = vec![
            make_graph("prefill_4", ProgramKind::Prefill, 1, 4),
            make_graph("terminal_prefill_4", ProgramKind::TerminalPrefill, 1, 4),
            make_graph("decode_b1", ProgramKind::Decode, 1, 1),
        ];
        let mut sched = UsefulWorkScheduler::new(
            "test-trailing",
            &graphs,
            1,
            128,
            64,
            1024,
            256,
            8,
            2,
            4,
            4,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap()
        .with_max_ngram_order(3); // carries 2 trailing tokens!

        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: vec![10, 20, 30, 40, 50, 60],
                message_cuts: Vec::new(),
                max_output_tokens: 4,
                seed: 1,
                sampling: None,
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(10).unwrap();

        let mut ref_trailing = Vec::new();
        // Chunk 1: prefill [10, 20, 30, 40] -> consumed=0, trailing_tokens=[]
        let p1 = sched.plan().unwrap();
        assert_eq!(p1.kind, ProgramKind::Prefill);
        let v1 = sched.active_request_stage_view(1).unwrap();
        assert!(v1.trailing_tokens.is_empty());
        let r1 = sched
            .active_request_stage_ref(p1.lanes[0].slot, 1, p1.lanes[0].generation)
            .unwrap();
        r1.fill_trailing_tokens(&mut ref_trailing);
        assert_eq!(ref_trailing, v1.trailing_tokens);
        sched.commit(&p1, 1).unwrap();
        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 1_000,
            wall_duration_ns: 1_000,
            was_isolated: true,
        };
        let rec1 = CompletionRecord {
            lane: 0,
            generation: p1.lanes[0].generation as i64,
            submission_sequence: 1,
            consumed_tokens: 4,
            generated_tokens: 0,
            token_id: 0,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 0,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 0,
            tokens: vec![],
        };
        sched.complete(1, &[rec1], timing, 2_000).unwrap();

        // Chunk 2: terminal prefill [50, 60] -> consumed=4, trailing_tokens=[30, 40]
        let p2 = sched.plan().unwrap();
        assert_eq!(p2.kind, ProgramKind::TerminalPrefill);
        let v2 = sched.active_request_stage_view(1).unwrap();
        assert_eq!(v2.trailing_tokens, vec![30, 40]);
        let r2 = sched
            .active_request_stage_ref(p2.lanes[0].slot, 1, p2.lanes[0].generation)
            .unwrap();
        r2.fill_trailing_tokens(&mut ref_trailing);
        assert_eq!(ref_trailing, v2.trailing_tokens);
        sched.commit(&p2, 2).unwrap();
        let rec2 = CompletionRecord {
            lane: 0,
            generation: p2.lanes[0].generation as i64,
            submission_sequence: 2,
            consumed_tokens: 6,
            generated_tokens: 1,
            token_id: 70,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![70],
        };
        sched.complete(2, &[rec2], timing, 3_000).unwrap();

        // Decode step 1: pending token is 70; trailing_tokens before 70 must be [50, 60]!
        let p3 = sched.plan().unwrap();
        assert_eq!(p3.kind, ProgramKind::Decode);
        let v3 = sched.active_request_stage_view(1).unwrap();
        assert_eq!(v3.trailing_tokens, vec![50, 60]);
        let r3 = sched
            .active_request_stage_ref(p3.lanes[0].slot, 1, p3.lanes[0].generation)
            .unwrap();
        r3.fill_trailing_tokens(&mut ref_trailing);
        assert_eq!(ref_trailing, v3.trailing_tokens);
        sched.commit(&p3, 3).unwrap();
        let rec3 = CompletionRecord {
            lane: 0,
            generation: p3.lanes[0].generation as i64,
            submission_sequence: 3,
            consumed_tokens: 6,
            generated_tokens: 2,
            token_id: 80,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![80],
        };
        sched.complete(3, &[rec3], timing, 4_000).unwrap();

        // Decode step 2: pending token is 80; trailing_tokens before 80 must be [60, 70]!
        let v4 = sched.active_request_stage_view(1).unwrap();
        assert_eq!(v4.trailing_tokens, vec![60, 70]);
        let r4 = sched
            .active_request_stage_ref(p3.lanes[0].slot, 1, p3.lanes[0].generation)
            .unwrap();
        r4.fill_trailing_tokens(&mut ref_trailing);
        assert_eq!(ref_trailing, v4.trailing_tokens);
        let mut stack_trailing = [0u32; 8];
        let n_stack = r4.fill_trailing_tokens_slice(&mut stack_trailing);
        assert_eq!(&stack_trailing[..n_stack], v4.trailing_tokens.as_slice());
    }

    #[test]
    fn parallel_multi_table_embedding_gather_matches_sequential_for_decode_and_prefill() {
        use crate::limits::EmbeddingTableStorage;
        use crate::ple_store::{write_ple_shard, EmbeddingTableRuntimeConfig};
        use superalloy_ingot::proto::EmbeddingTableDesc;

        let dir = std::env::temp_dir().join(format!(
            "superalloy_runtime_parallel_emb_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        let rows = 512usize;
        let row_bytes = 128usize;
        let heads = 16usize;
        let mut descs = Vec::with_capacity(4);
        for t in 0..4u32 {
            let mut data = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                for c in 0..row_bytes {
                    data[r * row_bytes + c] =
                        (((r * 97 + c * 13 + t as usize * 31) ^ (r >> 2)) & 0xFF) as u8;
                }
            }
            let name = format!("emb.table{t}");
            let path = dir.join(format!("{name}.ple"));
            let hdr = write_ple_shard(&path, rows as u64, row_bytes, &data).unwrap();
            descs.push(EmbeddingTableDesc {
                id: t,
                name: name.clone(),
                rows: rows as u64,
                embedding_width: 64,
                row_bytes: row_bytes as u32,
                shard_filename: format!("{name}.ple"),
                shard_sha256: hdr.sha256.to_vec(),
                ngram_max_order: 3,
                hash_multipliers: vec![131 + u64::from(t) * 7, 257 + u64::from(t) * 11, 521],
                head_vocab_sizes: vec![32; heads],
                head_offsets: (0..heads as u64).map(|k| k * 32).collect(),
                ..EmbeddingTableDesc::default()
            });
        }

        let cfg = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 4 * 64 * row_bytes as u64,
            resident_scales: false,
            worker_threads: 1,
        };
        let mut seq_store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
            .unwrap()
            .with_runtime_config(cfg)
            .unwrap();
        let par_store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
            .unwrap()
            .with_runtime_config(cfg)
            .unwrap();

        let prompt: [u32; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
        let generated: [u32; 3] = [90, 100, 110];
        let decode_view = ActiveRequestStageRef {
            prompt_tokens: &prompt,
            consumed_tokens: prompt.len(),
            generated_tokens: &generated,
            generated_len: generated.len(),
            last_token: Some(110),
            inflight_decode_tokens: 0,
            pinned_pages: &[],
            owned_pages: &[],
            max_output_tokens: 64,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            core_parameters: &[],
            max_ngram_order: 3,
            prefix_state_row: 0,
            snapshot_state_row: 0,
        };
        let decode_plan = ScheduledPlan::test_stub(
            ProgramKind::Decode,
            -1,
            vec![PlannedLane {
                slot: 0,
                request_id: 1,
                generation: 1,
                phase: PlannedPhase::Decode { width: 1 },
                expected_tokens: 1,
            }],
        );
        let decode_views = [Some(decode_view)];

        let tasks_4: Vec<EmbeddingGatherTask> = (0..4u32)
            .map(|t| EmbeddingGatherTask {
                allocation_id: 100 + t,
                byte_offset: 0,
                avail_bytes: 256 * 1024,
                table_id: t,
                pad_token_id: 0,
                is_scales: false,
                src: ValueSource::EmbeddingRows,
            })
            .collect();

        // 1. Single-table inline path (tasks.len() == 1): zero extra threads, bit-exact.
        let decode_contract = make_graph("decode_b1", ProgramKind::Decode, 1, 1);
        let mut scratch = Vec::new();
        let single_spans = gather_embedding_tasks_into_scratch(
            &par_store,
            &tasks_4[..1],
            &decode_contract,
            &decode_plan,
            &decode_views,
            4,
            None,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(single_spans.len(), 1);
        let mut trailing_ref = Vec::new();
        decode_view.fill_trailing_tokens(&mut trailing_ref);
        let seq_ids_0 = seq_store
            .compute_row_ids(0, &[110], &trailing_ref, 0, &[])
            .unwrap();
        let seq_bytes_0 = seq_store.gather_rows(0, &seq_ids_0).unwrap().to_vec();
        assert_eq!(
            &scratch[single_spans[0].offset..single_spans[0].offset + single_spans[0].len],
            seq_bytes_0.as_slice()
        );

        // 2. Four-table parallel decode path (table 0 warm cache hit, tables 1..3 cold misses).
        let spans_4 = gather_embedding_tasks_into_scratch(
            &par_store,
            &tasks_4,
            &decode_contract,
            &decode_plan,
            &decode_views,
            4,
            None,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(spans_4.len(), 4);
        for t in 0..4usize {
            let ids = seq_store
                .compute_row_ids(t as u32, &[110], &trailing_ref, 0, &[])
                .unwrap();
            let seq = seq_store.gather_rows(t as u32, &ids).unwrap();
            let got = &scratch[spans_4[t].offset..spans_4[t].offset + spans_4[t].len];
            assert_eq!(got, seq, "4-table parallel decode mismatch on table {t}");
        }

        // 3. Four-table parallel prefill path (> 64 row_ids per table -> exercises heap spill + HashMap dedup).
        let prefill_view = ActiveRequestStageRef {
            prompt_tokens: &prompt,
            consumed_tokens: 0,
            generated_tokens: &[],
            generated_len: 0,
            last_token: None,
            inflight_decode_tokens: 0,
            pinned_pages: &[],
            owned_pages: &[],
            max_output_tokens: 64,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            core_parameters: &[],
            max_ngram_order: 3,
            prefix_state_row: 0,
            snapshot_state_row: 0,
        };
        let prefill_plan = ScheduledPlan::test_stub(
            ProgramKind::Prefill,
            0,
            vec![PlannedLane {
                slot: 0,
                request_id: 2,
                generation: 1,
                phase: PlannedPhase::Prefill {
                    tokens: prompt.len(),
                    terminal: false,
                },
                expected_tokens: prompt.len() as u32,
            }],
        );
        let prefill_contract =
            make_graph("prefill_b1", ProgramKind::Prefill, 1, prompt.len() as u64);
        let prefill_views = [Some(prefill_view)];
        let prefill_spans = gather_embedding_tasks_into_scratch(
            &par_store,
            &tasks_4,
            &prefill_contract,
            &prefill_plan,
            &prefill_views,
            4,
            None,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(prefill_spans.len(), 4);
        for t in 0..4usize {
            assert_eq!(prefill_spans[t].row_count, prompt.len() * heads);
            let ids = seq_store
                .compute_row_ids(t as u32, &prompt, &[], 0, &[])
                .unwrap();
            let seq = seq_store.gather_rows(t as u32, &ids).unwrap();
            let got = &scratch[prefill_spans[t].offset..prefill_spans[t].offset + prefill_spans[t].len];
            assert_eq!(got, seq, "4-table parallel prefill mismatch on table {t}");
        }

        // 4. Capacity overflow fails closed before disk I/O.
        let mut tiny_tasks = tasks_4.clone();
        tiny_tasks[2].avail_bytes = 64;
        assert!(matches!(
            gather_embedding_tasks_into_scratch(
                &par_store,
                &tiny_tasks,
                &decode_contract,
                &decode_plan,
                &decode_views,
                4,
                None,
                &mut scratch,
            ),
            Err(ForgeError::Capacity(_))
        ));

        // 5. Split-speculative 4-table parallel gather for [last_token, d0, d1, d2] with rolling n-grams!
        let spec_contract_b1 = make_graph("spec_b1", ProgramKind::Speculative, 1, 4);
        let spec_plan_b1 = ScheduledPlan::test_stub(
            ProgramKind::Speculative,
            -1,
            vec![PlannedLane {
                slot: 0,
                request_id: 1,
                generation: 1,
                phase: PlannedPhase::Decode { width: 4 },
                expected_tokens: 4,
            }],
        );
        let draft_ids_b1: [i32; 3] = [120, 130, 140];
        let spec_spans = gather_embedding_tasks_into_scratch(
            &par_store,
            &tasks_4,
            &spec_contract_b1,
            &spec_plan_b1,
            &decode_views,
            4,
            Some((&draft_ids_b1, 3)),
            &mut scratch,
        )
        .unwrap();
        assert_eq!(spec_spans.len(), 4);
        for t in 0..4usize {
            assert_eq!(spec_spans[t].row_count, 4 * heads);
            let expected_ids = seq_store
                .compute_row_ids(t as u32, &[110, 120, 130, 140], &trailing_ref, 0, &[])
                .unwrap();
            let expected_bytes = seq_store.gather_rows(t as u32, &expected_ids).unwrap();
            let got = &scratch[spec_spans[t].offset..spec_spans[t].offset + spec_spans[t].len];
            assert_eq!(
                got, expected_bytes,
                "split-speculative parallel rolling n-gram mismatch on table {t}"
            );
        }

        // 6. Negative draft IDs clamp to task.pad_token_id (e.g. pad=5).
        let mut padded_tasks = tasks_4.clone();
        for task in &mut padded_tasks {
            task.pad_token_id = 5;
        }
        let draft_ids_neg: [i32; 3] = [120, -1, 140];
        let neg_spans = gather_embedding_tasks_into_scratch(
            &par_store,
            &padded_tasks,
            &spec_contract_b1,
            &spec_plan_b1,
            &decode_views,
            4,
            Some((&draft_ids_neg, 3)),
            &mut scratch,
        )
        .unwrap();
        for t in 0..4usize {
            let expected_ids = seq_store
                .compute_row_ids(t as u32, &[110, 120, 5, 140], &trailing_ref, 5, &[])
                .unwrap();
            let expected_bytes = seq_store.gather_rows(t as u32, &expected_ids).unwrap();
            let got = &scratch[neg_spans[t].offset..neg_spans[t].offset + neg_spans[t].len];
            assert_eq!(got, expected_bytes, "negative draft ID clamp mismatch on table {t}");
        }

        // 7. Batched (batch_capacity=2, 1 active lane + 1 inactive lane): lane 0 occupies [0..4],
        //    inactive lane 1 occupies [4..8] padded deterministically with pad_token_id!
        let spec_contract_b2 = make_graph("spec_b2", ProgramKind::Speculative, 2, 4);
        let mut spec_plan_b2 = spec_plan_b1.clone();
        spec_plan_b2.cost_key.batch_capacity = 2;
        let decode_views_b2 = [Some(decode_view), None];
        let draft_ids_b2: [i32; 6] = [120, 130, 140, -1, -1, -1];
        let b2_spans = gather_embedding_tasks_into_scratch(
            &par_store,
            &padded_tasks,
            &spec_contract_b2,
            &spec_plan_b2,
            &decode_views_b2,
            4,
            Some((&draft_ids_b2, 3)),
            &mut scratch,
        )
        .unwrap();
        for t in 0..4usize {
            assert_eq!(b2_spans[t].row_count, 8 * heads);
            let mut expected_ids = seq_store
                .compute_row_ids(t as u32, &[110, 120, 130, 140], &trailing_ref, 5, &[])
                .unwrap();
            let pad_lane_ids = seq_store
                .compute_row_ids(t as u32, &[5, 5, 5, 5], &[], 5, &[])
                .unwrap();
            expected_ids.extend_from_slice(&pad_lane_ids);
            let expected_bytes = seq_store.gather_rows(t as u32, &expected_ids).unwrap();
            let got = &scratch[b2_spans[t].offset..b2_spans[t].offset + b2_spans[t].len];
            assert_eq!(got, expected_bytes, "batched split-spec inactive-lane pad mismatch on table {t}");
        }

        // 8. Undersized draft_ids slice fails closed with Capacity error.
        assert!(matches!(
            gather_embedding_tasks_into_scratch(
                &par_store,
                &padded_tasks,
                &spec_contract_b2,
                &spec_plan_b2,
                &decode_views_b2,
                4,
                Some((&draft_ids_b1, 3)),
                &mut scratch,
            ),
            Err(ForgeError::Capacity(_))
        ));
    }

    #[test]
    fn speculative_draft_pairing_and_scheduler_ignores_draft_kind() {
        let mut spec_b1 = make_graph("spec_b1_d3", ProgramKind::Speculative, 1, 4);
        spec_b1.draft_tokens = Some(3);
        spec_b1.verify_tokens = Some(4);
        let mut spec_b1_draft = make_graph("spec_b1_d3__draft", ProgramKind::SpeculativeDraft, 1, 3);
        spec_b1_draft.draft_tokens = Some(3);
        let mut spec_b2 = make_graph("spec_b2_d3", ProgramKind::Speculative, 2, 4);
        spec_b2.draft_tokens = Some(3);
        spec_b2.verify_tokens = Some(4);
        let graphs = vec![
            make_graph("terminal_prefill_8", ProgramKind::TerminalPrefill, 1, 8),
            make_graph("decode_b1", ProgramKind::Decode, 1, 1),
            spec_b1,
            spec_b1_draft,
            spec_b2,
        ];

        let pairs = crate::model::pair_speculative_draft_contracts(&graphs).unwrap();
        assert_eq!(pairs, vec![None, None, Some(3), None, None]);

        // Speculative verify program with missing or <= 1 verify_tokens fails closed with Contract error.
        for bad_vt in [None, Some(0), Some(1)] {
            let mut bad_verify = make_graph("spec_bad", ProgramKind::Speculative, 1, 1);
            bad_verify.verify_tokens = bad_vt;
            assert!(
                matches!(
                    resolve_speculative_verify_draft_k(&bad_verify),
                    Err(ForgeError::Contract(_))
                ),
                "expected Contract error for verify_tokens={bad_vt:?}"
            );
        }
        let mut ok_verify = make_graph("spec_ok", ProgramKind::Speculative, 1, 8);
        ok_verify.verify_tokens = Some(8);
        assert_eq!(resolve_speculative_verify_draft_k(&ok_verify).unwrap(), 7);

        // Scheduler must never schedule `ProgramKind::SpeculativeDraft` standalone.
        let mut sched = UsefulWorkScheduler::new(
            "split-spec-sched-test",
            &graphs,
            2,
            128,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        let req_id = 1u64;
        sched
            .enqueue_request(SchedulerRequest {
                id: req_id,
                prompt_tokens: vec![10, 20, 30],
                message_cuts: Vec::new(),
                max_output_tokens: 16,
                seed: 1,
                sampling: None,
                core_parameters: vec![],
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(10).unwrap();
        let p_tp = sched.plan().expect("terminal prefill plan");
        assert_eq!(p_tp.kind, ProgramKind::TerminalPrefill);
        sched.commit(&p_tp, 1).unwrap();
        let tp_rec = CompletionRecord {
            lane: 0,
            generation: p_tp.lanes[0].generation as i64,
            submission_sequence: 1,
            consumed_tokens: 3,
            generated_tokens: 1,
            token_id: 42,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![42],
        };
        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 1_000_000,
            wall_duration_ns: 1_000_000,
            was_isolated: true,
        };
        let bursts = sched.complete(1, &[tp_rec], timing, 2_000).unwrap();
        assert_eq!(bursts[0].handle.id, req_id);

        // Next plan must be Decode or Speculative — NEVER SpeculativeDraft.
        let p_next = sched.plan().expect("next decode/spec plan");
        assert_ne!(p_next.kind, ProgramKind::SpeculativeDraft);
        assert!(matches!(
            p_next.kind,
            ProgramKind::Decode | ProgramKind::Speculative
        ));
    }

    #[test]
    fn next_chunk_embed_prefetch_window_trailing_prefix_and_zero_disk_read_overlap() {
        use crate::limits::EmbeddingTableStorage;
        use crate::ple_store::{write_ple_shard, EmbeddingTableRuntimeConfig};
        use superalloy_ingot::proto::EmbeddingTableDesc;

        let dir = std::env::temp_dir().join(format!(
            "superalloy_runtime_next_chunk_prefetch_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        let rows = 256usize;
        let row_bytes = 128usize;
        let heads = 8usize; // order=3 -> 4 bigram + 4 trigram heads
        let mut descs = Vec::with_capacity(4);
        for t in 0..4u32 {
            let mut data = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                for c in 0..row_bytes {
                    data[r * row_bytes + c] =
                        (((r * 109 + c * 19 + t as usize * 37) ^ (r >> 1)) & 0xFF) as u8;
                }
            }
            let name = format!("prefetch.table{t}");
            let path = dir.join(format!("{name}.ple"));
            let hdr = write_ple_shard(&path, rows as u64, row_bytes, &data).unwrap();
            descs.push(EmbeddingTableDesc {
                id: t,
                name: name.clone(),
                rows: rows as u64,
                embedding_width: 64,
                row_bytes: row_bytes as u32,
                shard_filename: format!("{name}.ple"),
                shard_sha256: hdr.sha256.to_vec(),
                ngram_max_order: 3,
                hash_multipliers: vec![131 + u64::from(t) * 7, 257 + u64::from(t) * 11, 521],
                head_vocab_sizes: vec![32; heads],
                head_offsets: (0..heads as u64).map(|k| k * 32).collect(),
                ..EmbeddingTableDesc::default()
            });
        }

        let cfg = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 4 * 128 * row_bytes as u64,
            resident_scales: false,
            worker_threads: 4,
        };
        let store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
            .unwrap()
            .with_runtime_config(cfg)
            .unwrap();
        let mut ref_store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 0,
                resident_scales: false,
                worker_threads: 1,
            })
            .unwrap();

        let program_inputs: Vec<ValueBinding> = (0..4u32)
            .map(|t| ValueBinding {
                allocation_id: 200 + t,
                byte_offset: 0,
                source: ValueSource::EmbeddingRows as i32,
                indexing: InputIndexing::PackedToken as i32,
                padding: 7,
                embedding_table_id: t,
                ..ValueBinding::default()
            })
            .collect();

        // 10-token prompt processed in 4-token chunks: [0..4], [4..8], [8..10].
        let prompt: [u32; 10] = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111];
        let make_view = |consumed: usize, max_ngram_order: usize| ActiveRequestStageRef {
            prompt_tokens: &prompt,
            consumed_tokens: consumed,
            generated_tokens: &[],
            generated_len: 0,
            last_token: None,
            inflight_decode_tokens: 0,
            pinned_pages: &[],
            owned_pages: &[],
            max_output_tokens: 32,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            core_parameters: &[],
            max_ngram_order,
            prefix_state_row: 0,
            snapshot_state_row: 0,
        };
        let make_prefill_plan = |kind: ProgramKind, chunk_tokens: usize| {
            ScheduledPlan::test_stub(
                kind,
                0,
                vec![PlannedLane {
                    slot: 0,
                    request_id: 1,
                    generation: 1,
                    phase: PlannedPhase::Prefill {
                        tokens: chunk_tokens,
                        terminal: kind == ProgramKind::TerminalPrefill,
                    },
                    expected_tokens: chunk_tokens as u32,
                }],
            )
        };

        // 1. Chunk 0 (consumed=0, query_len=4, max_ngram_order=3):
        //    next window is [4..8] with exact trailing_prefix [2..4] = [33, 44]!
        let plan_c0 = make_prefill_plan(ProgramKind::Prefill, 4);
        let view_c0 = make_view(0, 3);
        let job_c1 = build_next_chunk_prefetch_plan(&plan_c0, &view_c0, &program_inputs, &store)
            .expect("chunk 0 must plan chunk 1 prefetch");
        assert_eq!(job_c1.next_tokens, vec![55, 66, 77, 88]);
        assert_eq!(job_c1.trailing_prefix, vec![33, 44]);
        assert_eq!(job_c1.tables, vec![(0, 7), (1, 7), (2, 7), (3, 7)]);

        // 2. Chunk 1 (consumed=4, query_len=4, max_ngram_order=3):
        //    next window is final partial tail [8..10] with exact trailing_prefix [6..8] = [77, 88]!
        let view_c1 = make_view(4, 3);
        let job_c2 = build_next_chunk_prefetch_plan(&plan_c0, &view_c1, &program_inputs, &store)
            .expect("chunk 1 must plan partial tail prefetch");
        assert_eq!(job_c2.next_tokens, vec![99, 111]);
        assert_eq!(job_c2.trailing_prefix, vec![77, 88]);

        // 3. Short first chunk (consumed=0, query_len=1, max_ngram_order=4 -> need_prefix=3):
        //    clamps safely to prompt[0..1] = [11] without underflow!
        let plan_q1 = make_prefill_plan(ProgramKind::Prefill, 1);
        let job_q1 =
            build_next_chunk_prefetch_plan(&plan_q1, &make_view(0, 4), &program_inputs, &store)
                .expect("query_len=1 must clamp trailing_prefix cleanly");
        assert_eq!(job_q1.next_tokens, vec![22]);
        assert_eq!(job_q1.trailing_prefix, vec![11]);

        // 4. Guards: exact end, TerminalPrefill, Decode, and no-RowCache store all return None.
        assert!(
            build_next_chunk_prefetch_plan(&plan_c0, &make_view(6, 3), &program_inputs, &store)
                .is_none()
        );
        let plan_tp = make_prefill_plan(ProgramKind::TerminalPrefill, 4);
        assert!(
            build_next_chunk_prefetch_plan(&plan_tp, &view_c0, &program_inputs, &store).is_none()
        );
        assert!(
            build_next_chunk_prefetch_plan(&plan_c0, &view_c0, &program_inputs, &ref_store)
                .is_none()
        );

        // 5. Spawn async prefetch for Chunk 1 across all 4 tables, join, then run Chunk 1's real
        //    foreground `gather_embedding_tasks_into_scratch` and assert 0 additional disk reads
        //    and bit-exact parity across the chunk boundary!
        let handle = spawn_next_chunk_embed_prefetch(store.clone_shared_tables(), job_c1)
            .expect("spawn prefetch thread");
        handle.join().unwrap();
        let reads_after_prefetch = store.disk_reads();
        assert!(reads_after_prefetch > 0);

        let tasks_4: Vec<EmbeddingGatherTask> = (0..4u32)
            .map(|t| EmbeddingGatherTask {
                allocation_id: 200 + t,
                byte_offset: 0,
                avail_bytes: 256 * 1024,
                table_id: t,
                pad_token_id: 7,
                is_scales: false,
                src: ValueSource::EmbeddingRows,
            })
            .collect();
        let mut scratch = Vec::new();
        let prefill_contract = make_graph("prefill_c1", ProgramKind::Prefill, 1, 4);
        let views_c1 = [Some(view_c1)];
        let spans = gather_embedding_tasks_into_scratch(
            &store,
            &tasks_4,
            &prefill_contract,
            &plan_c0,
            &views_c1,
            4,
            None,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(
            store.disk_reads(),
            reads_after_prefetch,
            "Chunk 1 foreground gather after overlapped prefetch must issue 0 disk reads"
        );
        for t in 0..4usize {
            let expected_ids = ref_store
                .compute_row_ids(t as u32, &[55, 66, 77, 88], &[33, 44], 7, &[])
                .unwrap();
            let expected_bytes = ref_store.gather_rows(t as u32, &expected_ids).unwrap();
            let got = &scratch[spans[t].offset..spans[t].offset + spans[t].len];
            assert_eq!(
                got, expected_bytes,
                "Chunk 1 prefetched embedding parity mismatch on table {t}"
            );
        }
    }

    #[test]
    fn vision_pending_lane_selection_and_scheduler_ignores_vision_kind() {
        let vision_graph = make_graph("vision_encode", ProgramKind::Vision, 1, 64);
        let graphs = vec![
            vision_graph,
            make_graph("prefill_4", ProgramKind::Prefill, 1, 4),
            make_graph("terminal_prefill_4", ProgramKind::TerminalPrefill, 1, 4),
            make_graph("decode_b2", ProgramKind::Decode, 2, 2),
        ];

        // 1. Scheduler must never schedule `ProgramKind::Vision` standalone.
        let mut sched = UsefulWorkScheduler::new(
            "vision-sched-test",
            &graphs,
            2,
            128,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        sched
            .enqueue_request(SchedulerRequest {
                id: 10,
                prompt_tokens: vec![1, 2, 3, 4, 5, 6],
                message_cuts: Vec::new(),
                max_output_tokens: 4,
                seed: 1,
                sampling: None,
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(100).unwrap();
        let p0 = sched.plan().expect("first plan");
        assert_ne!(p0.kind, ProgramKind::Vision);
        assert_eq!(p0.kind, ProgramKind::Prefill);

        // 2. `pending_vision_lanes_for_plan` selects only unencoded multimodal lanes on
        //    Prefill / TerminalPrefill / ScoredPrefill / Mixed and skips Decode / Speculative.
        let make_stream = |img: Option<Vec<u8>>| {
            let (tx, _rx) = tokio_mpsc::unbounded_channel();
            let vision_encoded = img.is_none();
            ActiveStreamState {
                parser: StreamingOutputParser::from_contract(
                    None,
                    true,
                    StopConfig::default(),
                    OutputStart::Content,
                    None,
                ),
                grammar: None,
                sampling: ResolvedSamplingRequest {
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    repetition_penalty: 1.0,
                    presence_penalty: 0.0,
                    frequency_penalty: 0.0,
                },
                image_tensor_bytes: img,
                vision_grid_thw: None,
                vision_encoded,
                tx,
                prompt_tokens: 6,
                cached_prompt_tokens: 0,
                completion_tokens: 0,
                submitted_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                finished: false,
            }
        };

        let mut streams: HashMap<u64, ActiveStreamState> = HashMap::new();
        streams.insert(10, make_stream(Some(vec![1, 2, 3, 4])));
        streams.insert(11, make_stream(None));

        let lane_mm = PlannedLane {
            slot: 1,
            request_id: 10,
            generation: 1,
            phase: PlannedPhase::Prefill {
                tokens: 4,
                terminal: false,
            },
            expected_tokens: 4,
        };
        let lane_txt = PlannedLane {
            slot: 2,
            request_id: 11,
            generation: 1,
            phase: PlannedPhase::Decode { width: 1 },
            expected_tokens: 1,
        };

        // Prefill / TerminalPrefill / ScoredPrefill select multimodal lane 10.
        for kind in [
            ProgramKind::Prefill,
            ProgramKind::TerminalPrefill,
            ProgramKind::ScoredPrefill,
        ] {
            let plan = ScheduledPlan::test_stub(kind, 0, vec![lane_mm.clone()]);
            let pending = pending_vision_lanes_for_plan(&plan, &streams);
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].request_id, 10);
        }

        // Mixed plan with text decode in lane 0 and multimodal prefill in lane 1 extracts ONLY lane 1
        // and builds a 1-lane Vision plan with `prefill_row = 0` and `program_index = 0`.
        let mixed_plan =
            ScheduledPlan::test_stub(ProgramKind::Mixed, 1, vec![lane_txt.clone(), lane_mm.clone()]);
        let pending_mixed = pending_vision_lanes_for_plan(&mixed_plan, &streams);
        assert_eq!(pending_mixed.len(), 1);
        assert_eq!(pending_mixed[0].request_id, 10);
        let vision_plan = build_vision_lane_plan(0, &mixed_plan, pending_mixed[0].clone());
        assert_eq!(vision_plan.program_index, 0);
        assert_eq!(vision_plan.kind, ProgramKind::Prefill);
        assert_eq!(vision_plan.lanes.len(), 1);
        assert_eq!(vision_plan.lanes[0].slot, 1);
        assert_eq!(vision_plan.prefill_row, 0);

        // Decode / Speculative never trigger Vision.
        for kind in [ProgramKind::Decode, ProgramKind::Speculative] {
            let plan = ScheduledPlan::test_stub(kind, -1, vec![lane_mm.clone()]);
            assert!(pending_vision_lanes_for_plan(&plan, &streams).is_empty());
        }

        // Once marked vision_encoded and image_tensor_bytes freed, Prefill chunk 2 / TerminalPrefill
        // must NOT re-trigger Vision.
        let st10 = streams.get_mut(&10).unwrap();
        st10.vision_encoded = true;
        st10.image_tensor_bytes = None;
        st10.vision_grid_thw = None;
        let prefill_chunk2 =
            ScheduledPlan::test_stub(ProgramKind::TerminalPrefill, 0, vec![lane_mm.clone()]);
        assert!(pending_vision_lanes_for_plan(&prefill_chunk2, &streams).is_empty());

        // 3. `ValueSource::VisionGridThw` stages `[t, gh, gw, patch_count]` as little-endian i32s
        //    zero-padded to `avail_bytes`, and zeroes the buffer when cleared.
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        streams.get_mut(&10).unwrap().vision_grid_thw = Some(vec![[1, 4, 6, 24], [1, 2, 2, 4]]);
        let grid_plan = ScheduledPlan::test_stub(ProgramKind::Prefill, 0, vec![lane_mm.clone()]);
        let staged = encode_value_source_bytes(
            ValueSource::VisionGridThw,
            0,
            64, // 4 image slots * 16 B
            1,
            &grid_plan,
            &sched,
            &streams,
            &tok,
        )
        .expect("VisionGridThw bytes");
        assert_eq!(staged.len(), 64);
        let words: Vec<i32> = staged
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            words,
            vec![
                1, 4, 6, 24, // image 0
                1, 2, 2, 4, // image 1
                0, 0, 0, 0, // padded slot 2
                0, 0, 0, 0, // padded slot 3
            ]
        );

        // Cleared `vision_grid_thw = None` zero-fills `avail_bytes`.
        streams.get_mut(&10).unwrap().vision_grid_thw = None;
        let cleared = encode_value_source_bytes(
            ValueSource::VisionGridThw,
            0,
            64,
            1,
            &grid_plan,
            &sched,
            &streams,
            &tok,
        )
        .expect("cleared VisionGridThw bytes");
        assert_eq!(cleared, vec![0u8; 64]);
    }

    #[test]
    fn speculative_anchor_prefetch_warms_slot0_for_zero_redundant_phase15_reads() {
        use crate::limits::EmbeddingTableStorage;
        use crate::ple_store::{write_ple_shard, EmbeddingTableRuntimeConfig};
        use superalloy_ingot::proto::EmbeddingTableDesc;

        let dir = std::env::temp_dir().join(format!(
            "superalloy_runtime_spec_anchor_prefetch_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        let rows = 512usize;
        let row_bytes = 192usize;
        let heads = 4usize;
        let mut descs = Vec::with_capacity(4);
        for t in 0..4u32 {
            let mut data = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                for c in 0..row_bytes {
                    data[r * row_bytes + c] =
                        (((r * 97 + c * 29 + t as usize * 43) ^ (r >> 2)) & 0xFF) as u8;
                }
            }
            let name = format!("anchor.table{t}");
            let path = dir.join(format!("{name}.ple"));
            let hdr = write_ple_shard(&path, rows as u64, row_bytes, &data).unwrap();
            descs.push(EmbeddingTableDesc {
                id: t,
                name: name.clone(),
                rows: rows as u64,
                embedding_width: 96,
                row_bytes: row_bytes as u32,
                shard_filename: format!("{name}.ple"),
                shard_sha256: hdr.sha256.to_vec(),
                ngram_max_order: 3,
                hash_multipliers: vec![101 + u64::from(t) * 13, 211 + u64::from(t) * 17, 307],
                head_vocab_sizes: vec![128; heads],
                head_offsets: (0..heads as u64).map(|k| k * 128).collect(),
                ..EmbeddingTableDesc::default()
            });
        }

        let store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 4 * 128 * row_bytes as u64,
                resident_scales: false,
                worker_threads: 4,
            })
            .unwrap();
        let mut ref_store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 0,
                resident_scales: false,
                worker_threads: 1,
            })
            .unwrap();

        let verify_inputs: Vec<ValueBinding> = (0..4u32)
            .map(|t| ValueBinding {
                allocation_id: 300 + t,
                byte_offset: 0,
                source: ValueSource::EmbeddingRows as i32,
                indexing: InputIndexing::PackedToken as i32,
                padding: 3,
                embedding_table_id: t,
                ..ValueBinding::default()
            })
            .collect();

        let prompt: [u32; 4] = [10, 20, 30, 40];
        let generated: [u32; 2] = [50, 60]; // last_token = 60, trailing_prefix = [40, 50]
        let view = ActiveRequestStageRef {
            prompt_tokens: &prompt,
            consumed_tokens: 4,
            generated_tokens: &generated,
            generated_len: 2,
            last_token: Some(60),
            inflight_decode_tokens: 0,
            pinned_pages: &[],
            owned_pages: &[],
            max_output_tokens: 32,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            core_parameters: &[],
            max_ngram_order: 3,
            prefix_state_row: 0,
            snapshot_state_row: 0,
        };
        let plan = ScheduledPlan::test_stub(
            ProgramKind::Speculative,
            0,
            vec![PlannedLane {
                slot: 0,
                request_id: 1,
                generation: 1,
                phase: PlannedPhase::Decode { width: 8 },
                expected_tokens: 8,
            }],
        );
        let views = [Some(view)];

        // Phase 1 overlap: prefetch anchor token (slot 0 = 60) across all 4 tables.
        let cached_anchor =
            prefetch_speculative_anchor_embeddings(&store, &verify_inputs, &plan, &views, 1)
                .expect("anchor prefetch");
        assert!(cached_anchor > 0);
        let reads_after_anchor = store.disk_reads();
        assert_eq!(reads_after_anchor, cached_anchor as u64);

        // Phase 1.5 gather for [60, 70, 71, 72, 73, 74, 75, 76]:
        // slot 0 MUST hit RowCache (0 reads for slot 0), and all 8 slots match ref_store bit-exact!
        let tasks_4: Vec<EmbeddingGatherTask> = (0..4u32)
            .map(|t| EmbeddingGatherTask {
                allocation_id: 300 + t,
                byte_offset: 0,
                avail_bytes: 256 * 1024,
                table_id: t,
                pad_token_id: 3,
                is_scales: false,
                src: ValueSource::EmbeddingRows,
            })
            .collect();
        let draft_ids: [i32; 7] = [70, 71, 72, 73, 74, 75, 76];
        let spec_contract = make_graph("spec_b1_d7", ProgramKind::Speculative, 1, 8);
        let mut scratch = Vec::new();
        let spans = gather_embedding_tasks_into_scratch(
            &store,
            &tasks_4,
            &spec_contract,
            &plan,
            &views,
            1,
            Some((&draft_ids, 7)),
            &mut scratch,
        )
        .unwrap();

        // Slot 0 contributed at least `cached_anchor` hits, so Phase 1.5 disk reads must be
        // strictly less than the total unique rows across all 8 tokens.
        let phase15_reads = store.disk_reads() - reads_after_anchor;
        assert!(
            phase15_reads <= (4 * 7 * heads) as u64,
            "Phase 1.5 reads ({phase15_reads}) must not re-read prefetched slot-0 rows"
        );
        for t in 0..4u32 {
            assert!(
                store.row_cache(t).unwrap().hits() >= heads as u64,
                "table {t} slot-0 rows must hit RowCache"
            );
            let expected_ids = ref_store
                .compute_row_ids(t, &[60, 70, 71, 72, 73, 74, 75, 76], &[40, 50], 3, &[])
                .unwrap();
            let expected_bytes = ref_store.gather_rows(t, &expected_ids).unwrap();
            let got = &scratch[spans[t as usize].offset..spans[t as usize].offset + spans[t as usize].len];
            assert_eq!(got, expected_bytes, "table {t} Phase 1.5 parity mismatch");
        }
    }

    #[test]
    fn batched_speculative_b2_and_b4_draft_ids_embedding_gather_and_packed_positions_parity() {
        use crate::limits::EmbeddingTableStorage;
        use crate::ple_store::{write_ple_shard, EmbeddingTableRuntimeConfig};
        use superalloy_ingot::proto::EmbeddingTableDesc;

        let dir = std::env::temp_dir().join(format!(
            "superalloy_runtime_batched_spec_b2_b4_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        let rows = 512usize;
        let row_bytes = 128usize;
        let heads = 4usize;
        let pad_tok = 3u32;
        let mut descs = Vec::with_capacity(2);
        for t in 0..2u32 {
            let mut data = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                for c in 0..row_bytes {
                    data[r * row_bytes + c] =
                        (((r * 73 + c * 19 + t as usize * 37) ^ (r >> 1)) & 0xFF) as u8;
                }
            }
            let name = format!("batch_spec_t{t}");
            let path = dir.join(format!("{name}.ple"));
            let hdr = write_ple_shard(&path, rows as u64, row_bytes, &data).unwrap();
            descs.push(EmbeddingTableDesc {
                id: t,
                name: name.clone(),
                rows: rows as u64,
                embedding_width: 64,
                row_bytes: row_bytes as u32,
                shard_filename: format!("{name}.ple"),
                shard_sha256: hdr.sha256.to_vec(),
                ngram_max_order: 3,
                hash_multipliers: vec![101 + u64::from(t) * 13, 211 + u64::from(t) * 17, 307],
                head_vocab_sizes: vec![128; heads],
                head_offsets: (0..heads as u64).map(|k| k * 128).collect(),
                ..EmbeddingTableDesc::default()
            });
        }

        let store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 2 * 128 * row_bytes as u64,
                resident_scales: false,
                worker_threads: 4,
            })
            .unwrap();
        let mut ref_store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 0,
                resident_scales: false,
                worker_threads: 1,
            })
            .unwrap();

        let prompt0: [u32; 4] = [10, 11, 12, 13];
        let gen0: [u32; 2] = [20, 21]; // last_token = 21, trailing = [13, 20], kv_consumed = 4 + 1 = 5
        let prompt1: [u32; 3] = [30, 31, 32];
        let gen1: [u32; 3] = [40, 41, 42]; // last_token = 42, trailing = [40, 41], kv_consumed = 3 + 2 = 5
        let view0 = ActiveRequestStageRef {
            prompt_tokens: &prompt0,
            consumed_tokens: 4,
            generated_tokens: &gen0,
            generated_len: 2,
            last_token: Some(21),
            inflight_decode_tokens: 0,
            pinned_pages: &[],
            owned_pages: &[],
            max_output_tokens: 16,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            core_parameters: &[],
            max_ngram_order: 3,
            prefix_state_row: 0,
            snapshot_state_row: 0,
        };
        let view1 = ActiveRequestStageRef {
            prompt_tokens: &prompt1,
            consumed_tokens: 3,
            generated_tokens: &gen1,
            generated_len: 3,
            last_token: Some(42),
            inflight_decode_tokens: 0,
            pinned_pages: &[],
            owned_pages: &[],
            max_output_tokens: 16,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            core_parameters: &[],
            max_ngram_order: 3,
            prefix_state_row: 0,
            snapshot_state_row: 0,
        };
        let views = [Some(view0), Some(view1)];

        let tasks: Vec<EmbeddingGatherTask> = (0..2u32)
            .map(|t| EmbeddingGatherTask {
                allocation_id: 400 + t,
                byte_offset: 0,
                avail_bytes: 256 * 1024,
                table_id: t,
                pad_token_id: pad_tok,
                is_scales: false,
                src: ValueSource::EmbeddingRows,
            })
            .collect();

        // 1. B=2 full active cohort (batch_capacity=2, draft_k=3, verify_tokens=4).
        let contract_b2 = make_graph("spec_b2_d3", ProgramKind::Speculative, 2, 4);
        let mut plan_b2 = ScheduledPlan::test_stub(
            ProgramKind::Speculative,
            -1,
            vec![
                PlannedLane {
                    slot: 1,
                    request_id: 10,
                    generation: 1,
                    phase: PlannedPhase::Decode { width: 4 },
                    expected_tokens: 4,
                },
                PlannedLane {
                    slot: 2,
                    request_id: 20,
                    generation: 2,
                    phase: PlannedPhase::Decode { width: 4 },
                    expected_tokens: 4,
                },
            ],
        );
        plan_b2.cost_key.batch_capacity = 2;
        assert_eq!(speculative_spec_lanes(&contract_b2, &plan_b2, 4), 2);
        assert_eq!(speculative_spec_lanes(&contract_b2, &plan_b2, 1), 1);
        let draft_ids_b2: [i32; 6] = [50, 51, 52, 60, 61, -1]; // lane 1's 3rd draft negative -> clamps to pad_tok!

        // Fused pre-draft plan sizing MUST match known-draft plan sizing identically!
        let resolved_known = resolve_embedding_gather_plan(
            &store,
            &tasks,
            &contract_b2,
            &plan_b2,
            &views,
            4,
            Some((&draft_ids_b2, 3)),
            None,
        )
        .unwrap();
        let fused_lanes = speculative_spec_lanes(&contract_b2, &plan_b2, 4);
        let resolved_fused = resolve_embedding_gather_plan(
            &store,
            &tasks,
            &contract_b2,
            &plan_b2,
            &views,
            4,
            None,
            Some((fused_lanes, 3)),
        )
        .unwrap();
        assert_eq!(resolved_fused.total_rows, resolved_known.total_rows);
        assert_eq!(resolved_fused.total_bytes, resolved_known.total_bytes);
        assert_eq!(resolved_fused.total_rows, 2 * 2 * 4 * heads);

        let mut scratch_b2 = Vec::new();
        let spans_b2 = gather_embedding_tasks_into_scratch(
            &store,
            &tasks,
            &contract_b2,
            &plan_b2,
            &views,
            4,
            Some((&draft_ids_b2, 3)),
            &mut scratch_b2,
        )
        .unwrap();
        for t in 0..2u32 {
            let mut expected_ids = ref_store
                .compute_row_ids(t, &[21, 50, 51, 52], &[13, 20], pad_tok, &[])
                .unwrap();
            expected_ids.extend(
                ref_store
                    .compute_row_ids(t, &[42, 60, 61, pad_tok], &[40, 41], pad_tok, &[])
                    .unwrap(),
            );
            let expected = ref_store.gather_rows(t, &expected_ids).unwrap();
            let span = spans_b2[t as usize];
            assert_eq!(
                &scratch_b2[span.offset..span.offset + span.len],
                expected,
                "B=2 table {t} embedding parity mismatch"
            );
        }

        // 2. B=4 graph with 2 active lanes + 2 inactive lanes (padded cleanly with pad_token_id!).
        let contract_b4 = make_graph("spec_b4_d3", ProgramKind::Speculative, 4, 4);
        let mut plan_b4 = plan_b2.clone();
        plan_b4.cost_key.batch_capacity = 4;
        assert_eq!(speculative_spec_lanes(&contract_b4, &plan_b4, 4), 4);
        assert_eq!(
            speculative_spec_lanes(
                &make_graph("spec_b0", ProgramKind::Speculative, 0, 4),
                &plan_b2,
                4,
            ),
            2
        );
        // Modify lane 0 width to 2 (e.g. near max_output_tokens) to test fixed-grid vs ragged PromptPosition!
        plan_b4.lanes[0].phase = PlannedPhase::Decode { width: 2 };
        let draft_ids_b4: [i32; 12] = [50, 51, 52, 60, 61, 62, 99, 99, 99, 99, 99, 99];
        let mut scratch_b4 = Vec::new();
        let spans_b4 = gather_embedding_tasks_into_scratch(
            &store,
            &tasks,
            &contract_b4,
            &plan_b4,
            &views,
            4,
            Some((&draft_ids_b4, 3)),
            &mut scratch_b4,
        )
        .unwrap();
        for t in 0..2u32 {
            let mut expected_ids = ref_store
                .compute_row_ids(t, &[21, 50, 51, 52], &[13, 20], pad_tok, &[])
                .unwrap();
            expected_ids.extend(
                ref_store
                    .compute_row_ids(t, &[42, 60, 61, 62], &[40, 41], pad_tok, &[])
                    .unwrap(),
            );
            let pad_lane = ref_store
                .compute_row_ids(t, &[pad_tok, pad_tok, pad_tok, pad_tok], &[], pad_tok, &[])
                .unwrap();
            expected_ids.extend(&pad_lane);
            expected_ids.extend(&pad_lane);
            let expected = ref_store.gather_rows(t, &expected_ids).unwrap();
            let span = spans_b4[t as usize];
            assert_eq!(
                &scratch_b4[span.offset..span.offset + span.len],
                expected,
                "B=4 padded inactive lanes table {t} parity mismatch"
            );
        }

        // 3. Packed PromptPosition on fixed-grid [B=4, verify_tokens=4] keeps lane 1 aligned at
        //    indices 4..8 even when lane 0 has width=2, and pads inactive lanes 8..16 with -1!
        let mut pos_bytes = Vec::new();
        assert!(encode_speculative_packed_positions_into(
            Some(4),
            4,
            16 * 4,
            4,
            &plan_b4,
            &views,
            &mut pos_bytes,
        ));
        let pos_i32: Vec<i32> = pos_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            pos_i32,
            vec![5, 6, 7, 8, 5, 6, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1]
        );

        // 4. Ragged packed PromptPosition (avail_bytes = 6 * 4 < B=4 * verify_tokens=4) packs by lane width!
        assert!(encode_speculative_packed_positions_into(
            Some(4),
            4,
            6 * 4,
            4,
            &plan_b4,
            &views,
            &mut pos_bytes,
        ));
        let ragged_i32: Vec<i32> = pos_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(ragged_i32, vec![5, 6, 5, 6, 7, 8]);

        // 5. Verify RequestSlot, PendingToken, QueryLength staging on B=2 batched speculative.
        let tok = NativeTokenizer::byte_fallback(256, vec![0]);
        let default_mask = vec![0xFFu8; 32];
        let streams = HashMap::new();
        let mut enc_buf = Vec::new();
        assert!(encode_value_source_into(
            ValueSource::RequestSlot,
            0,
            16,
            4,
            &plan_b2,
            &views,
            &streams,
            &tok,
            &default_mask,
            &mut enc_buf,
        )
        .expect("RequestSlot"));
        let slots: Vec<i32> = enc_buf
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(slots, vec![1, 2, 0, 0]);

        assert!(encode_value_source_into(
            ValueSource::PendingToken,
            0,
            16,
            4,
            &plan_b2,
            &views,
            &streams,
            &tok,
            &default_mask,
            &mut enc_buf,
        )
        .expect("PendingToken"));
        let pending: Vec<i32> = enc_buf
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(pending, vec![21, 42, 0, 0]);

        assert!(encode_value_source_into(
            ValueSource::QueryLength,
            0,
            16,
            4,
            &plan_b2,
            &views,
            &streams,
            &tok,
            &default_mask,
            &mut enc_buf,
        )
        .expect("QueryLength"));
        let qlens: Vec<i32> = enc_buf
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(qlens, vec![4, 4, 0, 0]);
    }

    #[test]
    fn should_defer_pipelined_embeddings_gates_prefill_decode_and_fused_cleanly() {
        // Non-fused small Decode (32 rows) and 2-phase Speculative Verify (256 rows) MUST stay on
        // the fast single-CB direct-UMA path (zero cross-die waitForEvent drains!).
        assert!(!should_defer_pipelined_embeddings(true, true, 0, false));
        assert!(!should_defer_pipelined_embeddings(true, true, 32, false));
        assert!(!should_defer_pipelined_embeddings(true, true, 256, false));
        assert!(!should_defer_pipelined_embeddings(
            true,
            true,
            LAYER_PIPELINED_MIN_TOTAL_ROWS - 1,
            false
        ));

        // Large non-fused prefill chunks (>= LAYER_PIPELINED_MIN_TOTAL_ROWS) activate multi-stage pipelining!
        assert!(should_defer_pipelined_embeddings(
            true,
            true,
            LAYER_PIPELINED_MIN_TOTAL_ROWS,
            false
        ));
        assert!(should_defer_pipelined_embeddings(
            true,
            true,
            LAYER_PIPELINED_MIN_TOTAL_ROWS * 4,
            false
        ));

        // Fused single-CB Draft<->Verify MUST defer for ANY row count (1-stage collapsed when < 4096)!
        assert!(should_defer_pipelined_embeddings(true, true, 32, true));
        assert!(should_defer_pipelined_embeddings(true, true, 256, true));
        assert!(should_defer_pipelined_embeddings(
            true,
            true,
            LAYER_PIPELINED_MIN_TOTAL_ROWS,
            true
        ));

        // Must never activate when not allowed or GPU is not strictly idle / direct-UMA ineligible.
        assert!(!should_defer_pipelined_embeddings(
            false,
            true,
            LAYER_PIPELINED_MIN_TOTAL_ROWS,
            false
        ));
        assert!(!should_defer_pipelined_embeddings(
            true,
            false,
            LAYER_PIPELINED_MIN_TOTAL_ROWS,
            false
        ));
        assert!(!should_defer_pipelined_embeddings(true, false, 256, true));
    }

    #[test]
    fn follower_control_op_binary_codec_roundtrips_and_rejects_corruption() {
        let cases = vec![
            FollowerControlOp::ExecuteProgram {
                program_index: 7,
                writes: vec![
                    (11, 0, vec![1, 2, 3, 4]),
                    (42, 128, vec![0xAA; 256]),
                ],
            },
            FollowerControlOp::ExecuteAuxiliary {
                program_index: 23,
                writes: vec![],
            },
            FollowerControlOp::CopyStateRow {
                dst_row: 5,
                src_row: 1,
            },
            FollowerControlOp::WriteStateRow {
                row: 3,
                bytes: vec![9, 8, 7],
            },
            FollowerControlOp::WriteKvPage {
                page_id: 99,
                bytes: vec![0x55; 64],
            },
            FollowerControlOp::VisionBatchCollect {
                num_features: 1024,
                reset: true,
                commit: false,
            },
            FollowerControlOp::VisionBatchCollect {
                num_features: 512,
                reset: false,
                commit: true,
            },
            FollowerControlOp::VisionBatchCollect {
                num_features: 256,
                reset: true,
                commit: true,
            },
            FollowerControlOp::BroadcastAllocation {
                allocation_id: 17,
                byte_offset: 4096,
                byte_len: 96 * 1024 * 1024,
            },
        ];
        for op in cases {
            let encoded = op.encode();
            if matches!(op, FollowerControlOp::BroadcastAllocation { .. }) {
                assert_eq!(
                    encoded.len(),
                    21,
                    "BroadcastAllocation must stay a compact 21-byte control frame"
                );
            }
            let decoded = FollowerControlOp::decode(&encoded).expect("decode follower op");
            assert_eq!(decoded, op);
            // Truncation fails cleanly.
            if !encoded.is_empty() {
                assert!(FollowerControlOp::decode(&encoded[..encoded.len() - 1]).is_err());
            }
            // Trailing garbage fails cleanly.
            let mut extra = encoded.clone();
            extra.push(0xFF);
            assert!(FollowerControlOp::decode(&extra).is_err());
        }
        assert!(FollowerControlOp::decode(&[]).is_err());
        assert!(FollowerControlOp::decode(&[99]).is_err());
    }

    #[test]
    fn partition_vision_batches_packs_greedily_and_fails_closed() {
        let patch_bytes = 3 * 16 * 16 * 4; // 3072 B/patch
        let max_batch_patches = 4096;
        let max_batch_bytes = max_batch_patches * patch_bytes;

        // 1. Single-batch fast path: 3 images x 1024 patches = 3072 <= 4096 -> 1 batch.
        let g3 = vec![[1, 32, 32, 1024]; 3];
        let b3 = partition_vision_batches(
            3072 * patch_bytes,
            Some(&g3),
            patch_bytes,
            4,
            max_batch_bytes,
            max_batch_patches,
            64,
        )
        .expect("3 images fit in one 4096-patch batch");
        assert_eq!(b3.len(), 1);
        assert_eq!(b3[0].patch_count, 3072);
        assert_eq!(b3[0].feature_count, 768);
        assert_eq!((b3[0].grid_start, b3[0].grid_end), (0, 3));

        // 2. 64 images x 1024 patches = 65536 patches -> 16 batches of 4 images (4096 patches each).
        let g64 = vec![[1, 32, 32, 1024]; 64];
        let b64 = partition_vision_batches(
            65536 * patch_bytes,
            Some(&g64),
            patch_bytes,
            4,
            max_batch_bytes,
            max_batch_patches,
            64,
        )
        .expect("64 images partition into 16 micro-batches");
        assert_eq!(b64.len(), 16);
        assert_eq!(b64.iter().map(|b| b.patch_count).sum::<usize>(), 65536);
        assert_eq!(b64.iter().map(|b| b.feature_count).sum::<usize>(), 16384);
        assert_eq!(b64[0].byte_start, 0);
        assert_eq!(b64[15].byte_end, 65536 * patch_bytes);
        for w in b64.windows(2) {
            assert_eq!(w[0].byte_end, w[1].byte_start);
            assert_eq!(w[0].grid_end, w[1].grid_start);
        }

        // 3. Single-image ViT cap (`max_batch_images = 1`) forces 1 image per batch even when small.
        let b_one_per = partition_vision_batches(
            3072 * patch_bytes,
            Some(&g3),
            patch_bytes,
            4,
            max_batch_bytes,
            max_batch_patches,
            1,
        )
        .expect("max_batch_images=1 splits every image");
        assert_eq!(b_one_per.len(), 3);

        // 4. Oversized single image (> max_batch_patches) fails closed.
        let g_big = vec![[1, 128, 64, 8192]];
        assert!(partition_vision_batches(
            8192 * patch_bytes,
            Some(&g_big),
            patch_bytes,
            4,
            max_batch_bytes,
            max_batch_patches,
            64,
        )
        .is_err());

        // 5. Single-batch fast path still rejects zero or misaligned patch counts (R1-SF1).
        for bad in [vec![[1, 0, 0, 0]], vec![[1, 2, 3, 6]]] {
            assert!(
                partition_vision_batches(
                    6 * patch_bytes,
                    Some(&bad),
                    patch_bytes,
                    4,
                    max_batch_bytes,
                    max_batch_patches,
                    64,
                )
                .is_err(),
                "single-batch fast path must reject invalid grid {bad:?}"
            );
        }

        // 6. Tighter routed bucket fails closed on both ImageTensor bytes and VisionGridThw slots.
        let sample = VisionMicroBatch {
            byte_start: 0,
            byte_end: 512 * patch_bytes,
            grid_start: 0,
            grid_end: 4,
            patch_count: 512,
            feature_count: 128,
        };
        assert!(validate_vision_batch_for_program_caps(
            "vision_512",
            &sample,
            Some(512 * patch_bytes),
            Some(4),
        )
        .is_ok());
        assert!(validate_vision_batch_for_program_caps(
            "vision_512",
            &sample,
            Some(256 * patch_bytes),
            Some(4),
        )
        .is_err());
        assert!(validate_vision_batch_for_program_caps(
            "vision_512",
            &sample,
            Some(512 * patch_bytes),
            Some(2),
        )
        .is_err());
    }

    #[test]
    fn encode_state_row_value_sources_populates_init_restore_and_snapshot_rows() {
        let graphs = vec![
            make_graph("init", ProgramKind::Init, 4, 0),
            make_graph("restore", ProgramKind::Restore, 4, 0),
            make_graph("snapshot", ProgramKind::Snapshot, 4, 0),
            make_graph("prefill_64", ProgramKind::Prefill, 1, 64),
            make_graph("terminal_prefill_64", ProgramKind::TerminalPrefill, 1, 64),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        // first_snapshot_row = 5 (rows 1..=4 are active slots, rows 5..=8 are snapshot rows).
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-state-row-sources",
            &graphs,
            4,
            512,
            64,
            1024,
            256,
            64,
            5,
            4,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        let shared_prefix: Vec<u32> = (10..138).collect(); // 2 pages (128 tokens)
        let mut prompt1 = shared_prefix.clone();
        prompt1.extend_from_slice(&[90, 91]);
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: prompt1,
                message_cuts: vec![MessageCut {
                    token_offset: 128,
                    role: superalloy_temper::RetentionRole::Message,
                }],
                max_output_tokens: 1,
                seed: 1,
                sampling: None,
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(10).unwrap();

        let streams = HashMap::new();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let lane_cap = 4usize;
        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 100_000,
            wall_duration_ns: 100_000,
            was_isolated: true,
        };

        // 1. Cold request must first schedule Init with LiveStateRows == [slot, 0, 0, 0].
        let init_plan = sched.plan().expect("init plan");
        assert_eq!(init_plan.kind, ProgramKind::Init);
        let req1_slot = init_plan.lanes[0].slot as u32;
        assert!(req1_slot >= 1);
        let live_bytes = encode_value_source_bytes(
            ValueSource::LiveStateRows,
            0,
            lane_cap * 4,
            lane_cap,
            &init_plan,
            &sched,
            &streams,
            &tok,
        )
        .expect("LiveStateRows bytes");
        let live_rows: Vec<u32> = live_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(live_rows, vec![req1_slot, 0, 0, 0]);

        // Run req 1 through Init -> Prefill (publishes checkpoint at offset 8) -> TerminalPrefill -> Snapshot.
        let mut fence = 0u64;
        let mut published_snapshot: Option<u32> = None;
        let mut saw_snapshot_plan = false;
        while sched.active_count() > 0 {
            let plan = sched.plan().expect("plan req1");
            if plan.kind == ProgramKind::Snapshot {
                saw_snapshot_plan = true;
                let snap_bytes = encode_value_source_bytes(
                    ValueSource::SnapshotStateRow,
                    0,
                    lane_cap * 4,
                    lane_cap,
                    &plan,
                    &sched,
                    &streams,
                    &tok,
                )
                .expect("SnapshotStateRow bytes");
                let snap_rows: Vec<u32> = snap_bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert!(
                    (5..9).contains(&snap_rows[0]) && snap_rows[1..] == [0, 0, 0],
                    "expected SnapshotStateRow to encode allocated snapshot row in 5..9, got {snap_rows:?}"
                );
            }
            fence += 1;
            assert!(fence <= 12);
            sched.commit(&plan, fence).unwrap();
            let recs: Vec<CompletionRecord> = plan
                .lanes
                .iter()
                .enumerate()
                .map(|(idx, lane)| {
                    let is_term = matches!(lane.phase, PlannedPhase::Prefill { terminal: true, .. });
                    CompletionRecord {
                        lane: idx,
                        generation: lane.generation as i64,
                        submission_sequence: fence as i64,
                        consumed_tokens: 0,
                        generated_tokens: if is_term { 1 } else { 0 },
                        token_id: if is_term { 42 } else { -1 },
                        status: if is_term {
                            CompletionStatus::StoppedLength
                        } else {
                            CompletionStatus::Running
                        },
                        error_code: 0,
                        emitted_count: if is_term { 1 } else { 0 },
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        draft_cache_consumed: -1,
                        verification_width: 1,
                        tokens: if is_term { vec![42] } else { vec![] },
                    }
                })
                .collect();
            sched.complete(fence, &recs, timing, fence * 1_000).unwrap();
            for snap in sched.drain_pending_uma_snapshots() {
                published_snapshot = Some(snap.dst_snapshot.0);
            }
        }
        assert!(saw_snapshot_plan, "expected terminal Snapshot phase");
        let snap_row = published_snapshot.expect("prefix checkpoint snapshot must be published");
        assert!((5..9).contains(&snap_row), "snapshot row {snap_row} out of range");

        // 2. Warm request sharing the 8-token prefix must schedule Restore with
        //    PrefixStateRow == [snap_row, 0, 0, 0] and LiveStateRows == [req2_slot, 0, 0, 0].
        let mut prompt2 = shared_prefix;
        prompt2.extend_from_slice(&[92, 93]);
        sched
            .enqueue_request(SchedulerRequest {
                id: 2,
                prompt_tokens: prompt2,
                message_cuts: Vec::new(),
                max_output_tokens: 1,
                seed: 2,
                sampling: None,
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: false,
                constrained: false,
                has_host_stops: false,
                arrival_ns: 100,
            })
            .unwrap();
        sched.advance_to(110).unwrap();

        let restore_plan = sched.plan().expect("restore plan");
        assert_eq!(restore_plan.kind, ProgramKind::Restore);
        let req2_slot = restore_plan.lanes[0].slot as u32;
        assert!(req2_slot >= 1 && req2_slot <= 4);

        let prefix_bytes = encode_value_source_bytes(
            ValueSource::PrefixStateRow,
            0,
            lane_cap * 4,
            lane_cap,
            &restore_plan,
            &sched,
            &streams,
            &tok,
        )
        .expect("PrefixStateRow bytes");
        let prefix_rows: Vec<u32> = prefix_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(prefix_rows, vec![snap_row, 0, 0, 0]);

        let dst_live_bytes = encode_value_source_bytes(
            ValueSource::LiveStateRows,
            0,
            lane_cap * 4,
            lane_cap,
            &restore_plan,
            &sched,
            &streams,
            &tok,
        )
        .expect("LiveStateRows bytes on restore");
        let dst_live_rows: Vec<u32> = dst_live_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(dst_live_rows, vec![req2_slot, 0, 0, 0]);
    }

    #[test]
    fn inflight_embed_prefetch_does_not_block_unrelated_plan_and_joins_for_own_request() {
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let handle = thread::spawn(move || {
            let _ = started_tx.send(());
            let _ = release_rx.recv();
        });
        started_rx.recv().expect("prefetch worker started");

        let mut prefetch = InflightEmbedPrefetch::default();
        prefetch.set(1, handle);
        assert_eq!(prefetch.active_request_id(), Some(1));

        // Background worker stays blocked until `release_tx` fires.
        let release_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(150));
            let _ = release_tx.send(());
        });

        // A Decode plan for a different request must NOT wait on the prefetch thread.
        let decode_plan = ScheduledPlan::test_stub(
            ProgramKind::Decode,
            -1,
            vec![PlannedLane {
                request_id: 2,
                slot: 2,
                generation: 1,
                phase: PlannedPhase::Decode { width: 1 },
                expected_tokens: 1,
            }],
        );
        let t0 = Instant::now();
        prefetch.join_if_needed_for_plan(&decode_plan);
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "join_if_needed_for_plan blocked on an unrelated Decode plan ({:?})",
            t0.elapsed()
        );
        assert_eq!(
            prefetch.active_request_id(),
            Some(1),
            "prefetch must remain active across other-request plans"
        );
        release_thread.join().expect("release thread");

        // A plan that actually runs request 1 MUST join the prefetched chunk first.
        let prefill_plan = ScheduledPlan::test_stub(
            ProgramKind::Prefill,
            0,
            vec![PlannedLane {
                request_id: 1,
                slot: 1,
                generation: 1,
                phase: PlannedPhase::Prefill {
                    tokens: 128,
                    terminal: false,
                },
                expected_tokens: 128,
            }],
        );
        prefetch.join_if_needed_for_plan(&prefill_plan);
        assert!(!prefetch.is_active());
        assert_eq!(prefetch.active_request_id(), None);

        // Drop must also join an active prefetch thread.
        let finished = Arc::new(AtomicBool::new(false));
        let finished_clone = Arc::clone(&finished);
        let (release2_tx, release2_rx) = mpsc::channel::<()>();
        let handle2 = thread::spawn(move || {
            let _ = release2_rx.recv();
            finished_clone.store(true, Ordering::Release);
        });
        prefetch.set(7, handle2);
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            let _ = release2_tx.send(());
        });
        drop(prefetch);
        releaser.join().expect("releaser thread");
        assert!(
            finished.load(Ordering::Acquire),
            "drop must join the background prefetch thread"
        );
    }

    fn sample_diffusion_contract() -> DiffusionContract {
        use superalloy_ingot::proto::{AudioPcmFormat, IterationBounds, MediaModality};
        DiffusionContract {
            modality: MediaModality::Image as i32,
            iterations: Some(IterationBounds {
                min_steps: 1,
                default_steps: 8,
                max_steps: 32,
            }),
            pixel_format: MediaPixelFormat::Rgb8 as i32,
            audio_format: AudioPcmFormat::Unspecified as i32,
            default_bucket_index: 1,
            buckets: vec![
                MediaBucketSpec {
                    bucket_index: 0,
                    label: "512x512".to_string(),
                    width: 512,
                    height: 512,
                    frames: 1,
                    fps_numerator: 0,
                    fps_denominator: 0,
                    audio_sample_rate_hz: 0,
                    audio_channels: 0,
                    audio_samples: 0,
                    visual_output_bytes: 512 * 512 * 3,
                    audio_output_bytes: 0,
                    required_state_row_bytes: 4096,
                },
                MediaBucketSpec {
                    bucket_index: 1,
                    label: "1024x1024".to_string(),
                    width: 1024,
                    height: 1024,
                    frames: 1,
                    fps_numerator: 0,
                    fps_denominator: 0,
                    audio_sample_rate_hz: 0,
                    audio_channels: 0,
                    audio_samples: 0,
                    visual_output_bytes: 1024 * 1024 * 3,
                    audio_output_bytes: 0,
                    required_state_row_bytes: 4096,
                },
                MediaBucketSpec {
                    bucket_index: 2,
                    label: "1280x720".to_string(),
                    width: 1280,
                    height: 720,
                    frames: 1,
                    fps_numerator: 0,
                    fps_denominator: 0,
                    audio_sample_rate_hz: 0,
                    audio_channels: 0,
                    audio_samples: 0,
                    visual_output_bytes: 1280 * 720 * 3,
                    audio_output_bytes: 0,
                    required_state_row_bytes: 4096,
                },
                MediaBucketSpec {
                    bucket_index: 3,
                    label: "720x1280".to_string(),
                    width: 720,
                    height: 1280,
                    frames: 1,
                    fps_numerator: 0,
                    fps_denominator: 0,
                    audio_sample_rate_hz: 0,
                    audio_channels: 0,
                    audio_samples: 0,
                    visual_output_bytes: 720 * 1280 * 3,
                    audio_output_bytes: 0,
                    required_state_row_bytes: 4096,
                },
            ],
            max_batch_outputs: 2,
            supports_edits: true,
            supports_mask: false,
            supports_negative_prompt: false,
            max_reference_media: 2,
            max_reference_media_bytes: 16 * 1024 * 1024,
            requires_text_encoder: true,
            supported_output_formats: vec![
                "png".to_string(),
                "jpeg".to_string(),
                "webp".to_string(),
            ],
            default_output_format: "png".to_string(),
        }
    }

    #[test]
    fn diffusion_bucket_snapping_handles_auto_exact_aspect_and_edit_refs() {
        let diff = sample_diffusion_contract();

        // None / "auto" without ref image selects default_bucket_index (1 -> 1024x1024).
        assert_eq!(snap_media_bucket(&diff, None, None).unwrap().bucket_index, 1);
        assert_eq!(
            snap_media_bucket(&diff, Some("auto"), None)
                .unwrap()
                .bucket_index,
            1
        );

        // Exact match returns exact bucket.
        assert_eq!(
            snap_media_bucket(&diff, Some("512x512"), None)
                .unwrap()
                .bucket_index,
            0
        );

        // Landscape request snaps to 1280x720; portrait snaps to 720x1280.
        assert_eq!(
            snap_media_bucket(&diff, Some("1920x1080"), None)
                .unwrap()
                .bucket_index,
            2
        );
        assert_eq!(
            snap_media_bucket(&diff, Some("1080x1920"), None)
                .unwrap()
                .bucket_index,
            3
        );

        // Edit request with "auto" snaps to reference image dimensions.
        assert_eq!(
            snap_media_bucket(&diff, Some("auto"), Some((1600, 900)))
                .unwrap()
                .bucket_index,
            2
        );

        // Invalid size formats fail closed.
        assert!(snap_media_bucket(&diff, Some("badsize"), None).is_err());
        assert!(snap_media_bucket(&diff, Some("0x512"), None).is_err());
    }

    #[test]
    fn diffusion_encode_media_pixels_supports_png_jpeg_webp_rgb_and_rgba() {
        let w = 8u32;
        let h = 6u32;
        let rgb: Vec<u8> = (0..(w * h * 3) as usize)
            .map(|i| ((i * 37 + 13) & 0xFF) as u8)
            .collect();
        let rgba: Vec<u8> = (0..(w * h * 4) as usize)
            .map(|i| if i % 4 == 3 { 200 } else { ((i * 29 + 7) & 0xFF) as u8 })
            .collect();

        for (fmt, expected_mime) in [
            ("png", "image/png"),
            ("jpeg", "image/jpeg"),
            ("webp", "image/webp"),
        ] {
            let (enc_rgb, mime_rgb) =
                encode_media_pixels(MediaPixelFormat::Rgb8, &rgb, w, h, fmt)
                    .expect("RGB8 encode");
            assert_eq!(mime_rgb, expected_mime);
            let dec_rgb = image::load_from_memory(&enc_rgb).expect("decode RGB8 output");
            assert_eq!((dec_rgb.width(), dec_rgb.height()), (w, h));

            let (enc_rgba, mime_rgba) =
                encode_media_pixels(MediaPixelFormat::Rgba8, &rgba, w, h, fmt)
                    .expect("RGBA8 encode");
            assert_eq!(mime_rgba, expected_mime);
            let dec_rgba = image::load_from_memory(&enc_rgba).expect("decode RGBA8 output");
            assert_eq!((dec_rgba.width(), dec_rgba.height()), (w, h));
        }

        // Undersized pixel buffer fails closed.
        assert!(encode_media_pixels(MediaPixelFormat::Rgb8, &rgb[..10], w, h, "png").is_err());
        assert!(encode_media_pixels(MediaPixelFormat::Rgb8, &rgb, w, h, "bmp").is_err());
    }

    #[test]
    fn diffusion_value_source_staging_encodes_exact_little_endian_payloads() {
        let diff = sample_diffusion_contract();
        let bucket = &diff.buckets[2]; // 1280x720
        let req = DiffusionImageRequest {
            prompt: "test".to_string(),
            prompt_tokens: vec![10, 20, 30],
            negative_prompt_tokens: vec![40, 50],
            size: Some("1280x720".to_string()),
            bucket_index: 2,
            steps: 12,
            seed: 0x0123_4567_89AB_CDEF,
            output_format: "png".to_string(),
            reference_images: vec![],
            reference_image_tensor_bytes: None,
            reference_vision_grid_thw: None,
            reference_media_meta: vec![[1, 1280, 720, 1, 0, 0, 0, 0]],
            stream: false,
            core_parameters: vec![("guidance_scale".to_string(), 4.5)],
        };
        let specs = vec![CoreParameterSpec {
            name: "guidance_scale".to_string(),
            default_value: 3.5,
            min_value: 1.0,
            max_value: 10.0,
            affects_prefix_cache: false,
            parameter_index: 0,
        }];
        let mut buf = Vec::new();

        assert!(encode_diffusion_value_source(
            ValueSource::DiffusionStepIndex,
            0,
            64,
            5,
            12,
            1,
            bucket,
            &req,
            &specs,
            &[0, 1],
            &mut buf,
        )
        .expect("DiffusionStepIndex"));
        assert_eq!(buf, 5u32.to_le_bytes());

        assert!(encode_diffusion_value_source(
            ValueSource::DiffusionStepCount,
            0,
            64,
            5,
            12,
            1,
            bucket,
            &req,
            &specs,
            &[0, 1],
            &mut buf,
        )
        .expect("DiffusionStepCount"));
        assert_eq!(buf, 12u32.to_le_bytes());

        assert!(encode_diffusion_value_source(
            ValueSource::DiffusionSeed,
            0,
            64,
            5,
            12,
            1,
            bucket,
            &req,
            &specs,
            &[0, 1],
            &mut buf,
        )
        .expect("DiffusionSeed"));
        assert_eq!(buf, 0x0123_4567_89AB_CDEFu64.to_le_bytes());

        assert!(encode_diffusion_value_source(
            ValueSource::DiffusionBucketIndex,
            0,
            64,
            5,
            12,
            1,
            bucket,
            &req,
            &specs,
            &[0, 1],
            &mut buf,
        )
        .expect("DiffusionBucketIndex"));
        assert_eq!(buf, 2u32.to_le_bytes());

        assert!(encode_diffusion_value_source(
            ValueSource::DiffusionDims,
            0,
            64,
            5,
            12,
            1,
            bucket,
            &req,
            &specs,
            &[0, 1],
            &mut buf,
        )
        .expect("DiffusionDims"));
        assert_eq!(buf.len(), 16);
        assert_eq!(u32::from_le_bytes(buf[0..4].try_into().unwrap()), 1280);
        assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), 720);
        assert_eq!(u32::from_le_bytes(buf[8..12].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(buf[12..16].try_into().unwrap()), 0);

        assert!(encode_diffusion_value_source(
            ValueSource::ImageFeatureSlot,
            0,
            64,
            5,
            12,
            1,
            bucket,
            &req,
            &specs,
            &[3, 7],
            &mut buf,
        )
        .expect("ImageFeatureSlot"));
        assert_eq!(buf, [3u32.to_le_bytes(), 7u32.to_le_bytes()].concat());

        assert!(encode_diffusion_value_source(
            ValueSource::CoreParameter,
            0,
            64,
            5,
            12,
            1,
            bucket,
            &req,
            &specs,
            &[],
            &mut buf,
        )
        .expect("CoreParameter"));
        assert_eq!(buf, 4.5f32.to_le_bytes());

        assert!(!encode_diffusion_value_source(
            ValueSource::MediaOutputBytes,
            0,
            64,
            5,
            12,
            1,
            bucket,
            &req,
            &specs,
            &[],
            &mut buf,
        )
        .expect("MediaOutputBytes"));
    }

    #[test]
    fn tiered_slab_slot_value_source_defers_scalar_write_to_slot_binder() {
        let diff = sample_diffusion_contract();
        let bucket = &diff.buckets[0];
        let req = DiffusionImageRequest {
            prompt: "test".to_string(),
            prompt_tokens: vec![1, 2],
            negative_prompt_tokens: vec![],
            size: None,
            bucket_index: 0,
            steps: 4,
            seed: 42,
            output_format: "png".to_string(),
            reference_images: vec![],
            reference_image_tensor_bytes: None,
            reference_vision_grid_thw: None,
            reference_media_meta: vec![],
            stream: false,
            core_parameters: vec![],
        };
        let mut buf = Vec::new();
        for avail in [0usize, 64usize] {
            let wrote = encode_diffusion_value_source(
                ValueSource::TieredSlabSlot,
                0,
                avail,
                0,
                4,
                1,
                bucket,
                &req,
                &[],
                &[],
                &mut buf,
            )
            .expect("diffusion scalar encoder must defer TieredSlabSlot cleanly");
            assert!(!wrote);
            assert!(buf.is_empty());
        }

        let plan = ScheduledPlan::test_stub(ProgramKind::Decode, -1, vec![]);
        let tok = NativeTokenizer::byte_fallback(256, vec![0]);
        let default_mask = vec![0xFFu8; 32];
        let streams = HashMap::new();
        for avail in [0usize, 64usize] {
            let wrote = encode_value_source_into(
                ValueSource::TieredSlabSlot,
                0,
                avail,
                1,
                &plan,
                &[],
                &streams,
                &tok,
                &default_mask,
                &mut buf,
            )
            .expect("AR scalar encoder must defer TieredSlabSlot cleanly");
            assert!(!wrote);
            assert!(buf.is_empty());
        }
    }

    fn sample_audio_video_diffusion_contract() -> DiffusionContract {
        use superalloy_ingot::proto::{IterationBounds, MediaModality};
        DiffusionContract {
            modality: MediaModality::AudioVideo as i32,
            iterations: Some(IterationBounds {
                min_steps: 1,
                default_steps: 8,
                max_steps: 32,
            }),
            pixel_format: MediaPixelFormat::Rgb8 as i32,
            audio_format: AudioPcmFormat::PcmF32le as i32,
            default_bucket_index: 0,
            buckets: vec![
                MediaBucketSpec {
                    bucket_index: 0,
                    label: "768x432x24f@24fps".to_string(),
                    width: 768,
                    height: 432,
                    frames: 24,
                    fps_numerator: 24,
                    fps_denominator: 1,
                    audio_sample_rate_hz: 44_100,
                    audio_channels: 2,
                    audio_samples: 44_100,
                    visual_output_bytes: 768 * 432 * 24 * 3,
                    audio_output_bytes: 44_100 * 2 * 4,
                    required_state_row_bytes: 4096,
                },
                MediaBucketSpec {
                    bucket_index: 1,
                    label: "768x432x120f@24fps".to_string(),
                    width: 768,
                    height: 432,
                    frames: 120,
                    fps_numerator: 24,
                    fps_denominator: 1,
                    audio_sample_rate_hz: 44_100,
                    audio_channels: 2,
                    audio_samples: 44_100 * 5,
                    visual_output_bytes: 768 * 432 * 120 * 3,
                    audio_output_bytes: 44_100 * 5 * 2 * 4,
                    required_state_row_bytes: 4096,
                },
                MediaBucketSpec {
                    bucket_index: 2,
                    label: "1280x720x96f@24fps".to_string(),
                    width: 1280,
                    height: 720,
                    frames: 96,
                    fps_numerator: 24,
                    fps_denominator: 1,
                    audio_sample_rate_hz: 48_000,
                    audio_channels: 2,
                    audio_samples: 48_000 * 4,
                    visual_output_bytes: 1280 * 720 * 96 * 3,
                    audio_output_bytes: 48_000 * 4 * 2 * 4,
                    required_state_row_bytes: 4096,
                },
            ],
            max_batch_outputs: 1,
            supports_edits: false,
            supports_mask: false,
            supports_negative_prompt: true,
            max_reference_media: 0,
            max_reference_media_bytes: 0,
            requires_text_encoder: true,
            supported_output_formats: vec!["mp4".to_string()],
            default_output_format: "mp4".to_string(),
        }
    }

    #[test]
    fn video_bucket_selection_snaps_size_frames_seconds_and_fps() {
        let diff = sample_audio_video_diffusion_contract();

        // Omitted / auto returns default_bucket_index (0).
        assert_eq!(
            snap_video_media_bucket(&diff, None, None, None, None)
                .unwrap()
                .bucket_index,
            0
        );
        assert_eq!(
            snap_video_media_bucket(&diff, Some("auto"), None, None, None)
                .unwrap()
                .bucket_index,
            0
        );

        // Requesting 5 seconds selects the 120f@24fps bucket (index 1).
        assert_eq!(
            snap_video_media_bucket(&diff, Some("768x432"), None, Some(5.0), Some(24.0))
                .unwrap()
                .bucket_index,
            1
        );

        // Requesting 1280x720 + 96 frames selects bucket 2.
        assert_eq!(
            snap_video_media_bucket(&diff, Some("1280x720"), Some(96), None, None)
                .unwrap()
                .bucket_index,
            2
        );

        // Invalid parameters fail closed.
        assert!(snap_video_media_bucket(&diff, None, Some(0), None, None).is_err());
        assert!(snap_video_media_bucket(&diff, None, None, Some(-1.0), None).is_err());
        assert!(snap_video_media_bucket(&diff, None, None, None, Some(0.0)).is_err());
        assert!(snap_video_media_bucket(&diff, Some("not-a-size"), None, None, None).is_err());

        // Tie-breaking: equidistant spatial & temporal buckets deterministically prefer lower bucket_index.
        let mut tie_diff = sample_audio_video_diffusion_contract();
        tie_diff.buckets = vec![
            MediaBucketSpec {
                bucket_index: 0,
                label: "640x360x24f@24fps".to_string(),
                width: 640,
                height: 360,
                frames: 24,
                fps_numerator: 24,
                fps_denominator: 1,
                audio_sample_rate_hz: 44_100,
                audio_channels: 2,
                audio_samples: 44_100,
                visual_output_bytes: 640 * 360 * 24 * 3,
                audio_output_bytes: 44_100 * 2 * 4,
                required_state_row_bytes: 4096,
            },
            MediaBucketSpec {
                bucket_index: 1,
                label: "1280x720x96f@24fps".to_string(),
                width: 1280,
                height: 720,
                frames: 96,
                fps_numerator: 24,
                fps_denominator: 1,
                audio_sample_rate_hz: 44_100,
                audio_channels: 2,
                audio_samples: 44_100 * 4,
                visual_output_bytes: 1280 * 720 * 96 * 3,
                audio_output_bytes: 44_100 * 4 * 2 * 4,
                required_state_row_bytes: 4096,
            },
        ];
        // Geometric midpoint of 24 and 96 frames is 48 frames (equal log-distance to both).
        assert_eq!(
            snap_video_media_bucket(&tie_diff, None, Some(48), None, None)
                .unwrap()
                .bucket_index,
            0
        );
        // Geometric midpoint of 1.0s and 4.0s is 2.0s (equal log-distance to both).
        assert_eq!(
            snap_video_media_bucket(&tie_diff, None, None, Some(2.0), None)
                .unwrap()
                .bucket_index,
            0
        );
    }

    #[test]
    fn encode_video_mp4_validates_inputs_and_respects_media_io_feature_gate() {
        let w = 32u32;
        let h = 32u32;
        let frames = 4u32;
        let rgb = vec![0x7Fu8; (w * h * frames * 3) as usize];
        // 4 frames at 24 fps ~ 0.1667 s @ 44.1 kHz => 7350 stereo f32 frames.
        let audio_samples = 7_350usize;
        let mut audio_f32_bytes = Vec::with_capacity(audio_samples * 2 * 4);
        for i in 0..audio_samples {
            let s = ((i as f32) * 0.05).sin() * 0.1;
            audio_f32_bytes.extend_from_slice(&s.to_le_bytes());
            audio_f32_bytes.extend_from_slice(&s.to_le_bytes());
        }

        // Invalid dimensions / format / buffer length fail closed in ALL builds.
        assert!(encode_video_mp4(
            MediaPixelFormat::Rgb8,
            &rgb,
            15,
            32,
            frames,
            24,
            1,
            AudioPcmFormat::PcmF32le,
            None,
            0,
            0,
            "mp4",
        )
        .is_err());
        assert!(encode_video_mp4(
            MediaPixelFormat::Rgb8,
            &rgb[..10],
            w,
            h,
            frames,
            24,
            1,
            AudioPcmFormat::PcmF32le,
            None,
            0,
            0,
            "mp4",
        )
        .is_err());
        assert!(encode_video_mp4(
            MediaPixelFormat::Rgb8,
            &rgb,
            w,
            h,
            frames,
            24,
            1,
            AudioPcmFormat::PcmF32le,
            None,
            0,
            0,
            "webm",
        )
        .is_err());
        assert!(encode_video_mp4(
            MediaPixelFormat::Rgb8,
            &rgb,
            w,
            h,
            frames,
            24,
            1,
            AudioPcmFormat::PcmF32le,
            Some(&[0u8; 5]), // misaligned stereo f32
            44_100,
            2,
            "mp4",
        )
        .is_err());

        let res = encode_video_mp4(
            MediaPixelFormat::Rgb8,
            &rgb,
            w,
            h,
            frames,
            24,
            1,
            AudioPcmFormat::PcmF32le,
            Some(&audio_f32_bytes),
            44_100,
            2,
            "mp4",
        );

        #[cfg(not(feature = "media-io"))]
        {
            let err = res.expect_err("without media-io feature, MP4 muxing must fail closed");
            assert!(
                matches!(err, ForgeError::NotImplemented(ref m) if m.contains("media-io")),
                "expected ForgeError::NotImplemented mentioning media-io, got {err:?}"
            );
        }

        #[cfg(feature = "media-io")]
        {
            let (mp4_bytes, mime) = res.expect("with media-io feature, MP4 muxing must succeed");
            assert_eq!(mime, "video/mp4");
            assert!(mp4_bytes.len() > 128, "expected non-trivial MP4 container");
            assert_eq!(&mp4_bytes[4..8], b"ftyp", "expected ISO BMFF ftyp box");
        }
    }

    #[test]
    fn cancel_deferred_command_prunes_matching_submit_and_diffusion_requests() {
        let (tx1, _rx1) = tokio_mpsc::unbounded_channel();
        let (tx2, _rx2) = tokio_mpsc::unbounded_channel();
        let (tx3, _rx3) = tokio_mpsc::unbounded_channel();
        let mk_inf = || InferenceRequest {
            prompt_tokens: vec![1, 2, 3],
            message_cuts: vec![],
            initial_start: OutputStart::Content,
            max_output_tokens: 4,
            sampling: ResolvedSamplingRequest {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
            },
            core_parameters: vec![],
            cache_salt: None,
            skip_prefix_cache_write: false,
            thinking_token_budget: None,
            disable_tool_parsing: false,
            registered_tool_names: vec![],
            initial_recipient: None,
            seed: 0,
            verbatim: false,
            stops: StopConfig::default(),
            grammar: None,
            image_tensor_bytes: None,
            vision_grid_thw: None,
        };
        let mk_diff = || DiffusionImageRequest {
            prompt: "test".to_string(),
            prompt_tokens: vec![1],
            negative_prompt_tokens: vec![],
            size: None,
            bucket_index: 0,
            steps: 1,
            seed: 0,
            output_format: "png".to_string(),
            reference_images: vec![],
            reference_image_tensor_bytes: None,
            reference_vision_grid_thw: None,
            reference_media_meta: vec![],
            stream: false,
            core_parameters: vec![],
        };

        let mut deferred = VecDeque::new();
        deferred.push_back(WorkerCommand::Submit {
            request_id: 10,
            req: mk_inf(),
            tx: tx1,
        });
        deferred.push_back(WorkerCommand::SubmitDiffusion {
            request_id: 20,
            req: mk_diff(),
            tx: tx2,
        });
        deferred.push_back(WorkerCommand::Submit {
            request_id: 30,
            req: mk_inf(),
            tx: tx3,
        });

        assert_eq!(cancel_deferred_command(&mut deferred, 99), 0);
        assert_eq!(deferred.len(), 3);

        assert_eq!(cancel_deferred_command(&mut deferred, 10), 1);
        assert_eq!(deferred.len(), 2);

        assert_eq!(cancel_deferred_command(&mut deferred, 20), 1);
        assert_eq!(deferred.len(), 1);
        assert!(matches!(
            deferred.front(),
            Some(WorkerCommand::Submit { request_id: 30, .. })
        ));
    }
}
