//! `superalloy-forge`: Zero-Python Metal 4 serving runtime.
//!
//! Strictly ZERO Python, ZERO `MTL4Compiler`, ZERO shader source strings in serving paths,
//! ZERO environment-variable behavior toggles, and ZERO model/recipe policy branches.

pub mod adapter;
pub mod error;
pub mod executor;
pub mod frontend;
pub mod limits;
pub mod metrics;
pub mod model;
pub mod ple_store;
pub mod program_format;
pub mod runtime;
pub mod scheduler;
pub mod server;
pub(crate) mod server_transport;
pub mod slab_store;

pub use adapter::{
    merge_dirty_spans, plan_cohort_execution, restore_span_from_ingot_container,
    verify_adapter_compatibility, AdapterController, AdapterPayloadSource, AdapterSwitchReport,
    AdapterTargetHost, DirtySpan, LoadedAdapterInput, NativeModelAdapterHost, PlannedPatchStep,
};
pub use error::ForgeError;
pub use executor::{
    validate_completion_frame, CompletedFrame, CompletionRecord, CompletionStatus, EventStageGuard,
    FrameTiming, PipeliningContext, PoisonState, ProgramExecutor, COMPLETION_FRAMES,
    COMPLETION_HEADER_WORDS, MAX_FRAME_STAGING_BYTES,
};
pub use frontend::{
    apply_exif_orientation, decode_image_bytes, detect_output_start,
    detect_recipient_start_name,
    expand_vision_placeholder_tokens, expand_vision_placeholder_tokens_with_cuts,
    format_utc_strftime, is_recipient_headers_contract, is_tml_contract,
    lower_pydantic_decimal_pattern, normalize_atem_tool_name, pack_image_data_uris,
    parse_image_data_uri, parse_jpeg_exif_orientation, ChatMessage, ChatPrefixCache, ChatTemplate,
    CompiledGrammar, ImageTokenSpan, MessageCut, NativeTokenizer, OutputStart, PackedVisionInput,
    ParsedToolCall, ParserDelta, RenderedPrompt, ResolvedToolFormat, RgbImage, StopConfig,
    StreamingOutputParser,
};
pub use limits::{
    parse_drain_on_shutdown, parse_duration, parse_pool_address, parse_pool_address_kind,
    parse_size, EmbeddingTableStorage, KvCacheLimit, MemoryLimit, PoolAddress,
    DEFAULT_DRAIN_ON_SHUTDOWN, DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
};
pub use metrics::{AtomicHistogram, ForgeMetrics};
pub use ple_store::{
    estimate_embedding_host_ram_bytes, estimate_embedding_host_ram_bytes_with_assets,
    fast_range_index, write_ple_shard, write_suple002_compressed, write_suple002_from_encoded,
    EmbeddingTableRuntimeConfig, EmbeddingTableShard, EmbeddingTableStore, PleFile, PleFileHeader,
    PleHeader, PleShardWriter, RowCache, StoreTables, Suple002Codec, Suple002GpuDecoder,
    Suple002Header, Suple002Lut, Suple002TableMeta, Suple002Writer, MAX_GPU_DECODER_CACHED_LUTS,
    MAX_PLE_STAGING_BYTES, PLE_ALIGNMENT_BYTES, PLE_FORMAT_VERSION, PLE_MAGIC, ROW_CACHE_SET_WAYS,
    SUPLE002_FORMAT_VERSION, SUPLE002_GUARD_BYTES, SUPLE002_MAGIC,
};
pub use model::{
    plan_dynamic_sizing, CollectiveStage, DynamicCacheSizing, EmbeddingTableStage, LiveAllocation,
    ModelLoadConfig, NativeModel, PreparedProgram, TransportLayout, ALLOC_COMPLETION_RECORDS,
    ALLOC_FRAME_INDEX, ALLOC_SUBMISSION_SEQUENCE, DEFAULT_OPS_PER_CB_SPLIT,
    METAL_DRIVER_MARGIN_BYTES, UMA_RUNTIME_HEADROOM_BYTES,
};
pub use program_format::{
    CollectiveOpDtype, CollectiveOpKind, PipelineSpec, SerializedProgram, SerializedProgramBundle,
    SymbolicArg, SymbolicOp, PROGRAM_BUNDLE_VERSION,
};
pub use runtime::{
    compute_completion_digest, encode_media_pixels, encode_video_mp4, parse_size_string,
    resolve_core_parameters, resolve_core_parameters_with_defaults, snap_media_bucket,
    snap_video_media_bucket, validate_core_parameter_overrides, DiffusionEvent,
    DiffusionImageRequest, EngineConfig, EngineHandle, InferenceRequest, ModelInfo, StreamEvent,
};
pub use scheduler::cost::{CostCatalog, EstimateFreshness, GraphCostKey, DEFAULT_ESTIMATE_TTL_NS};
pub use scheduler::policy::{PolicyConfig, PolicyPreset, ScheduledPlan, SelectionReason};
pub use scheduler::{
    ActiveRequestStageView, FinishReason, GeneratedBurst, PendingTemperRestore, PendingUmaSnapshot,
    RequestHandle, SchedulerRequest, UsefulWorkScheduler,
};
pub use server::{build_router, serve};
pub use server_transport::ServerTransportConfig;
pub use slab_store::{
    estimate_tiered_slab_gpu_bytes, resolve_tiered_slab_slot_bindings,
    select_resident_slab_indices, OwnedSlabLease, ResolvedSlabSlotBinding, SlabBufferView,
    TieredSlabConfig, TieredSlabStats, TieredSlabStore, DEFAULT_SLAB_IO_WORKERS,
    SLAB_IO_CHUNK_BYTES, SLAB_PING_PONG_SLOTS,
};
