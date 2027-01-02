//! `superalloy-ingot`: Signed 16 KiB-aligned `.safetensors` runtime core format,
//! Protobuf `PreparedContract` validator, chunked zstd `MTL4Archive` codec,
//! Ed25519 `ProtectedCore` signing & offline `publisher.json` trust, and content-addressed
//! hardlinked `.verified` blob cache.

pub mod cache;
pub mod contract;
pub mod error;
pub mod executable;
pub mod inspect;
pub mod ple;
pub mod ple_codec;
pub mod proto;
pub mod safetensors;
pub mod signing;

pub use cache::{CachedIngotEntry, VerifiedBlobCache, VERIFIED_MARKER_FILENAME};
pub use contract::{
    cache_geometry_fingerprint, cache_geometry_fingerprint_for_ranks,
    collective_dtype_element_bytes, compute_base_span_metadata_commitment,
    resolve_completion_token_capacity, validate_core_parameters,
    validate_embedding_tables, validate_frontend_contract, validate_safe_relative_slab_path,
    validate_sampling_defaults, validate_speculative_contract, validate_tiered_slabs,
    validate_vision_capacity, PreparedContract, ResolvedSamplingRequest,
    ADAPTER_BASE_SPAN_COMMITMENT_DOMAIN, COLLECTIVE_OP_KINDS, DEFAULT_COMPLETION_TOKEN_CAPACITY,
    MAX_MODEL_CONTRACT_VERSION, MAX_SLAB_STAGING_ALLOCATIONS, METAL_ARG_TABLE_MAX_SLOT,
    MIN_MODEL_CONTRACT_VERSION, STATE_ALIGNMENT_BYTES, SUPPORTED_PAYLOAD_FORMAT_VERSION,
    TENSOR_STRIDE_ALIGN_BYTES,
};
pub use error::IngotError;
pub use executable::{
    encode_executable, verify_and_decode_executable, EncodedExecutable, EXECUTABLE_CHUNK_NBYTES,
    EXECUTABLE_MAX_WINDOW_LOG, MAX_EXECUTABLE_NBYTES,
};
pub use inspect::{
    build_inspect_report, build_inspect_report_with_options, inspect_json,
    inspect_json_with_options, AdapterBaseSpanInspect, AdapterInspect, AllocationInspect,
    DeploymentInspect, DiffusionInspect, FrontendInspect, GraphInspect, InspectOptions,
    InspectReport, IterationBoundsInspect, MediaBucketInspect, RankInspect, SpeculativeInspect,
    TensorInspect,
};
#[doc(hidden)]
pub use ple::ple_test_support;
pub use ple::{
    compute_suple002_layout, decode_suple002_block, encode_suple002_blocks,
    transcode_suple001_to_suple002, validate_suple002_block_offsets, verify_suple002_sha256,
    write_ple_shard, write_suple002_compressed, write_suple002_from_encoded,
    EncodedSuple002Blocks, PleFile, PleFileHeader, PleHeader, PleShardWriter, Suple002Codec,
    Suple002EncoderModel, Suple002Header, Suple002Histogram, Suple002Lut,
    Suple002StreamingEncoder, Suple002TableMeta, Suple002Writer,
    DEFAULT_SUPLE002_STREAM_CHUNK_BYTES, MAX_SUPLE002_BLOCK_BYTES, MAX_SUPLE002_OFFSETS_BYTES,
    PLE_ALIGNMENT_BYTES, PLE_FORMAT_VERSION, PLE_MAGIC, SUPLE002_FORMAT_VERSION,
    SUPLE002_GUARD_BYTES, SUPLE002_HEADER_BYTES, SUPLE002_MAGIC, SUPLE002_META_ALIGN_BYTES,
};
pub use safetensors::{
    materialize_allocation, materialize_allocation_into, write_aligned_safetensors,
    write_directory_ingot, write_packed_ingot,
    ContainerForm, IngotContainer, NamedPayload, SafetensorsFile, SafetensorsHeader, TensorEntry,
    FORMAT_METADATA_VALUE, INGOT_ALIGNMENT, MAX_HEADER_BYTES,
};
pub use signing::{
    key_fingerprint, parse_trust_file, sha256_bytes, sign_protected_core, AuthorizedCore,
    CoreClaim, PublisherProfile, PublisherTrustFile, PublisherTrustStore, VerifiedCore,
    VerifiedDeployment, SIGNATURE_DOMAIN,
};

#[cfg(test)]
mod tests;
