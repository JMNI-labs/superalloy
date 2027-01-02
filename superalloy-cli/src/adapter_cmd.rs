//! Zero-Python CLI subcommand for inspecting dynamic weight-patching adapter cores
//! (`superalloy inspect-adapter`).
//!
//! Dynamic weight-patching adapter core design (`AdapterInfo`, `AdapterBaseSpan`,
//! `PatchBegin` / `PatchAccumulate` / `PatchCommit`, selective dirty-span restore, and
//! zero-idle-VRAM transient staging) inspired by Luke Alonso (`@lukealonso`) and NVIDIA
//! Hyperflare (`NVIDIA/hyperflare-inference#1676`, `#1695`, Apache-2.0), adapted natively for
//! Apple Silicon Metal 4 symbolic `(AllocationId, byte_offset)` rebasing and `F_NOCACHE`
//! direct-I/O restore.
//!
//! Strictly ZERO Python, ZERO model-family names, and ZERO env-var toggles.

use std::fmt::Write as _;
use std::path::PathBuf;

use clap::Args;
use serde::Serialize;
use superalloy::{default_trust_path, format_byte_count, SuperalloyConfig, SuperalloyError};
use superalloy_ingot::proto::{ProgramKind, ServingContract};
use superalloy_ingot::{AdapterBaseSpanInspect, AdapterInspect};

use crate::{open_verified_for_plan, resolve_plan_core_path};

#[derive(Debug, Args)]
pub struct InspectAdapterArgs {
    /// Local adapter ingot path (packed `.safetensors` or directory) or cached core reference.
    #[arg(long, value_name = "PATH")]
    pub core: PathBuf,

    /// Path to offline `publisher.json` trust store.
    #[arg(long = "trust-file", alias = "trust-store", value_name = "PATH")]
    pub trust_file: Option<PathBuf>,

    /// Allow a development-marked core whose publisher profile is not bound to the claimed namespace.
    #[arg(long, default_value_t = false)]
    pub allow_untrusted_dev: bool,

    /// Emit machine-readable JSON output.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AdapterGraphSummary {
    pub name: String,
    pub kind: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub patch_target: String,
    pub input_count: usize,
    pub arg_binding_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectAdapterReport {
    pub core: String,
    pub deployment_id: String,
    pub model_id: String,
    pub identity: String,
    pub adapter_name: String,
    pub base_model_identity: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub source_base_core_id_hex: String,
    pub default_scale: f32,
    pub staging_allocation_id: u32,
    pub staging_nbytes: u64,
    pub dirty_span_count: usize,
    pub dirty_span_bytes: u64,
    pub patch_targets: Vec<String>,
    pub base_spans: Vec<AdapterBaseSpanInspect>,
    pub graphs: Vec<AdapterGraphSummary>,
}

/// Build an [`InspectAdapterReport`] from a validated adapter [`ServingContract`].
pub fn build_inspect_adapter_report(
    core_label: &str,
    deployment_id: &str,
    serving: &ServingContract,
) -> Result<InspectAdapterReport, SuperalloyError> {
    let info = serving.adapter.as_ref().ok_or_else(|| {
        SuperalloyError::Config(format!(
            "core `{core_label}` is not a dynamic weight-patching adapter core (missing ServingContract.adapter)"
        ))
    })?;
    let inspect =
        AdapterInspect::from_contract(info, &serving.adapter_base_spans, &serving.graphs);
    let graphs: Vec<AdapterGraphSummary> = serving
        .graphs
        .iter()
        .map(|g| AdapterGraphSummary {
            name: g.name.clone(),
            kind: ProgramKind::try_from(g.kind)
                .map(|k| format!("{k:?}"))
                .unwrap_or_else(|_| "Unknown".to_string()),
            patch_target: g.patch_target.clone(),
            input_count: g.inputs.len(),
            arg_binding_count: g.arg_bindings.len(),
        })
        .collect();

    Ok(InspectAdapterReport {
        core: core_label.to_string(),
        deployment_id: deployment_id.to_string(),
        model_id: serving.model_id.clone(),
        identity: serving.identity.clone(),
        adapter_name: inspect.adapter_name,
        base_model_identity: inspect.base_model_identity,
        source_base_core_id_hex: inspect.source_base_core_id_hex,
        default_scale: inspect.default_scale,
        staging_allocation_id: inspect.staging_allocation_id,
        staging_nbytes: inspect.staging_nbytes,
        dirty_span_count: inspect.span_count,
        dirty_span_bytes: inspect.total_span_bytes,
        patch_targets: inspect.patch_targets,
        base_spans: inspect.base_spans,
        graphs,
    })
}

pub fn format_inspect_adapter_text(report: &InspectAdapterReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Core:                 {}", report.core);
    let _ = writeln!(out, "Deployment:           {}", report.deployment_id);
    let _ = writeln!(out, "Model ID:             {}", report.model_id);
    let _ = writeln!(out, "Identity:             {}", report.identity);
    let _ = writeln!(out, "Adapter name:         {}", report.adapter_name);
    let _ = writeln!(out, "Base model identity:  {}", report.base_model_identity);
    if !report.source_base_core_id_hex.is_empty() {
        let _ = writeln!(
            out,
            "Source base core ID:  {}",
            report.source_base_core_id_hex
        );
    }
    let _ = writeln!(out, "Default scale:        {}", report.default_scale);
    let _ = writeln!(
        out,
        "Transient staging:    {} ({} bytes; alloc_id={})",
        format_byte_count(report.staging_nbytes),
        report.staging_nbytes,
        report.staging_allocation_id
    );
    let _ = writeln!(
        out,
        "Dirty base spans:     {} span(s), {} ({} bytes)",
        report.dirty_span_count,
        format_byte_count(report.dirty_span_bytes),
        report.dirty_span_bytes
    );
    if report.patch_targets.is_empty() {
        let _ = writeln!(out, "Patch targets:        (ungrouped direct ops)");
    } else {
        let _ = writeln!(
            out,
            "Patch targets ({}):   {}",
            report.patch_targets.len(),
            report.patch_targets.join(", ")
        );
    }
    let _ = writeln!(out, "Graphs ({}):", report.graphs.len());
    for g in &report.graphs {
        let target_note = if g.patch_target.is_empty() {
            "(ungrouped)"
        } else {
            g.patch_target.as_str()
        };
        let _ = writeln!(
            out,
            "  - {} [kind={}, target={}, inputs={}, args={}]",
            g.name, g.kind, target_note, g.input_count, g.arg_binding_count
        );
    }
    out
}

pub fn execute_inspect_adapter(
    args: &InspectAdapterArgs,
    file_cfg: &SuperalloyConfig,
) -> Result<InspectAdapterReport, SuperalloyError> {
    let core_path = resolve_plan_core_path(&args.core, file_cfg)?;
    let trust_path = args
        .trust_file
        .clone()
        .or_else(|| file_cfg.trust_file.clone())
        .unwrap_or_else(default_trust_path);
    let verified = open_verified_for_plan(&core_path, &trust_path, args.allow_untrusted_dev)?;
    let dep = verified
        .deployments
        .first()
        .ok_or_else(|| SuperalloyError::Config("ingot contains zero deployments".to_string()))?;
    let serving = dep.deployment.contract.as_ref().ok_or_else(|| {
        SuperalloyError::Config(format!(
            "deployment `{}` missing ServingContract",
            dep.deployment.deployment_id
        ))
    })?;
    let core_label = core_path.display().to_string();
    build_inspect_adapter_report(&core_label, &dep.deployment.deployment_id, serving)
}

pub fn run_inspect_adapter(
    args: &InspectAdapterArgs,
    file_cfg: &SuperalloyConfig,
) -> Result<(), SuperalloyError> {
    let report = execute_inspect_adapter(args, file_cfg)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_inspect_adapter_text(&report));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Command};
    use clap::Parser;
    use ed25519_dalek::SigningKey;
    use std::fs;
    use std::path::Path;
    use superalloy::TrustManager;
    use superalloy_ingot::proto::{
        AdapterBaseSpan, AdapterInfo, Allocation, CacheGeometry, ContinuationLayout, CoreBody,
        DeploymentBody, GraphContract, InputIndexing, PublisherMetadata, RankBody, StorageClass,
        ValueBinding, ValueSource, VisionCapacity,
    };
    use superalloy_ingot::{sha256_bytes, sign_protected_core, write_packed_ingot, PublisherProfile};

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "superalloy_cli_adapter_test_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_signed_adapter_core(dir: &Path, is_adapter: bool) -> (PathBuf, PathBuf) {
        let signing_key = SigningKey::from_bytes(&[0x5Au8; 32]);
        let verifying_key = signing_key.verifying_key();

        let (graphs, adapter, spans) = if is_adapter {
            (
                vec![
                    GraphContract {
                        name: "begin_qkv".to_string(),
                        kind: ProgramKind::PatchBegin as i32,
                        batch_capacity: 1,
                        token_capacity: 0,
                        prefill_capacity: 0,
                        draft_tokens: None,
                        verify_tokens: None,
                        packed_token_capacity: 0,
                        state_rows_per_request: 0,
                        inputs: vec![],
                        state: vec![],
                        draft_cursor: None,
                        embedding_tables: vec![],
                        tuned_bindings: vec![],
                        arg_bindings: vec![],
                        media_bucket_index: None,
                        patch_target: "layer0.qkv".to_string(),
                    },
                    GraphContract {
                        name: "acc_qkv".to_string(),
                        kind: ProgramKind::PatchAccumulate as i32,
                        batch_capacity: 1,
                        token_capacity: 0,
                        prefill_capacity: 0,
                        draft_tokens: None,
                        verify_tokens: None,
                        packed_token_capacity: 0,
                        state_rows_per_request: 0,
                        inputs: vec![ValueBinding {
                            allocation_id: 102,
                            byte_offset: 0,
                            source: ValueSource::AdapterScale as i32,
                            indexing: InputIndexing::Scalar as i32,
                            value_offset: 0,
                            padding: 0,
                            core_parameter_index: 0,
                            embedding_table_id: 0,
                        }],
                        state: vec![],
                        draft_cursor: None,
                        embedding_tables: vec![],
                        tuned_bindings: vec![],
                        arg_bindings: vec![],
                        media_bucket_index: None,
                        patch_target: "layer0.qkv".to_string(),
                    },
                    GraphContract {
                        name: "commit_qkv".to_string(),
                        kind: ProgramKind::PatchCommit as i32,
                        batch_capacity: 1,
                        token_capacity: 0,
                        prefill_capacity: 0,
                        draft_tokens: None,
                        verify_tokens: None,
                        packed_token_capacity: 0,
                        state_rows_per_request: 0,
                        inputs: vec![],
                        state: vec![],
                        draft_cursor: None,
                        embedding_tables: vec![],
                        tuned_bindings: vec![],
                        arg_bindings: vec![],
                        media_bucket_index: None,
                        patch_target: "layer0.qkv".to_string(),
                    },
                ],
                Some(AdapterInfo {
                    base_model_identity: "synthetic-base-v1".to_string(),
                    adapter_name: "cinematic-style".to_string(),
                    source_base_core_id: vec![0x11; 32],
                    default_scale: 0.8,
                    staging_allocation_id: 900,
                    staging_nbytes: 8_192,
                }),
                vec![AdapterBaseSpan {
                    base_allocation_id: 1,
                    byte_offset: 0,
                    byte_length: 8_192,
                    base_payload_sha256: vec![0x22; 32],
                }],
            )
        } else {
            (
                vec![GraphContract {
                    name: "encode_b1".to_string(),
                    kind: ProgramKind::Encode as i32,
                    batch_capacity: 1,
                    token_capacity: 1,
                    prefill_capacity: 0,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 1,
                    state_rows_per_request: 0,
                    inputs: vec![ValueBinding {
                        allocation_id: 102,
                        byte_offset: 0,
                        source: ValueSource::EmbeddingF32 as i32,
                        indexing: InputIndexing::Scalar as i32,
                        value_offset: 0,
                        padding: 0,
                        core_parameter_index: 0,
                        embedding_table_id: 0,
                    }],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![],
                    media_bucket_index: None,
                    patch_target: String::new(),
                }],
                None,
                vec![],
            )
        };

        let serving = ServingContract {
            model_id: "org/test-adapter-cli".to_string(),
            identity: "test-adapter-cli-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: None,
            sampling_defaults: None,
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 0,
                planes: vec![],
                row_plane_name: String::new(),
                row_bytes: 0,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 0,
                regions: vec![],
                state_rows_per_request: 0,
            }),
            max_active: 1,
            max_sequence_tokens: 1,
            prefill_chunk_size: 0,
            page_tokens: 0,
            completion_token_capacity: 0,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs,
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
            diffusion: None,
            adapter,
            adapter_base_spans: spans,
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };

        let allocs = vec![Allocation {
            id: 102,
            name: "adapter.scale".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        }];

        let deployment_id = "apple10-metal4-tp1".to_string();
        let rank_body = RankBody {
            rank: 0,
            deployment_id: deployment_id.clone(),
            allocations: allocs,
            initializers: vec![],
            payloads: vec![],
            resources: vec![],
        };
        let dep_body = DeploymentBody {
            deployment_id: deployment_id.clone(),
            tensor_parallel: 1,
            contract: Some(serving),
            payloads: vec![],
            ranks: vec![],
        };
        let core_body = CoreBody {
            format_version: 2,
            core_id: sha256_bytes(b"adapter-cli-test").to_vec(),
            model_identity: "test-adapter-cli-v1".to_string(),
            hardware_identity: "apple10-metal4".to_string(),
            publisher: Some(PublisherMetadata {
                namespace: "adapter-cli-test".to_string(),
                official_source: String::new(),
                development: true,
                license_name: "Apache-2.0".to_string(),
                license_link: String::new(),
                ranks: 1,
            }),
            payloads: vec![],
            assets: vec![],
            deployments: vec![],
        };

        let protected = sign_protected_core(
            &signing_key,
            core_body,
            vec![(dep_body, vec![rank_body])],
        )
        .expect("sign adapter core");

        let core_path = dir.join(if is_adapter {
            "adapter.safetensors"
        } else {
            "non_adapter.safetensors"
        });
        write_packed_ingot(&core_path, &protected, vec![deployment_id], &[])
            .expect("write packed ingot");

        let trust_path = dir.join("publisher.json");
        let tm = TrustManager::new(&trust_path);
        tm.add_publisher(PublisherProfile {
            name: "adapter-cli-test".to_string(),
            namespace: "adapter-cli-test".to_string(),
            public_key: verifying_key.to_bytes(),
            development: true,
        })
        .expect("add trust profile");

        (core_path, trust_path)
    }

    #[test]
    fn cli_parses_inspect_adapter_flags_and_inspects_signed_core() {
        let dir = temp_dir("inspect");
        let (adapter_path, trust_path) = write_signed_adapter_core(&dir, true);

        let cli = Cli::try_parse_from([
            "superalloy",
            "inspect-adapter",
            "--core",
            adapter_path.to_str().unwrap(),
            "--trust-file",
            trust_path.to_str().unwrap(),
            "--allow-untrusted-dev",
            "--json",
        ])
        .expect("parse inspect-adapter");
        let Command::InspectAdapter(args) = cli.command else {
            panic!("expected Command::InspectAdapter");
        };
        assert!(args.json);
        assert!(args.allow_untrusted_dev);

        let report =
            execute_inspect_adapter(&args, &SuperalloyConfig::default()).expect("inspect adapter");
        assert_eq!(report.adapter_name, "cinematic-style");
        assert_eq!(report.base_model_identity, "synthetic-base-v1");
        assert_eq!(report.default_scale, 0.8);
        assert_eq!(report.staging_allocation_id, 900);
        assert_eq!(report.staging_nbytes, 8_192);
        assert_eq!(report.dirty_span_count, 1);
        assert_eq!(report.dirty_span_bytes, 8_192);
        assert_eq!(report.patch_targets, vec!["layer0.qkv".to_string()]);
        assert_eq!(report.graphs.len(), 3);
        assert_eq!(report.graphs[0].kind, "PatchBegin");
        assert_eq!(report.graphs[1].kind, "PatchAccumulate");
        assert_eq!(report.graphs[2].kind, "PatchCommit");

        let text = format_inspect_adapter_text(&report);
        assert!(text.contains("cinematic-style"));
        assert!(text.contains("synthetic-base-v1"));
        assert!(text.contains("layer0.qkv"));
        assert!(text.contains("PatchAccumulate"));

        let json_str = serde_json::to_string_pretty(&report).expect("json serialize");
        assert!(json_str.contains("\"adapter_name\": \"cinematic-style\""));

        // Non-adapter core must be rejected cleanly.
        let (non_adapter_path, _) = write_signed_adapter_core(&dir, false);
        let non_args = InspectAdapterArgs {
            core: non_adapter_path,
            trust_file: Some(trust_path),
            allow_untrusted_dev: false,
            json: false,
        };
        let err = execute_inspect_adapter(&non_args, &SuperalloyConfig::default()).unwrap_err();
        assert!(
            err.to_string().contains("not a dynamic weight-patching adapter core"),
            "unexpected error: {err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
