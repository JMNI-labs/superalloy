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
mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use superalloy_ingot::PublisherProfile;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_app_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn trust_manager_pem_roundtrip_and_revocation() {
        let dir = temp_dir("trust");
        let _c = Cleanup(dir.clone());

        let key = SigningKey::from_bytes(&[0x19u8; 32]);
        let pem = encode_signing_key_pem(&key);
        let parsed = parse_signing_key_str(&pem).expect("parse PKCS#8 PEM");
        assert_eq!(parsed.as_bytes(), key.as_bytes());

        let pub_hex = hex::encode(key.verifying_key().to_bytes());
        assert_eq!(
            parse_public_key(&pub_hex).expect("parse hex pubkey"),
            key.verifying_key().to_bytes()
        );

        let trust_path = dir.join("publisher.json");
        let mgr = TrustManager::new(&trust_path);
        let fp = mgr
            .add_publisher(PublisherProfile {
                name: "Test Pub".to_string(),
                namespace: "org-test".to_string(),
                public_key: key.verifying_key().to_bytes(),
                development: true,
            })
            .expect("add publisher");
        assert_eq!(mgr.list_publishers().unwrap().publishers.len(), 1);
        let store = mgr.load_store().unwrap();
        let fp_bytes: [u8; 32] = hex::decode(&fp).unwrap().try_into().unwrap();
        assert!(store.resolve_key(&fp_bytes, "org-test").is_ok());

        mgr.revoke_fingerprint(&fp).expect("revoke");
        let revoked_store = mgr.load_store().unwrap();
        assert!(revoked_store.resolve_key(&fp_bytes, "org-test").is_err());
    }

    #[test]
    fn hub_plan_and_doctor_on_m5_pro() {
        let hub = HubClient::new(HubConfig::default());
        let plan = hub
            .plan_download(
                &HubCoreRef {
                    repo_id: "org/model-core".to_string(),
                    revision: "abc1234".to_string(),
                    filename: "model.safetensors".to_string(),
                },
                "/tmp/staging",
            )
            .expect("plan_download");
        assert_eq!(
            plan.url,
            "https://huggingface.co/org/model-core/resolve/abc1234/model.safetensors"
        );
        assert_eq!(plan.cache_model_key, "org--model-core");

        let report = run_doctor(0).expect("run_doctor");
        assert!(report.ready, "M5 Pro must report ready=true");
        assert!(report.page_size_16k_verified);
        assert!(report.metal_device.supports_metal4);
    }

    #[test]
    fn model_cache_gc_cleans_unreferenced_blobs() {
        let dir = temp_dir("cache_gc");
        let _c = Cleanup(dir.clone());
        let mgr = ModelCacheManager::open(&dir).expect("open cache");
        let orphan = mgr.cache().blobs_dir().join("deadbeef.safetensors");
        fs::write(&orphan, b"orphan data").unwrap();
        let stale = mgr.cache().root().join("staging").join("stale.tmp");
        fs::write(&stale, b"tmp").unwrap();

        let gc = mgr.gc().expect("gc");
        assert_eq!(gc.removed_blobs, 1);
        assert_eq!(gc.removed_staging_entries, 1);
        assert!(!orphan.exists());
        assert!(!stale.exists());
    }

    fn build_test_ingot_core(
        signing_key: &SigningKey,
        core_id: [u8; 32],
        namespace: &str,
        development: bool,
        weight_bytes: &[u8],
    ) -> (
        superalloy_ingot::proto::ProtectedCore,
        [u8; 32],
    ) {
        use superalloy_ingot::proto::*;
        use superalloy_ingot::{sha256_bytes, sign_protected_core, SUPPORTED_PAYLOAD_FORMAT_VERSION};

        let weight_id = sha256_bytes(weight_bytes);
        let allocs = vec![
            Allocation {
                id: 1,
                name: "weights.layer0".to_string(),
                storage_class: StorageClass::PersistentWeights as i32,
                nbytes: 65_536,
                alignment: 16_384,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 2,
                name: "retained.inputs".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 3,
                name: "scratch.arena".to_string(),
                storage_class: StorageClass::ScratchArena as i32,
                nbytes: 65_536,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ];
        let serving = ServingContract {
            model_id: "org/test-sign".to_string(),
            identity: "test-sign-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            vocab: Some(VocabContract {
                vocabulary: 32_768,
                input_vocabulary: 32_768,
                eos_token_ids: vec![2],
                rejected_tokens: vec![],
            }),
            sampling_defaults: Some(DefaultSamplingParameters {
                seed: None,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                ranges: None,
            }),
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 64,
                planes: vec![PagePlane {
                    name: "kv.0.k".to_string(),
                    unit_bytes: 4096,
                }],
                row_plane_name: "rows".to_string(),
                row_bytes: 256,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 256,
                regions: vec![StateRegion {
                    name: "r0".to_string(),
                    offset_bytes: 0,
                    size_bytes: 256,
                }],
                state_rows_per_request: 1,
            }),
            max_active: 1,
            max_sequence_tokens: 1024,
            prefill_chunk_size: 128,
            page_tokens: 64,
            completion_token_capacity: 8,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
        };
        let rank_body = RankBody {
            rank: 0,
            deployment_id: "dep0".to_string(),
            allocations: allocs,
            initializers: vec![],
            payloads: vec![PayloadDescriptor {
                id: weight_id.to_vec(),
                nbytes: weight_bytes.len() as u64,
            }],
            resources: vec![],
        };
        let dep_body = DeploymentBody {
            deployment_id: "dep0".to_string(),
            tensor_parallel: 1,
            contract: Some(serving),
            payloads: vec![],
            ranks: vec![],
        };
        let core_body = CoreBody {
            format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            core_id: core_id.to_vec(),
            model_identity: "test-sign-v1".to_string(),
            hardware_identity: "apple10".to_string(),
            publisher: Some(PublisherMetadata {
                namespace: namespace.to_string(),
                official_source: "https://example.invalid/test".to_string(),
                development,
                license_name: "Apache-2.0".to_string(),
                license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
                ranks: 1,
            }),
            payloads: vec![],
            assets: vec![],
            deployments: vec![],
        };
        let protected = sign_protected_core(signing_key, core_body, vec![(dep_body, vec![rank_body])])
            .expect("sign_protected_core");
        (protected, weight_id)
    }

    #[test]
    fn encrypted_key_roundtrip_wrong_passphrase_and_permissions() {
        let dir = temp_dir("enckey");
        let _c = Cleanup(dir.clone());

        let key = generate_signing_key().expect("generate_signing_key");
        assert!(validate_passphrase("too-short").is_err());
        let pass = "correct-horse-battery-staple-42";

        // Fast scrypt params for unit test of envelope tamper/bounds.
        let pem_fast = encode_encrypted_signing_key_pem_with_params(&key, pass, 10, 8, 1)
            .expect("encode fast");
        assert!(is_encrypted_signing_key_pem(&pem_fast));
        let dec = parse_encrypted_signing_key_pem(&pem_fast, pass).expect("decrypt");
        assert_eq!(dec.as_bytes(), key.as_bytes());
        assert!(parse_encrypted_signing_key_pem(&pem_fast, "wrong-passphrase-1234").is_err());
        assert!(parse_signing_key_str(&pem_fast).is_err());

        // Full default params saved to disk with 0700 dir and 0600 file perms.
        let key_dir = dir.join("keys");
        let key_path = key_dir.join("publisher.pem");
        save_encrypted_signing_key_file(&key_path, &key, pass).expect("save encrypted key");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::metadata(&key_dir).unwrap().permissions().mode() & 0o777;
            let file_mode = fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700, "key dir must be 0700");
            assert_eq!(file_mode, 0o600, "private key file must be 0600");
        }

        // Loading without passphrase fails closed.
        assert!(load_signing_key_with_passphrase(&key_path, None).is_err());
        let (loaded, is_legacy) =
            load_signing_key_with_passphrase(&key_path, Some(pass)).expect("load encrypted");
        assert!(!is_legacy);
        assert_eq!(loaded.as_bytes(), key.as_bytes());

        // Passing passphrase for legacy plaintext key fails closed.
        let legacy_path = dir.join("legacy.pem");
        fs::write(&legacy_path, encode_signing_key_pem(&key)).unwrap();
        assert!(load_signing_key_with_passphrase(&legacy_path, Some(pass)).is_err());
        let (legacy_loaded, was_legacy) =
            load_signing_key_with_passphrase(&legacy_path, None).expect("load legacy");
        assert!(was_legacy);
        assert_eq!(legacy_loaded.as_bytes(), key.as_bytes());

        // publisher.json created inside a new private dir enforces 0700/0600 and reads array form.
        let trust_dir = dir.join("trust");
        let trust_path = trust_dir.join("publisher.json");
        let mgr = TrustManager::new(&trust_path);
        mgr.add_publisher(PublisherProfile {
            name: "Enc Org".to_string(),
            namespace: "enc-org".to_string(),
            public_key: key.verifying_key().to_bytes(),
            development: false,
        })
        .expect("add publisher");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&trust_dir).unwrap().permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(
                fs::metadata(&trust_path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let array_entry =
            publisher_json_entry("Enc Org", "enc-org", &key.verifying_key(), false);
        assert!(array_entry.is_array());
        let array_store = superalloy_ingot::PublisherTrustStore::from_json_slice(
            serde_json::to_vec(&array_entry).unwrap().as_slice(),
        )
        .expect("array entry parses");
        let fp = superalloy_ingot::key_fingerprint(&key.verifying_key());
        assert!(array_store.resolve_key(&fp, "enc-org").is_ok());
    }

    #[test]
    fn sign_ingot_file_streams_packed_and_directory_detects_tamper_and_rotates_core_id() {
        use std::io::{Read, Seek, SeekFrom, Write};
        use superalloy_ingot::{
            write_directory_ingot, write_packed_ingot, NamedPayload, PublisherTrustStore,
            SafetensorsFile, VerifiedCore,
        };

        let dir = temp_dir("stream_sign");
        let _c = Cleanup(dir.clone());

        let old_key = SigningKey::from_bytes(&[0x11; 32]);
        let new_key = SigningKey::from_bytes(&[0x22; 32]);
        let new_key_path = dir.join("new.pem");
        let pass = "super-secret-passphrase-for-test-99";
        save_encrypted_signing_key_file(&new_key_path, &new_key, pass).unwrap();

        let weights: Vec<u8> = (0..(5 * 1024 * 1024 + 137))
            .map(|i| ((i * 29 + 7) & 0xFF) as u8)
            .collect();
        let old_core_id = [0xAA; 32];
        let (protected, weight_id) =
            build_test_ingot_core(&old_key, old_core_id, "old-ns", true, &weights);

        let named = [NamedPayload {
            payload_id: weight_id,
            directory_rel_path: "weights/layer-000.safetensors".to_string(),
            packed_tensor_name: "weights.layer-000".to_string(),
            bytes: &weights,
        }];

        // 1. Packed ingot re-sign (to new path AND in-place atomic overwrite).
        let packed_in = dir.join("in.safetensors");
        let packed_out = dir.join("out.safetensors");
        write_packed_ingot(&packed_in, &protected, vec!["dep0".to_string()], &named).unwrap();

        let (fp, is_legacy) = sign_ingot_file_with_passphrase(
            &packed_in,
            &new_key_path,
            Some(pass),
            &packed_out,
            Some("new-ns"),
            Some(false),
        )
        .expect("re-sign packed ingot");
        assert!(!is_legacy);
        assert_eq!(fp, hex::encode(superalloy_ingot::key_fingerprint(&new_key.verifying_key())));

        let mut trust = PublisherTrustStore::new();
        trust
            .add_profile(PublisherProfile {
                name: "New Pub".to_string(),
                namespace: "new-ns".to_string(),
                public_key: new_key.verifying_key().to_bytes(),
                development: false,
            })
            .unwrap();
        let verified = VerifiedCore::open(&packed_out, &trust).expect("verify re-signed packed");
        assert_ne!(verified.core_body.core_id.as_slice(), &old_core_id[..], "core_id must rotate");
        assert!(!verified.publisher_profile.development);
        assert!(verified.authorize("new-ns", true).is_ok());

        // In-place re-sign on packed_out rotates core_id again atomically.
        let prev_id = VerifiedCore::open(&packed_out, &trust)
            .unwrap()
            .core_body
            .core_id
            .clone();
        sign_ingot_file_with_passphrase(
            &packed_out,
            &new_key_path,
            Some(pass),
            &packed_out,
            None,
            None,
        )
        .expect("in-place re-sign packed");
        let after_inplace = VerifiedCore::open(&packed_out, &trust).expect("verify in-place packed");
        assert_ne!(after_inplace.core_body.core_id, prev_id);
        assert!(after_inplace.authorize("new-ns", true).is_ok());

        // 2. Tampered source payload MUST fail closed BEFORE writing output.
        let tampered_src = dir.join("tampered.safetensors");
        fs::copy(&packed_in, &tampered_src).unwrap();
        let sf = SafetensorsFile::open(&tampered_src).unwrap();
        let entry = sf.header().tensor("weights.layer-000").unwrap();
        let off = sf.header().data_start + entry.offset + 42;
        drop(sf);
        let mut f = fs::OpenOptions::new().read(true).write(true).open(&tampered_src).unwrap();
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut byte = [0u8; 1];
        f.read_exact(&mut byte).unwrap();
        byte[0] ^= 0xFF;
        f.seek(SeekFrom::Start(off)).unwrap();
        f.write_all(&byte).unwrap();
        f.sync_all().unwrap();
        drop(f);
        let refused_out = dir.join("refused.safetensors");
        let err = sign_ingot_file_with_passphrase(
            &tampered_src,
            &new_key_path,
            Some(pass),
            &refused_out,
            Some("new-ns"),
            Some(false),
        )
        .expect_err("tampered source must be rejected");
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert!(!refused_out.exists(), "output must not be created on tamper failure");

        // 3. Directory ingot re-sign preserves executable companion files & hard-links payloads.
        let dir_in = dir.join("dir_in");
        let dir_out = dir.join("dir_out");
        write_directory_ingot(&dir_in, &protected, vec!["dep0".to_string()], &named).unwrap();
        let helper_path = dir_in.join("companion_tool.sh");
        fs::write(&helper_path, "#!/bin/sh\necho ok\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&helper_path, fs::Permissions::from_mode(0o755)).unwrap();
        }
        sign_ingot_file_with_passphrase(
            &dir_in,
            &new_key_path,
            Some(pass),
            &dir_out,
            Some("new-ns"),
            Some(false),
        )
        .expect("re-sign directory ingot");
        let verified_dir = VerifiedCore::open(&dir_out, &trust).expect("verify re-signed dir");
        assert_ne!(verified_dir.core_body.core_id.as_slice(), &old_core_id[..]);
        assert!(verified_dir.authorize("new-ns", true).is_ok());
        let out_helper = dir_out.join("companion_tool.sh");
        assert!(out_helper.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&out_helper).unwrap().permissions().mode() & 0o111,
                0o111,
                "executable bit on companion file must be preserved"
            );
        }

        // In-place directory re-sign works cleanly.
        sign_ingot_file_with_passphrase(
            &dir_out,
            &new_key_path,
            Some(pass),
            &dir_out,
            Some("new-ns"),
            Some(false),
        )
        .expect("in-place directory re-sign");
        assert!(VerifiedCore::open(&dir_out, &trust)
            .unwrap()
            .authorize("new-ns", true)
            .is_ok());
    }

    #[test]
    fn session_start_fails_closed_on_unimplemented_flags() {
        let dir = temp_dir("fail_closed_flags");
        let _c = Cleanup(dir.clone());
        let trust = superalloy_ingot::PublisherTrustStore::new();

        // Remote TCP prefix-cache pool must fail closed.
        let mut cfg_tcp = SessionConfig::new(dir.join("missing.safetensors"), trust.clone(), dir.clone());
        cfg_tcp.prefix_cache_pool = Some("127.0.0.1:9999".to_string());
        let err = ServingSession::start(cfg_tcp)
            .err()
            .expect("remote TCP pool must fail closed");
        assert!(err.to_string().contains("not yet implemented"));

        // Remote TLS prefix-cache pool must fail closed.
        let mut cfg_tls = SessionConfig::new(dir.join("missing.safetensors"), trust.clone(), dir.clone());
        cfg_tls.prefix_cache_pool = Some("tls:pool.example.com:9999".to_string());
        let err = ServingSession::start(cfg_tls)
            .err()
            .expect("remote TLS pool must fail closed");
        assert!(err.to_string().contains("not yet implemented"));

        // Invalid embedding table config (e.g., 0 worker threads) must fail closed before opening ingot.
        let mut cfg_emb_bad = SessionConfig::new(dir.join("missing.safetensors"), trust.clone(), dir.clone());
        cfg_emb_bad.embedding_table_workers = Some(0);
        assert!(
            ServingSession::start(cfg_emb_bad).is_err(),
            "zero embedding table workers must fail closed"
        );

        // Valid non-default embedding table storage is wired into the Metal 4 runtime and must
        // pass config validation (failing only later when opening the missing ingot file).
        let mut cfg_emb = SessionConfig::new(dir.join("missing.safetensors"), trust.clone(), dir.clone());
        cfg_emb.embedding_table_storage = Some(superalloy_forge::EmbeddingTableStorage::Ram);
        let err = ServingSession::start(cfg_emb)
            .err()
            .expect("missing ingot must fail after passing embedding config validation");
        assert!(
            !err.to_string().contains("not yet wired"),
            "non-default embedding_table_storage is now wired; unexpected error: {err}"
        );

        // `--stage-only` without `--hosts` must fail closed before opening any ingot or GPU.
        let mut cfg_stage_no_hosts = SessionConfig::new(dir.join("missing.safetensors"), trust, dir);
        cfg_stage_no_hosts.stage_only = true;
        let err = stage_cluster_ingot(&cfg_stage_no_hosts)
            .expect_err("--stage-only without --hosts must fail closed");
        assert!(err.to_string().contains("--hosts"), "got: {err}");
    }

    #[test]
    fn stage_cluster_ingot_verifies_multi_rank_directory_without_gpu_init() {
        use superalloy_ingot::proto::*;
        use superalloy_ingot::{
            sha256_bytes, sign_protected_core, write_directory_ingot, NamedPayload,
            PublisherTrustStore, SUPPORTED_PAYLOAD_FORMAT_VERSION,
        };

        let dir = temp_dir("stage_tp2");
        let _c = Cleanup(dir.clone());

        let key = SigningKey::from_bytes(&[0x61; 32]);
        let w0 = vec![0x11u8; 65_536];
        let w1 = vec![0x22u8; 65_536];
        let id0 = sha256_bytes(&w0);
        let id1 = sha256_bytes(&w1);

        let make_rank = |rank: u32, pid: [u8; 32]| RankBody {
            rank,
            deployment_id: "tp2".to_string(),
            allocations: vec![
                Allocation {
                    id: 1,
                    name: "weights.layer0".to_string(),
                    storage_class: StorageClass::PersistentWeights as i32,
                    nbytes: 65_536,
                    alignment: 16_384,
                    sizing: None,
                    relocations: vec![],
                },
                Allocation {
                    id: 2,
                    name: "retained.inputs".to_string(),
                    storage_class: StorageClass::RetainedStorage as i32,
                    nbytes: 4096,
                    alignment: 256,
                    sizing: None,
                    relocations: vec![],
                },
                Allocation {
                    id: 3,
                    name: "scratch.arena".to_string(),
                    storage_class: StorageClass::ScratchArena as i32,
                    nbytes: 65_536,
                    alignment: 256,
                    sizing: None,
                    relocations: vec![],
                },
            ],
            initializers: vec![],
            payloads: vec![PayloadDescriptor {
                id: pid.to_vec(),
                nbytes: 65_536,
            }],
            resources: vec![],
        };

        let serving = ServingContract {
            model_id: "org/test-tp2".to_string(),
            identity: "test-tp2-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            vocab: Some(VocabContract {
                vocabulary: 32_768,
                input_vocabulary: 32_768,
                eos_token_ids: vec![2],
                rejected_tokens: vec![],
            }),
            sampling_defaults: Some(DefaultSamplingParameters {
                seed: None,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                ranges: None,
            }),
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 64,
                planes: vec![PagePlane {
                    name: "kv.0.k".to_string(),
                    unit_bytes: 4096,
                }],
                row_plane_name: "rows".to_string(),
                row_bytes: 256,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 256,
                regions: vec![StateRegion {
                    name: "r0".to_string(),
                    offset_bytes: 0,
                    size_bytes: 256,
                }],
                state_rows_per_request: 1,
            }),
            max_active: 1,
            max_sequence_tokens: 1024,
            prefill_chunk_size: 128,
            page_tokens: 64,
            completion_token_capacity: 8,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
        };
        let dep_body = DeploymentBody {
            deployment_id: "tp2".to_string(),
            tensor_parallel: 2,
            contract: Some(serving),
            payloads: vec![],
            ranks: vec![],
        };
        let core_body = CoreBody {
            format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            core_id: vec![0x77; 32],
            model_identity: "test-tp2-v1".to_string(),
            hardware_identity: "apple10".to_string(),
            publisher: Some(PublisherMetadata {
                namespace: "org-test".to_string(),
                official_source: "https://example.invalid/tp2".to_string(),
                development: true,
                license_name: "Apache-2.0".to_string(),
                license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
                ranks: 2,
            }),
            payloads: vec![],
            assets: vec![],
            deployments: vec![],
        };
        let protected = sign_protected_core(
            &key,
            core_body,
            vec![(dep_body, vec![make_rank(0, id0), make_rank(1, id1)])],
        )
        .expect("sign tp2 core");

        let ingot_dir = dir.join("tp2-ingot");
        let named = [
            NamedPayload {
                payload_id: id0,
                directory_rel_path: "weights/rank-0/layer-000.safetensors".to_string(),
                packed_tensor_name: "weights.rank-0.layer-000".to_string(),
                bytes: &w0,
            },
            NamedPayload {
                payload_id: id1,
                directory_rel_path: "weights/rank-1/layer-000.safetensors".to_string(),
                packed_tensor_name: "weights.rank-1.layer-000".to_string(),
                bytes: &w1,
            },
        ];
        write_directory_ingot(&ingot_dir, &protected, vec!["tp2".to_string()], &named).unwrap();

        let mut trust = PublisherTrustStore::new();
        trust
            .add_profile(PublisherProfile {
                name: "Test TP2".to_string(),
                namespace: "org-test".to_string(),
                public_key: key.verifying_key().to_bytes(),
                development: true,
            })
            .unwrap();

        let mut cfg = SessionConfig::new(ingot_dir.clone(), trust.clone(), dir.join("cache"));
        cfg.stage_only = true;
        cfg.hosts = vec!["localhost".to_string(), "127.0.0.1".to_string()];

        let report = stage_cluster_ingot(&cfg).expect("stage_cluster_ingot must succeed locally");
        assert_eq!(report.world_size, 2);
        assert_eq!(report.peers.len(), 1);
        assert_eq!(report.peers[0].rank, 1);
        assert_eq!(report.peers[0].status, PeerStagingStatus::LocalSkipped);

        // Wrong host count must fail closed.
        let mut cfg_bad_count = SessionConfig::new(ingot_dir, trust, dir.join("cache"));
        cfg_bad_count.stage_only = true;
        cfg_bad_count.hosts = vec!["localhost".to_string()];
        let err = stage_cluster_ingot(&cfg_bad_count)
            .expect_err("host count mismatch must fail closed");
        assert!(err.to_string().contains("world_size (2)"), "got: {err}");
    }

    // Deterministic throwaway test-only Ed25519 key fixtures (seed = [0x42; 32],
    // passphrase = "test-openssl-pbes2-passphrase-42") generated with `openssl pkcs8 -topk8`.
    const TEST_OPENSSL_SEED: [u8; 32] = [0x42u8; 32];
    const TEST_OPENSSL_PASSPHRASE: &str = "test-openssl-pbes2-passphrase-42";

    const TEST_OPENSSL_PBES2_PBKDF2_SHA256_AES256CBC: &str = "\
-----BEGIN ENCRYPTED PRIVATE KEY-----
MIGjMF8GCSqGSIb3DQEFDTBSMDEGCSqGSIb3DQEFDDAkBBAoGzi9uH+MdkGnYIbr
2AWmAgIIADAMBggqhkiG9w0CCQUAMB0GCWCGSAFlAwQBKgQQnG7TzbQWTRr9Q9eU
Qjw0PwRAYLW6XOnNTW9hPdhC623twIRQaTgNjTz4IkLJnqCsw4Zh3AgK6HcpWxyc
mKWh3zQg9EjZZ4j+WC61fNr/h7UEeA==
-----END ENCRYPTED PRIVATE KEY-----
";

    const TEST_OPENSSL_PBES2_PBKDF2_SHA256_AES128CBC: &str = "\
-----BEGIN ENCRYPTED PRIVATE KEY-----
MIGjMF8GCSqGSIb3DQEFDTBSMDEGCSqGSIb3DQEFDDAkBBCCvqmmd5rCTBFNOfQ4
HC/ZAgIIADAMBggqhkiG9w0CCQUAMB0GCWCGSAFlAwQBAgQQuvd1kDaC30lXbwdt
wzcKjQRAiyGu6zPsAljEY1aaogeb2sUQcarUA3B9IxncK7SNw+DYF9BzbdsGAg4H
fCsM8p0m7OeJP0/Yw5L8eoFbfff/Zg==
-----END ENCRYPTED PRIVATE KEY-----
";

    const TEST_OPENSSL_PBES2_PBKDF2_SHA512_AES256CBC: &str = "\
-----BEGIN ENCRYPTED PRIVATE KEY-----
MIGjMF8GCSqGSIb3DQEFDTBSMDEGCSqGSIb3DQEFDDAkBBAnIGYN03u1CxmL/tB9
mqdaAgIIADAMBggqhkiG9w0CCwUAMB0GCWCGSAFlAwQBKgQQncCL9Nko2cEA3cET
tvfKfwRAptncq5Dme8F/NbUgCUu3OkhOYqo0t2aroyO1k8J7bwkdVO5FHiqfkbmp
gW6xDuTHLU4J1g4r77EiZc2dr0d7KA==
-----END ENCRYPTED PRIVATE KEY-----
";

    const TEST_OPENSSL_PBES2_SCRYPT_AES256CBC: &str = "\
-----BEGIN ENCRYPTED PRIVATE KEY-----
MIGbMFcGCSqGSIb3DQEFDTBKMCkGCSsGAQQB2kcECzAcBBDuo3bvyCFi6n0aP9pK
x2bRAgIEAAIBCAIBATAdBglghkgBZQMEASoEEHhdAqYd1u/AI/LFsdXVHbUEQBVy
NOeC68w8GeSzuOiKvyxqzpii6UvYOA67bfl344VttE727Mw3bU8YyE9YHg43i9tD
s/vT4VTL0yrb2E5n4Ig=
-----END ENCRYPTED PRIVATE KEY-----
";

    const TEST_OPENSSL_PBES2_SCRYPT_AES128CBC: &str = "\
-----BEGIN ENCRYPTED PRIVATE KEY-----
MIGbMFcGCSqGSIb3DQEFDTBKMCkGCSsGAQQB2kcECzAcBBBRDbzEsVzvs0JomJ6V
PNLfAgIEAAIBCAIBATAdBglghkgBZQMEAQIEELdwof0oVYxcLebgpP75FS0EQO+c
ZDKI+537iwMqkkhAO7ihomeTnV6pqy+NZLAnLtr7cPEFESYHf+/4TAJxaPnrvYeR
cG1vQWlcRdybOoLJRFs=
-----END ENCRYPTED PRIVATE KEY-----
";

    const TEST_OPENSSL_PBES2_PBKDF2_SHA1_AES256CBC: &str = "\
-----BEGIN ENCRYPTED PRIVATE KEY-----
MIGVMFEGCSqGSIb3DQEFDTBEMCMGCSqGSIb3DQEFDDAWBBDSLCoIkQFdEHhjKoLo
LXeUAgIIADAdBglghkgBZQMEASoEEHc2dudRgigiwe+m6pXV6hgEQPZ68VTRLxL3
HrEbjVbVUy6RLLwSkH8QbeqR9TqPRxjX8VjqEpMQP0HxWic6Ofozv0Ry0geBBkea
p5iqFVvOrSc=
-----END ENCRYPTED PRIVATE KEY-----
";

    const TEST_OPENSSL_PBES2_X25519_AES256CBC: &str = "\
-----BEGIN ENCRYPTED PRIVATE KEY-----
MIGjMF8GCSqGSIb3DQEFDTBSMDEGCSqGSIb3DQEFDDAkBBDk/IVDopIouGwFQRCp
pDjTAgIIADAMBggqhkiG9w0CCQUAMB0GCWCGSAFlAwQBKgQQw7N3Cj9Pml6ejXkn
9ctppgRABPjMicNZYhOurlajdyi+DEVlrZ7qqJtRaZl2WDy4yDSBYdAfNcAbbOO0
CIJ/5KPoZeU+Emf1MWhfnX13kXy8dw==
-----END ENCRYPTED PRIVATE KEY-----
";

    const TEST_OPENSSL_PBES1_SHA1_3DES: &str = "\
-----BEGIN ENCRYPTED PRIVATE KEY-----
MFgwHAYKKoZIhvcNAQwBAzAOBAhw1MR2uDXjJwICCAAEOG7f06SAxC0kknVPAxzJ
8NQi9nW+FUAO+PfIkXEJEqGxL3R69HmWm5K93fY8wMiBtwV3RcrIzrtP
-----END ENCRYPTED PRIVATE KEY-----
";

    fn wrap_der_as_encrypted_pem(der: &[u8]) -> String {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(der);
        let mut pem = String::from("-----BEGIN ENCRYPTED PRIVATE KEY-----\n");
        for chunk in b64.as_bytes().chunks(64) {
            pem.push_str(std::str::from_utf8(chunk).unwrap());
            pem.push('\n');
        }
        pem.push_str("-----END ENCRYPTED PRIVATE KEY-----\n");
        pem
    }

    #[test]
    fn openssl_pbes2_ed25519_decrypt_pbkdf2_scrypt_and_pkcs8_v2() {
        let dir = temp_dir("pbes2_ok");
        let _c = Cleanup(dir.clone());
        let expected = SigningKey::from_bytes(&TEST_OPENSSL_SEED);

        let fixtures = [
            ("pbkdf2-sha256-aes256cbc", TEST_OPENSSL_PBES2_PBKDF2_SHA256_AES256CBC),
            ("pbkdf2-sha256-aes128cbc", TEST_OPENSSL_PBES2_PBKDF2_SHA256_AES128CBC),
            ("pbkdf2-sha512-aes256cbc", TEST_OPENSSL_PBES2_PBKDF2_SHA512_AES256CBC),
            ("scrypt-aes256cbc", TEST_OPENSSL_PBES2_SCRYPT_AES256CBC),
            ("scrypt-aes128cbc", TEST_OPENSSL_PBES2_SCRYPT_AES128CBC),
        ];

        for (label, pem) in fixtures {
            assert!(
                is_encrypted_signing_key_pem(pem),
                "{label}: is_encrypted_signing_key_pem must be true"
            );
            assert!(
                parse_signing_key_str(pem).is_err(),
                "{label}: plaintext parser must reject encrypted PBES2 PEM"
            );

            let key_path = dir.join(format!("{label}.pem"));
            fs::write(&key_path, pem).unwrap();
            assert!(
                is_encrypted_signing_key_file(&key_path).unwrap(),
                "{label}: is_encrypted_signing_key_file must be true"
            );

            // Missing passphrase must fail closed with actionable prompt message.
            let missing_err = load_signing_key_with_passphrase(&key_path, None)
                .err()
                .expect("missing passphrase must fail");
            assert!(
                missing_err.to_string().contains("passphrase"),
                "{label}: unexpected missing passphrase error: {missing_err}"
            );

            // Valid passphrase decrypts cleanly and marks is_legacy_key = false.
            let (loaded, is_legacy) =
                load_signing_key_with_passphrase(&key_path, Some(TEST_OPENSSL_PASSPHRASE))
                    .unwrap_or_else(|e| panic!("{label}: decrypt failed: {e}"));
            assert!(!is_legacy, "{label}: PBES2 key must not be marked legacy");
            assert_eq!(loaded.as_bytes(), expected.as_bytes(), "{label}: seed mismatch");
            assert_eq!(
                loaded.verifying_key().as_bytes(),
                expected.verifying_key().as_bytes(),
                "{label}: verifying key mismatch"
            );
        }

        // RFC 5958 PKCS#8 v2 (with embedded publicKey BIT STRING) decrypts when public key matches,
        // and fails closed when embedded public key mismatches the private seed.
        let mut curve_priv = [0u8; 34];
        curve_priv[0] = 0x04;
        curve_priv[1] = 0x20;
        curve_priv[2..].copy_from_slice(&TEST_OPENSSL_SEED);
        let pub_bytes = expected.verifying_key().to_bytes();
        let salt = [0x11u8; 16];
        let iv = [0x22u8; 16];
        let pbes2_params =
            pkcs8::pkcs5::pbes2::Parameters::pbkdf2_sha256_aes256cbc(2048, &salt, &iv).unwrap();

        let v2_ok_pki = pkcs8::PrivateKeyInfo {
            algorithm: pkcs8::AlgorithmIdentifierRef {
                oid: pkcs8::ObjectIdentifier::new_unwrap("1.3.101.112"),
                parameters: None,
            },
            private_key: &curve_priv,
            public_key: Some(&pub_bytes),
        };
        let v2_ok_doc = v2_ok_pki
            .encrypt_with_params(pbes2_params.clone(), TEST_OPENSSL_PASSPHRASE)
            .unwrap();
        let v2_ok_pem = wrap_der_as_encrypted_pem(v2_ok_doc.as_bytes());
        let parsed_v2 = parse_encrypted_signing_key_pem(&v2_ok_pem, TEST_OPENSSL_PASSPHRASE)
            .expect("PKCS#8 v2 PBES2 decrypt");
        assert_eq!(parsed_v2.as_bytes(), &TEST_OPENSSL_SEED);

        let mut bad_pub = pub_bytes;
        bad_pub[0] ^= 0xFF;
        let v2_bad_pki = pkcs8::PrivateKeyInfo {
            algorithm: pkcs8::AlgorithmIdentifierRef {
                oid: pkcs8::ObjectIdentifier::new_unwrap("1.3.101.112"),
                parameters: None,
            },
            private_key: &curve_priv,
            public_key: Some(&bad_pub),
        };
        let v2_bad_doc = v2_bad_pki
            .encrypt_with_params(pbes2_params, TEST_OPENSSL_PASSPHRASE)
            .unwrap();
        let v2_bad_pem = wrap_der_as_encrypted_pem(v2_bad_doc.as_bytes());
        let mismatch_err = parse_encrypted_signing_key_pem(&v2_bad_pem, TEST_OPENSSL_PASSPHRASE)
            .err()
            .expect("mismatched v2 public key must fail");
        assert!(
            mismatch_err.to_string().contains("public key does not match"),
            "unexpected v2 mismatch error: {mismatch_err}"
        );
    }

    #[test]
    fn openssl_pbes2_rejects_wrong_passphrase_tamper_non_ed25519_legacy_and_bad_kdf_bounds() {
        use base64::Engine;
        use pkcs8::der::Encode;

        let wrong_pass = "definitely-not-the-right-passphrase-99";
        let seed_hex = hex::encode(TEST_OPENSSL_SEED);

        // 1. Wrong passphrase on PBKDF2 and scrypt fixtures -> clean error, zero secret leaks.
        for pem in [
            TEST_OPENSSL_PBES2_PBKDF2_SHA256_AES256CBC,
            TEST_OPENSSL_PBES2_SCRYPT_AES256CBC,
        ] {
            let err = parse_encrypted_signing_key_pem(pem, wrong_pass)
                .err()
                .expect("wrong passphrase must fail");
            let msg = err.to_string();
            assert!(
                msg.contains("wrong passphrase") || msg.contains("failed to decrypt"),
                "unexpected wrong-passphrase error: {msg}"
            );
            assert!(!msg.contains(wrong_pass), "error must never leak passphrase");
            assert!(!msg.contains(&seed_hex), "error must never leak key bytes");
        }

        // 2. Empty passphrase -> clean error.
        let empty_err =
            parse_encrypted_signing_key_pem(TEST_OPENSSL_PBES2_PBKDF2_SHA256_AES256CBC, "")
                .err()
                .expect("empty passphrase must fail");
        assert!(empty_err.to_string().contains("passphrase is required"));

        // 3. Corrupted / tampered ciphertext bit flip -> clean error (no panic).
        let b64: String = TEST_OPENSSL_PBES2_PBKDF2_SHA256_AES256CBC
            .lines()
            .filter(|l| !l.trim().starts_with("-----"))
            .map(str::trim)
            .collect();
        let mut tampered_der = base64::engine::general_purpose::STANDARD
            .decode(&b64)
            .unwrap();
        let last_idx = tampered_der.len() - 1;
        tampered_der[last_idx] ^= 0xFF;
        let tampered_pem = wrap_der_as_encrypted_pem(&tampered_der);
        let tamper_err =
            parse_encrypted_signing_key_pem(&tampered_pem, TEST_OPENSSL_PASSPHRASE)
                .err()
                .expect("tampered ciphertext must fail");
        let tamper_msg = tamper_err.to_string();
        assert!(!tamper_msg.contains(TEST_OPENSSL_PASSPHRASE));
        assert!(!tamper_msg.contains(&seed_hex));

        // 4. Truncated ASN.1 DER envelope -> clean error (no panic).
        let truncated_pem = "-----BEGIN ENCRYPTED PRIVATE KEY-----\nMIICojBABgkqhkiG9w0BBQ0wMzAbBgkqhkiG9w0BBQwwDgQIAAAAAAAAAAAA\n-----END ENCRYPTED PRIVATE KEY-----\n";
        let trunc_err = parse_encrypted_signing_key_pem(truncated_pem, TEST_OPENSSL_PASSPHRASE)
            .err()
            .expect("truncated DER must fail");
        assert!(
            trunc_err.to_string().contains("PKCS#8"),
            "unexpected truncated error: {trunc_err}"
        );

        // 5. Non-Ed25519 key (X25519, OID 1.3.101.110) -> clean error.
        let non_ed_err = parse_encrypted_signing_key_pem(
            TEST_OPENSSL_PBES2_X25519_AES256CBC,
            TEST_OPENSSL_PASSPHRASE,
        )
        .err()
        .expect("X25519 key must be rejected");
        assert!(
            non_ed_err.to_string().contains("not an Ed25519 key")
                && non_ed_err.to_string().contains("1.3.101.110"),
            "unexpected non-Ed25519 error: {non_ed_err}"
        );

        // 6. Legacy PBKDF2-HMAC-SHA1 PRF -> rejected with clear actionable error.
        let sha1_err = parse_encrypted_signing_key_pem(
            TEST_OPENSSL_PBES2_PBKDF2_SHA1_AES256CBC,
            TEST_OPENSSL_PASSPHRASE,
        )
        .err()
        .expect("PBKDF2-HMAC-SHA1 must fail closed");
        assert!(
            sha1_err.to_string().contains("SHA1"),
            "unexpected SHA1 error: {sha1_err}"
        );

        // 7. Legacy OpenSSL PBES1 / PKCS#12 PBE -> rejected with clear error.
        let pbes1_3des_err =
            parse_encrypted_signing_key_pem(TEST_OPENSSL_PBES1_SHA1_3DES, TEST_OPENSSL_PASSPHRASE)
                .err()
                .expect("PBES1 3DES must fail closed");
        assert!(
            pbes1_3des_err.to_string().contains("PKCS#8")
                || pbes1_3des_err.to_string().contains("PBES1"),
            "unexpected PBES1 3DES error: {pbes1_3des_err}"
        );

        // 8. Pure PKCS#5 PBES1 (pbeWithSHA1AndDES-CBC) -> rejected explicitly as legacy PBES1.
        let pbes1_info = pkcs8::EncryptedPrivateKeyInfo {
            encryption_algorithm: pkcs8::pkcs5::EncryptionScheme::Pbes1(
                pkcs8::pkcs5::pbes1::Algorithm {
                    encryption: pkcs8::pkcs5::pbes1::EncryptionScheme::PbeWithSha1AndDesCbc,
                    parameters: pkcs8::pkcs5::pbes1::Parameters {
                        salt: [0x55; 8],
                        iteration_count: 2048,
                    },
                },
            ),
            encrypted_data: &[0xAA; 16],
        };
        let pbes1_der = pbes1_info.to_der().unwrap();
        let pbes1_pem = wrap_der_as_encrypted_pem(&pbes1_der);
        let pbes1_err = parse_encrypted_signing_key_pem(&pbes1_pem, TEST_OPENSSL_PASSPHRASE)
            .err()
            .expect("PKCS#5 PBES1 must fail closed");
        assert!(
            pbes1_err.to_string().contains("PBES1"),
            "unexpected PKCS#5 PBES1 error: {pbes1_err}"
        );

        // 9. Out-of-bounds KDF params (scrypt N=0 must NOT underflow/panic; PBKDF2 iter=0/huge).
        let salt = [0x33u8; 16];
        let iv = [0x44u8; 16];
        let zero_scrypt = pkcs8::EncryptedPrivateKeyInfo {
            encryption_algorithm: pkcs8::pkcs5::EncryptionScheme::Pbes2(
                pkcs8::pkcs5::pbes2::Parameters {
                    kdf: pkcs8::pkcs5::pbes2::Kdf::Scrypt(pkcs8::pkcs5::pbes2::ScryptParams {
                        salt: &salt,
                        cost_parameter: 0,
                        block_size: 8,
                        parallelization: 1,
                        key_length: None,
                    }),
                    encryption: pkcs8::pkcs5::pbes2::EncryptionScheme::Aes256Cbc { iv: &iv },
                },
            ),
            encrypted_data: &[0xBB; 16],
        };
        let zero_scrypt_pem = wrap_der_as_encrypted_pem(&zero_scrypt.to_der().unwrap());
        assert!(
            parse_encrypted_signing_key_pem(&zero_scrypt_pem, TEST_OPENSSL_PASSPHRASE).is_err()
        );

        let huge_pbkdf2 = pkcs8::EncryptedPrivateKeyInfo {
            encryption_algorithm: pkcs8::pkcs5::EncryptionScheme::Pbes2(
                pkcs8::pkcs5::pbes2::Parameters {
                    kdf: pkcs8::pkcs5::pbes2::Kdf::Pbkdf2(pkcs8::pkcs5::pbes2::Pbkdf2Params {
                        salt: &salt,
                        iteration_count: 50_000_000,
                        key_length: None,
                        prf: pkcs8::pkcs5::pbes2::Pbkdf2Prf::HmacWithSha256,
                    }),
                    encryption: pkcs8::pkcs5::pbes2::EncryptionScheme::Aes256Cbc { iv: &iv },
                },
            ),
            encrypted_data: &[0xCC; 16],
        };
        let huge_pbkdf2_pem = wrap_der_as_encrypted_pem(&huge_pbkdf2.to_der().unwrap());
        let huge_err = parse_encrypted_signing_key_pem(&huge_pbkdf2_pem, TEST_OPENSSL_PASSPHRASE)
            .err()
            .expect("excessive PBKDF2 iterations must fail closed");
        assert!(huge_err.to_string().contains("out of safe bounds"));
    }

    #[test]
    fn scrypt_memory_cap_rejects_excessive_pbes2_and_native_params_before_derivation() {
        use pkcs8::der::Encode;

        // 1. OpenSSL PBES2 scrypt with log_n=20 (N=2^20), r=32 -> 128 * N * r = 4 GiB > 256 MiB.
        let salt = [0x33u8; 16];
        let iv = [0x44u8; 16];
        let oom_pbes2 = pkcs8::EncryptedPrivateKeyInfo {
            encryption_algorithm: pkcs8::pkcs5::EncryptionScheme::Pbes2(
                pkcs8::pkcs5::pbes2::Parameters {
                    kdf: pkcs8::pkcs5::pbes2::Kdf::Scrypt(pkcs8::pkcs5::pbes2::ScryptParams {
                        salt: &salt,
                        cost_parameter: 1u64 << 20,
                        block_size: 32,
                        parallelization: 1,
                        key_length: None,
                    }),
                    encryption: pkcs8::pkcs5::pbes2::EncryptionScheme::Aes256Cbc { iv: &iv },
                },
            ),
            encrypted_data: &[0xDD; 16],
        };
        let oom_pbes2_pem = wrap_der_as_encrypted_pem(&oom_pbes2.to_der().unwrap());
        let pbes2_err = parse_encrypted_signing_key_pem(&oom_pbes2_pem, TEST_OPENSSL_PASSPHRASE)
            .err()
            .expect("4 GiB PBES2 scrypt params must be rejected before derivation");
        assert!(
            pbes2_err.to_string().contains("memory cost exceeds"),
            "unexpected PBES2 scrypt memory error: {pbes2_err}"
        );

        // 2. Native SA-ENCKEY-V1 encode and decode must enforce the same 256 MiB scrypt cap.
        let key = SigningKey::from_bytes(&TEST_OPENSSL_SEED);
        let encode_err =
            encode_encrypted_signing_key_pem_with_params(&key, TEST_OPENSSL_PASSPHRASE, 20, 32, 1)
                .err()
                .expect("4 GiB native scrypt encode must be rejected before derivation");
        assert!(
            encode_err.to_string().contains("memory cost exceeds"),
            "unexpected native encode scrypt memory error: {encode_err}"
        );

        let mut native_env = vec![0u8; 65 + 48 + 16];
        native_env[0..12].copy_from_slice(b"SA-ENCKEY-V1");
        native_env[12] = 20;
        native_env[13..17].copy_from_slice(&32u32.to_le_bytes());
        native_env[17..21].copy_from_slice(&1u32.to_le_bytes());
        let native_oom_pem = wrap_der_as_encrypted_pem(&native_env);
        let native_err =
            parse_encrypted_signing_key_pem(&native_oom_pem, TEST_OPENSSL_PASSPHRASE)
                .err()
                .expect("4 GiB native SA-ENCKEY-V1 envelope must be rejected before derivation");
        assert!(
            native_err.to_string().contains("memory cost exceeds"),
            "unexpected native decode scrypt memory error: {native_err}"
        );
    }

    #[test]
    fn openssl_pbes2_end_to_end_sign_ingot_and_verify_publisher_json() {
        use superalloy_ingot::{write_packed_ingot, NamedPayload, VerifiedCore};

        let dir = temp_dir("pbes2_sign");
        let _c = Cleanup(dir.clone());

        let old_key = SigningKey::from_bytes(&[0x11; 32]);
        let pbes2_expected_key = SigningKey::from_bytes(&TEST_OPENSSL_SEED);
        let pbes2_key_path = dir.join("openssl_pbes2.pem");
        fs::write(&pbes2_key_path, TEST_OPENSSL_PBES2_PBKDF2_SHA256_AES256CBC).unwrap();

        let weights: Vec<u8> = (0..65_536).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        let old_core_id = [0x99; 32];
        let (protected, weight_id) =
            build_test_ingot_core(&old_key, old_core_id, "old-ns", true, &weights);
        let named = [NamedPayload {
            payload_id: weight_id,
            directory_rel_path: "weights/layer-000.safetensors".to_string(),
            packed_tensor_name: "weights.layer-000".to_string(),
            bytes: &weights,
        }];

        let packed_in = dir.join("in.safetensors");
        let packed_out = dir.join("out.safetensors");
        write_packed_ingot(&packed_in, &protected, vec!["dep0".to_string()], &named).unwrap();

        // Missing passphrase fails closed without writing output.
        assert!(sign_ingot_file_with_passphrase(
            &packed_in,
            &pbes2_key_path,
            None,
            &packed_out,
            Some("pbes2-org"),
            Some(false),
        )
        .is_err());
        assert!(!packed_out.exists());

        // Signing with the OpenSSL PBES2 key succeeds with is_legacy_key == false.
        let (fp, is_legacy) = sign_ingot_file_with_passphrase(
            &packed_in,
            &pbes2_key_path,
            Some(TEST_OPENSSL_PASSPHRASE),
            &packed_out,
            Some("pbes2-org"),
            Some(false),
        )
        .expect("sign ingot with OpenSSL PBES2 key");
        assert!(!is_legacy, "OpenSSL PBES2 key must report is_legacy_key == false");
        assert_eq!(
            fp,
            hex::encode(superalloy_ingot::key_fingerprint(
                &pbes2_expected_key.verifying_key()
            ))
        );

        // Verify signature against publisher.json saved via TrustManager.
        let trust_path = dir.join("publisher.json");
        let trust_mgr = TrustManager::new(&trust_path);
        let added_fp = trust_mgr
            .add_publisher(PublisherProfile {
                name: "PBES2 Publisher".to_string(),
                namespace: "pbes2-org".to_string(),
                public_key: pbes2_expected_key.verifying_key().to_bytes(),
                development: false,
            })
            .expect("add publisher");
        assert_eq!(added_fp, fp);

        let store = trust_mgr.load_store().expect("load publisher.json");
        let verified = VerifiedCore::open(&packed_out, &store).expect("verify PBES2-signed ingot");
        assert!(!verified.publisher_profile.development);
        assert!(verified.authorize("pbes2-org", true).is_ok());
    }
}
