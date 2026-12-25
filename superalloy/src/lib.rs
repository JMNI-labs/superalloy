//! `superalloy`: Application library orchestrating verified `ingot` loading, `publisher.json`
//! trust management, `.verified` blob cache inspection/GC, Hub download planning, Metal 4
//! hardware `doctor` diagnostics, and zero-Python `forge` serving sessions.

pub mod cache;
pub mod config;
pub mod doctor;
pub mod error;
pub mod hub;
pub mod session;
pub mod trust;

pub use cache::{CacheVerificationResult, CachedModelSummary, GcReport, ModelCacheManager};
pub use config::{default_config_path, SuperalloyConfig};
pub use doctor::{run_doctor, DoctorReport};
pub use error::SuperalloyError;
pub use hub::{DownloadPlan, HubClient, HubConfig, HubCoreRef};
pub use session::{
    build_ingot_inspect_report, inspect_ingot_json, inspect_ingot_json_with_options,
    inspect_unverified_claim, sign_ingot_file, sign_ingot_file_with_passphrase, ServingSession,
    SessionConfig,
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

        // Non-default embedding table config must fail closed.
        let mut cfg_emb = SessionConfig::new(dir.join("missing.safetensors"), trust, dir);
        cfg_emb.embedding_table_storage = Some(superalloy_forge::EmbeddingTableStorage::Ram);
        let err = ServingSession::start(cfg_emb)
            .err()
            .expect("non-default embedding table storage must fail closed");
        assert!(err.to_string().contains("not yet wired"));
    }

    #[test]
    fn openssl_pbes2_pem_returns_clear_diagnostic() {
        // Minimal ASN.1 DER SEQUENCE header (0x30 ...) inside standard ENCRYPTED PRIVATE KEY markers.
        let fake_pbes2 = "-----BEGIN ENCRYPTED PRIVATE KEY-----\nMIICojBABgkqhkiG9w0BBQ0wMzAbBgkqhkiG9w0BBQwwDgQIAAAAAAAAAAAA\n-----END ENCRYPTED PRIVATE KEY-----\n";
        let err = parse_encrypted_signing_key_pem(fake_pbes2, "correct-horse-battery-staple-42")
            .err()
            .expect("OpenSSL PBES2 PEM must fail closed");
        assert!(
            err.to_string().contains("OpenSSL PBES2"),
            "unexpected error: {err}"
        );
    }
}
