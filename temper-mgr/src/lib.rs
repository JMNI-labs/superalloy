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
mod tests {
    use super::*;
    use crate::protocol::{read_blob, read_control, write_blob, write_control};
    use std::fs;
    use std::io::Cursor;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};
    use superalloy_temper::{
        CacheGeometry, OffloadIdentity, PagePlaneSpec, PrefixHistory, PrefixKey, StateMode,
    };

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(_tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from("/tmp").join(format!("stm_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct TempCleanup(PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample_geometry() -> CacheGeometry {
        CacheGeometry {
            ranks: 1,
            page_tokens: 64,
            planes: vec![
                PagePlaneSpec {
                    name: "kv.layer0.k".to_string(),
                    unit_bytes: 8192,
                },
                PagePlaneSpec {
                    name: "kv.layer0.v".to_string(),
                    unit_bytes: 8192,
                },
            ],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 1024,
        }
    }

    #[test]
    fn multi_instance_unix_socket_broker_sharing_flock_and_restart_drain() {
        let dir = temp_dir("broker_e2e");
        let _cleanup = TempCleanup(dir.clone());

        let root_dir = dir.join("pool_root");
        let socket_path = dir.join("temper.sock");
        let id = OffloadIdentity::derive("org/shared-model", StateMode::Ordinary);
        let geo = sample_geometry();

        let tokens: Vec<u32> = (0..192).map(|i| i * 5 + 1).collect();
        let hist = PrefixHistory::new(id, &tokens);
        let k1 = hist.key_at(128).unwrap();
        let b1 = hist.bucket_digest_at(128).unwrap();
        let k2 = hist.key_at(192).unwrap();
        let b2 = hist.bucket_digest_at(192).unwrap();

        let page_len = geo.total_page_bytes() as usize;
        let row_len = geo.total_row_bytes() as usize;
        let pages: Vec<Vec<u8>> = (0..3)
            .map(|p| (0..page_len).map(|i| ((p * 41 + i) & 0xFF) as u8).collect())
            .collect();
        let row1 = vec![0xA1u8; row_len];
        let row2 = vec![0xB2u8; row_len];

        // Start Broker #1.
        let mut broker1 = TemperBroker::start(BrokerConfig {
            pool_name: "studio-pool".to_string(),
            root_dir: root_dir.clone(),
            socket_path: socket_path.clone(),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        })
        .expect("start broker1");

        // Second broker on the SAME root MUST fail due to exclusive flock!
        assert!(TemperBroker::start(BrokerConfig {
            pool_name: "studio-pool-dup".to_string(),
            root_dir: root_dir.clone(),
            socket_path: dir.join("temper_dup.sock"),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        })
        .is_err());

        // Protocol version mismatch rejected at Hello.
        assert!(TemperClient::connect_with_protocol_version(
            &socket_path,
            999,
            "bad-client",
            id,
            geo.clone(),
        )
        .is_err());

        // Client A connects and publishes parent (128 tok) + child (192 tok).
        let mut client_a =
            TemperClient::connect(&socket_path, "instance-a", id, geo.clone()).expect("client_a");
        assert_eq!(client_a.handshake().pool_name, "studio-pool");

        let (stored1, len1) = client_a.put(k1, &[], b1, &pages[0..2], &row1).expect("put k1");
        assert!(stored1 && len1 > 0);
        let (stored2, len2) = client_a
            .put(k2, &[k1], b2, &pages, &row2)
            .expect("put k2");
        assert!(stored2 && len2 > 0);

        // Client B (second instance) connects concurrently, looks up, and restores bit-exact!
        let mut client_b =
            TemperClient::connect(&socket_path, "instance-b", id, geo.clone()).expect("client_b");
        let hit = client_b
            .lookup(&tokens, 0)
            .expect("lookup")
            .expect("expected shared hit");
        assert_eq!(hit.key, k2);
        assert_eq!(hit.restore_pages, 3);

        let restored = client_b.get(&hit).expect("get shared record");
        assert_eq!(restored.pages, pages);
        assert_eq!(restored.row.as_deref(), Some(row2.as_slice()));

        let (pool_name, ns_count, committed, _used, _limit) = client_b.stats().expect("stats");
        assert_eq!(pool_name, "studio-pool");
        assert_eq!(ns_count, 1);
        assert_eq!(committed, 2);

        // Clean shutdown drain via client Shutdown request + broker.shutdown().
        client_b.request_shutdown().expect("request_shutdown");
        drop(client_a);
        drop(client_b);
        broker1.shutdown().expect("broker1 shutdown");
        drop(broker1);

        // Restart Broker #2 on the same root -> reloads committed records from compact catalog!
        let mut broker2 = TemperBroker::start(BrokerConfig {
            pool_name: "studio-pool-restarted".to_string(),
            root_dir: root_dir.clone(),
            socket_path: socket_path.clone(),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        })
        .expect("start broker2");

        let mut client_c =
            TemperClient::connect(&socket_path, "instance-c", id, geo.clone()).expect("client_c");
        assert!(client_c.handshake().loaded_from_compact_catalog);
        assert_eq!(client_c.handshake().committed_records, 2);

        let hit_after_restart = client_c
            .lookup(&tokens, 0)
            .expect("lookup after restart")
            .expect("committed record survived restart");
        let restored2 = client_c.get(&hit_after_restart).expect("get after restart");
        assert_eq!(restored2.pages, pages);
        assert_eq!(restored2.row.as_deref(), Some(row2.as_slice()));

        drop(client_c);
        broker2.shutdown().expect("broker2 shutdown");
    }

    #[test]
    fn concurrent_clients_unique_req_ids_and_core_parameters_salted_lookup() {
        let dir = temp_dir("conc");
        let _cleanup = TempCleanup(dir.clone());

        let root_dir = dir.join("root");
        let socket_path = dir.join("t.sock");
        let id = OffloadIdentity::derive("org/concurrent-model", StateMode::Ordinary);
        let geo = sample_geometry();

        let tokens: Vec<u32> = (0..128).map(|i| i * 9 + 2).collect();
        let params_a = [("steering_scale", 1.0f32)];
        let params_b = [("steering_scale", 0.0f32)];
        let hist_a = PrefixHistory::with_core_parameters(id, &tokens, &params_a);
        let hist_b = PrefixHistory::with_core_parameters(id, &tokens, &params_b);
        let key_a = hist_a.key_at(128).unwrap();
        let bucket_a = hist_a.bucket_digest_at(128).unwrap();
        let key_b = hist_b.key_at(128).unwrap();
        let bucket_b = hist_b.bucket_digest_at(128).unwrap();

        let page_len = geo.total_page_bytes() as usize;
        let row_len = geo.total_row_bytes() as usize;
        let pages_a = vec![vec![0xAAu8; page_len], vec![0xABu8; page_len]];
        let pages_b = vec![vec![0xBBu8; page_len], vec![0xBCu8; page_len]];
        let row_a = vec![0x11u8; row_len];
        let row_b = vec![0x22u8; row_len];

        let mut broker = TemperBroker::start(BrokerConfig {
            pool_name: "concurrent-pool".to_string(),
            root_dir,
            socket_path: socket_path.clone(),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        })
        .expect("start broker");

        let mut seed_client =
            TemperClient::connect(&socket_path, "seed", id, geo.clone()).unwrap();
        assert!(seed_client.put(key_a, &[], bucket_a, &pages_a, &row_a).unwrap().0);
        assert!(seed_client.put(key_b, &[], bucket_b, &pages_b, &row_b).unwrap().0);
        drop(seed_client);

        // Two concurrent clients fetch records with the SAME consumed_tokens (128) under
        // different core_parameters simultaneously -> unique req_ids & zero dropped events!
        let sock1 = socket_path.clone();
        let geo1 = geo.clone();
        let tok1 = tokens.clone();
        let expected_pages_a = pages_a.clone();
        let expected_row_a = row_a.clone();
        let t1 = std::thread::spawn(move || {
            let mut c = TemperClient::connect(&sock1, "c1", id, geo1).unwrap();
            for _ in 0..8 {
                let hit = c
                    .lookup_with_options(&tok1, 0, &[("steering_scale", 1.0)], None)
                    .unwrap()
                    .expect("hit A");
                assert_eq!(hit.key, key_a);
                let payload = c.get(&hit).unwrap();
                assert_eq!(payload.pages, expected_pages_a);
                assert_eq!(payload.row.as_deref(), Some(expected_row_a.as_slice()));
            }
        });

        let sock2 = socket_path.clone();
        let geo2 = geo.clone();
        let tok2 = tokens.clone();
        let expected_pages_b = pages_b.clone();
        let expected_row_b = row_b.clone();
        let t2 = std::thread::spawn(move || {
            let mut c = TemperClient::connect(&sock2, "c2", id, geo2).unwrap();
            for _ in 0..8 {
                let hit = c
                    .lookup_with_options(&tok2, 0, &[("steering_scale", 0.0)], None)
                    .unwrap()
                    .expect("hit B");
                assert_eq!(hit.key, key_b);
                let payload = c.get(&hit).unwrap();
                assert_eq!(payload.pages, expected_pages_b);
                assert_eq!(payload.row.as_deref(), Some(expected_row_b.as_slice()));
            }
        });

        t1.join().expect("client 1 thread");
        t2.join().expect("client 2 thread");

        // Unsalted lookup must miss both core_parameters-salted records.
        let mut c3 = TemperClient::connect(&socket_path, "c3", id, geo).unwrap();
        assert!(c3.lookup(&tokens, 0).unwrap().is_none());
        drop(c3);

        broker.shutdown().expect("broker shutdown");
    }

    fn wait_until(mut predicate: impl FnMut() -> bool, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if predicate() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        predicate()
    }

    fn start_broker(dir: &std::path::Path, tag: &str) -> (TemperBroker, PathBuf) {
        let root_dir = dir.join(format!("root_{tag}"));
        let socket_path = dir.join(format!("{tag}.sock"));
        let broker = TemperBroker::start(BrokerConfig {
            pool_name: format!("pool-{tag}"),
            root_dir,
            socket_path: socket_path.clone(),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        })
        .expect("start test broker");
        (broker, socket_path)
    }

    struct ShortInterruptReader {
        data: Vec<u8>,
        pos: usize,
        interrupt_next: bool,
    }

    impl std::io::Read for ShortInterruptReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.interrupt_next = !self.interrupt_next;
            if self.interrupt_next {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "synthetic EINTR",
                ));
            }
            if self.pos >= self.data.len() || buf.is_empty() {
                return Ok(0);
            }
            let n = 1.min(buf.len()).min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn protocol_rejects_zero_and_oversized_frame_headers_before_allocation() {
        let mut zero_control = Cursor::new(0u32.to_le_bytes().to_vec());
        let err = read_control::<BrokerResponse, _>(&mut zero_control).unwrap_err();
        assert!(matches!(err, BrokerError::Protocol(_)));

        for len in [MAX_CONTROL_FRAME_BYTES as u32 + 1, u32::MAX] {
            let mut cursor = Cursor::new(len.to_le_bytes().to_vec());
            let err = read_control::<BrokerResponse, _>(&mut cursor).unwrap_err();
            assert!(matches!(err, BrokerError::Protocol(_)));
        }

        for len in [MAX_BLOB_FRAME_BYTES as u32 + 1, u32::MAX] {
            let mut cursor = Cursor::new(len.to_le_bytes().to_vec());
            let err = read_blob(&mut cursor).unwrap_err();
            assert!(matches!(err, BrokerError::Protocol(_)));
        }
    }

    #[test]
    fn protocol_handles_short_reads_and_eintr() {
        let mut encoded_control = Vec::new();
        write_control(&mut encoded_control, &BrokerResponse::ShutdownAck)
            .expect("encode control");
        let mut reader = ShortInterruptReader {
            data: encoded_control,
            pos: 0,
            interrupt_next: false,
        };
        let decoded = read_control::<BrokerResponse, _>(&mut reader)
            .expect("decode short control")
            .expect("frame present");
        assert!(matches!(decoded, BrokerResponse::ShutdownAck));

        let mut encoded_blob = Vec::new();
        write_blob(&mut encoded_blob, &[7u8, 8, 9, 10]).expect("encode blob");
        let mut reader = ShortInterruptReader {
            data: encoded_blob,
            pos: 0,
            interrupt_next: false,
        };
        let blob = read_blob(&mut reader).expect("decode short blob");
        assert_eq!(blob, vec![7, 8, 9, 10]);

        let mut partial = Cursor::new(vec![1u8, 2]);
        assert!(read_control::<BrokerResponse, _>(&mut partial).is_err());
    }

    #[test]
    fn protocol_request_validation_enforces_field_bounds() {
        let empty_lookup = BrokerRequest::Lookup {
            tokens: Vec::new(),
            resident_consumed: 0,
            core_parameters: Vec::new(),
            cache_salt: None,
        };
        assert!(empty_lookup.validate().is_err());

        let zero_key_put = BrokerRequest::Put {
            key: PrefixKey {
                consumed_tokens: 0,
                digest: [0u8; 16],
            },
            offered_ancestors: Vec::new(),
            bucket_digest: [0u8; 16],
            page_count: 1,
            page_bytes: 1,
            row_bytes: 1,
        };
        assert!(zero_key_put.validate().is_err());

        let zero_geometry_put = BrokerRequest::Put {
            key: PrefixKey {
                consumed_tokens: 64,
                digest: [1u8; 16],
            },
            offered_ancestors: Vec::new(),
            bucket_digest: [0u8; 16],
            page_count: 1,
            page_bytes: 0,
            row_bytes: 16,
        };
        assert!(zero_geometry_put.validate().is_err());

        let empty_chain_get = BrokerRequest::Get {
            chain: Vec::new(),
            endpoint_key: PrefixKey {
                consumed_tokens: 64,
                digest: [2u8; 16],
            },
            skip_leading_pages: 0,
        };
        assert!(empty_chain_get.validate().is_err());

        let oversized_chain: Vec<PrefixKey> = (0..=MAX_PREFIX_KEY_CHAIN_LEN)
            .map(|i| PrefixKey {
                consumed_tokens: (i as u64) + 1,
                digest: [3u8; 16],
            })
            .collect();
        let too_long_get = BrokerRequest::Get {
            chain: oversized_chain,
            endpoint_key: PrefixKey {
                consumed_tokens: 1,
                digest: [3u8; 16],
            },
            skip_leading_pages: 0,
        };
        assert!(too_long_get.validate().is_err());
    }

    #[test]
    fn bound_socket_has_0600_permissions_and_is_removed_on_shutdown_and_drop() {
        let dir = temp_dir("socket_perms");
        let _cleanup = TempCleanup(dir.clone());

        let (mut broker, socket_path) = start_broker(&dir, "perms");
        let mode = fs::metadata(&socket_path)
            .expect("socket metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
        broker.shutdown().expect("shutdown");
        assert!(!socket_path.exists());

        let (broker_drop, socket_drop) = start_broker(&dir, "drop");
        assert!(socket_drop.exists());
        drop(broker_drop);
        assert!(!socket_drop.exists());
    }

    #[test]
    fn start_refuses_symlink_socket_path_without_touching_target() {
        let dir = temp_dir("socket_symlink");
        let _cleanup = TempCleanup(dir.clone());

        let target = dir.join("target.sock");
        fs::write(&target, b"sentinel").expect("write target");
        let socket_path = dir.join("link.sock");
        std::os::unix::fs::symlink(&target, &socket_path).expect("create symlink");

        let result = TemperBroker::start(BrokerConfig {
            pool_name: "symlink-pool".to_string(),
            root_dir: dir.join("root"),
            socket_path: socket_path.clone(),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        });
        assert!(result.is_err());
        assert!(fs::symlink_metadata(&socket_path)
            .expect("symlink metadata")
            .file_type()
            .is_symlink());
        assert_eq!(fs::read(&target).expect("read target"), b"sentinel");
    }

    #[test]
    fn stalled_client_times_out_without_blocking_broker_shutdown() {
        let dir = temp_dir("stalled");
        let _cleanup = TempCleanup(dir.clone());
        let (mut broker, socket_path) = start_broker(&dir, "stalled");

        let stalled = UnixStream::connect(&socket_path).expect("connect stalled client");
        assert!(
            wait_until(
                || broker.active_client_count() >= 1,
                Duration::from_secs(2)
            ),
            "broker did not accept stalled client"
        );

        let started = Instant::now();
        broker.shutdown().expect("shutdown with stalled client");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "shutdown waited on stalled client for {:?}",
            started.elapsed()
        );
        assert!(!socket_path.exists());
        drop(stalled);
    }

    #[test]
    fn concurrent_client_cap_rejects_excess_and_recovers_when_slot_frees() {
        let dir = temp_dir("client_cap");
        let _cleanup = TempCleanup(dir.clone());
        let (mut broker, socket_path) = start_broker(&dir, "cap");
        let id = OffloadIdentity::derive("org/cap-model", StateMode::Ordinary);
        let geo = sample_geometry();

        let mut clients = Vec::new();
        for i in 0..MAX_ACTIVE_CLIENTS {
            let client = TemperClient::connect(&socket_path, format!("client-{i}"), id, geo.clone())
                .expect("connect within cap");
            clients.push(client);
        }
        assert_eq!(broker.active_client_count(), MAX_ACTIVE_CLIENTS);

        let excess = TemperClient::connect(&socket_path, "excess", id, geo.clone());
        assert!(
            excess.is_err(),
            "connection beyond MAX_ACTIVE_CLIENTS must be rejected"
        );

        let removed = clients.pop().expect("one client");
        drop(removed);
        assert!(
            wait_until(
                || broker.active_client_count() < MAX_ACTIVE_CLIENTS,
                Duration::from_secs(2)
            ),
            "slot was not released after client disconnect"
        );
        let replacement = TemperClient::connect(&socket_path, "replacement", id, geo)
            .expect("reconnect after slot frees");
        clients.push(replacement);

        drop(clients);
        assert!(
            wait_until(
                || broker.active_client_count() == 0,
                Duration::from_secs(2)
            ),
            "active client count did not return to zero"
        );
        broker.shutdown().expect("shutdown");
    }

    #[test]
    fn repeated_short_lived_clients_do_not_leak_slots_or_worker_handles() {
        let dir = temp_dir("churn");
        let _cleanup = TempCleanup(dir.clone());
        let (mut broker, socket_path) = start_broker(&dir, "churn");
        let id = OffloadIdentity::derive("org/churn-model", StateMode::Ordinary);
        let geo = sample_geometry();

        for i in 0..128 {
            let mut client = TemperClient::connect(&socket_path, format!("churn-{i}"), id, geo.clone())
                .expect("connect churn client");
            let _ = client.stats().expect("stats churn client");
            drop(client);
        }

        assert!(
            wait_until(
                || broker.active_client_count() == 0 && broker.pending_worker_handles() == 0,
                Duration::from_secs(3)
            ),
            "leaked active clients ({}) or worker handles ({})",
            broker.active_client_count(),
            broker.pending_worker_handles()
        );
        assert_eq!(broker.active_client_count(), 0);
        assert_eq!(broker.pending_worker_handles(), 0);
        broker.shutdown().expect("shutdown");
    }
}
