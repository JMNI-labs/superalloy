//! `superalloy-lattice`: Multi-Mac signed-grant control plane, rank coordinator, and
//! multi-rail Thunderbolt 5 TCP / UC RDMA collective transport.

pub mod coordinator;
pub mod error;
pub mod fabric;
pub mod grant;
pub mod pool;
pub mod rdma;
pub mod reduce;
pub mod rendezvous;
pub mod topology;
pub mod transport;

pub use coordinator::{CollectiveKind, RankConsensus, RankCoordinator, SingleRankCoordinator};
pub use error::LatticeError;
pub use fabric::{
    parse_hardware_ports, parse_ifconfig_snapshot, parse_thunderbolt_ports, plan_cluster_tb5_links,
    plan_fleet_mesh_subnets, plan_fleet_subnets, plan_fleet_tb5_setup, BridgeStatus, CableLink,
    ClusterSetupPlan, FabricDiagnostics, FabricShape, FleetSetupPlan, FleetSubnetLink,
    FleetSubnetPlan, FleetTopology, HostLinkAssignment, HostSetupPlan, HostTbSnapshot,
    LocalInterface, RailPlan, ThunderboltPort, MAX_RAILS, MAX_UC_QPS_PER_HOST,
};
pub use grant::{
    verifying_key_fingerprint, ControllerSet, GrantClaims, GrantScope, SignedControllerSet,
    SignedGrant, CONTROLLER_SET_DOMAIN, GRANT_SIGNATURE_DOMAIN,
};
pub use rdma::{
    connect_multinode_uc_transport, ensure_librdma, list_live_rdma_devices,
    plan_multinode_rdma_fabric, preopen_streams_per_device, preopen_uc_links, LiveRdma, MockRdma,
    MultiNodeRdmaPlan, PairedUcLink, RdmaBackend, RdmaCompletion, RdmaDestination, RdmaWrDesc,
    RegisteredUcBuffer, UcBuffer, UcCollectiveTransport, UcLink, MAX_WR_BATCH,
    UC_ZC_PIPELINE_DEPTH,
};
pub use rendezvous::{
    detect_routable_local_ip, GrantPolicy, RendezvousConfig, RendezvousHello, RendezvousWelcome,
    TcpRankCoordinator, DEFAULT_CONTROL_TIMEOUT,
};
pub use pool::RailThreadPool;
pub use reduce::{reduce_sum_in_place, reduce_sum_pair, reduce_sum_rank_order};
pub use topology::{RankEndpoint, RankId, WorldTopology, MAX_WORLD_SIZE};
pub use transport::{
    CollectiveDtype, CollectiveStats, CollectiveTelemetrySnapshot, CollectiveTransport,
    RegisteredRegionId, TcpRailListeners, TcpRailTransport, DEFAULT_MULTI_RAIL_MIN_BYTES,
    DEFAULT_RSAG_MIN_BYTES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;
    use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    fn free_loopback_addr() -> SocketAddr {
        let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .expect("bind ephemeral loopback");
        listener.local_addr().expect("local addr")
    }

    #[test]
    fn world_topology_validation_tp1_through_tp16() {
        let single = WorldTopology::single_rank();
        assert_eq!(single.world_size(), 1);
        assert_eq!(single.local_rank(), RankId(0));
        assert!(single.is_single_rank());
        assert!(single.is_leader());

        let eps = (0..4)
            .map(|r| RankEndpoint {
                rank: RankId(r),
                host: format!("studio-{r}.local"),
                port: 9000 + r as u16,
                device_ordinal: 0,
            })
            .collect();
        let tp4 = WorldTopology::new(4, RankId(2), eps).expect("valid TP4");
        assert_eq!(tp4.world_size(), 4);
        assert!(!tp4.is_single_rank());
        assert!(!tp4.is_leader());
        assert_eq!(tp4.endpoint(RankId(2)).unwrap().host, "studio-2.local");

        assert!(WorldTopology::new(0, RankId(0), vec![]).is_err());
        assert!(WorldTopology::new(
            3,
            RankId(0),
            (0..3)
                .map(|r| RankEndpoint {
                    rank: RankId(r),
                    host: "h".into(),
                    port: 1,
                    device_ordinal: 0
                })
                .collect()
        )
        .is_err());
        assert!(WorldTopology::new(
            2,
            RankId(2),
            vec![
                RankEndpoint {
                    rank: RankId(0),
                    host: "a".into(),
                    port: 1,
                    device_ordinal: 0
                },
                RankEndpoint {
                    rank: RankId(1),
                    host: "b".into(),
                    port: 1,
                    device_ordinal: 0
                },
            ]
        )
        .is_err());
    }

    #[test]
    fn signed_grant_and_monotonic_controller_set_enforce_authority() {
        let key1 = SigningKey::from_bytes(&[0x33u8; 32]);
        let key2 = SigningKey::from_bytes(&[0x44u8; 32]);
        let key3 = SigningKey::from_bytes(&[0x55u8; 32]);

        let claims = GrantClaims {
            grant_id: "grant-001".to_string(),
            issuer_namespace: "superalloy-official".to_string(),
            core_id_hex: "aa".repeat(32),
            world_size: 4,
            allowed_ranks: vec![RankId(0), RankId(1), RankId(2), RankId(3)],
            scopes: vec![GrantScope::Serve, GrantScope::Inspect],
            issued_at_unix_s: 1_000,
            expires_at_unix_s: 2_000,
        };

        let grant = SignedGrant::sign(&key1, &claims).expect("sign grant");
        let verified = grant
            .verify(&key1.verifying_key(), 1_500)
            .expect("verify valid grant");
        assert_eq!(verified, claims);
        assert!(verified.allows_rank(RankId(3)));
        assert!(verified.allows_scope(GrantScope::Serve));
        assert!(!verified.allows_scope(GrantScope::Prepare));
        assert!(matches!(
            grant.verify(&key1.verifying_key(), 2_000),
            Err(LatticeError::GrantExpired { .. })
        ));
        assert!(grant.verify(&key2.verifying_key(), 1_500).is_err());
        let mut tampered = grant.clone();
        tampered.claims_bytes[0] ^= 0x01;
        assert!(tampered.verify(&key1.verifying_key(), 1_500).is_err());

        // Monotonic controller set rotation: rev 1 (key1) -> rev 2 (key2 only) -> key1 rejected.
        let set1 = ControllerSet {
            revision: 1,
            verifying_keys: vec![key1.verifying_key().to_bytes()],
        };
        let signed1 = SignedControllerSet::sign(&key1, &set1).expect("sign rev 1");
        let verified1 = signed1.verify(None).expect("bootstrap rev 1");
        assert!(grant.verify_with_controllers(&verified1, 1_500).is_ok());

        let set2 = ControllerSet {
            revision: 2,
            verifying_keys: vec![key2.verifying_key().to_bytes()],
        };
        let signed2 = SignedControllerSet::sign(&key1, &set2).expect("sign rev 2 with key1");
        let verified2 = signed2.verify(Some(&verified1)).expect("advance to rev 2");
        assert!(grant.verify_with_controllers(&verified2, 1_500).is_err());

        // Removed key1 cannot install rev 3, and replaying rev 1/2 fails.
        let set3 = ControllerSet {
            revision: 3,
            verifying_keys: vec![key3.verifying_key().to_bytes()],
        };
        let forged3 = SignedControllerSet::sign(&key1, &set3).expect("sign rev 3 with removed key");
        assert!(forged3.verify(Some(&verified2)).is_err());
        assert!(signed1.verify(Some(&verified2)).is_err());
        let valid3 = SignedControllerSet::sign(&key2, &set3).expect("sign rev 3 with key2");
        assert_eq!(valid3.verify(Some(&verified2)).unwrap().revision, 3);
    }

    #[test]
    fn single_rank_coordinator_lifecycle() {
        let coord = SingleRankCoordinator::new(0);
        assert_eq!(coord.world_size(), 1);
        assert_eq!(coord.local_rank(), RankId(0));
        coord.barrier(1).expect("barrier 1");
        let vote = RankConsensus {
            sequence: 2,
            status_code: 0,
            completion_digest: [0x5A; 32],
        };
        assert_eq!(coord.exchange_consensus(vote).expect("consensus"), vote);
        assert_eq!(coord.last_sequence(), 2);

        coord.shutdown();
        assert!(coord.is_shut_down());
        assert!(matches!(coord.barrier(3), Err(LatticeError::ShutDown)));
    }

    #[test]
    fn rail_plan_and_bridge_loop_hazard_detection() {
        // 2-node 3-cable (M5 Pro <-> M5 Ultra) and 2-node 6-cable fit under 10 UC QPs.
        assert_eq!(
            RailPlan::plan(2, 3, FabricShape::PointToPoint)
                .unwrap()
                .qps_per_rank,
            3
        );
        assert_eq!(
            RailPlan::plan(2, 6, FabricShape::PointToPoint)
                .unwrap()
                .qps_per_rank,
            6
        );
        // 4-node 1-cable full mesh (3 QPs) and 4-node 2-cable ring (4 QPs) fit.
        assert_eq!(
            RailPlan::plan(4, 1, FabricShape::FullMesh)
                .unwrap()
                .qps_per_rank,
            3
        );
        assert_eq!(
            RailPlan::plan(4, 2, FabricShape::Ring).unwrap().qps_per_rank,
            4
        );
        // 4-node 4-cable full mesh requires 12 UC QPs > 10 -> rejected!
        assert!(RailPlan::plan(4, 4, FabricShape::FullMesh).is_err());

        let sample_ifconfig = "\
en1: flags=8963<UP,BROADCAST,SMART,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 1500
\tstatus: active
en6: flags=8963<UP,BROADCAST,SMART,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 1500
\tstatus: active
en2: flags=8963<UP,BROADCAST,SMART,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 1500
\tstatus: active
bridge0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tmember: en1 flags=3<LEARNING,DISCOVER>
\tmember: en6 flags=3<LEARNING,DISCOVER>
\tmember: en2 flags=3<LEARNING,DISCOVER>
\tstatus: active
en7: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 169.254.187.189 netmask 0xffff0000 broadcast 169.254.255.255
\tstatus: active
anri0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tstatus: active
";
        let (bridge, ifaces) = fabric::parse_ifconfig_snapshot(sample_ifconfig);
        assert!(bridge.present && bridge.up && bridge.loop_hazard);
        assert_eq!(bridge.members, vec!["en1", "en6", "en2"]);
        assert!(ifaces.iter().any(|i| i.name == "anri0" && i.is_rdma_netif));
        assert!(ifaces.iter().any(|i| i.name == "en7" && i.ipv4.is_some()));
    }

    #[test]
    fn mock_rdma_tri_rail_collectives_and_stall_fault_containment() {
        let mock = MockRdma::new();
        let rails = 3usize;
        let mut links_r0 = Vec::with_capacity(rails);
        let mut links_r1 = Vec::with_capacity(rails);
        for rail in 0..rails {
            let l0 = UcLink::open(mock.clone(), &format!("rdma_r0_{rail}"), 10 + rail as u32)
                .expect("open r0");
            let l1 = UcLink::open(mock.clone(), &format!("rdma_r1_{rail}"), 20 + rail as u32)
                .expect("open r1");
            l0.connect(&l1.local_destination()).expect("connect r0->r1");
            l1.connect(&l0.local_destination()).expect("connect r1->r0");
            links_r0.push(l0);
            links_r1.push(l1);
        }
        let r0_qpn0 = links_r0[0].local_destination().qp_num;

        let t0 = UcCollectiveTransport::new(
            2,
            0,
            vec![vec![], links_r0],
            8 * 1024,
            Duration::from_millis(250),
        )
        .expect("t0");
        let t1 = UcCollectiveTransport::new(
            2,
            1,
            vec![links_r1, vec![]],
            8 * 1024,
            Duration::from_millis(250),
        )
        .expect("t1");

        // FABRIC_CHECK across all 3 rails.
        std::thread::scope(|s| {
            let h0 = s.spawn(|| t0.fabric_check());
            let h1 = s.spawn(|| t1.fabric_check());
            h0.join().unwrap().expect("r0 fabric_check");
            h1.join().unwrap().expect("r1 fabric_check");
        });

        // Multi-rail striped AllReduceSum on 64 KiB F32 (16,384 floats across 3 rails).
        let n_elems = 16_384usize;
        let src0: Vec<u8> = (0..n_elems)
            .flat_map(|i| ((i as f32) * 0.5).to_le_bytes())
            .collect();
        let src1: Vec<u8> = (0..n_elems)
            .flat_map(|i| ((i as f32) * 1.5 + 1.0).to_le_bytes())
            .collect();
        let mut dst0 = vec![0u8; src0.len()];
        let mut dst1 = vec![0u8; src1.len()];

        std::thread::scope(|s| {
            let h0 = s.spawn(|| t0.all_reduce_sum(CollectiveDtype::F32, &src0, &mut dst0));
            let h1 = s.spawn(|| t1.all_reduce_sum(CollectiveDtype::F32, &src1, &mut dst1));
            h0.join().unwrap().expect("r0 allreduce");
            h1.join().unwrap().expect("r1 allreduce");
        });
        assert_eq!(dst0, dst1);
        for i in 0..n_elems {
            let got = f32::from_le_bytes(dst0[i * 4..(i + 1) * 4].try_into().unwrap());
            let expected = (i as f32) * 2.0 + 1.0;
            assert!((got - expected).abs() < 1e-4, "idx {i}: {got} != {expected}");
        }

        // AllGather + ReduceScatter round-trip.
        let mut ag0 = vec![0u8; src0.len() * 2];
        let mut ag1 = vec![0u8; src1.len() * 2];
        std::thread::scope(|s| {
            let h0 = s.spawn(|| t0.all_gather(&src0, &mut ag0));
            let h1 = s.spawn(|| t1.all_gather(&src1, &mut ag1));
            h0.join().unwrap().expect("r0 allgather");
            h1.join().unwrap().expect("r1 allgather");
        });
        assert_eq!(ag0, ag1);
        assert_eq!(&ag0[..src0.len()], src0.as_slice());
        assert_eq!(&ag0[src0.len()..], src1.as_slice());

        // Inject UC packet drop on rail 0 -> peer times out cleanly and poisons transport (no hang!).
        mock.inject_drop(r0_qpn0, 1);
        let tiny0 = [1u8; 256];
        let tiny1 = [2u8; 256];
        let mut out0 = [0u8; 256];
        let mut out1 = [0u8; 256];
        std::thread::scope(|s| {
            let h0 = s.spawn(|| t0.all_reduce_sum(CollectiveDtype::U8, &tiny0, &mut out0));
            let h1 = s.spawn(|| t1.all_reduce_sum(CollectiveDtype::U8, &tiny1, &mut out1));
            let _ = h0.join().unwrap();
            let err1 = h1.join().unwrap().expect_err("dropped UC packet must time out");
            assert!(matches!(err1, LatticeError::Timeout { .. }), "got {err1:?}");
        });
        assert!(t1.is_poisoned());
    }

    #[test]
    fn tcp_rendezvous_signed_grant_tri_rail_collectives_and_consensus_poison() {
        let key = SigningKey::from_bytes(&[0x77u8; 32]);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let claims = GrantClaims {
            grant_id: "test-tp2-grant".to_string(),
            issuer_namespace: "superalloy-official".to_string(),
            core_id_hex: "bb".repeat(32),
            world_size: 2,
            allowed_ranks: vec![RankId(0), RankId(1)],
            scopes: vec![GrantScope::Serve],
            issued_at_unix_s: now.saturating_sub(60),
            expires_at_unix_s: now + 600,
        };
        let grant = SignedGrant::sign(&key, &claims).expect("sign grant");
        let rendezvous_addr = free_loopback_addr();

        let eps = vec![
            RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".into(),
                port: rendezvous_addr.port(),
                device_ordinal: 0,
            },
            RankEndpoint {
                rank: RankId(1),
                host: "127.0.0.1".into(),
                port: rendezvous_addr.port() + 1,
                device_ordinal: 0,
            },
        ];
        let topo0 = WorldTopology::new(2, RankId(0), eps.clone()).unwrap();
        let topo1 = WorldTopology::new(2, RankId(1), eps).unwrap();
        let fp = topo0.fingerprint();

        let l0 = TcpRailListeners::bind(&[
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        ])
        .unwrap();
        let l1 = TcpRailListeners::bind(&[
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        ])
        .unwrap();

        let h0 = RendezvousHello {
            rank: 0,
            world_size: 2,
            topology_fingerprint: fp,
            proposed_capacity_bytes: 64 * 1024 * 1024,
            grant: Some(grant.clone()),
            rail_addrs: l0.advertised_addrs().to_vec(),
            rdma_destinations: vec![],
        };
        let h1 = RendezvousHello {
            rank: 1,
            world_size: 2,
            topology_fingerprint: fp,
            proposed_capacity_bytes: 32 * 1024 * 1024,
            grant: Some(grant),
            rail_addrs: l1.advertised_addrs().to_vec(),
            rdma_destinations: vec![],
        };

        let cfg = RendezvousConfig {
            bind_or_connect: rendezvous_addr,
            timeout: Duration::from_secs(5),
            grant_policy: GrantPolicy::VerifyingKey {
                key: key.verifying_key(),
                required_scope: GrantScope::Serve,
            },
        };

        let (c0, c1) = std::thread::scope(|s| {
            let t0 = s.spawn(|| TcpRankCoordinator::bootstrap(topo0, &cfg, h0).unwrap());
            let t1 = s.spawn(|| TcpRankCoordinator::bootstrap(topo1, &cfg, h1).unwrap());
            (t0.join().unwrap(), t1.join().unwrap())
        });
        // Downward capacity convergence picks min(64 MiB, 32 MiB) = 32 MiB.
        assert_eq!(c0.welcome().agreed_capacity_bytes, 32 * 1024 * 1024);
        assert_eq!(c1.welcome().agreed_capacity_bytes, 32 * 1024 * 1024);

        let (tr0, tr1) = std::thread::scope(|s| {
            let a0 = c0.welcome().all_rail_addrs.clone();
            let a1 = c1.welcome().all_rail_addrs.clone();
            let t0 = s.spawn(move || {
                TcpRailTransport::connect_mesh(2, 0, l0, &a0, 8 * 1024, Duration::from_secs(5))
                    .unwrap()
            });
            let t1 = s.spawn(move || {
                TcpRailTransport::connect_mesh(2, 1, l1, &a1, 8 * 1024, Duration::from_secs(5))
                    .unwrap()
            });
            (t0.join().unwrap(), t1.join().unwrap())
        });
        assert_eq!(tr0.rail_count(), 3);
        assert_eq!(tr1.rail_count(), 3);

        // Verify FABRIC_CHECK + BF16 AllReduceSum over 3 striped TCP rails.
        let src0: Vec<u8> = (0..16_384)
            .flat_map(|i| ((i % 7) as f32).to_bits().to_le_bytes()[2..4].to_vec())
            .collect();
        let src1: Vec<u8> = (0..16_384)
            .flat_map(|_| (2.0_f32).to_bits().to_le_bytes()[2..4].to_vec())
            .collect();
        let mut dst0 = vec![0u8; src0.len()];
        let mut dst1 = vec![0u8; src1.len()];
        std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                tr0.fabric_check().unwrap();
                tr0.all_reduce_sum(CollectiveDtype::Bf16, &src0, &mut dst0)
                    .unwrap();
            });
            let h1 = s.spawn(|| {
                tr1.fabric_check().unwrap();
                tr1.all_reduce_sum(CollectiveDtype::Bf16, &src1, &mut dst1)
                    .unwrap();
            });
            h0.join().unwrap();
            h1.join().unwrap();
        });
        assert_eq!(dst0, dst1);

        // Matching consensus succeeds; divergent consensus permanently poisons both ranks.
        let good = RankConsensus {
            sequence: 1,
            status_code: 0,
            completion_digest: [0xAB; 32],
        };
        let bad = RankConsensus {
            sequence: 2,
            status_code: 0,
            completion_digest: [0xCD; 32],
        };
        let good2 = RankConsensus {
            sequence: 2,
            status_code: 0,
            completion_digest: [0xAB; 32],
        };
        std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                c0.barrier(1).unwrap();
                assert_eq!(c0.exchange_consensus(good).unwrap(), good);
                assert!(matches!(
                    c0.exchange_consensus(good2),
                    Err(LatticeError::ConsensusMismatch { sequence: 2, .. })
                ));
            });
            let h1 = s.spawn(|| {
                c1.barrier(1).unwrap();
                assert_eq!(c1.exchange_consensus(good).unwrap(), good);
                assert!(matches!(
                    c1.exchange_consensus(bad),
                    Err(LatticeError::ConsensusMismatch { sequence: 2, .. })
                ));
            });
            h0.join().unwrap();
            h1.join().unwrap();
        });
        assert!(c0.is_poisoned());
        assert!(c1.is_poisoned());
    }

    #[test]
    fn tb5_cable_auto_discovery_matches_three_cables_and_plans_slash30_subnets() {
        let hw0 = "\
Hardware Port: Thunderbolt 1\nDevice: en1\n
Hardware Port: Thunderbolt 2\nDevice: en6\n
Hardware Port: Thunderbolt 3\nDevice: en2\n";
        let hw1 = "\
Hardware Port: Thunderbolt 1\nDevice: en2\n
Hardware Port: Thunderbolt 2\nDevice: en3\n
Hardware Port: Thunderbolt 3\nDevice: en4\n";

        let sp0 = r#"{
          "SPThunderboltDataType": [
            {
              "domain_uuid_key": "AAA-1",
              "receptacle_1_tag": { "receptacle_id_key": "1", "current_speed_key": "80 Gb/s" },
              "_items": [{ "domain_uuid_key": "BBB-1", "device_name_key": "Mac17,15" }]
            },
            {
              "domain_uuid_key": "AAA-2",
              "receptacle_1_tag": { "receptacle_id_key": "2", "current_speed_key": "80 Gb/s" },
              "_items": [{ "domain_uuid_key": "BBB-2", "device_name_key": "Mac17,15" }]
            },
            {
              "domain_uuid_key": "AAA-3",
              "receptacle_1_tag": { "receptacle_id_key": "3", "current_speed_key": "80 Gb/s" },
              "_items": [{ "domain_uuid_key": "BBB-3", "device_name_key": "Mac17,15" }]
            }
          ]
        }"#;
        let sp1 = r#"{
          "SPThunderboltDataType": [
            {
              "domain_uuid_key": "BBB-1",
              "receptacle_1_tag": { "receptacle_id_key": "1", "current_speed_key": "80 Gb/s" },
              "_items": [{ "domain_uuid_key": "AAA-1", "device_name_key": "MacBook Pro" }]
            },
            {
              "domain_uuid_key": "BBB-2",
              "receptacle_1_tag": { "receptacle_id_key": "2", "current_speed_key": "80 Gb/s" },
              "_items": [{ "domain_uuid_key": "AAA-2", "device_name_key": "MacBook Pro" }]
            },
            {
              "domain_uuid_key": "BBB-3",
              "receptacle_1_tag": { "receptacle_id_key": "3", "current_speed_key": "80 Gb/s" },
              "_items": [{ "domain_uuid_key": "AAA-3", "device_name_key": "MacBook Pro" }]
            }
          ]
        }"#;

        let p0 = parse_thunderbolt_ports(sp0, &parse_hardware_ports(hw0)).unwrap();
        let p1 = parse_thunderbolt_ports(sp1, &parse_hardware_ports(hw1)).unwrap();
        assert_eq!(p0.len(), 3);
        assert_eq!(p1.len(), 3);

        let plan = plan_cluster_tb5_links(
            &[
                HostTbSnapshot {
                    host: "localhost".into(),
                    rdma_ctl_status: "disabled".into(),
                    rdma_devices: vec![],
                    bridge0_members: vec![],
                    ports: p0,
                },
                HostTbSnapshot {
                    host: "studio0".into(),
                    rdma_ctl_status: "disabled".into(),
                    rdma_devices: vec![],
                    bridge0_members: vec![],
                    ports: p1,
                },
            ],
            "10.200",
        )
        .unwrap();

        assert_eq!(plan.links.len(), 3);
        assert_eq!(plan.links[0].iface_a, "en1");
        assert_eq!(plan.links[0].iface_b, "en2");
        assert_eq!(plan.links[0].ip_a, Ipv4Addr::new(10, 200, 1, 1));
        assert_eq!(plan.links[0].ip_b, Ipv4Addr::new(10, 200, 1, 2));
        assert_eq!(plan.links[2].ip_a, Ipv4Addr::new(10, 200, 3, 1));
        assert_eq!(plan.links[2].ip_b, Ipv4Addr::new(10, 200, 3, 2));
        assert_eq!(plan.hosts[0].links[0].rdma_device, "rdma_en1");
        assert_eq!(plan.hosts[1].links[0].rdma_device, "rdma_en2");
    }

    #[test]
    fn neon_bf16_and_f32_pair_reductions_match_scalar_reference_bit_for_bit() {
        // Test non-multiple-of-8 tail (23 elements) + NaN + negative + subnormal-like edges.
        let vals_a: Vec<f32> = vec![
            0.0, -0.0, 1.0, -2.5, 3.75, 1024.0, -0.125, 65504.0, 1.5, 2.25, -3.5, 4.125, 0.5,
            -0.5, 100.0, -99.5, 7.25, 8.5, -16.0, 32.0, f32::INFINITY, -f32::INFINITY, f32::NAN,
        ];
        let vals_b: Vec<f32> = vec![
            0.0, 1.0, -1.0, 2.5, 0.25, -1000.0, 0.125, 64.0, -1.5, 0.75, 3.5, -0.125, 0.25,
            0.5, -50.0, 99.5, -7.25, 1.5, 16.0, 32.0, 1.0, -1.0, 1.0,
        ];
        let mut a_bf16 = Vec::new();
        let mut b_bf16 = Vec::new();
        for (&va, &vb) in vals_a.iter().zip(vals_b.iter()) {
            a_bf16.extend_from_slice(&((va.to_bits() >> 16) as u16).to_le_bytes());
            b_bf16.extend_from_slice(&((vb.to_bits() >> 16) as u16).to_le_bytes());
        }
        let mut out_pair = vec![0u8; a_bf16.len()];
        reduce_sum_pair(CollectiveDtype::Bf16, &a_bf16, &b_bf16, &mut out_pair).unwrap();
        let mut out_in_place = a_bf16.clone();
        reduce_sum_in_place(CollectiveDtype::Bf16, &mut out_in_place, &b_bf16).unwrap();
        assert_eq!(out_pair, out_in_place);

        // F32 check (including tail past multiple of 8).
        let a_f32: Vec<u8> = vals_a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_f32: Vec<u8> = vals_b.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out_f32 = vec![0u8; a_f32.len()];
        reduce_sum_pair(CollectiveDtype::F32, &a_f32, &b_f32, &mut out_f32).unwrap();
        let mut ref_f32 = a_f32.clone();
        reduce_sum_in_place(CollectiveDtype::F32, &mut ref_f32, &b_f32).unwrap();
        for i in 0..vals_a.len() {
            let g = f32::from_le_bytes(out_f32[i * 4..(i + 1) * 4].try_into().unwrap());
            let r = f32::from_le_bytes(ref_f32[i * 4..(i + 1) * 4].try_into().unwrap());
            if r.is_nan() {
                assert!(g.is_nan());
            } else {
                assert_eq!(g.to_bits(), r.to_bits(), "f32 mismatch at {i}: {g} vs {r}");
            }
        }
    }

    #[test]
    fn external_zero_copy_buffer_qp_error_and_partial_pool_dispatch() {
        // 1. Exercise UcBuffer::register_external_zero_copy (valid 16 KiB-aligned + invalid cases).
        let mock = MockRdma::new();
        let (dev, _port) = mock.open_device("rdma_en1").unwrap();
        let layout = std::alloc::Layout::from_size_align(16_384, 16_384).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        {
            let mut ext = unsafe {
                UcBuffer::register_external_zero_copy(mock.clone(), dev, ptr, 16_384)
                    .expect("register aligned external buffer")
            };
            ext.as_mut_slice(4).copy_from_slice(&[1, 2, 3, 4]);
            assert_eq!(ext.as_slice(4), &[1, 2, 3, 4]);
            assert_eq!(ext.len(), 16_384);
            assert!(!ext.is_empty());
            // Unaligned pointer rejected.
            assert!(
                unsafe {
                    UcBuffer::register_external_zero_copy(mock.clone(), dev, ptr.add(1), 4096)
                }
                .is_err()
            );
            // Null pointer rejected.
            assert!(
                unsafe {
                    UcBuffer::register_external_zero_copy(
                        mock.clone(),
                        dev,
                        std::ptr::null_mut(),
                        4096,
                    )
                }
                .is_err()
            );
        }
        unsafe { std::alloc::dealloc(ptr, layout) };
        mock.close_device(dev);

        // 2. Exercise MockRdma::inject_qp_error + length mismatch guard on UcCollectiveTransport.
        let l0 = UcLink::open(mock.clone(), "rdma_a", 10).unwrap();
        let l1 = UcLink::open(mock.clone(), "rdma_b", 20).unwrap();
        let qpn0 = l0.local_destination().qp_num;
        let qpn1 = l1.local_destination().qp_num;
        l0.connect(&l1.local_destination()).unwrap();
        l1.connect(&l0.local_destination()).unwrap();
        // Double-connecting an already-RTS QP must fail INIT state validation.
        assert!(l0.connect(&l1.local_destination()).is_err());

        let t0 = UcCollectiveTransport::new(
            2,
            0,
            vec![vec![], vec![l0]],
            4096,
            Duration::from_millis(400),
        )
        .unwrap();
        let t1 = UcCollectiveTransport::new(
            2,
            1,
            vec![vec![l1], vec![]],
            4096,
            Duration::from_millis(400),
        )
        .unwrap();
        // Length mismatch rejected before unsafe slicing.
        let mut short_recv = [0u8; 8];
        assert!(t0.exchange_with_peer(1, &[0u8; 16], &mut short_recv).is_err());
        // Drop packet from rank 0 and force rank 1's QP into IBV_QPS_ERR -> stall check catches error!
        mock.inject_drop(qpn0, 1);
        mock.inject_qp_error(qpn1);
        let mut out0 = [0u8; 64];
        let mut out1 = [0u8; 64];
        std::thread::scope(|s| {
            let h0 = s.spawn(|| t0.all_reduce_sum(CollectiveDtype::U8, &[1u8; 64], &mut out0));
            let h1 = s.spawn(|| t1.all_reduce_sum(CollectiveDtype::U8, &[2u8; 64], &mut out1));
            let _ = h0.join().unwrap();
            let err1 = h1.join().unwrap().expect_err("QP error must fail exchange");
            assert!(
                matches!(err1, LatticeError::Transport(_)),
                "expected Transport error on IBV_QPS_ERR, got {err1:?}"
            );
        });
        assert!(t1.is_poisoned());

        // 3. Exercise RailThreadPool partial-lane dispatch across multiple back-to-back epochs.
        let pool = RailThreadPool::new(4);
        assert_eq!(pool.max_lanes(), 5);
        for round in 0..32u32 {
            let lanes = if round % 2 == 0 { 2 } else { 5 };
            let hits = std::sync::Mutex::new(vec![0u32; lanes]);
            pool.run(lanes, |lane| {
                hits.lock().unwrap()[lane] += 1;
            });
            assert_eq!(*hits.lock().unwrap(), vec![1u32; lanes]);
        }
    }

    #[test]
    fn zero_copy_registered_rdma_collectives_and_guards() {
        let mock = MockRdma::new();
        let mut r0_links = Vec::new();
        let mut r1_links = Vec::new();
        for r in 0..3u32 {
            let l0 = UcLink::open(mock.clone(), &format!("rdma_r0_{r}"), 10 + r).unwrap();
            let l1 = UcLink::open(mock.clone(), &format!("rdma_r1_{r}"), 20 + r).unwrap();
            l0.connect(&l1.local_destination()).unwrap();
            l1.connect(&l0.local_destination()).unwrap();
            r0_links.push(l0);
            r1_links.push(l1);
        }
        let t0 = UcCollectiveTransport::new(2, 0, vec![vec![], r0_links], 4096, Duration::from_secs(5))
            .unwrap();
        let t1 = UcCollectiveTransport::new(2, 1, vec![r1_links, vec![]], 4096, Duration::from_secs(5))
            .unwrap();

        // Test zero-copy AllGather, BF16 AllReduce, and ReduceScatter across 16 KiB buffers.
        let bytes = 16_384usize;
        let mut s0 = t0.alloc_registered(bytes).unwrap();
        let mut s1 = t1.alloc_registered(bytes).unwrap();
        let mut ag0 = t0.alloc_registered(bytes * 2).unwrap();
        let mut ag1 = t1.alloc_registered(bytes * 2).unwrap();
        let mut ar0 = t0.alloc_registered(bytes).unwrap();
        let mut ar1 = t1.alloc_registered(bytes).unwrap();
        let mut rs0 = t0.alloc_registered(bytes / 2).unwrap();
        let mut rs1 = t1.alloc_registered(bytes / 2).unwrap();

        for (i, ch) in s0.as_mut_slice().chunks_exact_mut(2).enumerate() {
            let bits = (0x3f80u16).wrapping_add((i & 0x1f) as u16);
            ch.copy_from_slice(&bits.to_le_bytes());
        }
        for (i, ch) in s1.as_mut_slice().chunks_exact_mut(2).enumerate() {
            let bits = (0x3f00u16).wrapping_add((i & 0x1f) as u16);
            ch.copy_from_slice(&bits.to_le_bytes());
        }

        // Guard: aliasing src/dst or wrong transport rejected cleanly.
        assert!(t0.all_reduce_sum_registered(CollectiveDtype::Bf16, &s0, &mut ar1).is_err());

        std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                t0.all_gather_registered(&s0, &mut ag0).unwrap();
                t0.all_reduce_sum_registered(CollectiveDtype::Bf16, &s0, &mut ar0).unwrap();
                t0.reduce_scatter_sum_registered(CollectiveDtype::Bf16, &s0, &mut rs0).unwrap();
            });
            let h1 = s.spawn(|| {
                t1.all_gather_registered(&s1, &mut ag1).unwrap();
                t1.all_reduce_sum_registered(CollectiveDtype::Bf16, &s1, &mut ar1).unwrap();
                t1.reduce_scatter_sum_registered(CollectiveDtype::Bf16, &s1, &mut rs1).unwrap();
            });
            h0.join().unwrap();
            h1.join().unwrap();
        });

        assert_eq!(ag0.as_slice(), ag1.as_slice());
        assert_eq!(&ag0.as_slice()[..bytes], s0.as_slice());
        assert_eq!(&ag0.as_slice()[bytes..], s1.as_slice());
        assert_eq!(ar0.as_slice(), ar1.as_slice());
        assert_eq!(rs0.as_slice(), &ar0.as_slice()[..bytes / 2]);
        assert_eq!(rs1.as_slice(), &ar0.as_slice()[bytes / 2..]);

        // External 16 KiB-aligned UMA buffer registration + unaligned/null rejection + MR count check.
        let baseline_mrs = mock.active_mr_count();
        let layout = std::alloc::Layout::from_size_align(16_384, 16_384).unwrap();
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        {
            let ext = unsafe { t0.register_external(raw, 16_384) }.expect("register external");
            assert_eq!(ext.len(), 16_384);
            assert_eq!(mock.active_mr_count(), baseline_mrs + 3);
            assert!(unsafe { t0.register_external(raw.add(1), 4096) }.is_err());
            assert!(unsafe { t0.register_external(std::ptr::null_mut(), 4096) }.is_err());
        }
        assert_eq!(
            mock.active_mr_count(),
            baseline_mrs,
            "every external MR must be deregistered before buffer drop completes"
        );
        unsafe { std::alloc::dealloc(raw, layout) };

        // Zero-copy timeout MUST fence & destroy QP BEFORE returning so dropping RegisteredUcBuffer
        // can never race with live DMA WRs (R1-B1).
        let f_mock = MockRdma::new();
        let fl0 = UcLink::open(f_mock.clone(), "rdma_f0", 1).unwrap();
        let fl1 = UcLink::open(f_mock.clone(), "rdma_f1", 2).unwrap();
        let fqpn0 = fl0.local_destination().qp_num;
        let fqpn1 = fl1.local_destination().qp_num;
        fl0.connect(&fl1.local_destination()).unwrap();
        fl1.connect(&fl0.local_destination()).unwrap();
        let ft0 = UcCollectiveTransport::new(
            2,
            0,
            vec![vec![], vec![fl0]],
            4096,
            Duration::from_millis(80),
        )
        .unwrap();
        let ft1 = UcCollectiveTransport::new(
            2,
            1,
            vec![vec![fl1], vec![]],
            4096,
            Duration::from_millis(80),
        )
        .unwrap();
        let mrs_before = f_mock.active_mr_count();
        {
            let fs0 = ft0.alloc_registered(4096).unwrap();
            let mut fd0 = ft0.alloc_registered(8192).unwrap();
            let fs1 = ft1.alloc_registered(4096).unwrap();
            let mut fd1 = ft1.alloc_registered(8192).unwrap();
            assert_eq!(f_mock.active_mr_count(), mrs_before + 4);
            f_mock.inject_drop(fqpn0, 1);
            std::thread::scope(|s| {
                let h0 = s.spawn(|| ft0.all_gather_registered(&fs0, &mut fd0));
                let h1 = s.spawn(|| ft1.all_gather_registered(&fs1, &mut fd1));
                let _ = h0.join().unwrap();
                let err1 = h1.join().unwrap().expect_err("dropped packet must time out");
                assert!(matches!(err1, LatticeError::Timeout { .. }));
            });
            // QP on timed-out rank 1 MUST already be destroyed BEFORE fs1/fd1 drop!
            assert!(
                !f_mock.is_qp_alive(fqpn1),
                "QP must be destroyed on zero-copy timeout before caller buffer drops"
            );
            assert!(ft1.is_poisoned());
        }
        assert_eq!(
            f_mock.active_mr_count(),
            mrs_before,
            "all registered MRs must be deregistered cleanly after fault"
        );
    }

    #[test]
    fn four_node_ring_and_full_mesh_rdma_collectives() {
        let mock = MockRdma::new();
        let world = 4usize;

        // 1. 4-node Ring with 3 cables per edge = 6 QPs/host (12 cables total).
        let mut right_per_rank: Vec<Vec<UcLink<MockRdma>>> = (0..world).map(|_| Vec::new()).collect();
        let mut left_per_rank: Vec<Vec<UcLink<MockRdma>>> = (0..world).map(|_| Vec::new()).collect();
        for r in 0..world {
            let next = (r + 1) % world;
            for c in 0..3usize {
                let lr = UcLink::open(mock.clone(), &format!("ring_r{r}_c{c}"), (r * 10 + c) as u32).unwrap();
                let ll = UcLink::open(mock.clone(), &format!("ring_l{next}_c{c}"), (next * 10 + c) as u32).unwrap();
                lr.connect(&ll.local_destination()).unwrap();
                ll.connect(&lr.local_destination()).unwrap();
                right_per_rank[r].push(lr);
                left_per_rank[next].push(ll);
            }
        }
        let ring_transports: Vec<UcCollectiveTransport<MockRdma>> = (0..world)
            .map(|r| {
                let ll = std::mem::take(&mut left_per_rank[r]);
                let rl = std::mem::take(&mut right_per_rank[r]);
                UcCollectiveTransport::new_ring(world as u32, r as u32, ll, rl, 4096, Duration::from_secs(5))
                    .unwrap()
            })
            .collect();

        let bytes = 8192usize;
        let inputs: Vec<Vec<u8>> = (0..world)
            .map(|r| {
                let mut v = vec![0u8; bytes];
                for (i, ch) in v.chunks_exact_mut(4).enumerate() {
                    let val = (r as f32 + 1.0) + (i as f32) * 0.25;
                    ch.copy_from_slice(&val.to_le_bytes());
                }
                v
            })
            .collect();
        let mut ring_ag = vec![vec![0u8; bytes * world]; world];
        let mut ring_ar = vec![vec![0u8; bytes]; world];
        let mut ring_rs = vec![vec![0u8; bytes / world]; world];

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for ((t, inp), ((ag, ar), rs)) in ring_transports
                .iter()
                .zip(inputs.iter())
                .zip(ring_ag.iter_mut().zip(ring_ar.iter_mut()).zip(ring_rs.iter_mut()))
            {
                handles.push(s.spawn(move || {
                    t.barrier(1).unwrap();
                    t.all_gather(inp, ag).unwrap();
                    t.all_reduce_sum(CollectiveDtype::F32, inp, ar).unwrap();
                    t.reduce_scatter_sum(CollectiveDtype::F32, inp, rs).unwrap();
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });

        for r in 1..world {
            assert_eq!(ring_ag[0], ring_ag[r]);
            assert_eq!(ring_ar[0], ring_ar[r]);
        }
        let shard = bytes / world;
        for r in 0..world {
            assert_eq!(ring_rs[r], ring_ar[0][r * shard..(r + 1) * shard]);
        }
        // Check exact numeric sum: (1+2+3+4) + 4*(i*0.25) = 10.0 + i
        for (i, ch) in ring_ar[0].chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            let expected = 10.0 + i as f32;
            assert!((got - expected).abs() < 1e-5, "elem {i}: got {got} expected {expected}");
        }

        // 2. 4-node Full Mesh with 2 cables per pair = 6 QPs/host (12 cables total).
        let mut mesh_links: Vec<Vec<Vec<UcLink<MockRdma>>>> = (0..world)
            .map(|_| (0..world).map(|_| Vec::new()).collect())
            .collect();
        for a in 0..world {
            for b in (a + 1)..world {
                for c in 0..2usize {
                    let la = UcLink::open(mock.clone(), &format!("m_{a}_{b}_{c}"), (a * 16 + b * 4 + c) as u32).unwrap();
                    let lb = UcLink::open(mock.clone(), &format!("m_{b}_{a}_{c}"), (b * 16 + a * 4 + c) as u32).unwrap();
                    la.connect(&lb.local_destination()).unwrap();
                    lb.connect(&la.local_destination()).unwrap();
                    mesh_links[a][b].push(la);
                    mesh_links[b][a].push(lb);
                }
            }
        }
        let mesh_transports: Vec<UcCollectiveTransport<MockRdma>> = mesh_links
            .into_iter()
            .enumerate()
            .map(|(r, peers)| {
                UcCollectiveTransport::new(world as u32, r as u32, peers, 4096, Duration::from_secs(5))
                    .unwrap()
            })
            .collect();
        let mut mesh_ar = vec![vec![0u8; bytes]; world];
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for ((t, inp), ar) in mesh_transports.iter().zip(inputs.iter()).zip(mesh_ar.iter_mut()) {
                handles.push(s.spawn(move || {
                    t.fabric_check().unwrap();
                    t.all_reduce_sum(CollectiveDtype::F32, inp, ar).unwrap();
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
        for r in 0..world {
            assert_eq!(mesh_ar[r], ring_ar[0]);
        }
    }

    #[test]
    fn batched_wr_doorbells_and_native_alltoall_broadcast_ring_mesh_tp2() {
        let mock = MockRdma::new();

        // 1. TP2 zero-copy registered AllToAll & Broadcast + batched doorbell amortization check.
        let mut r0_links = Vec::new();
        let mut r1_links = Vec::new();
        for c in 0..3u32 {
            let l0 = UcLink::open(mock.clone(), &format!("tp2_a_{c}"), 10 + c).unwrap();
            let l1 = UcLink::open(mock.clone(), &format!("tp2_b_{c}"), 20 + c).unwrap();
            l0.connect(&l1.local_destination()).unwrap();
            l1.connect(&l0.local_destination()).unwrap();
            r0_links.push(l0);
            r1_links.push(l1);
        }
        let t0 = UcCollectiveTransport::new(2, 0, vec![vec![], r0_links], 4096, Duration::from_secs(5))
            .unwrap();
        let t1 = UcCollectiveTransport::new(2, 1, vec![r1_links, vec![]], 4096, Duration::from_secs(5))
            .unwrap();

        let bytes = 3 * 1024 * 1024; // 3 MiB -> multiple chunks per QP -> proves WR batching!
        let (sb0, rb0, sw0, rw0) = mock.doorbell_stats();
        std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                let mut src = t0.alloc_registered(bytes).unwrap();
                let mut dst = t0.alloc_registered(bytes).unwrap();
                src.as_mut_slice()[..bytes / 2].fill(0xA0);
                src.as_mut_slice()[bytes / 2..].fill(0xA1);
                t0.all_to_all_registered(&src, &mut dst).unwrap();
                assert!(dst.as_slice()[..bytes / 2].iter().all(|&b| b == 0xA0));
                assert!(dst.as_slice()[bytes / 2..].iter().all(|&b| b == 0xB0));

                // Broadcast root=0 -> root=1 zero-copy.
                let mut bbuf = t0.alloc_registered(bytes).unwrap();
                bbuf.as_mut_slice().fill(0x5C);
                t0.broadcast_registered(0, &mut bbuf).unwrap();
                assert!(bbuf.as_slice().iter().all(|&b| b == 0x5C));

                // Broadcast root=1 -> root=0 zero-copy.
                t0.broadcast_registered(1, &mut bbuf).unwrap();
                assert!(bbuf.as_slice().iter().all(|&b| b == 0x9E));
            });
            let h1 = s.spawn(|| {
                let mut src = t1.alloc_registered(bytes).unwrap();
                let mut dst = t1.alloc_registered(bytes).unwrap();
                src.as_mut_slice()[..bytes / 2].fill(0xB0);
                src.as_mut_slice()[bytes / 2..].fill(0xB1);
                t1.all_to_all_registered(&src, &mut dst).unwrap();
                assert!(dst.as_slice()[..bytes / 2].iter().all(|&b| b == 0xA1));
                assert!(dst.as_slice()[bytes / 2..].iter().all(|&b| b == 0xB1));

                let mut bbuf = t1.alloc_registered(bytes).unwrap();
                t1.broadcast_registered(0, &mut bbuf).unwrap();
                assert!(bbuf.as_slice().iter().all(|&b| b == 0x5C));

                bbuf.as_mut_slice().fill(0x9E);
                t1.broadcast_registered(1, &mut bbuf).unwrap();
                assert!(bbuf.as_slice().iter().all(|&b| b == 0x9E));
            });
            h0.join().unwrap();
            h1.join().unwrap();
        });
        let (sb1, rb1, sw1, rw1) = mock.doorbell_stats();
        let send_db = sb1 - sb0;
        let recv_db = rb1 - rb0;
        let send_wr = sw1 - sw0;
        let recv_wr = rw1 - rw0;
        assert!(
            send_wr >= send_db * 2 && recv_wr >= recv_db * 2,
            "expected batched linked-list WR posting (send: {send_wr} WRs / {send_db} doorbells; recv: {recv_wr} WRs / {recv_db} doorbells)"
        );

        // 2. 4-node Bidirectional Ring + 4-node FullMesh AllToAll & Broadcast (small + large!).
        let world = 4usize;
        let mut right_links: Vec<Vec<UcLink<MockRdma>>> = (0..world).map(|_| Vec::new()).collect();
        let mut left_links: Vec<Vec<UcLink<MockRdma>>> = (0..world).map(|_| Vec::new()).collect();
        for r in 0..world {
            let next = (r + 1) % world;
            for c in 0..2usize {
                let lr = UcLink::open(mock.clone(), &format!("br_{r}_{next}_{c}"), (r * 8 + c) as u32).unwrap();
                let ll = UcLink::open(mock.clone(), &format!("bl_{next}_{r}_{c}"), (next * 8 + 4 + c) as u32).unwrap();
                lr.connect(&ll.local_destination()).unwrap();
                ll.connect(&lr.local_destination()).unwrap();
                right_links[r].push(lr);
                left_links[next].push(ll);
            }
        }
        let ring_t: Vec<UcCollectiveTransport<MockRdma>> = (0..world)
            .map(|r| {
                let ll = std::mem::take(&mut left_links[r]);
                let rl = std::mem::take(&mut right_links[r]);
                UcCollectiveTransport::new_ring(world as u32, r as u32, ll, rl, 4096, Duration::from_secs(5))
                    .unwrap()
            })
            .collect();

        let mut mesh_links: Vec<Vec<Vec<UcLink<MockRdma>>>> = (0..world)
            .map(|_| (0..world).map(|_| Vec::new()).collect())
            .collect();
        for a in 0..world {
            for b in (a + 1)..world {
                for c in 0..2usize {
                    let la = UcLink::open(mock.clone(), &format!("bm_{a}_{b}_{c}"), (a * 16 + b * 4 + c) as u32).unwrap();
                    let lb = UcLink::open(mock.clone(), &format!("bm_{b}_{a}_{c}"), (b * 16 + a * 4 + c) as u32).unwrap();
                    la.connect(&lb.local_destination()).unwrap();
                    lb.connect(&la.local_destination()).unwrap();
                    mesh_links[a][b].push(la);
                    mesh_links[b][a].push(lb);
                }
            }
        }
        let mesh_t: Vec<UcCollectiveTransport<MockRdma>> = mesh_links
            .into_iter()
            .enumerate()
            .map(|(r, peers)| {
                UcCollectiveTransport::new(world as u32, r as u32, peers, 4096, Duration::from_secs(5))
                    .unwrap()
            })
            .collect();

        for transports in [&ring_t, &mesh_t] {
            // AllToAll: rank r fills shard d with `(r * 16 + d) as u8`.
            let chunk = 16_384usize;
            let a2a_in: Vec<Vec<u8>> = (0..world)
                .map(|r| {
                    let mut v = vec![0u8; chunk * world];
                    for d in 0..world {
                        v[d * chunk..(d + 1) * chunk].fill((r * 16 + d) as u8);
                    }
                    v
                })
                .collect();
            let mut a2a_out = vec![vec![0u8; chunk * world]; world];

            // Broadcast small (4 KiB, root=0) + large (128 KiB, root=2 -> exercises pipelined bidir ring & mesh scatter+AG!).
            let small_len = 4096usize;
            let large_len = 128 * 1024usize;
            let small_expected: Vec<u8> = (0..small_len).map(|i| (i * 7 + 3) as u8).collect();
            let large_expected: Vec<u8> = (0..large_len).map(|i| (i * 13 + 5) as u8).collect();
            let mut small_bufs: Vec<Vec<u8>> = (0..world)
                .map(|r| if r == 0 { small_expected.clone() } else { vec![0u8; small_len] })
                .collect();
            let mut large_bufs: Vec<Vec<u8>> = (0..world)
                .map(|r| if r == 2 { large_expected.clone() } else { vec![0u8; large_len] })
                .collect();

            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for ((((t, inp), out), sb), lb) in transports
                    .iter()
                    .zip(a2a_in.iter())
                    .zip(a2a_out.iter_mut())
                    .zip(small_bufs.iter_mut())
                    .zip(large_bufs.iter_mut())
                {
                    handles.push(s.spawn(move || {
                        t.all_to_all(inp, out).unwrap();
                        t.broadcast(0, sb).unwrap();
                        t.broadcast(2, lb).unwrap();
                    }));
                }
                for h in handles {
                    h.join().unwrap();
                }
            });

            for r in 0..world {
                for src_r in 0..world {
                    let expected_byte = (src_r * 16 + r) as u8;
                    assert!(
                        a2a_out[r][src_r * chunk..(src_r + 1) * chunk]
                            .iter()
                            .all(|&b| b == expected_byte),
                        "AllToAll mismatch on rank {r} from src {src_r}"
                    );
                }
                assert_eq!(small_bufs[r], small_expected, "small broadcast mismatch on rank {r}");
                assert_eq!(large_bufs[r], large_expected, "large broadcast mismatch on rank {r}");
            }
        }

        // 3. FullMesh-only fanout helpers MUST fail closed with InvalidTopology on Ring (never panic).
        let mut dummy_dst = vec![0u8; 4096 * world];
        assert!(matches!(
            ring_t[0].exchange_all_peers_direct(|_| &[0u8; 4096], &mut dummy_dst, 4096),
            Err(LatticeError::InvalidTopology(_))
        ));
        assert!(matches!(
            ring_t[0].send_all_peers(|_| &[0u8; 4096], 4096),
            Err(LatticeError::InvalidTopology(_))
        ));
        // Each FullMesh rank ran exactly 3 collectives above (all_to_all + small & large broadcast).
        assert_eq!(mesh_t[0].stats().ops_completed, 3);
    }

    #[test]
    fn tcp_coordinator_broadcast_control_shutdown_and_poison() {
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let endpoints = vec![
            RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".into(),
                port,
                device_ordinal: 0,
            },
            RankEndpoint {
                rank: RankId(1),
                host: "127.0.0.1".into(),
                port,
                device_ordinal: 0,
            },
        ];
        let topo0 = WorldTopology::new(2, RankId(0), endpoints.clone()).unwrap();
        let topo1 = WorldTopology::new(2, RankId(1), endpoints).unwrap();
        let fp = topo0.fingerprint();

        let cfg = RendezvousConfig::new(addr);
        let h0 = RendezvousHello {
            rank: 0,
            world_size: 2,
            topology_fingerprint: fp,
            proposed_capacity_bytes: 32 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };
        let h1 = RendezvousHello {
            rank: 1,
            world_size: 2,
            topology_fingerprint: fp,
            proposed_capacity_bytes: 32 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };

        let (c0, c1) = std::thread::scope(|s| {
            let t0 = s.spawn(|| TcpRankCoordinator::bootstrap(topo0, &cfg, h0).unwrap());
            std::thread::sleep(Duration::from_millis(20));
            let t1 = s.spawn(|| TcpRankCoordinator::bootstrap(topo1, &cfg, h1).unwrap());
            (t0.join().unwrap(), t1.join().unwrap())
        });

        assert!(!c0.is_follower());
        assert!(c1.is_follower());

        let msg_a = b"step-payload-alpha".to_vec();
        let msg_b = vec![0x5Au8; 65_536];
        let (rx_a, rx_b, rx_eof) = std::thread::scope(|s| {
            let follower = s.spawn(|| {
                let a = c1.recv_control().unwrap().expect("payload a");
                let b = c1.recv_control().unwrap().expect("payload b");
                let eof = c1.recv_control().unwrap();
                (a, b, eof)
            });
            c0.broadcast_control(&msg_a).unwrap();
            c0.broadcast_control(&msg_b).unwrap();
            c0.shutdown();
            follower.join().unwrap()
        });
        assert_eq!(rx_a, msg_a);
        assert_eq!(rx_b, msg_b);
        assert!(rx_eof.is_none(), "clean leader shutdown must return Ok(None)");

        // Separate session: leader poison wakes follower recv_control with PeerFailed.
        let port2 = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let addr2: SocketAddr = format!("127.0.0.1:{port2}").parse().unwrap();
        let endpoints2 = vec![
            RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".into(),
                port: port2,
                device_ordinal: 0,
            },
            RankEndpoint {
                rank: RankId(1),
                host: "127.0.0.1".into(),
                port: port2,
                device_ordinal: 0,
            },
        ];
        let topo0b = WorldTopology::new(2, RankId(0), endpoints2.clone()).unwrap();
        let topo1b = WorldTopology::new(2, RankId(1), endpoints2).unwrap();
        let fp2 = topo0b.fingerprint();
        let cfg2 = RendezvousConfig::new(addr2);
        let h0b = RendezvousHello {
            rank: 0,
            world_size: 2,
            topology_fingerprint: fp2,
            proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };
        let h1b = RendezvousHello {
            rank: 1,
            world_size: 2,
            topology_fingerprint: fp2,
            proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };
        let (p0, p1) = std::thread::scope(|s| {
            let t0 = s.spawn(|| TcpRankCoordinator::bootstrap(topo0b, &cfg2, h0b).unwrap());
            std::thread::sleep(Duration::from_millis(20));
            let t1 = s.spawn(|| TcpRankCoordinator::bootstrap(topo1b, &cfg2, h1b).unwrap());
            (t0.join().unwrap(), t1.join().unwrap())
        });
        let err = std::thread::scope(|s| {
            let follower = s.spawn(|| p1.recv_control());
            std::thread::sleep(Duration::from_millis(30));
            p0.poison("injected leader fault");
            follower.join().unwrap()
        });
        assert!(
            matches!(err, Err(LatticeError::PeerFailed { rank: 0, .. })),
            "expected PeerFailed from leader poison, got {err:?}"
        );

        // Separate session: follower drops/exits while idle -> leader broadcast_control fails
        // immediately via non-blocking peer liveness check (never stalls for 30s).
        let port3 = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let addr3: SocketAddr = format!("127.0.0.1:{port3}").parse().unwrap();
        let endpoints3 = vec![
            RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".into(),
                port: port3,
                device_ordinal: 0,
            },
            RankEndpoint {
                rank: RankId(1),
                host: "127.0.0.1".into(),
                port: port3,
                device_ordinal: 0,
            },
        ];
        let topo0c = WorldTopology::new(2, RankId(0), endpoints3.clone()).unwrap();
        let topo1c = WorldTopology::new(2, RankId(1), endpoints3).unwrap();
        let fp3 = topo0c.fingerprint();
        let cfg3 = RendezvousConfig::new(addr3);
        let h0c = RendezvousHello {
            rank: 0,
            world_size: 2,
            topology_fingerprint: fp3,
            proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };
        let h1c = RendezvousHello {
            rank: 1,
            world_size: 2,
            topology_fingerprint: fp3,
            proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };
        let (d0, d1) = std::thread::scope(|s| {
            let t0 = s.spawn(|| TcpRankCoordinator::bootstrap(topo0c, &cfg3, h0c).unwrap());
            std::thread::sleep(Duration::from_millis(20));
            let t1 = s.spawn(|| TcpRankCoordinator::bootstrap(topo1c, &cfg3, h1c).unwrap());
            (t0.join().unwrap(), t1.join().unwrap())
        });
        drop(d1);
        std::thread::sleep(Duration::from_millis(20));
        let bcast_err = d0.broadcast_control(b"next-step");
        assert!(
            matches!(bcast_err, Err(LatticeError::PeerFailed { rank: 1, .. })),
            "expected instant PeerFailed when follower dropped, got {bcast_err:?}"
        );

        // Separate session: graceful follower shutdown() notifies leader cleanly with ShutDown
        // and MUST NOT permanently poison the leader coordinator.
        let port4 = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let addr4: SocketAddr = format!("127.0.0.1:{port4}").parse().unwrap();
        let endpoints4 = vec![
            RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".into(),
                port: port4,
                device_ordinal: 0,
            },
            RankEndpoint {
                rank: RankId(1),
                host: "127.0.0.1".into(),
                port: port4,
                device_ordinal: 0,
            },
        ];
        let topo0d = WorldTopology::new(2, RankId(0), endpoints4.clone()).unwrap();
        let topo1d = WorldTopology::new(2, RankId(1), endpoints4).unwrap();
        let fp4 = topo0d.fingerprint();
        let cfg4 = RendezvousConfig::new(addr4);
        let h0d = RendezvousHello {
            rank: 0,
            world_size: 2,
            topology_fingerprint: fp4,
            proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };
        let h1d = RendezvousHello {
            rank: 1,
            world_size: 2,
            topology_fingerprint: fp4,
            proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };
        let (g0, g1) = std::thread::scope(|s| {
            let t0 = s.spawn(|| TcpRankCoordinator::bootstrap(topo0d, &cfg4, h0d).unwrap());
            std::thread::sleep(Duration::from_millis(20));
            let t1 = s.spawn(|| TcpRankCoordinator::bootstrap(topo1d, &cfg4, h1d).unwrap());
            (t0.join().unwrap(), t1.join().unwrap())
        });
        g1.shutdown();
        std::thread::sleep(Duration::from_millis(20));
        let clean_err = g0.broadcast_control(b"next-step");
        assert!(
            matches!(clean_err, Err(LatticeError::ShutDown)),
            "graceful follower shutdown must yield ShutDown, got {clean_err:?}"
        );
        assert!(
            !g0.is_poisoned(),
            "graceful follower shutdown MUST NOT poison leader coordinator"
        );
    }

    #[test]
    fn uc_and_tcp_transports_report_lock_free_collective_telemetry() {
        use std::sync::Arc;

        // 1. Mock UC RDMA transport with 3 physical rails × 2 streams/rail = 6 QPs.
        let mock = MockRdma::new();
        let mut links_r0 = Vec::with_capacity(6);
        let mut links_r1 = Vec::with_capacity(6);
        for q in 0..6 {
            let l0 = UcLink::open(mock.clone(), &format!("rdma_tel0_{q}"), 100 + q as u32)
                .expect("open r0");
            let l1 = UcLink::open(mock.clone(), &format!("rdma_tel1_{q}"), 200 + q as u32)
                .expect("open r1");
            l0.connect(&l1.local_destination()).expect("connect r0->r1");
            l1.connect(&l0.local_destination()).expect("connect r1->r0");
            links_r0.push(l0);
            links_r1.push(l1);
        }
        let t0: Arc<dyn CollectiveTransport> = Arc::new(
            UcCollectiveTransport::new(
                2,
                0,
                vec![vec![], links_r0],
                8 * 1024,
                Duration::from_millis(500),
            )
            .expect("t0")
            .with_streams_per_rail(2),
        );
        let t1: Arc<dyn CollectiveTransport> = Arc::new(
            UcCollectiveTransport::new(
                2,
                1,
                vec![links_r1, vec![]],
                8 * 1024,
                Duration::from_millis(500),
            )
            .expect("t1")
            .with_streams_per_rail(2),
        );

        // Register two 4 KiB-aligned external buffers via object-safe trait API.
        let layout = std::alloc::Layout::from_size_align(16_384, 4096).unwrap();
        let ext_a = unsafe { std::alloc::alloc_zeroed(layout) };
        let ext_b = unsafe { std::alloc::alloc_zeroed(layout) };
        let reg_a = unsafe { t0.register_external_region(ext_a, 16_384) }
            .expect("reg a")
            .expect("uc returns Some region");
        let reg_b = unsafe { t0.register_external_region(ext_b, 16_384) }
            .expect("reg b")
            .expect("uc returns Some region");
        assert_eq!(t0.telemetry().registered_external_regions, 2);

        // Execute both staged and zero-copy registered collectives.
        let src0 = vec![1u8; 16_384];
        let src1 = vec![2u8; 16_384];
        let mut dst0 = vec![0u8; 16_384];
        let mut dst1 = vec![0u8; 16_384];
        let ext_slice = unsafe { std::slice::from_raw_parts(ext_a, 16_384) };
        std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                t0.all_reduce_sum(CollectiveDtype::U8, &src0, &mut dst0)
                    .unwrap();
                unsafe {
                    t0.all_reduce_sum_registered_raw(
                        CollectiveDtype::U8,
                        reg_a,
                        ext_slice,
                        &mut dst0,
                    )
                    .unwrap();
                }
            });
            let h1 = s.spawn(|| {
                t1.all_reduce_sum(CollectiveDtype::U8, &src1, &mut dst1)
                    .unwrap();
                t1.all_reduce_sum(CollectiveDtype::U8, &src1, &mut dst1)
                    .unwrap();
            });
            h0.join().unwrap();
            h1.join().unwrap();
        });

        let snap0 = t0.telemetry();
        assert_eq!(snap0.backend_name, "tb5-rdma-uc");
        assert_eq!(snap0.world_size, 2);
        assert_eq!(snap0.rank, 0);
        assert_eq!(snap0.active_rails, 3);
        assert_eq!(snap0.active_qps, 6);
        assert_eq!(snap0.ops_completed, 2);
        assert_eq!(snap0.bytes_transferred, (16_384 * 2 * 2) as u64);
        assert_eq!(snap0.registered_external_regions, 2);
        assert!(snap0.max_op_us >= snap0.last_op_us);
        assert!(snap0.collective_time_us_total >= snap0.max_op_us);
        assert!(!snap0.poisoned);

        // Deregister once and twice (double deregister must not underflow).
        t0.deregister_external_region(reg_a);
        t0.deregister_external_region(reg_a);
        assert_eq!(t0.telemetry().registered_external_regions, 1);
        t0.deregister_external_region(reg_b);
        assert_eq!(t0.telemetry().registered_external_regions, 0);
        unsafe {
            std::alloc::dealloc(ext_a, layout);
            std::alloc::dealloc(ext_b, layout);
        }

        // 2. Multi-rail TCP transport telemetry.
        let bind_addrs = vec![
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        ];
        let l0 = TcpRailListeners::bind(&bind_addrs).expect("bind l0");
        let l1 = TcpRailListeners::bind(&bind_addrs).expect("bind l1");
        let all_addrs = vec![
            l0.advertised_addrs().to_vec(),
            l1.advertised_addrs().to_vec(),
        ];
        let (tcp0, tcp1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                TcpRailTransport::connect_mesh(
                    2,
                    0,
                    l0,
                    &all_addrs,
                    8 * 1024,
                    Duration::from_secs(2),
                )
                .expect("tcp0")
            });
            let h1 = s.spawn(|| {
                TcpRailTransport::connect_mesh(
                    2,
                    1,
                    l1,
                    &all_addrs,
                    8 * 1024,
                    Duration::from_secs(2),
                )
                .expect("tcp1")
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        let mut out0 = vec![0u8; 32_768];
        let mut out1 = vec![0u8; 32_768];
        let in0 = vec![3u8; 16_384];
        let in1 = vec![4u8; 16_384];
        std::thread::scope(|s| {
            let h0 = s.spawn(|| tcp0.all_gather(&in0, &mut out0).unwrap());
            let h1 = s.spawn(|| tcp1.all_gather(&in1, &mut out1).unwrap());
            h0.join().unwrap();
            h1.join().unwrap();
        });
        let tcp_snap = tcp0.telemetry();
        assert_eq!(tcp_snap.backend_name, "tcp-rails");
        assert_eq!(tcp_snap.world_size, 2);
        assert_eq!(tcp_snap.rank, 0);
        assert_eq!(tcp_snap.active_rails, 2);
        assert_eq!(tcp_snap.active_qps, 0);
        assert_eq!(tcp_snap.ops_completed, 1);
        assert_eq!(tcp_snap.bytes_transferred, (16_384 * 2) as u64);
        assert_eq!(tcp_snap.registered_external_regions, 0);
        assert!(tcp_snap.max_op_us >= tcp_snap.last_op_us);
        assert!(tcp_snap.collective_time_us_total >= tcp_snap.max_op_us);
        assert!(!tcp_snap.poisoned);

        // 3. Default `CollectiveTelemetrySnapshot` is loopback world_size=1.
        let def = CollectiveTelemetrySnapshot::default();
        assert_eq!(def.backend_name, "loopback");
        assert_eq!(def.world_size, 1);
    }

    fn make_ipv4_dest(device_name: &str, qp_num: u32, ip: Ipv4Addr) -> RdmaDestination {
        let mut gid = [0u8; 16];
        gid[10] = 0xff;
        gid[11] = 0xff;
        gid[12..16].copy_from_slice(&ip.octets());
        RdmaDestination {
            local_id: 1,
            qp_num,
            psn: 1000 + qp_num,
            gid,
            device_name: device_name.to_string(),
            path_mtu: rdma::IBV_MTU_1024,
        }
    }

    /// Verify cross-rank plan symmetry, shared `/30` subnets, unique local indices, and QP ceiling;
    /// returns `(cables_per_peer, rails_per_peer, qps_per_rank)` derived directly from `plan`.
    fn assert_plan_symmetry(
        plan: &MultiNodeRdmaPlan,
        all_dests: &[Vec<RdmaDestination>],
    ) -> (usize, usize, usize) {
        let world = plan.world_size as usize;
        assert_eq!(plan.per_rank_peers.len(), world);
        assert_eq!(all_dests.len(), world);
        let mut expected_qps_per_rank: Option<usize> = None;
        let mut expected_rails_per_peer: Option<usize> = None;
        for rank in 0..world {
            assert_eq!(plan.per_rank_peers[rank].len(), world);
            assert!(plan.per_rank_peers[rank][rank].is_empty());
            let mut used_local = std::collections::HashSet::new();
            let mut rank_qps = 0usize;
            for peer in 0..world {
                let fwd = &plan.per_rank_peers[rank][peer];
                let rev = &plan.per_rank_peers[peer][rank];
                assert_eq!(fwd.len(), rev.len());
                if !fwd.is_empty() {
                    if let Some(rpp) = expected_rails_per_peer {
                        assert_eq!(fwd.len(), rpp);
                    } else {
                        expected_rails_per_peer = Some(fwd.len());
                    }
                }
                rank_qps += fwd.len();
                for (a, b) in fwd.iter().zip(rev.iter()) {
                    assert_eq!(a.peer_rank, peer);
                    assert_eq!(b.peer_rank, rank);
                    assert_eq!(a.local_dest_idx, b.peer_dest_idx);
                    assert_eq!(a.peer_dest_idx, b.local_dest_idx);
                    assert_eq!(
                        all_dests[rank][a.local_dest_idx].ipv4_slash30_subnet(),
                        all_dests[peer][b.local_dest_idx].ipv4_slash30_subnet()
                    );
                    assert!(
                        used_local.insert(a.local_dest_idx),
                        "duplicate local_dest_idx {} on rank {rank}",
                        a.local_dest_idx
                    );
                }
            }
            assert!(rank_qps <= MAX_UC_QPS_PER_HOST);
            if let Some(qpr) = expected_qps_per_rank {
                assert_eq!(rank_qps, qpr);
            } else {
                expected_qps_per_rank = Some(rank_qps);
            }
        }
        let rails_per_peer = expected_rails_per_peer.expect("at least one peer");
        assert!(rails_per_peer.is_multiple_of(plan.streams_per_cable));
        let cables_per_peer = rails_per_peer / plan.streams_per_cable;
        (cables_per_peer, rails_per_peer, expected_qps_per_rank.unwrap())
    }

    #[test]
    fn multinode_rdma_planner_matches_p2p_full_mesh_ring_and_fallback() {
        assert_eq!(preopen_streams_per_device(0), 0);
        assert_eq!(preopen_streams_per_device(3), 2);
        assert_eq!(preopen_streams_per_device(5), 2);
        assert_eq!(preopen_streams_per_device(6), 1);

        // 1. 2-node 3-cable (backwards-compatible with 6 QPs, scrambled rank-1 device order).
        let mut p2p_r0 = Vec::new();
        let mut p2p_r1 = Vec::new();
        for stream in 0..2u32 {
            for cable in 1..=3u8 {
                p2p_r0.push(make_ipv4_dest(
                    &format!("rdma_en{cable}"),
                    100 + stream * 10 + cable as u32,
                    Ipv4Addr::new(10, 200, cable, 1),
                ));
            }
            // Rank 1 advertises cables in reverse order (3, 1, 2).
            for &cable in &[3u8, 1u8, 2u8] {
                p2p_r1.push(make_ipv4_dest(
                    &format!("rdma_en{}", cable + 3),
                    200 + stream * 10 + cable as u32,
                    Ipv4Addr::new(10, 200, cable, 2),
                ));
            }
        }
        let p2p_dests = vec![p2p_r0, p2p_r1];
        let p2p_plan = plan_multinode_rdma_fabric(2, &p2p_dests).expect("2-node 3-cable");
        assert_eq!(p2p_plan.shape, FabricShape::PointToPoint);
        assert_eq!(p2p_plan.streams_per_cable, 2);
        assert_eq!(assert_plan_symmetry(&p2p_plan, &p2p_dests), (3, 6, 6));
        // Canonical order: stream 0 cables [1, 2, 3], then stream 1 cables [1, 2, 3].
        let subnets: Vec<[u8; 4]> = p2p_plan.per_rank_peers[0][1]
            .iter()
            .map(|p| p2p_dests[0][p.local_dest_idx].ipv4_slash30_subnet().unwrap())
            .collect();
        assert_eq!(
            subnets,
            vec![
                [10, 200, 1, 0],
                [10, 200, 2, 0],
                [10, 200, 3, 0],
                [10, 200, 1, 0],
                [10, 200, 2, 0],
                [10, 200, 3, 0],
            ]
        );

        // 2. 4-node 6-cable Full-Mesh (1 cable/pair, 2 QPs/cable -> 6 QPs/host <= 10).
        let mut mesh6: Vec<Vec<RdmaDestination>> = vec![Vec::new(); 4];
        let mut sub_id = 1u8;
        let mut qpn = 300u32;
        for a in 0..4usize {
            for b in (a + 1)..4usize {
                for _stream in 0..2 {
                    mesh6[a].push(make_ipv4_dest(
                        &format!("rdma_m6_{a}_{b}"),
                        qpn,
                        Ipv4Addr::new(10, 200, sub_id, 1),
                    ));
                    qpn += 1;
                    mesh6[b].push(make_ipv4_dest(
                        &format!("rdma_m6_{b}_{a}"),
                        qpn,
                        Ipv4Addr::new(10, 200, sub_id, 2),
                    ));
                    qpn += 1;
                }
                sub_id += 1;
            }
        }
        let mesh6_plan = plan_multinode_rdma_fabric(4, &mesh6).expect("4-node 6-cable mesh");
        assert_eq!(mesh6_plan.shape, FabricShape::FullMesh);
        assert_eq!(mesh6_plan.streams_per_cable, 2);
        assert_eq!(assert_plan_symmetry(&mesh6_plan, &mesh6), (1, 2, 6));

        // 3. 4-node 12-cable Full-Mesh (2 cables/pair, 1 QP/cable -> 6 QPs/host <= 10).
        let mut mesh12: Vec<Vec<RdmaDestination>> = vec![Vec::new(); 4];
        let mut sub_id = 10u8;
        for a in 0..4usize {
            for b in (a + 1)..4usize {
                for c in 0..2usize {
                    mesh12[a].push(make_ipv4_dest(
                        &format!("rdma_m12_{a}_{b}_{c}"),
                        qpn,
                        Ipv4Addr::new(10, 200, sub_id, 1),
                    ));
                    qpn += 1;
                    mesh12[b].push(make_ipv4_dest(
                        &format!("rdma_m12_{b}_{a}_{c}"),
                        qpn,
                        Ipv4Addr::new(10, 200, sub_id, 2),
                    ));
                    qpn += 1;
                    sub_id += 1;
                }
            }
        }
        let mesh12_plan = plan_multinode_rdma_fabric(4, &mesh12).expect("4-node 12-cable mesh");
        assert_eq!(mesh12_plan.shape, FabricShape::FullMesh);
        assert_eq!(mesh12_plan.streams_per_cable, 1);
        assert_eq!(assert_plan_symmetry(&mesh12_plan, &mesh12), (2, 2, 6));

        // 4. 4-node Ring (2 cables/edge, 2 QPs/cable -> 8 QPs/host <= 10; diagonals absent).
        let mut ring8: Vec<Vec<RdmaDestination>> = vec![Vec::new(); 4];
        let mut sub_id = 40u8;
        for r in 0..4usize {
            let next = (r + 1) % 4;
            for c in 0..2usize {
                for _stream in 0..2 {
                    ring8[r].push(make_ipv4_dest(
                        &format!("rdma_ring_{r}_{next}_{c}"),
                        qpn,
                        Ipv4Addr::new(10, 200, sub_id, 1),
                    ));
                    qpn += 1;
                    ring8[next].push(make_ipv4_dest(
                        &format!("rdma_ring_{next}_{r}_{c}"),
                        qpn,
                        Ipv4Addr::new(10, 200, sub_id, 2),
                    ));
                    qpn += 1;
                }
                sub_id += 1;
            }
        }
        let ring8_plan = plan_multinode_rdma_fabric(4, &ring8).expect("4-node 8-cable ring");
        assert_eq!(ring8_plan.shape, FabricShape::Ring);
        assert_eq!(ring8_plan.streams_per_cable, 2);
        assert!(ring8_plan.per_rank_peers[0][2].is_empty());
        assert!(ring8_plan.per_rank_peers[1][3].is_empty());
        assert_eq!(assert_plan_symmetry(&ring8_plan, &ring8), (2, 4, 8));

        // 5. 16-node Ring (3 cables/edge -> 6 QPs/host <= 10; FullMesh skipped since 15 > 10).
        let mut ring16: Vec<Vec<RdmaDestination>> = vec![Vec::new(); 16];
        let mut sub_id = 1u8;
        for r in 0..16usize {
            let next = (r + 1) % 16;
            for c in 0..3usize {
                ring16[r].push(make_ipv4_dest(
                    &format!("rdma_r16_{r}_{c}"),
                    qpn,
                    Ipv4Addr::new(10, 201, sub_id, 1),
                ));
                qpn += 1;
                ring16[next].push(make_ipv4_dest(
                    &format!("rdma_l16_{next}_{c}"),
                    qpn,
                    Ipv4Addr::new(10, 201, sub_id, 2),
                ));
                qpn += 1;
                sub_id += 1;
            }
        }
        let ring16_plan = plan_multinode_rdma_fabric(16, &ring16).expect("16-node ring");
        assert_eq!(ring16_plan.shape, FabricShape::Ring);
        assert_eq!(ring16_plan.streams_per_cable, 1);
        assert_eq!(assert_plan_symmetry(&ring16_plan, &ring16), (3, 3, 6));

        // 6. Missing ring edge (3 -> 0 removed) -> cleanly falls back to TCP (`None`).
        let mut broken_ring: Vec<Vec<RdmaDestination>> = vec![Vec::new(); 4];
        for r in 0..3usize {
            let next = r + 1;
            broken_ring[r].push(make_ipv4_dest(
                &format!("rdma_b_{r}"),
                qpn,
                Ipv4Addr::new(10, 202, (r + 1) as u8, 1),
            ));
            qpn += 1;
            broken_ring[next].push(make_ipv4_dest(
                &format!("rdma_b_{next}"),
                qpn,
                Ipv4Addr::new(10, 202, (r + 1) as u8, 2),
            ));
            qpn += 1;
        }
        assert!(plan_multinode_rdma_fabric(4, &broken_ring).is_none());

        // 7. Identical IPv4 on both ends (`ip_a == ip_b`) rejected -> fallback (`None`).
        let dup_ip = vec![
            vec![make_ipv4_dest("rdma_en1", 900, Ipv4Addr::new(10, 200, 1, 1))],
            vec![make_ipv4_dest("rdma_en1", 901, Ipv4Addr::new(10, 200, 1, 1))],
        ];
        assert!(plan_multinode_rdma_fabric(2, &dup_ip).is_none());
    }

    #[test]
    fn multinode_rdma_end_to_end_four_rank_full_mesh_and_ring_bootstrap_collectives() {
        let world = 4usize;
        let bytes = 8192usize;
        let inputs: Vec<Vec<u8>> = (0..world)
            .map(|r| {
                let mut v = vec![0u8; bytes];
                for (i, ch) in v.chunks_exact_mut(4).enumerate() {
                    let val = (r as f32 + 1.0) + (i as f32) * 0.5;
                    ch.copy_from_slice(&val.to_le_bytes());
                }
                v
            })
            .collect();

        // Scenario A: 4-node 12-cable Full-Mesh (2 cables/pair = 6 active ports/host -> 6 QPs/host).
        {
            let mock = MockRdma::new();
            let mut rank_devs: Vec<Vec<String>> = vec![Vec::new(); world];
            let mut sub_id = 1u8;
            for a in 0..world {
                for b in (a + 1)..world {
                    for c in 0..2usize {
                        let dev_a = format!("fm_r{a}_to_r{b}_c{c}");
                        let dev_b = format!("fm_r{b}_to_r{a}_c{c}");
                        mock.set_device_ipv4(&dev_a, Ipv4Addr::new(10, 200, sub_id, 1));
                        mock.set_device_ipv4(&dev_b, Ipv4Addr::new(10, 200, sub_id, 2));
                        rank_devs[a].push(dev_a);
                        rank_devs[b].push(dev_b);
                        sub_id += 1;
                    }
                }
            }
            // Scramble rank 3's device order to verify canonical /30 subnet pairing.
            rank_devs[3].reverse();

            let mut preopened_links = Vec::with_capacity(world);
            let mut all_dests = Vec::with_capacity(world);
            for (r, devs) in rank_devs.iter().enumerate() {
                let (links, dests) = preopen_uc_links(mock.clone(), r as u32, devs, None).unwrap();
                assert_eq!(links.len(), 6);
                preopened_links.push(links);
                all_dests.push(dests);
            }
            let plan = plan_multinode_rdma_fabric(world as u32, &all_dests)
                .expect("4-node 12-cable FullMesh plan");
            assert_eq!(plan.shape, FabricShape::FullMesh);
            assert_eq!(plan.streams_per_cable, 1);
            assert_eq!(assert_plan_symmetry(&plan, &all_dests), (2, 2, 6));

            let barrier = std::sync::Barrier::new(world);
            let transports: Vec<UcCollectiveTransport<MockRdma>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(world);
                for (r, links) in preopened_links.into_iter().enumerate() {
                    let plan_ref = &plan;
                    let dests_ref = &all_dests;
                    let barrier_ref = &barrier;
                    handles.push(s.spawn(move || {
                        connect_multinode_uc_transport(
                            plan_ref,
                            r as u32,
                            links,
                            dests_ref,
                            4096,
                            Duration::from_secs(5),
                            || {
                                barrier_ref.wait();
                                Ok(())
                            },
                        )
                        .expect("connect full-mesh transport")
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            let mut ar_out = vec![vec![0u8; bytes]; world];
            let mut ag_out = vec![vec![0u8; bytes * world]; world];
            let mut bcast = (0..world)
                .map(|r| if r == 2 { vec![0x7Au8; 4096] } else { vec![0u8; 4096] })
                .collect::<Vec<_>>();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (((t, inp), (ar, ag)), bc) in transports
                    .iter()
                    .zip(inputs.iter())
                    .zip(ar_out.iter_mut().zip(ag_out.iter_mut()))
                    .zip(bcast.iter_mut())
                {
                    handles.push(s.spawn(move || {
                        assert_eq!(t.shape(), FabricShape::FullMesh);
                        assert_eq!(t.active_qps(), 6);
                        assert_eq!(t.physical_rails(), 2);
                        t.fabric_check().unwrap();
                        t.all_reduce_sum(CollectiveDtype::F32, inp, ar).unwrap();
                        t.all_gather(inp, ag).unwrap();
                        t.broadcast(2, bc).unwrap();
                    }));
                }
                for h in handles {
                    h.join().unwrap();
                }
            });
            for r in 0..world {
                assert_eq!(ar_out[r], ar_out[0]);
                assert_eq!(ag_out[r], ag_out[0]);
                assert!(bcast[r].iter().all(|&b| b == 0x7A));
            }
            for (i, ch) in ar_out[0].chunks_exact(4).enumerate() {
                let got = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                let expected = 10.0 + (i as f32) * 2.0;
                assert!((got - expected).abs() < 1e-4, "mesh elem {i}: {got} != {expected}");
            }
        }

        // Scenario B: 4-node 8-cable Ring + 1 extra unused diagonal `(0, 2)` cable.
        // Verifies automatic Ring selection, clean teardown of unused diagonal QPs before the
        // post-RTS barrier, and full 2x Bidirectional Ring collectives.
        {
            let mock = MockRdma::new();
            let mut rank_devs: Vec<Vec<String>> = vec![Vec::new(); world];
            let mut sub_id = 50u8;
            for r in 0..world {
                let next = (r + 1) % world;
                for c in 0..2usize {
                    let dev_r = format!("rg_r{r}_to_r{next}_c{c}");
                    let dev_n = format!("rg_r{next}_to_r{r}_c{c}");
                    mock.set_device_ipv4(&dev_r, Ipv4Addr::new(10, 200, sub_id, 1));
                    mock.set_device_ipv4(&dev_n, Ipv4Addr::new(10, 200, sub_id, 2));
                    rank_devs[r].push(dev_r);
                    rank_devs[next].push(dev_n);
                    sub_id += 1;
                }
            }
            // Add one stray diagonal `(0, 2)` cable (still not a FullMesh since `(1, 3)` is missing).
            mock.set_device_ipv4("rg_diag_0_2", Ipv4Addr::new(10, 200, 99, 1));
            mock.set_device_ipv4("rg_diag_2_0", Ipv4Addr::new(10, 200, 99, 2));
            rank_devs[0].push("rg_diag_0_2".to_string());
            rank_devs[2].push("rg_diag_2_0".to_string());

            let mut preopened_links = Vec::with_capacity(world);
            let mut all_dests = Vec::with_capacity(world);
            for (r, devs) in rank_devs.iter().enumerate() {
                let (links, dests) = preopen_uc_links(mock.clone(), r as u32, devs, None).unwrap();
                preopened_links.push(links);
                all_dests.push(dests);
            }
            let unused_diag_qpns: Vec<u32> = all_dests[0]
                .iter()
                .filter(|d| d.device_name == "rg_diag_0_2")
                .map(|d| d.qp_num)
                .collect();
            assert_eq!(unused_diag_qpns.len(), 2);
            assert!(unused_diag_qpns.iter().all(|&q| mock.is_qp_alive(q)));

            let plan = plan_multinode_rdma_fabric(world as u32, &all_dests)
                .expect("4-node 8-cable Ring plan");
            assert_eq!(plan.shape, FabricShape::Ring);
            assert_eq!(plan.streams_per_cable, 2);
            assert_eq!(assert_plan_symmetry(&plan, &all_dests), (2, 4, 8));

            let barrier = std::sync::Barrier::new(world);
            let transports: Vec<UcCollectiveTransport<MockRdma>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(world);
                for (r, links) in preopened_links.into_iter().enumerate() {
                    let plan_ref = &plan;
                    let dests_ref = &all_dests;
                    let barrier_ref = &barrier;
                    handles.push(s.spawn(move || {
                        connect_multinode_uc_transport(
                            plan_ref,
                            r as u32,
                            links,
                            dests_ref,
                            4096,
                            Duration::from_secs(5),
                            || {
                                barrier_ref.wait();
                                Ok(())
                            },
                        )
                        .expect("connect ring transport")
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            // Unused diagonal QPs MUST have been torn down cleanly before transport creation.
            assert!(
                unused_diag_qpns.iter().all(|&q| !mock.is_qp_alive(q)),
                "unused diagonal QPs must be destroyed cleanly"
            );

            let mut ar_out = vec![vec![0u8; bytes]; world];
            let mut rs_out = vec![vec![0u8; bytes / world]; world];
            let mut a2a_out = vec![vec![0u8; bytes]; world];
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (((t, inp), ar), (rs, a2a)) in transports
                    .iter()
                    .zip(inputs.iter())
                    .zip(ar_out.iter_mut())
                    .zip(rs_out.iter_mut().zip(a2a_out.iter_mut()))
                {
                    handles.push(s.spawn(move || {
                        assert_eq!(t.shape(), FabricShape::Ring);
                        assert_eq!(t.active_qps(), 8);
                        assert_eq!(t.physical_rails(), 2);
                        t.fabric_check().unwrap();
                        t.all_reduce_sum(CollectiveDtype::F32, inp, ar).unwrap();
                        t.reduce_scatter_sum(CollectiveDtype::F32, inp, rs).unwrap();
                        t.all_to_all(inp, a2a).unwrap();
                    }));
                }
                for h in handles {
                    h.join().unwrap();
                }
            });
            let shard = bytes / world;
            for r in 0..world {
                assert_eq!(ar_out[r], ar_out[0]);
                assert_eq!(rs_out[r], ar_out[0][r * shard..(r + 1) * shard]);
                for src_r in 0..world {
                    assert_eq!(
                        &a2a_out[r][src_r * shard..(src_r + 1) * shard],
                        &inputs[src_r][r * shard..(r + 1) * shard]
                    );
                }
            }
            for (i, ch) in ar_out[0].chunks_exact(4).enumerate() {
                let got = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                let expected = 10.0 + (i as f32) * 2.0;
                assert!((got - expected).abs() < 1e-4, "ring elem {i}: {got} != {expected}");
            }
        }
    }
}
