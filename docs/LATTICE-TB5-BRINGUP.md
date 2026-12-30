# Multi-Mac `lattice` Thunderbolt 5 Bring-Up & Troubleshooting Guide

Operational runbook for multi-cable Thunderbolt 5 fabrics (`M5 Pro <-> M5 Ultra`, `2x M5 Ultra`, and `4x M5 Ultra`) running `superalloy lattice`.

---

## 1. Critical macOS Pitfall: `bridge0` L2 Broadcast Storm on Multi-Cable / Loop Topologies

### Symptom
Any time **>= 2 Thunderbolt 5 cables** connect the same pair of Macs (or 3–4 Macs form a ring/mesh), stock macOS auto-bridges all Thunderbolt ports into `bridge0` (`Thunderbolt Bridge`) **with Spanning Tree (STP) disabled**. This immediately creates a Layer-2 broadcast/multicast loop:
- `bridge0` floods **~400,000–500,000 pkt/s (~550–650 MB/s)** across the parallel cables.
- `kernel_task` spikes to **500%+ CPU** and exhausts **99% of kernel 16 KB mbuf clusters** (`netstat -m` reports hundreds of millions of denied allocations and `mbuf_allocpacket` log spam).
- `mDNSResponder` pegs at **80–100% CPU**, `ifconfig` / SSH stalls, and RDMA/TCP latency degrades or risks kernel panics.

### Why `networksetup -setnetworkserviceenabled "Thunderbolt Bridge" off` Is NOT Enough
Disabling the `"Thunderbolt Bridge"` network service only removes IPv4 from `scutil --nwi`. The kernel pseudo-interface `bridge0` **remains `UP` and `RUNNING` over IPv6 link-local** with all Thunderbolt `en*` ports still in `PROMISC` mode, and the loop continues at full rate.

### Immediate Fix (Works Over SSH on Headless Mac Studios)
Remove every member port (clears `PROMISC`) and destroy `bridge0` on **every Mac in the cluster**:
```bash
for m in $(ifconfig bridge0 2>/dev/null | awk '/member:/{print $2}'); do
  sudo ifconfig bridge0 deletem "$m"
done
sudo ifconfig bridge0 down 2>/dev/null || true
sudo ifconfig bridge0 destroy 2>/dev/null || true
```
Verify recovery:
```bash
superalloy lattice probe --strict
```
*(If `mDNSResponder` stays high after `bridge0` is gone, run `sudo killall mDNSResponder`.)*

### Permanent Fix (Survives Reboots & Hot-Plugs)
Note: `sudo ifconfig bridge0 destroy` is ephemeral—macOS `configd` automatically recreates `bridge0` on every reboot (including after enabling `rdma_ctl` in Recovery) from the `Thunderbolt Bridge` service in System Configuration unless removed or automated at boot:
- **Interactive Mac (GUI):** **System Settings -> Network -> `...` -> Manage Virtual Interfaces... -> select `Thunderbolt Bridge` -> `-` (Remove)**.
- **Headless Mac Studio (SSH) or automated cluster onboarding:** Run `superalloy lattice setup --hosts localhost,superalloy0 --apply --persist` to install `/Library/LaunchDaemons/com.superalloy.disable-tb-bridge.plist` with both `RunAtLoad` and `WatchPaths` on `/Library/Preferences/SystemConfiguration/preferences.plist` (auto-tears down `bridge0` on reboot and cable hot-plug):
```bash
sudo tee /Library/LaunchDaemons/com.superalloy.disable-tb-bridge.plist >/dev/null <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//W3C//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.superalloy.disable-tb-bridge</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/sh</string>
    <string>-c</string>
    <string>for m in $(/sbin/ifconfig bridge0 2>/dev/null | /usr/bin/awk '/member:/{print $2}'); do /sbin/ifconfig bridge0 deletem "$m"; done; /sbin/ifconfig bridge0 down 2>/dev/null; /sbin/ifconfig bridge0 destroy 2>/dev/null; exit 0</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>WatchPaths</key>
  <array>
    <string>/Library/Preferences/SystemConfiguration/preferences.plist</string>
  </array>
</dict>
</plist>
EOF
sudo launchctl bootstrap system /Library/LaunchDaemons/com.superalloy.disable-tb-bridge.plist
```

### Fleet Preflight & Multi-Host Setup (`--hosts`)
For 2-node, 3-node, and 4-node Full-Mesh or multi-node Ring clusters, `superalloy lattice` orchestrates readiness checks and deterministic `/30` subnet setup across all hosts (`localhost`/local hostname runs locally; peers run in parallel over `ssh -o BatchMode=yes -o ConnectTimeout=5`):

```bash
# 1. Parallel fleet readiness table (use --json for array output; --ssh-user to override SSH user):
superalloy lattice probe --hosts localhost,studio1,studio2,studio3 --strict

# 2. Dry-run deterministic /30 Mesh or Ring plan (prints exact commands & preflight bridge0 warnings):
superalloy lattice setup --hosts localhost,studio1,studio2,studio3 --topology mesh
superalloy lattice setup --hosts localhost,studio1,studio2,studio3 --topology ring

# 3. Apply bridge0 teardown, /30 subnets, and persistent LaunchDaemon via non-interactive `sudo -n`,
#    followed by automatic post-apply fleet verification:
superalloy lattice setup --hosts localhost,studio1,studio2,studio3 --topology mesh --apply --persist
```
- **UUID-match safety requirement for `--apply`:** `superalloy lattice setup --apply` requires live inter-host Thunderbolt `domain_uuid_key` cable matches so `/30` subnets are never written to mismatched physical ports. Offline/unconnected receptacle-order fallback requires explicit `--cables-per-pair <N>` and is restricted to dry-run (`--apply` fails closed).

---

## 2. Enabling RDMA over Thunderbolt 5 (`rdma_ctl enable` — One-Time per Mac)

Apple intentionally restricts `rdma_ctl enable` to **macOS Recovery** (it cannot be toggled from normal macOS or over SSH). You only need to do this **once per Mac**—it persists across normal reboots.

### On a MacBook Pro / Mac with a Display
1. **Shut down** completely (`Apple menu -> Shut Down`).
2. **Press and hold the Power / Touch ID button** until the screen says **"Loading startup options"** (~8–10 seconds), then release.
3. Click **Options** -> **Continue** (enter your admin password if prompted).
4. In the top menu bar, open **Utilities -> Terminal**.
5. Run:
   ```bash
   rdma_ctl enable
   ```
   Confirm it prints `RDMA enabled` (or `enabled`), then reboot:
   ```bash
   reboot
   ```
6. Back in normal macOS, verify:
   ```bash
   rdma_ctl status          # should print: enabled
   ibv_devices              # should list rdma_en* devices when TB5 cables are connected
   superalloy lattice probe --strict
   ```

### On a Headless Mac Studio
Because macOS Recovery has no SSH daemon, briefly plug in an HDMI monitor + USB keyboard (takes ~2 minutes total, one-time):
1. Shut down cleanly (`ssh <studio> 'sudo shutdown -h now'`).
2. Press and hold the rear **Power button** until the front LED turns solid amber / **"Loading startup options"** appears on screen, then release.
3. Click **Options -> Continue -> Utilities -> Terminal**.
4. Run `rdma_ctl enable` followed by `reboot`.
5. Unplug the monitor/keyboard—future boots remain headless with RDMA enabled.

---

## 3. Apple Silicon Thunderbolt 5 RDMA Constraints (Apple TN3205)

| Property | Hardware / OS Limit | `lattice` Design Consequence |
|---|---|---|
| **Link rate** | `80 Gb/s` TX + `80 Gb/s` RX symmetric (`160 Gb/s` full-duplex); `120 Gb/s` boost is DisplayPort video only | Stripe across **3 cables** (`240 Gb/s` each way, M5 Pro <-> M5U) or **4–6 cables** (`320–480 Gb/s`, 2x M5U); `MAX_RAILS = 6` |
| **Enablement** | `rdma_ctl enable` in **macOS Recovery** on every Mac | TCP multi-rail transport works before rebooting; verify `ibv_devices` after Recovery toggle |
| **Verbs / QP type** | `IBV_QPT_UC` (Unreliable Connected) only; two-sided `IBV_WR_SEND` / `post_recv` only (`max_inline_data = 0`, `IBV_MTU_1024`, per-WQE SGE cap `512 KiB` — `1 MiB` returns `-12`/`ENOMEM`) | No one-sided `RDMA_WRITE`; cap `path_mtu` at `IBV_MTU_1024` and WQE chunks at `512 KiB`, pre-post recvs, check `ibv_query_qp` on stalls, and enforce hard per-op deadlines with fail-closed poison |
| **Queue-pair ceiling** | **Max 10 UC QPs per host** | 2-node 3-cable auto-uses **6 UC QPs** (2 per cable: 1 QP `< 8 KiB`, 3 QPs `8 KiB..<2 MiB`, 6 QPs `>= 2 MiB`); 4-node full mesh (2 cables/pair = 12 cables total) uses **6 QPs/host**; 4-node ring (3 cables/edge = 12 cables total) uses **6 QPs/host** |
| **GID addressing** | IPv4-mapped GID (`::ffff:a.b.c.d`) published only after the TB5 interface has an IPv4 address | Assign disjoint point-to-point `/30` subnets per cable (never bridge them) |
| **Mac Studio ports** | Use the **rear 4 TB5 ports** first (independent controllers, expose `anri*` RDMA interfaces cleanly) | Prefer rear ports over front ports for multi-cable meshes |

---

## 4. Quick Smoke Test & Benchmark Commands

> **CRITICAL Interface Distinction (`AppleThunderboltIP` vs `AppleUSBNCM11Data`):**
> On macOS 27 with TB5 cables connected, macOS exposes *two* sets of interfaces per cable:
> - **`en7`/`en9`/`en10` (`AppleUSBNCM11Data`, auto-assigned `169.254.x.x`)** are low-speed USB NCM control links (~`0.16 Gb/s` / `20 MB/s` per cable). Use them only for quick control/smoke tests, **never** for performance benchmarks or TP serving.
> - **`Thunderbolt 1/2/3/4` (`en1`/`en2`/`en6` on M5 Pro, `AppleThunderboltIP` `acio*`)** are the true **80 Gb/s** TB5 data interfaces (and back `rdma_en*` once `rdma_ctl enable` is set). Once `bridge0` is destroyed, assign disjoint `/30` point-to-point IPv4 addresses (e.g. `10.200.1.1/30 <-> 10.200.1.2/30`, `10.200.2.1/30 <-> 10.200.2.2/30`, `10.200.3.1/30 <-> 10.200.3.2/30`) to the `Thunderbolt N` ports (find exact device names via `networksetup -listallhardwareports`).

1. **Preflight every node (must report `loop_hazard=false`):**
   ```bash
   superalloy lattice probe --strict
   ```
2. **Multi-rail 80 Gb/s TCP-over-TB5 benchmark (assign `/30` IPs to `Thunderbolt 1/2/3` first):**
   ```bash
   # Rank 0 (M5 Pro):
   superalloy lattice bench --rank 0 --world 2 --rendezvous 192.168.50.29:29800 \
     --rails 10.200.1.1:0,10.200.2.1:0,10.200.3.1:0 --op all

   # Rank 1 (M5 Ultra):
   superalloy lattice bench --rank 1 --world 2 --rendezvous 192.168.50.29:29800 \
     --rails 10.200.1.2:0,10.200.2.2:0,10.200.3.2:0 --op all
   ```
3. **Zero-config native TB5 RDMA benchmark (after Recovery `rdma_ctl enable` on both Macs):**
   ```bash
   # Verify raw verbs first (pick the IPv4-mapped GID index shown by `ibv_devinfo -v`, e.g. -g 3):
   ibv_devices
   ibv_uc_pingpong -d rdma_en1 -g 3

   # Zero-config auto-discovery (automatically selects RDMA, skips unconnected Mac Studio ports,
   # pairs cables canonically by /30 subnet, and tiers 1 -> 3 -> 6 UC QPs by message size):
   # Rank 0 (M5 Pro):
   superalloy lattice bench --rank 0 --world 2 --rendezvous 192.168.50.29:29800 --op all
   # Rank 1 (M5 Ultra):
   superalloy lattice bench --rank 1 --world 2 --rendezvous 192.168.50.29:29800 --op all
   ```

---

## 5. Measured Live Hardware Baselines (M5 Pro <-> M5 Ultra, 3x 80 Gb/s TB5 Cables)

| Transport | Config | `4 KiB` BF16 AllReduce | `16 KiB` BF16 AllReduce | `64 KiB` BF16 AllReduce | `16 MiB` BF16 AllReduce (unidir / full-duplex) | `16 MiB` AllGather (unidir / full-duplex) |
|---|---|---|---|---|---|---|
| **TCP over TB5** (`MTU 16384`) | 3 cables x 4 streams (12 ch, zero Recovery) | `37.6 us` | `38.6 us` | `51.8 us` | `86.6 Gb/s` / `173.2 Gb/s` | `92.2 Gb/s` / `184.4 Gb/s` |
| **Native TB5 UC RDMA** (`IBV_MTU_1024`) | 1 cable (1 QP, HW `bfcvtn`) | `9.5 us` | `24.2 us` | `21.7 us` | `73.4 Gb/s` / `146.7 Gb/s` | `71.4 Gb/s` / `142.7 Gb/s` |
| **Native TB5 UC RDMA** (`IBV_MTU_1024`) | 3 cables x 2 QPs (6 QPs, tiered 1/3/6, HW `bfcvtn`) | **`~7.3 us`** (`0.89 ms`/122x) | **`~6.3 us`** (`0.77 ms`/122x) | **`~14.2 us`** (`1.73 ms`/122x) | **`193.7 Gb/s` / `387.4 Gb/s`** | **`205.6 Gb/s` / `411.2 Gb/s`** |
| **Zero-Copy Registered TB5 RDMA** (`--zero-copy`, batched WRs) | 3 cables (`RegisteredUcBuffer`, `512 KiB` WQE, `UC_ZC_PIPELINE_DEPTH=8`, HW `bfcvtn`) | **`7.0–10.0 us`** (`3.7 us` AllGather, `3.9 us` AllToAll, `2.8–3.7 us` Broadcast) | **`10.6 us`** (`4.7 us` AllToAll, `3.2 us` Broadcast) | **`17.2 us`** (`6.5 us` AllToAll, `6.1 us` Broadcast) | **`200.5–209.8 Gb/s` / `401.0–419.6 Gb/s`** | **`218.6–218.9 Gb/s` / `437.3–437.7 Gb/s`** AllGather, **`216.7 Gb/s` / `433.5 Gb/s`** AllToAll, **`223.7 Gb/s`** Broadcast (93.2% wire) |
| **Direct Metal 4 GPU ↔ TB5 RDMA DMA** (`--metal`, persistent `MTLStorageModeShared`) | 3 cables (`ibv_reg_mr` on Metal UMA buffers, GPU `MTLSharedEvent` verified) | **`7.4 us`** (`p99 8.5 us`; `3.6 us` AllGather, `3.4 us` AllToAll, `3.9 us` RS, `2.9 us` Bcast) | **`7.5 us`** (`3.8 us` AllToAll) | **`13.3 us`** (`6.3 us` AllToAll) | **`203.9 Gb/s` / `407.9 Gb/s`** (`193.5 Gb/s` @ 4 MiB) | **`217.8 Gb/s` / `435.7 Gb/s`** AllGather, **`213.8 Gb/s` / `427.5 Gb/s`** AllToAll, **`199.5 Gb/s` / `399.0 Gb/s`** RS, **`223.7 Gb/s`** Bcast |

*(For reference, a single 200 Gb/s ConnectX-7 link on DGX Spark caps at 200 Gb/s raw unidirectional line rate.)*
