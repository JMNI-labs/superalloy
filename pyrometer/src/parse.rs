//! Probe scripts and parsers shared by local and remote macOS nodes.

use std::collections::HashMap;

use crate::config::AUTO_METRICS_URL;
use crate::sample::{
    CpuSample, DiskCounters, GpuProcess, GpuSample, NetIface, Sample, ServeSample, UmaMemory,
};

/// Prefix used to delimit probe sections in raw output.
pub const MACOS_PROBE_DELIM_PREFIX: &str = "===PYRO:";

fn push_probe_section(script: &mut String, section: &str) {
    script.push_str("echo \"");
    script.push_str(MACOS_PROBE_DELIM_PREFIX);
    script.push_str(section);
    script.push_str("===\"\n");
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// Builds the POSIX `sh` auto-discovery snippet that probes `initial_ports`
/// (and optionally listening `superalloy` TCP ports via `pgrep`/`lsof`, echoing
/// the local-discovery precedent in `clink/src/discovery/local.rs` while staying
/// self-contained for agentless SSH execution on remote macOS hosts).
fn build_auto_metrics_selection_script(initial_ports: &str, scan_lsof: bool) -> String {
    let mut script = format!("_pyro_ports={}\n", shell_quote(initial_ports));
    if scan_lsof {
        script.push_str(
            "if command -v lsof >/dev/null 2>&1; then\n\
               _pyro_pids=\"\"\n\
               if command -v pgrep >/dev/null 2>&1; then\n\
                 _pyro_pids=$(pgrep -x superalloy 2>/dev/null | paste -sd, -)\n\
               fi\n\
               if [ -n \"$_pyro_pids\" ]; then\n\
                 _pyro_extra=$(lsof -nP -a -iTCP -sTCP:LISTEN -p \"$_pyro_pids\" -Fn 2>/dev/null | sed -n 's/^n.*:\\([0-9][0-9]*\\)$/\\1/p' | sort -nu)\n\
               else\n\
                 _pyro_extra=$(lsof -nP -a -iTCP -sTCP:LISTEN -c superalloy -Fn 2>/dev/null | sed -n 's/^n.*:\\([0-9][0-9]*\\)$/\\1/p' | sort -nu)\n\
               fi\n\
               for _p in $_pyro_extra; do\n\
                 case \" $_pyro_ports \" in *\" $_p \"*) ;; *) _pyro_ports=\"$_pyro_ports $_p\" ;; esac\n\
               done\n\
             fi\n",
        );
    }
    script.push_str(
        "_pyro_best_port=\"\"\n\
         _pyro_best_body=\"\"\n\
         for _p in $_pyro_ports; do\n\
           _body=$(curl -sf --max-time 0.5 \"http://127.0.0.1:${_p}/metrics\" 2>/dev/null || true)\n\
           [ -n \"$_body\" ] || continue\n\
           if printf '%s\\n' \"$_body\" | grep -qE '^(superalloy_|vllm:)'; then\n\
             if [ -z \"$_pyro_best_port\" ]; then\n\
               _pyro_best_port=\"$_p\"\n\
               _pyro_best_body=\"$_body\"\n\
             fi\n\
             if printf '%s\\n' \"$_body\" | grep -qE '^(superalloy_(requests_active|active_requests|kv_pages_total) [1-9]|vllm:num_requests_running(\\{[^}]*\\})? [1-9])'; then\n\
               _pyro_best_port=\"$_p\"\n\
               _pyro_best_body=\"$_body\"\n\
               break\n\
             fi\n\
           fi\n\
         done\n",
    );
    push_probe_section(&mut script, "METRICS");
    script.push_str(
        "if [ -n \"$_pyro_best_body\" ]; then printf '%s\\n' \"$_pyro_best_body\"; fi\n",
    );
    push_probe_section(&mut script, "MODELS");
    script.push_str(
        "if [ -n \"$_pyro_best_port\" ]; then curl -sf --max-time 1.5 \"http://127.0.0.1:${_pyro_best_port}/v1/models\" 2>/dev/null || true; fi\nprintf '\\n'\n",
    );
    script
}

/// Builds the compound macOS probe script. The same script runs locally via `sh -c`
/// and remotely over SSH; sections are separated by `===PYRO:<NAME>===` markers.
pub fn build_macos_probe_script(metrics_url: Option<&str>) -> String {
    let mut script = String::new();

    push_probe_section(&mut script, "SYSCTL");
    script.push_str(
        "sysctl hw.model machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu \
         hw.perflevel1.physicalcpu hw.ncpu vm.loadavg vm.swapusage 2>/dev/null || true\n",
    );

    push_probe_section(&mut script, "IOREG");
    script.push_str("ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null || true\n");

    push_probe_section(&mut script, "DISK");
    script.push_str("ioreg -r -d 1 -w 0 -c IOBlockStorageDriver 2>/dev/null || true\n");

    push_probe_section(&mut script, "VMSTAT");
    script.push_str("vm_stat 2>/dev/null || true\n");

    push_probe_section(&mut script, "PMSET");
    script.push_str("pmset -g therm 2>/dev/null || true\n");

    push_probe_section(&mut script, "NETSTAT");
    script.push_str("netstat -ibn 2>/dev/null || true\n");

    push_probe_section(&mut script, "PS");
    script.push_str("ps -axo pid=,rss=,%cpu=,comm= 2>/dev/null || true\n");

    if let Some(url) = metrics_url {
        if url.eq_ignore_ascii_case(AUTO_METRICS_URL) {
            script.push_str(&build_auto_metrics_selection_script("8080 8000", true));
        } else {
            let base = url.trim_end_matches('/');
            let metrics_url = shell_quote(&format!("{base}/metrics"));
            let models_url = shell_quote(&format!("{base}/v1/models"));

            push_probe_section(&mut script, "METRICS");
            script.push_str(&format!(
                "curl -sf --max-time 1.5 {metrics_url} 2>/dev/null || true\nprintf '\\n'\n"
            ));

            push_probe_section(&mut script, "MODELS");
            script.push_str(&format!(
                "curl -sf --max-time 1.5 {models_url} 2>/dev/null || true\nprintf '\\n'\n"
            ));
        }
    }

    script
}

fn split_probe_sections(raw: &str) -> HashMap<String, String> {
    let mut sections: HashMap<String, String> = HashMap::new();
    let mut current: Option<String> = None;
    let mut buf = String::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(name) = trimmed
            .strip_prefix(MACOS_PROBE_DELIM_PREFIX)
            .and_then(|rest| rest.strip_suffix("==="))
        {
            if let Some(prev) = current.replace(name.trim().to_ascii_uppercase()) {
                sections.insert(prev, std::mem::take(&mut buf));
            }
            buf.clear();
            continue;
        }
        if current.is_some() {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    if let Some(prev) = current {
        sections.insert(prev, buf);
    }
    sections
}

#[derive(Debug, Default)]
struct SysctlProbe {
    hw_model: String,
    cpu_brand: String,
    memsize_bytes: u64,
    perf_cores: u32,
    eff_cores: u32,
    logical_cpus: u32,
    load_avg: (f64, f64, f64),
    swap_used_bytes: u64,
    swap_total_bytes: u64,
}

fn parse_sysctl_probe(text: &str) -> SysctlProbe {
    let mut info = SysctlProbe::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        match key {
            "hw.model" => info.hw_model = val.to_string(),
            "machdep.cpu.brand_string" => info.cpu_brand = val.to_string(),
            "hw.memsize" => {
                if let Ok(n) = val.parse::<u64>() {
                    info.memsize_bytes = n;
                }
            }
            "hw.perflevel0.physicalcpu" => {
                info.perf_cores = val.parse::<u32>().unwrap_or(0);
            }
            "hw.perflevel1.physicalcpu" => {
                info.eff_cores = val.parse::<u32>().unwrap_or(0);
            }
            "hw.ncpu" => {
                info.logical_cpus = val.parse::<u32>().unwrap_or(0);
            }
            "vm.loadavg" => {
                let cleaned = val.trim_matches(|c| c == '{' || c == '}' || c == ' ');
                let nums: Vec<f64> = cleaned
                    .split_whitespace()
                    .filter_map(|token| token.parse::<f64>().ok())
                    .collect();
                if nums.len() >= 3 {
                    info.load_avg = (nums[0], nums[1], nums[2]);
                }
            }
            "vm.swapusage" => {
                info.swap_total_bytes = parse_swap_field_bytes(val, "total =").unwrap_or(0);
                info.swap_used_bytes = parse_swap_field_bytes(val, "used =").unwrap_or(0);
            }
            _ => {}
        }
    }
    info
}

fn parse_swap_field_bytes(text: &str, needle: &str) -> Option<u64> {
    let pos = text.find(needle)?;
    let tail = text[pos + needle.len()..].trim_start();
    let token = tail.split_whitespace().next()?;
    let (num_str, mult) = if let Some(s) = token.strip_suffix('T') {
        (s, 1024.0 * 1024.0 * 1024.0 * 1024.0)
    } else if let Some(s) = token.strip_suffix('G') {
        (s, 1024.0 * 1024.0 * 1024.0)
    } else if let Some(s) = token.strip_suffix('M') {
        (s, 1024.0 * 1024.0)
    } else if let Some(s) = token.strip_suffix('K') {
        (s, 1024.0)
    } else {
        (token, 1.0)
    };
    let value = num_str.parse::<f64>().ok()?;
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    Some((value * mult).round() as u64)
}

fn extract_ioreg_u64(line: &str, needle: &str) -> Option<u64> {
    let pos = line.find(needle)?;
    let tail = line[pos + needle.len()..].trim_start();
    let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u64>().ok()
    }
}

#[derive(Debug, Default)]
struct IoregProbe {
    model: String,
    gpu_core_count: u32,
    device_util_pct: f64,
    renderer_util_pct: f64,
    tiler_util_pct: f64,
    in_use_bytes: u64,
    alloc_bytes: u64,
}

fn parse_ioreg_probe(text: &str) -> IoregProbe {
    let mut info = IoregProbe::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("\"gpu-core-count\" = ") {
            info.gpu_core_count = rest
                .trim()
                .trim_end_matches(',')
                .parse::<u32>()
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("\"model\" = ") {
            let model = rest.trim().trim_end_matches(',').trim().trim_matches('"');
            if !model.is_empty() {
                info.model = model.to_string();
            }
        }
        if line.contains("\"PerformanceStatistics\"") {
            if let Some(v) = extract_ioreg_u64(line, "\"Device Utilization %\"=") {
                info.device_util_pct = v as f64;
            }
            if let Some(v) = extract_ioreg_u64(line, "\"Renderer Utilization %\"=") {
                info.renderer_util_pct = v as f64;
            }
            if let Some(v) = extract_ioreg_u64(line, "\"Tiler Utilization %\"=") {
                info.tiler_util_pct = v as f64;
            }
            if let Some(v) = extract_ioreg_u64(line, "\"In use system memory\"=") {
                info.in_use_bytes = v;
            }
            if let Some(v) = extract_ioreg_u64(line, "\"Alloc system memory\"=") {
                info.alloc_bytes = v;
            }
        }
    }
    info
}

fn parse_disk_totals(text: &str) -> DiskCounters {
    let mut read_bytes: u64 = 0;
    let mut write_bytes: u64 = 0;
    for line in text.lines() {
        if let Some(v) = extract_ioreg_u64(line, "\"Bytes (Read)\"=") {
            read_bytes = read_bytes.saturating_add(v);
        }
        if let Some(v) = extract_ioreg_u64(line, "\"Bytes (Write)\"=") {
            write_bytes = write_bytes.saturating_add(v);
        }
    }
    DiskCounters {
        read_bytes,
        write_bytes,
    }
}

#[derive(Debug)]
struct VmStatProbe {
    page_size: u64,
    pages_free: u64,
    pages_active: u64,
    pages_inactive: u64,
    pages_speculative: u64,
    pages_wired: u64,
    pages_compressor: u64,
}

impl Default for VmStatProbe {
    fn default() -> Self {
        Self {
            page_size: 16384,
            pages_free: 0,
            pages_active: 0,
            pages_inactive: 0,
            pages_speculative: 0,
            pages_wired: 0,
            pages_compressor: 0,
        }
    }
}

fn parse_vm_stat_probe(text: &str) -> VmStatProbe {
    let mut info = VmStatProbe::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if let Some(pos) = line.find("page size of ") {
            let tail = &line[pos + "page size of ".len()..];
            let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(page_size) = digits.parse::<u64>()
                && page_size > 0
            {
                info.page_size = page_size;
            }
            continue;
        }
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        let count_str = val.trim().trim_end_matches('.');
        let Ok(count) = count_str.parse::<u64>() else {
            continue;
        };
        match key.trim() {
            "Pages free" => info.pages_free = count,
            "Pages active" => info.pages_active = count,
            "Pages inactive" => info.pages_inactive = count,
            "Pages speculative" => info.pages_speculative = count,
            "Pages wired down" => info.pages_wired = count,
            "Pages occupied by compressor" => info.pages_compressor = count,
            _ => {}
        }
    }
    info
}

#[derive(Debug, Default)]
struct ThermalProbe {
    throttled: bool,
    cpu_speed_limit_pct: Option<u32>,
}

fn parse_pmset_probe(text: &str) -> ThermalProbe {
    let mut status = ThermalProbe::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("Note: No ") {
            continue;
        }
        if let Some((_, rhs)) = line.split_once("CPU_Speed_Limit") {
            let digits: String = rhs
                .chars()
                .skip_while(|c| !c.is_ascii_digit())
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(pct) = digits.parse::<u32>() {
                status.cpu_speed_limit_pct = Some(pct);
                if pct < 100 {
                    status.throttled = true;
                }
            }
        }
        for key in ["Thermal_Warning", "Performance_Warning"] {
            if let Some((_, rhs)) = line.split_once(key) {
                let digits: String = rhs
                    .chars()
                    .skip_while(|c| !c.is_ascii_digit())
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if digits.parse::<u32>().is_ok_and(|v| v > 0) {
                    status.throttled = true;
                }
            }
        }
    }
    status
}

fn parse_netstat(text: &str) -> Vec<NetIface> {
    let mut out: Vec<NetIface> = Vec::new();
    for line in text.lines() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 10 {
            continue;
        }
        let (rx_idx, tx_idx) = if tokens.len() >= 11 { (6, 9) } else { (5, 8) };
        let (Ok(rx_bytes), Ok(tx_bytes)) = (
            tokens[rx_idx].parse::<u64>(),
            tokens[tx_idx].parse::<u64>(),
        ) else {
            continue;
        };
        let name = tokens[0].trim_end_matches('*');
        if name.is_empty() {
            continue;
        }
        if out.iter().any(|iface| iface.name == name) {
            continue;
        }
        out.push(NetIface {
            name: name.to_string(),
            rx_bytes,
            tx_bytes,
        });
    }
    out
}

fn parse_ps(text: &str) -> (Vec<GpuProcess>, f64) {
    let mut processes = Vec::new();
    let mut cpu_sum = 0.0f64;
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 4 {
            continue;
        }
        let Ok(pid) = fields[0].parse::<u32>() else {
            continue;
        };
        let Ok(rss_kb) = fields[1].parse::<u64>() else {
            continue;
        };
        let cpu_pct = fields[2].parse::<f64>().unwrap_or(0.0);
        let name = fields[3..].join(" ");
        if name.is_empty() {
            continue;
        }
        if cpu_pct.is_finite() && cpu_pct > 0.0 {
            cpu_sum += cpu_pct;
        }
        processes.push(GpuProcess {
            pid,
            name,
            rss_bytes: rss_kb.saturating_mul(1024),
            cpu_pct,
        });
    }
    (processes, cpu_sum)
}

/// Parses the output of [`build_macos_probe_script`] into a complete [`Sample`].
pub fn parse_macos_probe_output(raw: &str, timestamp_unix: u64, monotonic_ms: u64) -> Sample {
    let sections = split_probe_sections(raw);
    let get = |name: &str| sections.get(name).map(String::as_str).unwrap_or("");

    let sysctl = parse_sysctl_probe(get("SYSCTL"));
    let ioreg = parse_ioreg_probe(get("IOREG"));
    let disk = parse_disk_totals(get("DISK"));
    let vm = parse_vm_stat_probe(get("VMSTAT"));
    let thermal = parse_pmset_probe(get("PMSET"));
    let net = parse_netstat(get("NETSTAT"));
    let (processes, cpu_sum) = parse_ps(get("PS"));

    let chip_name = if !ioreg.model.is_empty() {
        ioreg.model.clone()
    } else if !sysctl.cpu_brand.is_empty() {
        sysctl.cpu_brand.clone()
    } else {
        "Apple Silicon".to_string()
    };

    let logical_cpus = sysctl.logical_cpus;
    let aggregate_pct = if logical_cpus > 0 {
        let pct = cpu_sum / logical_cpus as f64;
        (pct.clamp(0.0, 100.0) * 100.0).round() / 100.0
    } else {
        0.0
    };

    let page = vm.page_size.max(1);
    let active_bytes = vm.pages_active.saturating_mul(page);
    let wired_bytes = vm.pages_wired.saturating_mul(page);
    let compressed_bytes = vm.pages_compressor.saturating_mul(page);
    let cached_bytes = vm
        .pages_inactive
        .saturating_add(vm.pages_speculative)
        .saturating_mul(page);
    let free_reclaimable = vm
        .pages_free
        .saturating_add(vm.pages_inactive)
        .saturating_add(vm.pages_speculative)
        .saturating_mul(page);
    let used_bytes = if sysctl.memsize_bytes > 0 {
        sysctl
            .memsize_bytes
            .saturating_sub(free_reclaimable.min(sysctl.memsize_bytes))
    } else {
        active_bytes
            .saturating_add(wired_bytes)
            .saturating_add(compressed_bytes)
    };

    let thermal_state = if thermal.throttled {
        "throttled".to_string()
    } else {
        "nominal".to_string()
    };

    let gpu = GpuSample {
        index: 0,
        name: chip_name.clone(),
        core_count: ioreg.gpu_core_count,
        util_pct: ioreg.device_util_pct,
        renderer_pct: ioreg.renderer_util_pct,
        tiler_pct: ioreg.tiler_util_pct,
        in_use_bytes: ioreg.in_use_bytes,
        alloc_bytes: ioreg.alloc_bytes,
        total_uma_bytes: sysctl.memsize_bytes,
        thermal_state,
        throttled: thermal.throttled,
        cpu_speed_limit_pct: thermal.cpu_speed_limit_pct,
    };

    let serve = sections
        .get("METRICS")
        .filter(|text| !text.trim().is_empty())
        .and_then(|metrics| {
            parse_prometheus_metrics(
                metrics,
                sections.get("MODELS").map(String::as_str),
            )
        });

    Sample {
        timestamp_unix,
        monotonic_ms,
        chip_name,
        hardware_model: sysctl.hw_model,
        cpu: CpuSample {
            aggregate_pct,
            load_avg: sysctl.load_avg,
            perf_cores: sysctl.perf_cores,
            eff_cores: sysctl.eff_cores,
            logical_cpus,
            per_core_pct: Vec::new(),
            user_ticks: 0,
            sys_ticks: 0,
            idle_ticks: 0,
            nice_ticks: 0,
        },
        memory: UmaMemory {
            total_bytes: sysctl.memsize_bytes,
            used_bytes,
            active_bytes,
            wired_bytes,
            compressed_bytes,
            cached_bytes,
            swap_used_bytes: sysctl.swap_used_bytes,
            swap_total_bytes: sysctl.swap_total_bytes,
        },
        gpus: vec![gpu],
        net,
        disk,
        processes,
        serve,
    }
}

fn split_metric_line(line: &str) -> Option<(&str, &str, f64)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let mut in_quotes = false;
    let mut escaped = false;
    let mut brace_depth = 0i32;
    let mut split_idx = None;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_quotes && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
            continue;
        }
        if !in_quotes {
            match ch {
                '{' => brace_depth += 1,
                '}' => brace_depth -= 1,
                _ => {}
            }
            if ch.is_whitespace() && brace_depth <= 0 {
                split_idx = Some(idx);
                break;
            }
        }
    }
    let idx = split_idx?;
    let metric = &line[..idx];
    let value_token = line[idx..].split_whitespace().next()?;
    let value = value_token.parse::<f64>().ok()?;
    if !value.is_finite() {
        return None;
    }
    let (name, labels) = match metric.split_once('{') {
        Some((name, labels)) => (name, labels.strip_suffix('}').unwrap_or(labels)),
        None => (metric, ""),
    };
    if name.is_empty() {
        return None;
    }
    Some((name, labels, value))
}

fn split_labels(labels: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in labels.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_quotes && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
            continue;
        }
        if ch == ',' && !in_quotes {
            parts.push(labels[start..idx].trim());
            start = idx + 1;
        }
    }
    let tail = labels[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn label_value<'a>(labels: &'a str, key: &str) -> Option<&'a str> {
    for pair in split_labels(labels) {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        if k.trim() != key {
            continue;
        }
        let v = v.trim();
        let unquoted = v
            .strip_prefix('"')
            .and_then(|rest| rest.strip_suffix('"'))
            .unwrap_or(v);
        return Some(unquoted);
    }
    None
}

fn parse_le(labels: &str) -> Option<f64> {
    let raw = label_value(labels, "le")?;
    if raw == "+Inf" || raw.eq_ignore_ascii_case("inf") {
        Some(f64::INFINITY)
    } else {
        raw.parse::<f64>().ok().filter(|v| v.is_finite())
    }
}

fn as_u64(value: f64) -> u64 {
    if value <= 0.0 {
        0
    } else if value >= u64::MAX as f64 {
        u64::MAX
    } else {
        value.round() as u64
    }
}

fn bucket_add(buckets: &mut Vec<(f64, u64)>, le: f64, count: u64) {
    if let Some(slot) = buckets.iter_mut().find(|(bound, _)| *bound == le) {
        slot.1 = slot.1.saturating_add(count);
    } else {
        buckets.push((le, count));
    }
}

fn sort_buckets(buckets: &mut [(f64, u64)]) {
    buckets.sort_by(|a, b| a.0.total_cmp(&b.0));
}

/// Extracts the first served model `id` from an OpenAI `/v1/models` payload.
pub fn parse_models_json(text: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(text.trim()).ok()?;
    let id = value
        .get("data")?
        .as_array()?
        .first()?
        .get("id")?
        .as_str()?
        .trim();
    if id.is_empty() {
        None
    } else {
        Some(id.to_string())
    }
}

const RECOGNIZED_SERVE_METRICS: &[&str] = &[
    "superalloy_active_requests",
    "superalloy_requests_active",
    "superalloy_requests_queued",
    "superalloy_requests_completed_total",
    "superalloy_requests_failed_total",
    "superalloy_prefill_tokens_total",
    "superalloy_tokens_prompt_total",
    "superalloy_decode_tokens_total",
    "superalloy_tokens_generated_total",
    "superalloy_kv_pages_used",
    "superalloy_kv_pages_total",
    "superalloy_kv_used_bytes",
    "superalloy_prefix_hits_total",
    "superalloy_prefix_misses_total",
    "superalloy_prefix_cache_reused_tokens_total",
    "superalloy_temper_restores_total",
    "superalloy_temper_spills_total",
    "superalloy_preemptions_total",
    "superalloy_speculative_steps_total",
    "superalloy_speculative_drafted_tokens_total",
    "superalloy_speculative_accepted_tokens_total",
    "superalloy_pipelined_frames_total",
    "superalloy_residency_allocated_bytes",
    "superalloy_executor_poisoned",
    "superalloy_time_to_first_token_seconds_bucket",
    "superalloy_time_per_output_token_seconds_bucket",
    "superalloy_lattice_world_size",
    "superalloy_lattice_rank",
    "superalloy_lattice_rails_active",
    "superalloy_lattice_qps_active",
    "superalloy_lattice_pinned_metal_regions",
    "superalloy_lattice_collectives_total",
    "superalloy_lattice_collective_bytes_total",
    "superalloy_lattice_collective_seconds_total",
    "superalloy_lattice_collective_max_seconds",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:request_success_total",
    "vllm:request_failure_total",
    "vllm:request_failures_total",
    "vllm:num_preemptions_total",
    "vllm:time_to_first_token_seconds_bucket",
    "vllm:inter_token_latency_seconds_bucket",
    "vllm:time_per_output_token_seconds_bucket",
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
];

/// Parses `superalloy_*` Prometheus metrics (with `vllm:*` fallback) plus an
/// optional `/v1/models` payload into a [`ServeSample`].
pub fn parse_prometheus_metrics(text: &str, models_json: Option<&str>) -> Option<ServeSample> {
    let mut saw_superalloy = false;
    let mut saw_vllm = false;
    let mut recognized = false;
    let mut model_label: Option<String> = None;

    let mut active_requests: u64 = 0;
    let mut queued_requests: u64 = 0;
    let mut completed_requests_total: u64 = 0;
    let mut failed_requests_total: u64 = 0;
    let mut preemptions_total: u64 = 0;
    let mut prefill_tokens_total: u64 = 0;
    let mut decode_tokens_total: u64 = 0;
    let mut prompt_tokens_fallback: u64 = 0;
    let mut generated_tokens_fallback: u64 = 0;
    let mut saw_prefill = false;
    let mut saw_decode = false;
    let mut kv_pages_used: u64 = 0;
    let mut kv_pages_total: u64 = 0;
    let mut kv_used_bytes: u64 = 0;
    let mut kv_gauge_modern: Option<f64> = None;
    let mut kv_gauge_legacy: Option<f64> = None;
    let mut prefix_hits_total: u64 = 0;
    let mut prefix_misses_total: u64 = 0;
    let mut prefix_reused_tokens_total: u64 = 0;
    let mut prefix_queries_total: u64 = 0;
    let mut temper_restores_total: u64 = 0;
    let mut temper_spills_total: u64 = 0;
    let mut speculative_steps_total: u64 = 0;
    let mut speculative_drafted_total: u64 = 0;
    let mut speculative_accepted_total: u64 = 0;
    let mut pipelined_frames_total: u64 = 0;
    let mut residency_allocated_bytes: u64 = 0;
    let mut poisoned = false;
    let mut ttft_buckets: Vec<(f64, u64)> = Vec::new();
    let mut sa_tpot_buckets: Vec<(f64, u64)> = Vec::new();
    let mut vllm_itl_buckets: Vec<(f64, u64)> = Vec::new();
    let mut vllm_tpot_buckets: Vec<(f64, u64)> = Vec::new();
    let mut lattice_world_size: u32 = 0;
    let mut lattice_rank: u32 = 0;
    let mut lattice_rails_active: u32 = 0;
    let mut lattice_qps_active: u32 = 0;
    let mut lattice_pinned_metal_regions: u64 = 0;
    let mut lattice_collectives_total: u64 = 0;
    let mut lattice_collective_bytes_total: u64 = 0;
    let mut lattice_collective_seconds_total: f64 = 0.0;
    let mut lattice_collective_max_seconds: f64 = 0.0;

    for raw_line in text.lines() {
        let Some((name, labels, value)) = split_metric_line(raw_line) else {
            continue;
        };
        let is_superalloy = name.starts_with("superalloy_");
        let is_vllm = name.starts_with("vllm:");
        if !is_superalloy && !is_vllm {
            continue;
        }
        if is_superalloy {
            saw_superalloy = true;
        } else {
            saw_vllm = true;
        }
        if RECOGNIZED_SERVE_METRICS.contains(&name) {
            recognized = true;
        }
        if model_label.is_none() {
            if let Some(model) = label_value(labels, "model_name")
                .or_else(|| label_value(labels, "model"))
            {
                let model = model.trim();
                if !model.is_empty() && !model.starts_with('$') {
                    model_label = Some(model.to_string());
                }
            }
        }
        match name {
            "superalloy_active_requests" | "superalloy_requests_active" => {
                active_requests = as_u64(value);
            }
            "superalloy_requests_queued" => queued_requests = as_u64(value),
            "superalloy_requests_completed_total" => {
                completed_requests_total = as_u64(value);
            }
            "superalloy_requests_failed_total" => failed_requests_total = as_u64(value),
            "superalloy_prefill_tokens_total" => {
                prefill_tokens_total = as_u64(value);
                saw_prefill = true;
            }
            "superalloy_tokens_prompt_total" => prompt_tokens_fallback = as_u64(value),
            "superalloy_decode_tokens_total" => {
                decode_tokens_total = as_u64(value);
                saw_decode = true;
            }
            "superalloy_tokens_generated_total" => generated_tokens_fallback = as_u64(value),
            "superalloy_kv_pages_used" => kv_pages_used = as_u64(value),
            "superalloy_kv_pages_total" => kv_pages_total = as_u64(value),
            "superalloy_kv_used_bytes" => kv_used_bytes = as_u64(value),
            "superalloy_prefix_hits_total" => prefix_hits_total = as_u64(value),
            "superalloy_prefix_misses_total" => prefix_misses_total = as_u64(value),
            "superalloy_prefix_cache_reused_tokens_total" => {
                prefix_reused_tokens_total = as_u64(value);
            }
            "superalloy_temper_restores_total" => temper_restores_total = as_u64(value),
            "superalloy_temper_spills_total" => temper_spills_total = as_u64(value),
            "superalloy_preemptions_total" => preemptions_total = as_u64(value),
            "superalloy_speculative_steps_total" => speculative_steps_total = as_u64(value),
            "superalloy_speculative_drafted_tokens_total" => {
                speculative_drafted_total = as_u64(value);
            }
            "superalloy_speculative_accepted_tokens_total" => {
                speculative_accepted_total = as_u64(value);
            }
            "superalloy_pipelined_frames_total" => pipelined_frames_total = as_u64(value),
            "superalloy_residency_allocated_bytes" => {
                residency_allocated_bytes = as_u64(value);
            }
            "superalloy_executor_poisoned" => poisoned = value >= 0.5,
            "superalloy_time_to_first_token_seconds_bucket" => {
                if let Some(le) = parse_le(labels) {
                    bucket_add(&mut ttft_buckets, le, as_u64(value));
                }
            }
            "superalloy_time_per_output_token_seconds_bucket" => {
                if let Some(le) = parse_le(labels) {
                    bucket_add(&mut sa_tpot_buckets, le, as_u64(value));
                }
            }
            "superalloy_lattice_world_size" => lattice_world_size = as_u64(value) as u32,
            "superalloy_lattice_rank" => lattice_rank = as_u64(value) as u32,
            "superalloy_lattice_rails_active" => lattice_rails_active = as_u64(value) as u32,
            "superalloy_lattice_qps_active" => lattice_qps_active = as_u64(value) as u32,
            "superalloy_lattice_pinned_metal_regions" => {
                lattice_pinned_metal_regions = as_u64(value);
            }
            "superalloy_lattice_collectives_total" => {
                lattice_collectives_total = as_u64(value);
            }
            "superalloy_lattice_collective_bytes_total" => {
                lattice_collective_bytes_total = as_u64(value);
            }
            "superalloy_lattice_collective_seconds_total" => {
                lattice_collective_seconds_total = value.max(0.0);
            }
            "superalloy_lattice_collective_max_seconds" => {
                lattice_collective_max_seconds = value.max(0.0);
            }
            "vllm:prompt_tokens_total" => {
                prefill_tokens_total = prefill_tokens_total.saturating_add(as_u64(value));
                saw_prefill = true;
            }
            "vllm:generation_tokens_total" => {
                decode_tokens_total = decode_tokens_total.saturating_add(as_u64(value));
                saw_decode = true;
            }
            "vllm:num_requests_running" => {
                active_requests = active_requests.saturating_add(as_u64(value));
            }
            "vllm:num_requests_waiting" => {
                queued_requests = queued_requests.saturating_add(as_u64(value));
            }
            "vllm:kv_cache_usage_perc" => {
                kv_gauge_modern = Some(kv_gauge_modern.map_or(value, |cur| cur.max(value)));
            }
            "vllm:gpu_cache_usage_perc" => {
                kv_gauge_legacy = Some(kv_gauge_legacy.map_or(value, |cur| cur.max(value)));
            }
            "vllm:prefix_cache_hits_total" => {
                prefix_hits_total = prefix_hits_total.saturating_add(as_u64(value));
            }
            "vllm:prefix_cache_queries_total" => {
                prefix_queries_total = prefix_queries_total.saturating_add(as_u64(value));
            }
            "vllm:request_success_total" => {
                completed_requests_total = completed_requests_total.saturating_add(as_u64(value));
            }
            "vllm:request_failure_total" | "vllm:request_failures_total" => {
                failed_requests_total = failed_requests_total.saturating_add(as_u64(value));
            }
            "vllm:num_preemptions_total" => {
                preemptions_total = preemptions_total.saturating_add(as_u64(value));
            }
            "vllm:time_to_first_token_seconds_bucket" => {
                if let Some(le) = parse_le(labels) {
                    bucket_add(&mut ttft_buckets, le, as_u64(value));
                }
            }
            "vllm:inter_token_latency_seconds_bucket" => {
                if let Some(le) = parse_le(labels) {
                    bucket_add(&mut vllm_itl_buckets, le, as_u64(value));
                }
            }
            "vllm:time_per_output_token_seconds_bucket" => {
                if let Some(le) = parse_le(labels) {
                    bucket_add(&mut vllm_tpot_buckets, le, as_u64(value));
                }
            }
            "vllm:spec_decode_num_drafts_total" => {
                speculative_steps_total = speculative_steps_total.saturating_add(as_u64(value));
            }
            "vllm:spec_decode_num_draft_tokens_total" => {
                speculative_drafted_total =
                    speculative_drafted_total.saturating_add(as_u64(value));
            }
            "vllm:spec_decode_num_accepted_tokens_total" => {
                speculative_accepted_total =
                    speculative_accepted_total.saturating_add(as_u64(value));
            }
            _ => {}
        }
    }

    if !saw_superalloy && !saw_vllm {
        return None;
    }
    if !recognized {
        return None;
    }
    if !saw_prefill {
        prefill_tokens_total = prompt_tokens_fallback;
    }
    if !saw_decode {
        decode_tokens_total = generated_tokens_fallback;
    }
    if !saw_superalloy && prefix_queries_total > 0 {
        prefix_misses_total = prefix_queries_total.saturating_sub(prefix_hits_total);
    }

    let mut tpot_buckets = if !sa_tpot_buckets.is_empty() {
        sa_tpot_buckets
    } else if !vllm_itl_buckets.is_empty() {
        vllm_itl_buckets
    } else {
        vllm_tpot_buckets
    };
    sort_buckets(&mut ttft_buckets);
    sort_buckets(&mut tpot_buckets);

    let kv_occupancy_pct = if kv_pages_total > 0 {
        Some(kv_pages_used as f64 / kv_pages_total as f64 * 100.0)
    } else {
        kv_gauge_modern.or(kv_gauge_legacy).map(|g| g * 100.0)
    };
    let model = models_json.and_then(parse_models_json).or(model_label);
    let stack = if saw_superalloy {
        "superalloy"
    } else {
        "vllm"
    };

    Some(ServeSample {
        stack: stack.to_string(),
        model,
        active_requests,
        queued_requests,
        completed_requests_total,
        failed_requests_total,
        preemptions_total,
        prefill_tokens_total,
        decode_tokens_total,
        kv_pages_used,
        kv_pages_total,
        kv_used_bytes,
        kv_occupancy_pct,
        prefix_hits_total,
        prefix_misses_total,
        prefix_reused_tokens_total,
        temper_restores_total,
        temper_spills_total,
        speculative_steps_total,
        speculative_drafted_total,
        speculative_accepted_total,
        pipelined_frames_total,
        residency_allocated_bytes,
        poisoned,
        ttft_buckets,
        tpot_buckets,
        lattice_world_size,
        lattice_rank,
        lattice_rails_active,
        lattice_qps_active,
        lattice_pinned_metal_regions,
        lattice_collectives_total,
        lattice_collective_bytes_total,
        lattice_collective_seconds_total,
        lattice_collective_max_seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "expected {b}, got {a}");
    }

    #[test]
    fn probe_script_has_expected_markers_and_commands() {
        assert_eq!(MACOS_PROBE_DELIM_PREFIX, "===PYRO:");
        let plain = build_macos_probe_script(None);
        for section in [
            "SYSCTL",
            "IOREG",
            "DISK",
            "VMSTAT",
            "PMSET",
            "NETSTAT",
            "PS",
        ] {
            assert!(
                plain.contains(&format!("{MACOS_PROBE_DELIM_PREFIX}{section}===")),
                "missing section {section}"
            );
        }
        assert!(!plain.contains("curl"));
        assert!(!plain.contains("METRICS"));
        assert!(plain.contains("sysctl hw.model"));
        assert!(plain.contains("ioreg -r -d 1 -w 0 -c IOAccelerator"));
        assert!(plain.contains("vm_stat"));
        assert!(plain.contains("pmset -g therm"));
        assert!(plain.contains("netstat -ibn"));
        assert!(plain.contains("ps -axo pid=,rss=,%cpu=,comm="));

        let with_metrics = build_macos_probe_script(Some("http://127.0.0.1:8080/"));
        assert!(with_metrics.contains("===PYRO:METRICS==="));
        assert!(with_metrics.contains("===PYRO:MODELS==="));
        assert!(with_metrics.contains("curl -sf --max-time 1.5 'http://127.0.0.1:8080/metrics'"));
        assert!(with_metrics.contains("curl -sf --max-time 1.5 'http://127.0.0.1:8080/v1/models'"));
        assert!(!with_metrics.contains("8080//metrics"));

        let auto = build_macos_probe_script(Some(AUTO_METRICS_URL));
        assert!(auto.contains("===PYRO:METRICS==="));
        assert!(auto.contains("===PYRO:MODELS==="));
        assert!(auto.contains("_pyro_ports='8080 8000'"));
        assert!(auto.contains("lsof -nP -a -iTCP -sTCP:LISTEN"));
        assert!(auto.contains("http://127.0.0.1:${_p}/metrics"));
        assert!(auto.contains("http://127.0.0.1:${_pyro_best_port}/v1/models"));
        let syntax = std::process::Command::new("sh")
            .arg("-n")
            .arg("-c")
            .arg(&auto)
            .status()
            .expect("spawn sh -n");
        assert!(syntax.success(), "auto-discovery probe script must be valid sh");
    }

    fn spawn_mock_metrics_server(
        metrics_body: &'static str,
        models_body: &'static str,
        max_requests: usize,
    ) -> (u16, std::thread::JoinHandle<()>) {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for _ in 0..max_requests {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 1024];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = if req.starts_with("GET /v1/models") {
                    models_body
                } else {
                    metrics_body
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });
        (port, handle)
    }

    #[test]
    fn auto_discovery_prefers_active_llm_over_idle_vllm_and_diffusion() {
        // Case 1: Idle vllm on first port must NOT preempt active superalloy LLM on second port.
        let (vllm_port, h1) = spawn_mock_metrics_server(
            "vllm:num_requests_running{model_name=\"idle-vllm\"} 0\nvllm:prompt_tokens_total 0\n",
            r#"{"data":[{"id":"idle-vllm"}]}"#,
            1,
        );
        let (sa_port, h2) = spawn_mock_metrics_server(
            "superalloy_requests_active 1\nsuperalloy_kv_pages_total 256\nsuperalloy_decode_tokens_total 42\n",
            r#"{"data":[{"id":"active-llm"}]}"#,
            2,
        );
        let script = build_auto_metrics_selection_script(&format!("{vllm_port} {sa_port}"), false);
        let out = std::process::Command::new("sh")
            .arg("-c")
            .arg(&script)
            .output()
            .expect("run auto-discovery script");
        assert!(out.status.success());
        let sample = parse_macos_probe_output(&String::from_utf8_lossy(&out.stdout), 1, 1);
        let serve = sample.serve.expect("selected active superalloy");
        assert_eq!(serve.stack, "superalloy");
        assert_eq!(serve.model.as_deref(), Some("active-llm"));
        assert_eq!(serve.decode_tokens_total, 42);
        let _ = h1.join();
        let _ = h2.join();

        // Case 2: Idle diffusion server (kv_pages_total=0, active=0) on first port yields to LLM (kv_pages_total>0) on second port.
        let (diff_port, h3) = spawn_mock_metrics_server(
            "superalloy_requests_active 0\nsuperalloy_kv_pages_total 0\n",
            r#"{"data":[{"id":"image-model"}]}"#,
            1,
        );
        let (llm_port, h4) = spawn_mock_metrics_server(
            "superalloy_requests_active 0\nsuperalloy_kv_pages_total 1024\n",
            r#"{"data":[{"id":"chat-model"}]}"#,
            2,
        );
        let script2 = build_auto_metrics_selection_script(&format!("{diff_port} {llm_port}"), false);
        let out2 = std::process::Command::new("sh")
            .arg("-c")
            .arg(&script2)
            .output()
            .expect("run diffusion-vs-llm script");
        assert!(out2.status.success());
        let sample2 = parse_macos_probe_output(&String::from_utf8_lossy(&out2.stdout), 2, 2);
        let serve2 = sample2.serve.expect("selected kv-backed llm");
        assert_eq!(serve2.model.as_deref(), Some("chat-model"));
        assert_eq!(serve2.kv_pages_total, 1024);
        let _ = h3.join();
        let _ = h4.join();
    }

    #[test]
    fn parses_full_macos_probe_output() {
        let raw = r#"===PYRO:SYSCTL===
hw.model: Mac16,7
machdep.cpu.brand_string: Apple M5 Pro
hw.memsize: 68719476736
hw.perflevel0.physicalcpu: 6
hw.perflevel1.physicalcpu: 12
hw.ncpu: 18
vm.loadavg: { 1.42 1.88 2.05 }
vm.swapusage: total = 2048.00M  used = 128.00M  free = 1920.00M  (encrypted)
===PYRO:IOREG===
+-o AGXAcceleratorG17X <class AGXAcceleratorG17X>
    {
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=2195914752,"Tiler Utilization %"=12,"Renderer Utilization %"=47,"Device Utilization %"=63,"In use system memory"=169246720}
      "model" = "Apple M5 Pro"
      "gpu-core-count" = 20
    }
===PYRO:DISK===
"Statistics" = {"Bytes (Read)"=4096,"Bytes (Write)"=8192}
===PYRO:VMSTAT===
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   1000.
Pages active:                                 2000.
Pages inactive:                               3000.
Pages speculative:                             500.
Pages wired down:                              400.
Pages occupied by compressor:                  200.
Pages purgeable:                               100.
===PYRO:PMSET===
CPU_Scheduler_Limit = 100
CPU_Available_CPUs = 18
CPU_Speed_Limit = 72
===PYRO:NETSTAT===
Name       Mtu   Network       Address            Ipkts Ierrs     Ibytes    Opkts Oerrs     Obytes  Coll
lo0       16384 <Link#1>                       10     0       1000       10     0       2000     0
en0        1500 <Link#15>   aa:bb:cc:dd:ee:ff     20     0       3000       30     0       4000     0
en0        1500 192.168.1.5   192.168.1.10        20     -       3000       30     -       4000     -
===PYRO:PS===
    1  28896   0.9 /sbin/launchd
  339  86880   1.8 /usr/libexec/logd
===PYRO:METRICS===
superalloy_requests_active 2
superalloy_kv_pages_used 40
superalloy_kv_pages_total 100
superalloy_time_to_first_token_seconds_bucket{le="0.25"} 4
superalloy_time_to_first_token_seconds_bucket{le="+Inf"} 4
===PYRO:MODELS===
{"data":[{"id":"demo-model"}]}
"#;
        let sample = parse_macos_probe_output(raw, 1_700_000_000, 123_456);
        assert_eq!(sample.timestamp_unix, 1_700_000_000);
        assert_eq!(sample.monotonic_ms, 123_456);
        assert_eq!(sample.chip_name, "Apple M5 Pro");
        assert_eq!(sample.hardware_model, "Mac16,7");

        assert_eq!(sample.cpu.perf_cores, 6);
        assert_eq!(sample.cpu.eff_cores, 12);
        assert_eq!(sample.cpu.logical_cpus, 18);
        assert_eq!(sample.cpu.load_avg, (1.42, 1.88, 2.05));
        approx(sample.cpu.aggregate_pct, 0.15);
        assert!(sample.cpu.per_core_pct.is_empty());
        assert_eq!(sample.cpu.total_ticks(), 0);

        assert_eq!(sample.memory.total_bytes, 68_719_476_736);
        assert_eq!(sample.memory.active_bytes, 2000 * 16384);
        assert_eq!(sample.memory.wired_bytes, 400 * 16384);
        assert_eq!(sample.memory.compressed_bytes, 200 * 16384);
        assert_eq!(sample.memory.cached_bytes, (3000 + 500) * 16384);
        let reclaimable = (1000u64 + 3000 + 500) * 16384;
        assert_eq!(sample.memory.used_bytes, 68_719_476_736 - reclaimable);
        assert_eq!(sample.memory.swap_used_bytes, 128 * 1024 * 1024);
        assert_eq!(sample.memory.swap_total_bytes, 2048 * 1024 * 1024);
        approx(sample.memory.used_fraction(), (68_719_476_736u64 - reclaimable) as f64 / 68_719_476_736.0);

        assert_eq!(sample.gpus.len(), 1);
        let gpu = &sample.gpus[0];
        assert_eq!(gpu.index, 0);
        assert_eq!(gpu.name, "Apple M5 Pro");
        assert_eq!(gpu.core_count, 20);
        approx(gpu.util_pct, 63.0);
        approx(gpu.renderer_pct, 47.0);
        approx(gpu.tiler_pct, 12.0);
        assert_eq!(gpu.in_use_bytes, 169_246_720);
        assert_eq!(gpu.alloc_bytes, 2_195_914_752);
        assert_eq!(gpu.total_uma_bytes, 68_719_476_736);
        assert_eq!(gpu.thermal_state, "throttled");
        assert!(gpu.throttled);
        assert_eq!(gpu.cpu_speed_limit_pct, Some(72));

        assert_eq!(sample.net.len(), 2);
        assert_eq!(sample.net[0].name, "lo0");
        assert_eq!(sample.net[0].rx_bytes, 1000);
        assert_eq!(sample.net[0].tx_bytes, 2000);
        assert_eq!(sample.net[1].name, "en0");
        assert_eq!(sample.net[1].rx_bytes, 3000);
        assert_eq!(sample.net[1].tx_bytes, 4000);

        assert_eq!(sample.disk.read_bytes, 4096);
        assert_eq!(sample.disk.write_bytes, 8192);

        assert_eq!(sample.processes.len(), 2);
        assert_eq!(sample.processes[0].pid, 1);
        assert_eq!(sample.processes[0].name, "/sbin/launchd");
        assert_eq!(sample.processes[0].rss_bytes, 28896 * 1024);
        approx(sample.processes[0].cpu_pct, 0.9);
        assert_eq!(sample.processes[1].pid, 339);
        assert_eq!(sample.processes[1].name, "/usr/libexec/logd");

        let serve = sample.serve.expect("serve sample parsed");
        assert_eq!(serve.stack, "superalloy");
        assert_eq!(serve.model.as_deref(), Some("demo-model"));
        assert_eq!(serve.active_requests, 2);
        assert_eq!(serve.kv_pages_used, 40);
        assert_eq!(serve.kv_pages_total, 100);
        approx(serve.kv_occupancy_pct.unwrap(), 40.0);
        assert_eq!(serve.ttft_buckets, vec![(0.25, 4), (f64::INFINITY, 4)]);
    }

    #[test]
    fn parses_cool_macos_probe_without_serve() {
        let raw = r#"===PYRO:SYSCTL===
hw.model: Mac17,9
machdep.cpu.brand_string: Apple M5 Pro
hw.memsize: 68719476736
hw.perflevel0.physicalcpu: 6
hw.perflevel1.physicalcpu: 12
hw.ncpu: 18
vm.loadavg: { 0.50 0.60 0.70 }
===PYRO:IOREG===
"PerformanceStatistics" = {"Device Utilization %"=5,"Renderer Utilization %"=3,"Tiler Utilization %"=1,"In use system memory"=1024,"Alloc system memory"=2048}
"gpu-core-count" = 20
===PYRO:VMSTAT===
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 100.
Pages active: 200.
===PYRO:PMSET===
Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
===PYRO:NETSTAT===
Name Mtu Network Address Ipkts Ierrs Ibytes Opkts Oerrs Obytes Coll
gif0* 1280 <Link#2> 0 0 0 0 0 0 0
===PYRO:PS===
"#;
        let sample = parse_macos_probe_output(raw, 10, 20);
        assert_eq!(sample.chip_name, "Apple M5 Pro");
        assert_eq!(sample.gpus[0].thermal_state, "nominal");
        assert!(!sample.gpus[0].throttled);
        assert_eq!(sample.gpus[0].cpu_speed_limit_pct, None);
        assert_eq!(sample.net.len(), 1);
        assert_eq!(sample.net[0].name, "gif0");
        assert!(sample.processes.is_empty());
        approx(sample.cpu.aggregate_pct, 0.0);
        assert!(sample.serve.is_none());
    }

    #[test]
    fn parses_full_superalloy_prometheus_plus_models_json() {
        let metrics = r#"# HELP superalloy_constrained_max_inflight Maximum in-flight frames
superalloy_constrained_max_inflight 1
superalloy_max_inflight 2
superalloy_pipelined_frames_total 42
superalloy_kv_pages_used 128
superalloy_kv_pages_total 512
superalloy_kv_used_bytes 268435456
superalloy_prefix_hits_total 10
superalloy_prefix_misses_total 5
superalloy_prefix_cache_reused_tokens_total 2048
superalloy_temper_restores_total 3
superalloy_temper_spills_total 4
superalloy_preemptions_total 3
superalloy_executor_poisoned 0
superalloy_active_requests 2
superalloy_requests_active 2
superalloy_requests_queued 1
superalloy_requests_completed_total 100
superalloy_requests_failed_total 2
superalloy_tokens_prompt_total 5000
superalloy_tokens_generated_total 4000
superalloy_prefill_tokens_total 4800
superalloy_decode_tokens_total 3900
superalloy_speculative_steps_total 7
superalloy_speculative_drafted_tokens_total 21
superalloy_speculative_accepted_tokens_total 15
superalloy_residency_allocated_bytes 1073741824
# TYPE superalloy_time_to_first_token_seconds histogram
superalloy_time_to_first_token_seconds_bucket{le="0.1"} 3
superalloy_time_to_first_token_seconds_bucket{le="0.5"} 5
superalloy_time_to_first_token_seconds_bucket{le="+Inf"} 5
superalloy_time_to_first_token_seconds_sum 1.2
superalloy_time_to_first_token_seconds_count 5
superalloy_time_per_output_token_seconds_bucket{le="0.01"} 4
superalloy_time_per_output_token_seconds_bucket{le="0.05"} 7
superalloy_time_per_output_token_seconds_bucket{le="+Inf"} 7
"#;
        let models = r#"{"object":"list","data":[{"id":"superalloy-demo","object":"model"}]}"#;
        let serve = parse_prometheus_metrics(metrics, Some(models)).expect("serve metrics");
        assert_eq!(serve.stack, "superalloy");
        assert_eq!(serve.model.as_deref(), Some("superalloy-demo"));
        assert_eq!(serve.active_requests, 2);
        assert_eq!(serve.queued_requests, 1);
        assert_eq!(serve.completed_requests_total, 100);
        assert_eq!(serve.failed_requests_total, 2);
        assert_eq!(serve.preemptions_total, 3);
        assert_eq!(serve.prefill_tokens_total, 4800);
        assert_eq!(serve.decode_tokens_total, 3900);
        assert_eq!(serve.kv_pages_used, 128);
        assert_eq!(serve.kv_pages_total, 512);
        assert_eq!(serve.kv_used_bytes, 268_435_456);
        approx(serve.kv_occupancy_pct.unwrap(), 25.0);
        assert_eq!(serve.prefix_hits_total, 10);
        assert_eq!(serve.prefix_misses_total, 5);
        assert_eq!(serve.prefix_reused_tokens_total, 2048);
        approx(serve.prefix_hit_rate().unwrap(), 10.0 / 15.0);
        assert_eq!(serve.temper_restores_total, 3);
        assert_eq!(serve.temper_spills_total, 4);
        assert_eq!(serve.speculative_steps_total, 7);
        assert_eq!(serve.speculative_drafted_total, 21);
        assert_eq!(serve.speculative_accepted_total, 15);
        assert_eq!(serve.pipelined_frames_total, 42);
        assert_eq!(serve.residency_allocated_bytes, 1_073_741_824);
        assert!(!serve.poisoned);
        assert_eq!(
            serve.ttft_buckets,
            vec![(0.1, 3), (0.5, 5), (f64::INFINITY, 5)]
        );
        assert_eq!(
            serve.tpot_buckets,
            vec![(0.01, 4), (0.05, 7), (f64::INFINITY, 7)]
        );
    }

    #[test]
    fn superalloy_poisoned_and_token_fallbacks() {
        let metrics = "\
superalloy_executor_poisoned 1
superalloy_tokens_prompt_total 123
superalloy_tokens_generated_total 456
";
        let serve = parse_prometheus_metrics(metrics, None).unwrap();
        assert!(serve.poisoned);
        assert_eq!(serve.prefill_tokens_total, 123);
        assert_eq!(serve.decode_tokens_total, 456);
        assert_eq!(serve.model, None);
        assert_eq!(serve.kv_occupancy_pct, None);
    }

    #[test]
    fn parses_vllm_fallback_exposition() {
        let metrics = r#"# HELP vllm:num_requests_running Number of requests running
vllm:prompt_tokens_total{model_name="demo-llm"} 1000
vllm:generation_tokens_total{model_name="demo-llm"} 2000
vllm:num_requests_running{model_name="demo-llm"} 3
vllm:num_requests_waiting{model_name="demo-llm"} 2
vllm:gpu_cache_usage_perc{model_name="demo-llm"} 0.42
vllm:prefix_cache_hits_total{model_name="demo-llm"} 10
vllm:prefix_cache_queries_total{model_name="demo-llm"} 15
vllm:request_success_total{model_name="demo-llm",finished_reason="stop"} 40
vllm:request_success_total{model_name="demo-llm",finished_reason="length"} 5
vllm:num_preemptions_total{model_name="demo-llm"} 2
vllm:time_to_first_token_seconds_bucket{model_name="demo-llm",le="0.05"} 1
vllm:time_to_first_token_seconds_bucket{model_name="demo-llm",le="+Inf"} 1
vllm:time_per_output_token_seconds_bucket{model_name="demo-llm",le="0.02"} 3
vllm:time_per_output_token_seconds_bucket{model_name="demo-llm",le="+Inf"} 3
"#;
        let serve = parse_prometheus_metrics(metrics, None).expect("vllm metrics");
        assert_eq!(serve.stack, "vllm");
        assert_eq!(serve.model.as_deref(), Some("demo-llm"));
        assert_eq!(serve.active_requests, 3);
        assert_eq!(serve.queued_requests, 2);
        assert_eq!(serve.completed_requests_total, 45);
        assert_eq!(serve.failed_requests_total, 0);
        assert_eq!(serve.preemptions_total, 2);
        assert_eq!(serve.prefill_tokens_total, 1000);
        assert_eq!(serve.decode_tokens_total, 2000);
        assert_eq!(serve.kv_pages_used, 0);
        assert_eq!(serve.kv_pages_total, 0);
        approx(serve.kv_occupancy_pct.unwrap(), 42.0);
        assert_eq!(serve.prefix_hits_total, 10);
        assert_eq!(serve.prefix_misses_total, 5);
        assert_eq!(
            serve.ttft_buckets,
            vec![(0.05, 1), (f64::INFINITY, 1)]
        );
        assert_eq!(
            serve.tpot_buckets,
            vec![(0.02, 3), (f64::INFINITY, 3)]
        );
    }

    #[test]
    fn vllm_prefers_modern_kv_gauge_and_itl_buckets() {
        let metrics = r#"vllm:gpu_cache_usage_perc 0.10
vllm:kv_cache_usage_perc 0.55
vllm:time_per_output_token_seconds_bucket{le="0.5"} 1
vllm:time_per_output_token_seconds_bucket{le="+Inf"} 1
vllm:inter_token_latency_seconds_bucket{le="0.02"} 4
vllm:inter_token_latency_seconds_bucket{le="+Inf"} 4
"#;
        let serve = parse_prometheus_metrics(metrics, None).unwrap();
        assert_eq!(serve.stack, "vllm");
        approx(serve.kv_occupancy_pct.unwrap(), 55.0);
        assert_eq!(serve.tpot_buckets, vec![(0.02, 4), (f64::INFINITY, 4)]);
    }

    #[test]
    fn prometheus_non_matching_input_returns_none() {
        assert!(parse_prometheus_metrics("", None).is_none());
        assert!(parse_prometheus_metrics("# just comments\nother_metric 1\n", None).is_none());
        assert!(parse_prometheus_metrics("vllm:nothing_useful 1\n", None).is_none());
    }

    #[test]
    fn parses_models_json_payloads() {
        assert_eq!(
            parse_models_json(r#"{"data":[{"id":"first-model"},{"id":"second"}]}"#).as_deref(),
            Some("first-model")
        );
        assert_eq!(parse_models_json("not json"), None);
        assert_eq!(parse_models_json(r#"{"data":[]}"#), None);
        assert_eq!(parse_models_json(r#"{"data":[{"id":""}]}"#), None);
        assert_eq!(parse_models_json(r#"{"data":[{"object":"model"}]}"#), None);
    }

    #[test]
    fn sample_serde_round_trip() {
        let sample = parse_macos_probe_output(
            "===PYRO:SYSCTL===\nhw.model: Mac16,7\nmachdep.cpu.brand_string: Apple M5 Pro\nhw.memsize: 1024\nhw.ncpu: 8\n===PYRO:PMSET===\nCPU_Speed_Limit = 100\n",
            100,
            200,
        );
        let json = serde_json::to_string(&sample).unwrap();
        let back: Sample = serde_json::from_str(&json).unwrap();
        assert_eq!(sample, back);
    }

    #[test]
    fn parses_superalloy_lattice_rdma_metrics() {
        let metrics = "\
superalloy_requests_active 1
superalloy_lattice_world_size 2
superalloy_lattice_rank 0
superalloy_lattice_rails_active 3
superalloy_lattice_qps_active 6
superalloy_lattice_pinned_metal_regions 4
superalloy_lattice_collectives_total 1200
superalloy_lattice_collective_bytes_total 104857600
superalloy_lattice_collective_seconds_total 0.180000
superalloy_lattice_collective_max_seconds 0.000420
";
        let serve = parse_prometheus_metrics(metrics, None).expect("lattice metrics");
        assert_eq!(serve.stack, "superalloy");
        assert_eq!(serve.lattice_world_size, 2);
        assert_eq!(serve.lattice_rank, 0);
        assert_eq!(serve.lattice_rails_active, 3);
        assert_eq!(serve.lattice_qps_active, 6);
        assert_eq!(serve.lattice_pinned_metal_regions, 4);
        assert_eq!(serve.lattice_collectives_total, 1200);
        assert_eq!(serve.lattice_collective_bytes_total, 104_857_600);
        approx(serve.lattice_collective_seconds_total, 0.18);
        approx(serve.lattice_collective_max_seconds, 0.00042);
    }
}
