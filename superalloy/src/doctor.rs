//! Hardware & OS readiness diagnostics (`superalloy doctor`) powered by `flux` + `quench`.

use serde::Serialize;
use superalloy_flux::{process_rss_bytes, verify_arm64_page_size, HostInfo};
use superalloy_quench::{Device, DeviceInfo};

use crate::error::SuperalloyError;

/// Minimum supported macOS version `(major, minor)` for Metal 4 / MSL 4.1.
pub const MIN_MACOS_VERSION: (u32, u32) = (27, 2);

/// Parse a dotted macOS product version (e.g. `"27.2.1"`) into `(major, minor)`.
pub fn parse_macos_version(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    Some((major, minor))
}

/// Complete Apple Silicon + Metal 4 readiness report.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub ready: bool,
    pub host: HostInfo,
    pub macos_27_2_verified: bool,
    pub page_size_16k_verified: bool,
    pub process_rss_bytes: u64,
    pub device_ordinal: u32,
    pub metal_device: DeviceInfo,
    pub notes: Vec<String>,
}

/// Probe macOS host OS primitives (`flux`) and Metal 4 GPU capabilities (`quench`).
pub fn run_doctor(device_ordinal: u32) -> Result<DoctorReport, SuperalloyError> {
    let page_size_16k_verified = verify_arm64_page_size().is_ok();
    let host = HostInfo::probe()?;
    let macos_27_2_verified = parse_macos_version(&host.macos_product_version)
        .map(|v| v >= MIN_MACOS_VERSION)
        .unwrap_or(false);
    let rss = process_rss_bytes()?;
    let device = Device::open(device_ordinal)?;
    let metal_device = device.info()?;

    let mut notes = Vec::new();
    if macos_27_2_verified {
        notes.push(format!(
            "OK: macOS {} (>= {}.{})",
            host.macos_product_version, MIN_MACOS_VERSION.0, MIN_MACOS_VERSION.1
        ));
    } else {
        notes.push(format!(
            "FAIL: macOS {} detected; superalloy requires macOS {}.{} or newer",
            host.macos_product_version, MIN_MACOS_VERSION.0, MIN_MACOS_VERSION.1
        ));
    }
    if !metal_device.supports_metal4 {
        notes.push("FAIL: GPU does not support MTLGPUFamilyMetal4".to_string());
    }
    if metal_device.supports_apple10_nax {
        notes.push("OK: MTLGPUFamilyApple10 (M5+ NAX neural accelerators) detected".to_string());
    } else {
        notes.push("INFO: Apple10 NAX not detected; pre-M5 Metal 4 fallback path".to_string());
    }
    if !page_size_16k_verified {
        notes.push("FAIL: system page size is not 16 KiB (arm64 vm_page_size)".to_string());
    }

    let ready = macos_27_2_verified && page_size_16k_verified && metal_device.supports_metal4;
    Ok(DoctorReport {
        ready,
        host,
        macos_27_2_verified,
        page_size_16k_verified,
        process_rss_bytes: rss,
        device_ordinal,
        metal_device,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_macos_versions_for_minimum_check() {
        assert_eq!(parse_macos_version("27.2.1"), Some((27, 2)));
        assert_eq!(parse_macos_version("27.2"), Some((27, 2)));
        assert_eq!(parse_macos_version("27"), Some((27, 0)));
        assert!(parse_macos_version("27.2.1").unwrap() >= MIN_MACOS_VERSION);
        assert!(parse_macos_version("27.1.9").unwrap() < MIN_MACOS_VERSION);
        assert!(parse_macos_version("26.5").unwrap() < MIN_MACOS_VERSION);
        assert_eq!(parse_macos_version("unknown"), None);
    }
}
