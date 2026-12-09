//! Native SexOS (`target_os = "hermit"`) GPU Bridge.
//!
//! Probes SexOS's GPU service (`/dev/sexgpu` / `sexgpu-nv` / `sex-gpu-amd-accel` / `sex-gpu-intel`)
//! and encodes GPU compute/blit command packets without pulling `wgpu` into the ≤ 32 MiB SexOS
//! PIE binary. Automatically falls back to the `rayon` CPU compositor in headless QEMU runs.

#![forbid(unsafe_code)]

use crate::{GpuBackendKind, GpuInfo};

/// SexOS GPU command packet magic (`"SXGP"`).
pub const SEXGPU_PACKET_MAGIC: [u8; 4] = *b"SXGP";

pub fn probe_sexos_gpu() -> GpuInfo {
    // Check SexOS GPU device nodes exposed by servers/sexgpu-nv, sex-gpu-amd-accel, sex-gpu-intel.
    if std::path::Path::new("/dev/sexgpu-nv").exists() {
        return GpuInfo {
            available: true,
            name: "SexOS NVIDIA Compute GPU (sexgpu-nv)".into(),
            backend: GpuBackendKind::SexOsNvidia,
            driver: "sex-gpu-nv".into(),
            driver_info: "QMD/Compute Ring".into(),
            max_texture_dim: 16384,
        };
    }
    if std::path::Path::new("/dev/sexgpu-amd").exists() {
        return GpuInfo {
            available: true,
            name: "SexOS AMD Accel GPU (sex-gpu-amd-accel)".into(),
            backend: GpuBackendKind::SexOsAmd,
            driver: "sex-gpu-amd-accel".into(),
            driver_info: "PM4/Compute Ring".into(),
            max_texture_dim: 16384,
        };
    }
    if std::path::Path::new("/dev/sexgpu-intel").exists() {
        return GpuInfo {
            available: true,
            name: "SexOS Intel GPU (sex-gpu-intel)".into(),
            backend: GpuBackendKind::SexOsIntel,
            driver: "sex-gpu-intel".into(),
            driver_info: "Render/Blit Ring".into(),
            max_texture_dim: 16384,
        };
    }
    GpuInfo::cpu_fallback()
}
