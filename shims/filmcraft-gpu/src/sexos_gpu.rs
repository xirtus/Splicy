//! Native SexOS (`target_os = "hermit"`) SASOS Media & GPU Bridge.
//!
//! Provides zero-copy Single-Address-Space (`GLOBAL_VAS`) media transport,
//! IOMMU DMA frame-ring lending (`SYS_DMA = 90`), binary compute dispatch
//! packets (`"SXGP"` v1) for SexOS ring-3 GPU servers (`sexgpu-nv` Ampere/Ada
//! QMD + GPFIFO, `sex-gpu-amd-accel` PM4, `sex-gpu-intel`), lock-free SPSC
//! `SexMediaRing` A/V chaining (Splicy <-> Moan <-> Cabaret) enforcing SexOS
//! UiIR sequence/epoch determinism, and deterministic real-time deadline pacing
//! (`SYS_SCHED = 104`) for 23.976–120 fps video and 48 kHz audio quanta.
//!
//! Pure Rust with `#![forbid(unsafe_code)]`; compiles and passes unit tests on
//! both `target_os = "hermit"` and desktop hosts without pulling `wgpu` into
//! the <= 32 MiB SexOS PIE binary.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::{AnalogStandard, CompositeSignalParams, GpuBackendKind, GpuInfo, GpuOp};

// ---------------------------------------------------------------------------
// 1. SexOS Kernel ABI Constants (pinned to crates/sex-pdx/src/{dma_lend,sched}.rs)
// ---------------------------------------------------------------------------

/// Page size used by SexOS `GLOBAL_VAS`, PKU, and IOMMU DMA loans (4 KiB).
pub const SEXOS_PAGE_SIZE: u64 = 4096;

/// Maximum capability slots per protection domain (`ARCHITECTURE.md` §3).
pub const SEXOS_MAX_CAP_SLOTS: u16 = 1024;

/// `crates/sex-pdx/src/dma_lend.rs` — IOMMU DMA lending syscall number.
pub const SYS_DMA: u64 = 90;
pub const DMA_OP_INFO: u64 = 0;
pub const DMA_OP_LEND: u64 = 1;
pub const DMA_OP_RETURN: u64 = 2;
pub const DMA_OP_LEND_CLIENT: u64 = 3;
pub const DMA_OP_RETURN_CLIENT: u64 = 4;
pub const DMA_OP_OFFER: u64 = 5;

/// IOMMU device access flags (`dma_lend.rs`).
pub const DMA_DEVICE_READ: u64 = 1;
pub const DMA_DEVICE_WRITE: u64 = 2;

/// IOMMU DMA error codes (`dma_lend.rs`).
pub const DMA_ERR_DENIED: u64 = u64::MAX;
pub const DMA_ERR_NO_IOMMU: u64 = u64::MAX - 1;
pub const DMA_ERR_EXHAUSTED: u64 = u64::MAX - 2;
pub const DMA_ERR_UNCERTAIN: u64 = u64::MAX - 3;

/// Maximum simultaneous IOMMU loans per driver service (`dma_lend.rs`).
pub const DMA_MAX_LOANS: usize = 64;

/// Per-service IOMMU device-address window in bytes (128 MiB, `dma_lend.rs`).
pub const DMA_WINDOW_BYTES: u64 = 128 * 1024 * 1024;

/// `crates/sex-pdx/src/sched.rs` — deadline scheduling syscall number.
pub const SYS_SCHED: u64 = 104;
pub const SCHED_OP_DEADLINE: u64 = 1;
pub const SCHED_OP_PRIORITY_HINT: u64 = 2;

/// Kernel deadline period clamp bounds (`sched.rs`: 500 us ..= 100 ms).
pub const SCHED_MIN_PERIOD_US: u64 = 500;
pub const SCHED_MAX_PERIOD_US: u64 = 100_000;

/// Kernel deadline admission window (`sched.rs`: 50% of each core per 10 ms).
pub const SCHED_DEADLINE_WINDOW_US: u64 = 10_000;
pub const SCHED_DEADLINE_MAX_BUDGET_US: u64 = 5_000;

/// SexOS GPU command packet magic (`"SXGP"`) and protocol version.
pub const SEXGPU_PACKET_MAGIC: [u8; 4] = *b"SXGP";
pub const SEXGPU_PACKET_VERSION: u16 = 1;
/// Fixed wire size of a `SexGpuComputePacket` in bytes (96 B, 8-byte aligned).
pub const SEXGPU_PACKET_BYTES: usize = 96;

// ---------------------------------------------------------------------------
// 2. SexOS GPU Probe
// ---------------------------------------------------------------------------

pub fn probe_sexos_gpu() -> GpuInfo {
    // Check SexOS GPU device nodes exposed by servers/sexgpu-nv, sex-gpu-amd-accel, sex-gpu-intel.
    if std::path::Path::new("/dev/sexgpu-nv").exists() {
        return GpuInfo {
            available: true,
            name: "SexOS NVIDIA Compute GPU (sexgpu-nv)".into(),
            backend: GpuBackendKind::SexOsNvidia,
            driver: "sex-gpu-nv".into(),
            driver_info: "QMD 0xC7C0 / GPFIFO 0xC56F".into(),
            max_texture_dim: 16384,
        };
    }
    if std::path::Path::new("/dev/sexgpu-amd").exists() {
        return GpuInfo {
            available: true,
            name: "SexOS AMD Accel GPU (sex-gpu-amd-accel)".into(),
            backend: GpuBackendKind::SexOsAmd,
            driver: "sex-gpu-amd-accel".into(),
            driver_info: "PM4 / Compute Ring".into(),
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

// ---------------------------------------------------------------------------
// 3. SexDmaFrameRing — Zero-Copy IOMMU DMA Frame Ring (SYS_DMA = 90)
// ---------------------------------------------------------------------------

/// Pixel layout used to size page-aligned IOMMU DMA frame slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FramePixelFormat {
    /// 8-bit 4:2:0 planar (12 bits/px = 1.5 bytes/px).
    Yuv420p8,
    /// 10-bit 4:2:0 P010 (24 bits/px = 3 bytes/px).
    Yuv420p10,
    /// 8-bit RGBA (4 bytes/px).
    Rgba8,
    /// 16-bit half-float linear RGBA (8 bytes/px).
    Rgba16F,
    /// 32-bit float linear RGBA (16 bytes/px).
    Rgba32F,
}

impl FramePixelFormat {
    /// Exact unaligned byte size for a frame of `width x height`.
    pub const fn frame_bytes(self, width: u32, height: u32) -> u64 {
        let pixels = (width as u64).saturating_mul(height as u64);
        match self {
            Self::Yuv420p8 => pixels.saturating_mul(3) / 2,
            Self::Yuv420p10 => pixels.saturating_mul(3),
            Self::Rgba8 => pixels.saturating_mul(4),
            Self::Rgba16F => pixels.saturating_mul(8),
            Self::Rgba32F => pixels.saturating_mul(16),
        }
    }

    /// Frame byte size rounded up to a 4 KiB SexOS page boundary.
    pub const fn page_aligned_frame_bytes(self, width: u32, height: u32) -> u64 {
        align_up_page(self.frame_bytes(width, height))
    }
}

/// Round `bytes` up to the nearest 4 KiB SexOS page boundary.
pub const fn align_up_page(bytes: u64) -> u64 {
    let mask = SEXOS_PAGE_SIZE - 1;
    (bytes.saturating_add(mask)) & !mask
}

/// Returns `true` when `addr` is non-zero and 4 KiB page-aligned.
pub const fn is_page_aligned(addr: u64) -> bool {
    addr != 0 && (addr & (SEXOS_PAGE_SIZE - 1)) == 0
}

/// Lifecycle state of a single IOMMU DMA loan slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DmaLoanState {
    /// Slot is free and owned solely by the host domain.
    Free,
    /// Host called `OP_OFFER` (`SYS_DMA = 90`) on its heap VA; waiting for Files/driver `OP_LEND_CLIENT`.
    Offered,
    /// Actively mapped in the device's IOMMU domain via `OP_LEND` or `OP_LEND_CLIENT`.
    Lent,
    /// `OP_RETURN` returned `UNCERTAIN`: IOMMU flush was not confirmed; device address is quarantined permanently.
    QuarantinedUncertain,
}

/// Descriptor for one page-aligned zero-copy frame slot in `SexDmaFrameRing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaLoanSlot {
    pub slot_index: usize,
    /// 4 KiB-aligned `GLOBAL_VAS` virtual address in the producer/client domain.
    pub host_va: u64,
    /// Device IOVA returned by `OP_LEND` / `OP_LEND_CLIENT` (0 when not lent).
    pub device_address: u64,
    /// Page-aligned byte length of the frame buffer.
    pub bytes: u64,
    /// Number of 4 KiB pages covered by this loan.
    pub pages: u64,
    /// `DMA_DEVICE_READ` and/or `DMA_DEVICE_WRITE`.
    pub access_flags: u64,
    pub state: DmaLoanState,
}

/// Errors produced by `SexDmaFrameRing` validation and loan transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaRingError {
    ZeroDimensions,
    UnalignedAddress,
    FrameExceedsWindow,
    InvalidSlotIndex,
    InvalidStateTransition,
    WindowExhausted,
    LoanTableFull,
    ZeroAccessFlags,
}

/// Page-aligned zero-copy IOMMU DMA frame ring matching `crates/sex-pdx/src/dma_lend.rs`.
///
/// Tracks frame slots carved out of a contiguous `GLOBAL_VAS` backing allocation
/// and enforces both the 128 MiB per-service IOMMU window (`DMA_WINDOW_BYTES`)
/// and the 64-loan table ceiling (`DMA_MAX_LOANS`).
#[derive(Clone, Debug)]
pub struct SexDmaFrameRing {
    pub width: u32,
    pub height: u32,
    pub format: FramePixelFormat,
    pub region_cap_slot: u16,
    pub base_va: u64,
    pub slot_stride_bytes: u64,
    slots: Vec<DmaLoanSlot>,
    lent_bytes: u64,
    active_loans: usize,
    quarantined_loans: usize,
}

impl SexDmaFrameRing {
    /// Compute the maximum number of page-aligned frame slots that fit inside
    /// SexOS's 128 MiB IOMMU loan window (`DMA_WINDOW_BYTES`) and `DMA_MAX_LOANS` (64).
    pub const fn optimal_slot_count(width: u32, height: u32, format: FramePixelFormat) -> usize {
        if width == 0 || height == 0 {
            return 0;
        }
        let stride = format.page_aligned_frame_bytes(width, height);
        if stride == 0 || stride > DMA_WINDOW_BYTES {
            return 0;
        }
        let by_window = (DMA_WINDOW_BYTES / stride) as usize;
        if by_window > DMA_MAX_LOANS {
            DMA_MAX_LOANS
        } else {
            by_window
        }
    }

    /// Construct a new DMA frame ring rooted at a page-aligned `GLOBAL_VAS` `base_va`.
    /// If `requested_slots` is `None`, uses `optimal_slot_count`.
    pub fn new(
        width: u32,
        height: u32,
        format: FramePixelFormat,
        region_cap_slot: u16,
        base_va: u64,
        requested_slots: Option<usize>,
    ) -> Result<Self, DmaRingError> {
        if width == 0 || height == 0 {
            return Err(DmaRingError::ZeroDimensions);
        }
        if !is_page_aligned(base_va) {
            return Err(DmaRingError::UnalignedAddress);
        }
        let stride = format.page_aligned_frame_bytes(width, height);
        let max_slots = Self::optimal_slot_count(width, height, format);
        if max_slots == 0 {
            return Err(DmaRingError::FrameExceedsWindow);
        }
        let count = match requested_slots {
            Some(0) => return Err(DmaRingError::InvalidSlotIndex),
            Some(n) if n > max_slots => return Err(DmaRingError::WindowExhausted),
            Some(n) => n,
            None => max_slots,
        };

        let pages = stride / SEXOS_PAGE_SIZE;
        let mut slots = Vec::with_capacity(count);
        for i in 0..count {
            let host_va = base_va
                .checked_add((i as u64).saturating_mul(stride))
                .ok_or(DmaRingError::WindowExhausted)?;
            slots.push(DmaLoanSlot {
                slot_index: i,
                host_va,
                device_address: 0,
                bytes: stride,
                pages,
                access_flags: 0,
                state: DmaLoanState::Free,
            });
        }

        Ok(Self {
            width,
            height,
            format,
            region_cap_slot,
            base_va,
            slot_stride_bytes: stride,
            slots,
            lent_bytes: 0,
            active_loans: 0,
            quarantined_loans: 0,
        })
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn slots(&self) -> &[DmaLoanSlot] {
        &self.slots
    }

    pub fn active_loans(&self) -> usize {
        self.active_loans
    }

    pub fn quarantined_loans(&self) -> usize {
        self.quarantined_loans
    }

    pub fn lent_bytes(&self) -> u64 {
        self.lent_bytes
    }

    pub fn remaining_window_bytes(&self) -> u64 {
        DMA_WINDOW_BYTES.saturating_sub(self.lent_bytes)
    }

    /// Record an `OP_OFFER` (`SYS_DMA = 90`, op 5) on `slot_index` so `sexfiles`
    /// can zero-copy DMA a decoded/encoded frame directly into this domain's heap VA.
    pub fn offer_slot(&mut self, slot_index: usize) -> Result<(u64, u64), DmaRingError> {
        let slot = self.slots.get_mut(slot_index).ok_or(DmaRingError::InvalidSlotIndex)?;
        if slot.state != DmaLoanState::Free {
            return Err(DmaRingError::InvalidStateTransition);
        }
        slot.state = DmaLoanState::Offered;
        slot.access_flags = DMA_DEVICE_WRITE;
        Ok((slot.host_va, slot.bytes))
    }

    /// Record a completed `OP_LEND` (op 1) or `OP_LEND_CLIENT` (op 3) loan with the
    /// IOMMU `device_address` returned by the kernel.
    pub fn mark_lent(
        &mut self,
        slot_index: usize,
        device_address: u64,
        access_flags: u64,
    ) -> Result<&DmaLoanSlot, DmaRingError> {
        if access_flags == 0 {
            return Err(DmaRingError::ZeroAccessFlags);
        }
        if !is_page_aligned(device_address) {
            return Err(DmaRingError::UnalignedAddress);
        }
        if self.active_loans + self.quarantined_loans >= DMA_MAX_LOANS {
            return Err(DmaRingError::LoanTableFull);
        }
        let slot = self.slots.get_mut(slot_index).ok_or(DmaRingError::InvalidSlotIndex)?;
        if slot.state != DmaLoanState::Free && slot.state != DmaLoanState::Offered {
            return Err(DmaRingError::InvalidStateTransition);
        }
        if self.lent_bytes.saturating_add(slot.bytes) > DMA_WINDOW_BYTES {
            return Err(DmaRingError::WindowExhausted);
        }
        slot.device_address = device_address;
        slot.access_flags = access_flags;
        slot.state = DmaLoanState::Lent;
        self.lent_bytes = self.lent_bytes.saturating_add(slot.bytes);
        self.active_loans += 1;
        Ok(slot)
    }

    /// Record a confirmed `OP_RETURN` / `OP_RETURN_CLIENT` unmap + IOMMU TLB flush.
    pub fn return_loan(&mut self, slot_index: usize) -> Result<u64, DmaRingError> {
        let slot = self.slots.get_mut(slot_index).ok_or(DmaRingError::InvalidSlotIndex)?;
        if slot.state != DmaLoanState::Lent {
            return Err(DmaRingError::InvalidStateTransition);
        }
        let returned_pages = slot.pages;
        self.lent_bytes = self.lent_bytes.saturating_sub(slot.bytes);
        self.active_loans = self.active_loans.saturating_sub(1);
        slot.device_address = 0;
        slot.access_flags = 0;
        slot.state = DmaLoanState::Free;
        Ok(returned_pages)
    }

    /// Handle `DMA_ERR_UNCERTAIN` on `OP_RETURN`: keep the device address and
    /// window reservation permanently quarantined so hardware can never alias it.
    pub fn mark_uncertain(&mut self, slot_index: usize) -> Result<(), DmaRingError> {
        let slot = self.slots.get_mut(slot_index).ok_or(DmaRingError::InvalidSlotIndex)?;
        if slot.state != DmaLoanState::Lent {
            return Err(DmaRingError::InvalidStateTransition);
        }
        slot.state = DmaLoanState::QuarantinedUncertain;
        self.active_loans = self.active_loans.saturating_sub(1);
        self.quarantined_loans += 1;
        Ok(())
    }

    /// Submit a 4-pass zero-copy analog composite pipeline across 5 strictly non-overlapping
    /// `GLOBAL_VAS` DMA slots (`src`, `scratch_a`, `scratch_b`, `history_prev`, `dst`),
    /// transitioning all 5 slots atomically from `Free -> Lent` and returning the 4 chained
    /// `"SXGP"` v1 compute packets.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_analog_chain(
        &mut self,
        target: SexGpuTarget,
        pku_domain_badge: u32,
        slots: AnalogChainSlots,
        device_iova_base: u64,
        base_fence_seq: u64,
        params: &CompositeSignalParams,
    ) -> Result<[SexGpuComputePacket; 4], DmaRingError> {
        if !is_page_aligned(device_iova_base) {
            return Err(DmaRingError::UnalignedAddress);
        }
        let indices = [
            slots.src_slot,
            slots.scratch_a_slot,
            slots.scratch_b_slot,
            slots.history_prev_slot,
            slots.dst_slot,
        ];
        for (i, &idx) in indices.iter().enumerate() {
            let slot = self.slots.get(idx).ok_or(DmaRingError::InvalidSlotIndex)?;
            if slot.state != DmaLoanState::Free {
                return Err(DmaRingError::InvalidStateTransition);
            }
            for &other in &indices[i + 1..] {
                if idx == other {
                    return Err(DmaRingError::InvalidStateTransition);
                }
            }
        }
        if self.active_loans + self.quarantined_loans + 5 > DMA_MAX_LOANS {
            return Err(DmaRingError::LoanTableFull);
        }
        let needed_bytes = self.slot_stride_bytes.saturating_mul(5);
        if self.lent_bytes.saturating_add(needed_bytes) > DMA_WINDOW_BYTES {
            return Err(DmaRingError::WindowExhausted);
        }

        let access = [
            (slots.src_slot, DMA_DEVICE_READ),
            (slots.scratch_a_slot, DMA_DEVICE_READ | DMA_DEVICE_WRITE),
            (slots.scratch_b_slot, DMA_DEVICE_READ | DMA_DEVICE_WRITE),
            (slots.history_prev_slot, DMA_DEVICE_READ),
            (slots.dst_slot, DMA_DEVICE_READ | DMA_DEVICE_WRITE),
        ];
        for (idx, flags) in access {
            let iova = device_iova_base
                .checked_add((idx as u64).saturating_mul(self.slot_stride_bytes))
                .ok_or(DmaRingError::WindowExhausted)?;
            self.mark_lent(idx, iova, flags)?;
        }

        let src_va = self.slots[slots.src_slot].host_va;
        let scratch_a_va = self.slots[slots.scratch_a_slot].host_va;
        let scratch_b_va = self.slots[slots.scratch_b_slot].host_va;
        let history_prev_va = self.slots[slots.history_prev_slot].host_va;
        let dst_va = self.slots[slots.dst_slot].host_va;

        Ok(SexGpuComputePacket::analog_composite_chain(
            target,
            pku_domain_badge,
            self.width,
            self.height,
            src_va,
            scratch_a_va,
            scratch_b_va,
            history_prev_va,
            dst_va,
            base_fence_seq,
            params,
        ))
    }

    /// Complete an analog chain DMA batch: returns all 5 loans when the IOMMU TLB flush
    /// succeeded, or permanently quarantines them (`QuarantinedUncertain`) on timeout/UNCERTAIN.
    pub fn complete_analog_chain(
        &mut self,
        slots: AnalogChainSlots,
        iommu_flushed: bool,
    ) -> Result<(), DmaRingError> {
        let indices = [
            slots.src_slot,
            slots.scratch_a_slot,
            slots.scratch_b_slot,
            slots.history_prev_slot,
            slots.dst_slot,
        ];
        for idx in indices {
            if iommu_flushed {
                let _ = self.return_loan(idx)?;
            } else {
                self.mark_uncertain(idx)?;
            }
        }
        Ok(())
    }
}

/// Non-overlapping DMA slot indices for a 4-pass [`SexDmaFrameRing::submit_analog_chain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalogChainSlots {
    pub src_slot: usize,
    pub scratch_a_slot: usize,
    pub scratch_b_slot: usize,
    pub history_prev_slot: usize,
    pub dst_slot: usize,
}

// ---------------------------------------------------------------------------
// 4. SexGpuComputePacket ("SXGP" v1) — Direct GLOBAL_VAS GPU Compute Dispatch
// ---------------------------------------------------------------------------

/// Target ring-3 SexOS GPU server queue format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SexGpuTarget {
    /// `servers/sexgpu-nv` — Ampere/Ada `0xC7C0` QMD + `0xC56F` GPFIFO.
    NvidiaQmd = 1,
    /// `crates/sex-gpu-amd-accel` — PM4 compute ring.
    AmdPm4 = 2,
    /// `crates/sex-gpu-intel` — Render/Blit ring.
    IntelBlit = 3,
}

impl SexGpuTarget {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::NvidiaQmd),
            2 => Some(Self::AmdPm4),
            3 => Some(Self::IntelBlit),
            _ => None,
        }
    }
}

/// Packet flags for `SexGpuComputePacket`.
pub const SXGP_FLAG_ZERO_COPY_GLOBAL_VAS: u8 = 1 << 0;
pub const SXGP_FLAG_SYNC_FENCE: u8 = 1 << 1;
pub const SXGP_PASS_INDEX_SHIFT: u8 = 2;
pub const SXGP_PASS_INDEX_MASK: u8 = 0b11 << 2;
pub const SXGP_FLAG_PAL_443: u8 = 1 << 4;
pub const SXGP_FLAG_HAS_HISTORY: u8 = 1 << 5;
pub const SXGP_FLAG_MULTI_PASS_CONT: u8 = 1 << 6;

/// Errors returned by `SexGpuComputePacket::decode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketDecodeError {
    InvalidLength,
    BadMagic,
    UnsupportedVersion,
    UnknownTarget,
    ChecksumMismatch,
    ZeroDimensions,
}

/// Compact 96-byte binary compute dispatch packet (`"SXGP"` v1) sent over
/// `PDX_CALL` / shared command rings to SexOS's ring-3 GPU servers.
///
/// Because SexOS has one `GLOBAL_VAS` translation for every domain, `src_a_va`,
/// `src_b_va`, and `dst_va` are passed directly as 64-bit virtual addresses with
/// zero user-to-kernel or cross-process pixel copies; `pku_domain_badge` binds
/// the dispatch to the caller's capability/PKU authority.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SexGpuComputePacket {
    pub version: u16,
    pub target: SexGpuTarget,
    pub flags: u8,
    pub pku_domain_badge: u32,
    pub op_code: u32,
    pub sub_mode: u32,
    pub width: u32,
    pub height: u32,
    pub src_a_va: u64,
    pub src_b_va: u64,
    pub dst_va: u64,
    /// 4 scalar uniforms `[p0, p1, p2, p3]` followed by 4 color floats `[r, g, b, a]`.
    pub uniforms: [f32; 8],
    /// Monotonic fence sequence for GPU completion tracking.
    pub fence_seq: u64,
}

impl SexGpuComputePacket {
    /// Build a zero-copy `GLOBAL_VAS` compute packet from a `filmcraft-gpu` [`GpuOp`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_gpu_op(
        target: SexGpuTarget,
        pku_domain_badge: u32,
        width: u32,
        height: u32,
        src_a_va: u64,
        src_b_va: u64,
        dst_va: u64,
        fence_seq: u64,
        op: GpuOp,
    ) -> Self {
        let (op_code, sub_mode, p0, p1, p2, p3, color) = op.to_uniforms();
        Self {
            version: SEXGPU_PACKET_VERSION,
            target,
            flags: SXGP_FLAG_ZERO_COPY_GLOBAL_VAS | SXGP_FLAG_SYNC_FENCE,
            pku_domain_badge,
            op_code,
            sub_mode,
            width,
            height,
            src_a_va,
            src_b_va,
            dst_va,
            uniforms: [p0, p1, p2, p3, color[0], color[1], color[2], color[3]],
            fence_seq,
        }
    }

    /// Pass index (`0..=3`) encoded in `flags` bits `2..=3`.
    pub const fn pass_index(&self) -> u8 {
        (self.flags & SXGP_PASS_INDEX_MASK) >> SXGP_PASS_INDEX_SHIFT
    }

    pub const fn is_pal_443(&self) -> bool {
        (self.flags & SXGP_FLAG_PAL_443) != 0
    }

    pub const fn has_history(&self) -> bool {
        (self.flags & SXGP_FLAG_HAS_HISTORY) != 0
    }

    pub const fn is_multi_pass_cont(&self) -> bool {
        (self.flags & SXGP_FLAG_MULTI_PASS_CONT) != 0
    }

    /// Build a 4-packet zero-copy `GLOBAL_VAS` compute chain for the 4-pass analog composite
    /// pipeline (`op_code = 15`), using strictly non-aliasing virtual addresses and distributing
    /// all 17 [`CompositeSignalParams`] fields across Passes 1–4.
    #[allow(clippy::too_many_arguments)]
    pub fn analog_composite_chain(
        target: SexGpuTarget,
        pku_domain_badge: u32,
        width: u32,
        height: u32,
        src_va: u64,
        scratch_a_va: u64,
        scratch_b_va: u64,
        history_prev_va: u64,
        dst_and_hist_next_va: u64,
        base_fence_seq: u64,
        params: &CompositeSignalParams,
    ) -> [Self; 4] {
        let is_pal = params.standard == AnalogStandard::Pal443;
        let sub_mode = u32::from(is_pal);
        let pal_flag = if is_pal { SXGP_FLAG_PAL_443 } else { 0 };
        let base_flags = SXGP_FLAG_ZERO_COPY_GLOBAL_VAS | SXGP_FLAG_SYNC_FENCE | pal_flag;
        let hist_flag = if history_prev_va != 0 { SXGP_FLAG_HAS_HISTORY } else { 0 };

        let p1 = Self {
            version: SEXGPU_PACKET_VERSION,
            target,
            flags: base_flags | SXGP_FLAG_MULTI_PASS_CONT,
            pku_domain_badge,
            op_code: 15,
            sub_mode,
            width,
            height,
            src_a_va: src_va,
            src_b_va: 0,
            dst_va: scratch_a_va,
            uniforms: [params.rgb_split_px, params.time_sec, params.bandwidth_14mhz, 0.0, 0.0, 0.0, 0.0, 0.0],
            fence_seq: base_fence_seq,
        };

        let p2 = Self {
            version: SEXGPU_PACKET_VERSION,
            target,
            flags: base_flags | SXGP_FLAG_MULTI_PASS_CONT | (1 << SXGP_PASS_INDEX_SHIFT),
            pku_domain_badge,
            op_code: 15,
            sub_mode,
            width,
            height,
            src_a_va: scratch_a_va,
            src_b_va: 0,
            dst_va: scratch_b_va,
            uniforms: [
                params.bandwidth_14mhz,
                params.dot_crawl,
                params.yc_crosstalk,
                params.chroma_bleed,
                params.burst_phase_deg,
                params.hue_drift,
                params.voltage_fold,
                params.fold_resonance,
            ],
            fence_seq: base_fence_seq.wrapping_add(1),
        };

        let p3 = Self {
            version: SEXGPU_PACKET_VERSION,
            target,
            flags: base_flags | SXGP_FLAG_MULTI_PASS_CONT | (2 << SXGP_PASS_INDEX_SHIFT),
            pku_domain_badge,
            op_code: 15,
            sub_mode,
            width,
            height,
            src_a_va: scratch_b_va,
            src_b_va: 0,
            dst_va: scratch_a_va,
            uniforms: [params.loose_sync, params.hue_drift, params.time_sec, params.mix, 0.0, 0.0, 0.0, 0.0],
            fence_seq: base_fence_seq.wrapping_add(2),
        };

        let p4 = Self {
            version: SEXGPU_PACKET_VERSION,
            target,
            flags: base_flags | hist_flag | (3 << SXGP_PASS_INDEX_SHIFT),
            pku_domain_badge,
            op_code: 15,
            sub_mode,
            width,
            height,
            src_a_va: scratch_a_va,
            src_b_va: history_prev_va,
            dst_va: dst_and_hist_next_va,
            uniforms: [
                params.echo_decay,
                params.rescan_feedback,
                params.rescan_zoom,
                params.rescan_rotate_deg.to_radians(),
                params.mix,
                params.time_sec,
                0.0,
                0.0,
            ],
            fence_seq: base_fence_seq.wrapping_add(3),
        };

        [p1, p2, p3, p4]
    }

    /// Encode this packet into its 96-byte wire format with an FNV-1a integrity checksum.
    pub fn encode(&self) -> [u8; SEXGPU_PACKET_BYTES] {
        let mut buf = [0u8; SEXGPU_PACKET_BYTES];
        buf[0..4].copy_from_slice(&SEXGPU_PACKET_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6] = self.target as u8;
        buf[7] = self.flags;
        buf[8..12].copy_from_slice(&self.pku_domain_badge.to_le_bytes());
        buf[12..16].copy_from_slice(&self.op_code.to_le_bytes());
        buf[16..20].copy_from_slice(&self.sub_mode.to_le_bytes());
        buf[20..24].copy_from_slice(&self.width.to_le_bytes());
        buf[24..28].copy_from_slice(&self.height.to_le_bytes());
        // Bytes 28..32 hold the checksum (zeroed while computing).
        buf[32..40].copy_from_slice(&self.src_a_va.to_le_bytes());
        buf[40..48].copy_from_slice(&self.src_b_va.to_le_bytes());
        buf[48..56].copy_from_slice(&self.dst_va.to_le_bytes());
        for (i, u) in self.uniforms.iter().enumerate() {
            let off = 56 + i * 4;
            buf[off..off + 4].copy_from_slice(&u.to_bits().to_le_bytes());
        }
        buf[88..96].copy_from_slice(&self.fence_seq.to_le_bytes());

        let checksum = packet_checksum(&buf);
        buf[28..32].copy_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Decode and verify a 96-byte `"SXGP"` v1 compute packet.
    pub fn decode(bytes: &[u8]) -> Result<Self, PacketDecodeError> {
        if bytes.len() != SEXGPU_PACKET_BYTES {
            return Err(PacketDecodeError::InvalidLength);
        }
        if bytes[0..4] != SEXGPU_PACKET_MAGIC {
            return Err(PacketDecodeError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != SEXGPU_PACKET_VERSION {
            return Err(PacketDecodeError::UnsupportedVersion);
        }
        let target = SexGpuTarget::from_u8(bytes[6]).ok_or(PacketDecodeError::UnknownTarget)?;
        let flags = bytes[7];

        let stored_checksum = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let mut check_buf = [0u8; SEXGPU_PACKET_BYTES];
        check_buf.copy_from_slice(bytes);
        check_buf[28..32].fill(0);
        if packet_checksum(&check_buf) != stored_checksum {
            return Err(PacketDecodeError::ChecksumMismatch);
        }

        let pku_domain_badge = read_u32_le(bytes, 8);
        let op_code = read_u32_le(bytes, 12);
        let sub_mode = read_u32_le(bytes, 16);
        let width = read_u32_le(bytes, 20);
        let height = read_u32_le(bytes, 24);
        if width == 0 || height == 0 {
            return Err(PacketDecodeError::ZeroDimensions);
        }

        let src_a_va = read_u64_le(bytes, 32);
        let src_b_va = read_u64_le(bytes, 40);
        let dst_va = read_u64_le(bytes, 48);

        let mut uniforms = [0.0f32; 8];
        for (i, slot) in uniforms.iter_mut().enumerate() {
            *slot = f32::from_bits(read_u32_le(bytes, 56 + i * 4));
        }
        let fence_seq = read_u64_le(bytes, 88);

        Ok(Self {
            version,
            target,
            flags,
            pku_domain_badge,
            op_code,
            sub_mode,
            width,
            height,
            src_a_va,
            src_b_va,
            dst_va,
            uniforms,
            fence_seq,
        })
    }
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

/// 32-bit FNV-1a checksum over the packet bytes (with checksum field zeroed).
fn packet_checksum(buf: &[u8; SEXGPU_PACKET_BYTES]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for &b in buf {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

// ---------------------------------------------------------------------------
// 5. SexMediaRing — Lock-Free SPSC GLOBAL_VAS Fabric (Splicy <-> Moan <-> Cabaret)
// ---------------------------------------------------------------------------

/// Payload kind carried across `SexMediaRing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum MediaPayloadKind {
    VideoFrame = 1,
    AudioPcmBlock = 2,
    ControlEvent = 3,
}

/// Zero-copy descriptor passed through `SexMediaRing`.
///
/// Carries a 64-bit `GLOBAL_VAS` buffer pointer, the sender's capability slot,
/// and SexOS UiIR determinism metadata (`sequence` strictly contiguous per
/// sender; `epoch` monotonically non-decreasing).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaRingEntry {
    pub buffer_va: u64,
    pub byte_len: u32,
    pub pku_cap_slot: u16,
    pub kind: MediaPayloadKind,
    pub flags: u8,
    pub sender_domain: u32,
    pub sequence: u64,
    pub epoch: u64,
    pub pts_ns: u64,
}

impl MediaRingEntry {
    const EMPTY: Self = Self {
        buffer_va: 0,
        byte_len: 0,
        pku_cap_slot: 0,
        kind: MediaPayloadKind::ControlEvent,
        flags: 0,
        sender_domain: 0,
        sequence: 0,
        epoch: 0,
        pts_ns: 0,
    };
}

/// Errors enforcing `SexMediaRing` SPSC and UiIR determinism invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaRingError {
    InvalidCapacity,
    NullAddress,
    InvalidCapSlot,
    RingFull,
    SequenceGap { expected: u64, got: u64 },
    EpochRegression { last: u64, got: u64 },
}

/// Lock-free Single-Producer Single-Consumer (SPSC) descriptor ring for live
/// `GLOBAL_VAS` A/V chaining between Splicy, Moan, and Cabaret.
///
/// Zero WAV exports, zero POSIX pipes, zero byte copies: only 48-byte
/// descriptors traverse the ring while pixel/PCM buffers stay pinned in place
/// in `GLOBAL_VAS` under PKU hardware enforcement.
#[derive(Debug)]
pub struct SexMediaRing {
    capacity: usize,
    mask: usize,
    /// Producer-written cursor (next slot to write).
    head: AtomicU64,
    /// Consumer-written cursor (next slot to read).
    tail: AtomicU64,
    /// Producer-side UiIR monotonicity tracking.
    expected_push_seq: u64,
    last_push_epoch: u64,
    /// Consumer-side UiIR verification tracking.
    expected_pop_seq: u64,
    last_pop_epoch: u64,
    slots: Vec<MediaRingEntry>,
}

impl SexMediaRing {
    /// Create a new SPSC ring with a power-of-two capacity (`2..=256`).
    pub fn new(capacity: usize) -> Result<Self, MediaRingError> {
        if !(2..=256).contains(&capacity) || !capacity.is_power_of_two() {
            return Err(MediaRingError::InvalidCapacity);
        }
        Ok(Self {
            capacity,
            mask: capacity - 1,
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            expected_push_seq: 0,
            last_push_epoch: 0,
            expected_pop_seq: 0,
            last_pop_epoch: 0,
            slots: vec![MediaRingEntry::EMPTY; capacity],
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        let h = self.head.load(Ordering::Acquire);
        let t = self.tail.load(Ordering::Acquire);
        h.saturating_sub(t) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_full(&self) -> bool {
        self.len() >= self.capacity
    }

    /// Enqueue a zero-copy `GLOBAL_VAS` media descriptor, enforcing UiIR
    /// contiguous sequence numbers and non-decreasing epochs.
    pub fn push(&mut self, entry: MediaRingEntry) -> Result<(), MediaRingError> {
        if entry.buffer_va == 0 {
            return Err(MediaRingError::NullAddress);
        }
        if entry.pku_cap_slot >= SEXOS_MAX_CAP_SLOTS {
            return Err(MediaRingError::InvalidCapSlot);
        }
        if entry.sequence != self.expected_push_seq {
            return Err(MediaRingError::SequenceGap {
                expected: self.expected_push_seq,
                got: entry.sequence,
            });
        }
        if entry.epoch < self.last_push_epoch {
            return Err(MediaRingError::EpochRegression {
                last: self.last_push_epoch,
                got: entry.epoch,
            });
        }

        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head.saturating_sub(tail) >= self.capacity as u64 {
            return Err(MediaRingError::RingFull);
        }

        let idx = (head as usize) & self.mask;
        self.slots[idx] = entry;
        self.head.store(head.wrapping_add(1), Ordering::Release);
        self.expected_push_seq = self.expected_push_seq.wrapping_add(1);
        self.last_push_epoch = entry.epoch;
        Ok(())
    }

    /// Dequeue the next descriptor and verify UiIR contiguous sequence and
    /// non-decreasing epoch invariants on the consumer side.
    pub fn pop(&mut self) -> Result<Option<MediaRingEntry>, MediaRingError> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail == head {
            return Ok(None);
        }

        let idx = (tail as usize) & self.mask;
        let entry = self.slots[idx];
        if entry.sequence != self.expected_pop_seq {
            return Err(MediaRingError::SequenceGap {
                expected: self.expected_pop_seq,
                got: entry.sequence,
            });
        }
        if entry.epoch < self.last_pop_epoch {
            return Err(MediaRingError::EpochRegression {
                last: self.last_pop_epoch,
                got: entry.epoch,
            });
        }

        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        self.expected_pop_seq = self.expected_pop_seq.wrapping_add(1);
        self.last_pop_epoch = entry.epoch;
        Ok(Some(entry))
    }

    /// Push a zero-copy descriptor into the ring and record its frame/quantum completion
    /// against `pacer` (`SYS_SCHED = 104`), returning the deterministic [`PacingVerdict`].
    pub fn push_paced(
        &mut self,
        pacer: &mut SexRtPacer,
        entry: MediaRingEntry,
        elapsed_us: u64,
    ) -> Result<PacingVerdict, MediaRingError> {
        self.push(entry)?;
        Ok(pacer.record_completion(elapsed_us))
    }
}

/// Enqueue a zero-copy `GLOBAL_VAS` frame descriptor into [`SexMediaRing`] and record its
/// completion against [`SexRtPacer`].
pub fn enqueue_paced_frame(
    ring: &mut SexMediaRing,
    pacer: &mut SexRtPacer,
    entry: MediaRingEntry,
    elapsed_us: u64,
) -> Result<PacingVerdict, MediaRingError> {
    ring.push_paced(pacer, entry, elapsed_us)
}

// ---------------------------------------------------------------------------
// 6. SexRtPacer — Deterministic Real-Time Deadline Pacer (SYS_SCHED = 104)
// ---------------------------------------------------------------------------

/// Standard video and audio real-time cadences for SexOS `sched::deadline(period_us)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RtCadence {
    /// 24000 / 1001 fps (~23.976 fps, period ~41,708 us).
    Video23_976,
    /// 24 fps (period ~41,667 us).
    Video24,
    /// 30000 / 1001 fps (~29.97 fps, period ~33,367 us).
    Video29_97,
    /// 30 fps (period ~33,333 us).
    Video30,
    /// 60 fps (period ~16,667 us).
    Video60,
    /// 120 fps (period ~8,333 us).
    Video120,
    /// 48 kHz / 128-sample audio quantum (period 2,667 us).
    Audio48k128,
    /// 48 kHz / 64-sample ultra-low-latency audio quantum (period 1,333 us).
    Audio48k64,
    /// Custom period in microseconds (clamped to `500..=100_000` us).
    Custom { period_us: u64 },
}

impl RtCadence {
    /// Exact rational rate `(numerator_hz, denominator)` for drift-free deadline timestamps.
    pub const fn rational_rate(self) -> (u64, u64) {
        match self {
            Self::Video23_976 => (24_000, 1001),
            Self::Video24 => (24, 1),
            Self::Video29_97 => (30_000, 1001),
            Self::Video30 => (30, 1),
            Self::Video60 => (60, 1),
            Self::Video120 => (120, 1),
            Self::Audio48k128 => (48_000, 128),
            Self::Audio48k64 => (48_000, 64),
            Self::Custom { period_us } => {
                let p = clamp_period_us(period_us);
                (1_000_000, p)
            }
        }
    }

    /// Rounded nominal period in microseconds, clamped to SexOS's `sched.rs` bounds (`500..=100_000`).
    pub const fn period_us(self) -> u64 {
        let (num, den) = self.rational_rate();
        // period_us = round(1_000_000 * den / num)
        let scaled = 1_000_000u64.saturating_mul(den);
        let rounded = (scaled.saturating_add(num / 2)) / num;
        clamp_period_us(rounded)
    }

    /// Exact deadline timestamp in nanoseconds for tick `index` starting from `origin_ns`.
    pub const fn tick_deadline_ns(self, origin_ns: u64, index: u64) -> u64 {
        let (num, den) = self.rational_rate();
        let offset_ns = ((index as u128) * 1_000_000_000u128 * (den as u128)) / (num as u128);
        origin_ns.saturating_add(offset_ns as u64)
    }
}

const fn clamp_period_us(period_us: u64) -> u64 {
    if period_us < SCHED_MIN_PERIOD_US {
        SCHED_MIN_PERIOD_US
    } else if period_us > SCHED_MAX_PERIOD_US {
        SCHED_MAX_PERIOD_US
    } else {
        period_us
    }
}

/// Per-frame / per-quantum pacing verdict from `SexRtPacer::record_completion`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacingVerdict {
    /// Finished inside the target work budget with full jitter headroom.
    OnTime { slack_us: u64 },
    /// Finished before the hard deadline, but encroached on the jitter reserve.
    JitterWarning { slack_us: u64 },
    /// Exceeded the deadline period by `overrun_us`.
    DeadlineMiss { overrun_us: u64 },
}

/// Deterministic real-time deadline and jitter-budget pacer for SexOS `sched.rs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SexRtPacer {
    pub cadence: RtCadence,
    pub period_us: u64,
    pub jitter_reserve_us: u64,
    pub work_budget_us: u64,
    pub ticks_completed: u64,
    pub on_time_ticks: u64,
    pub warning_ticks: u64,
    pub missed_ticks: u64,
    pub max_observed_us: u64,
    pub cumulative_overrun_us: u64,
}

impl SexRtPacer {
    /// Create a pacer for `cadence` reserving `jitter_reserve_us` of headroom
    /// inside each deadline period.
    pub const fn new(cadence: RtCadence, jitter_reserve_us: u64) -> Self {
        let period_us = cadence.period_us();
        let clamped_jitter = if jitter_reserve_us >= period_us {
            period_us / 4
        } else {
            jitter_reserve_us
        };
        let work_budget_us = period_us - clamped_jitter;
        Self {
            cadence,
            period_us,
            jitter_reserve_us: clamped_jitter,
            work_budget_us,
            ticks_completed: 0,
            on_time_ticks: 0,
            warning_ticks: 0,
            missed_ticks: 0,
            max_observed_us: 0,
            cumulative_overrun_us: 0,
        }
    }

    /// Value to pass directly to `sex_pdx::sched::deadline(period_us)` (`SYS_SCHED = 104`).
    pub const fn sched_deadline_period_us(&self) -> u64 {
        self.period_us
    }

    /// Exact drift-free deadline timestamp (ns) for the next tick from `origin_ns`.
    pub const fn next_deadline_ns(&self, origin_ns: u64) -> u64 {
        self.cadence.tick_deadline_ns(origin_ns, self.ticks_completed + 1)
    }

    /// Check whether a task consuming `work_us` every `period_us` stays within
    /// SexOS's kernel deadline admission cap (50% of one core per 10 ms window).
    pub const fn within_kernel_rt_cap(&self, work_us: u64) -> bool {
        // Utilization work_us / period_us <= 1 / 2  <=>  work_us * 2 <= period_us,
        // and single-burst work_us <= 5_000 us within any 10 ms window.
        work_us <= SCHED_DEADLINE_MAX_BUDGET_US && work_us.saturating_mul(2) <= self.period_us
    }

    /// Record the measured execution duration of one frame or audio quantum.
    pub fn record_completion(&mut self, elapsed_us: u64) -> PacingVerdict {
        self.ticks_completed += 1;
        if elapsed_us > self.max_observed_us {
            self.max_observed_us = elapsed_us;
        }

        if elapsed_us <= self.work_budget_us {
            self.on_time_ticks += 1;
            PacingVerdict::OnTime { slack_us: self.period_us - elapsed_us }
        } else if elapsed_us <= self.period_us {
            self.warning_ticks += 1;
            PacingVerdict::JitterWarning { slack_us: self.period_us - elapsed_us }
        } else {
            let overrun_us = elapsed_us - self.period_us;
            self.missed_ticks += 1;
            self.cumulative_overrun_us = self.cumulative_overrun_us.saturating_add(overrun_us);
            PacingVerdict::DeadlineMiss { overrun_us }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Unit Tests (runnable on both desktop hosts and SexOS)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dma_ring_optimal_4k_slots_within_128mib_window() {
        // 4K 3840x2160 YUV420p8 = 12,441,600 B -> page-aligned 12,443,648 B -> 10 slots in 128 MiB.
        assert_eq!(FramePixelFormat::Yuv420p8.frame_bytes(3840, 2160), 12_441_600);
        assert_eq!(FramePixelFormat::Yuv420p8.page_aligned_frame_bytes(3840, 2160), 12_443_648);
        assert_eq!(SexDmaFrameRing::optimal_slot_count(3840, 2160, FramePixelFormat::Yuv420p8), 10);

        // 4K 3840x2160 RGBA8 = 33,177,600 B (exact 4 KiB multiple) -> 4 slots in 128 MiB.
        assert_eq!(FramePixelFormat::Rgba8.frame_bytes(3840, 2160), 33_177_600);
        assert_eq!(FramePixelFormat::Rgba8.page_aligned_frame_bytes(3840, 2160), 33_177_600);
        assert_eq!(SexDmaFrameRing::optimal_slot_count(3840, 2160, FramePixelFormat::Rgba8), 4);

        // 1080p YUV420p8 = 3,110,400 B -> 43 slots in 128 MiB (< MAX_LOANS = 64).
        assert_eq!(SexDmaFrameRing::optimal_slot_count(1920, 1080, FramePixelFormat::Yuv420p8), 43);

        // Small 640x360 YUV420p8 caps at DMA_MAX_LOANS (64).
        assert_eq!(SexDmaFrameRing::optimal_slot_count(640, 360, FramePixelFormat::Yuv420p8), DMA_MAX_LOANS);
    }

    #[test]
    fn dma_ring_loan_lifecycle_and_uncertain_quarantine() {
        let base_va = 0x0000_4000_0000_0000u64;
        let mut ring = SexDmaFrameRing::new(3840, 2160, FramePixelFormat::Rgba8, 32, base_va, None)
            .expect("4K RGBA8 ring should fit 4 slots");
        assert_eq!(ring.slot_count(), 4);
        assert_eq!(ring.remaining_window_bytes(), DMA_WINDOW_BYTES);

        // Unaligned base VA must be rejected.
        assert_eq!(
            SexDmaFrameRing::new(1920, 1080, FramePixelFormat::Rgba8, 32, base_va + 128, None).unwrap_err(),
            DmaRingError::UnalignedAddress
        );

        // OP_OFFER -> OP_LEND_CLIENT -> OP_RETURN lifecycle on slot 0.
        let (offer_va, offer_bytes) = ring.offer_slot(0).unwrap();
        assert_eq!(offer_va, base_va);
        assert_eq!(offer_bytes, 33_177_600);
        assert_eq!(ring.slots()[0].state, DmaLoanState::Offered);

        let lent = ring.mark_lent(0, 0x1000_0000, DMA_DEVICE_WRITE).unwrap();
        assert_eq!(lent.state, DmaLoanState::Lent);
        assert_eq!(lent.pages, 33_177_600 / SEXOS_PAGE_SIZE);
        assert_eq!(ring.active_loans(), 1);
        assert_eq!(ring.lent_bytes(), 33_177_600);

        let returned_pages = ring.return_loan(0).unwrap();
        assert_eq!(returned_pages, 33_177_600 / SEXOS_PAGE_SIZE);
        assert_eq!(ring.active_loans(), 0);
        assert_eq!(ring.lent_bytes(), 0);
        assert_eq!(ring.slots()[0].state, DmaLoanState::Free);

        // UNCERTAIN quarantine must keep slot & window bytes permanently reserved.
        ring.mark_lent(1, 0x2000_0000, DMA_DEVICE_READ | DMA_DEVICE_WRITE).unwrap();
        ring.mark_uncertain(1).unwrap();
        assert_eq!(ring.slots()[1].state, DmaLoanState::QuarantinedUncertain);
        assert_eq!(ring.active_loans(), 0);
        assert_eq!(ring.quarantined_loans(), 1);
        assert_eq!(ring.lent_bytes(), 33_177_600);
        assert_eq!(ring.offer_slot(1).unwrap_err(), DmaRingError::InvalidStateTransition);
    }

    #[test]
    fn gpu_compute_packet_round_trip_and_integrity() {
        let pkt = SexGpuComputePacket::from_gpu_op(
            SexGpuTarget::NvidiaQmd,
            0x0000_0005, // PKU key 5 (program row 0)
            3840,
            2160,
            0x0000_4000_0000_0000,
            0x0000_4000_0200_0000,
            0x0000_4000_0400_0000,
            42,
            GpuOp::ChromaKey {
                key_rgb: [0.0, 1.0, 0.0],
                similarity: 0.35,
                smoothness: 0.12,
                spill: 0.25,
            },
        );
        let wire = pkt.encode();
        assert_eq!(&wire[0..4], b"SXGP");
        assert_eq!(wire.len(), SEXGPU_PACKET_BYTES);

        let decoded = SexGpuComputePacket::decode(&wire).expect("valid SXGP packet must decode");
        assert_eq!(decoded, pkt);
        assert_eq!(decoded.op_code, 1);
        assert_eq!(decoded.uniforms[0], 0.35);
        assert_eq!(decoded.uniforms[5], 1.0); // green channel

        // Corrupt a single payload byte -> checksum mismatch.
        let mut corrupted = wire;
        corrupted[40] ^= 0x01;
        assert_eq!(SexGpuComputePacket::decode(&corrupted).unwrap_err(), PacketDecodeError::ChecksumMismatch);

        // Corrupt magic -> bad magic.
        let mut bad_magic = wire;
        bad_magic[0] = b'X';
        assert_eq!(SexGpuComputePacket::decode(&bad_magic).unwrap_err(), PacketDecodeError::BadMagic);
    }

    #[test]
    fn media_ring_spsc_ordering_and_uiir_epoch_monotonicity() {
        let mut ring = SexMediaRing::new(4).expect("power-of-two ring");
        assert!(ring.is_empty());
        assert_eq!(SexMediaRing::new(3).unwrap_err(), MediaRingError::InvalidCapacity);

        let mk = |seq: u64, epoch: u64, va: u64| MediaRingEntry {
            buffer_va: va,
            byte_len: 33_177_600,
            pku_cap_slot: 32,
            kind: MediaPayloadKind::VideoFrame,
            flags: 0,
            sender_domain: 20,
            sequence: seq,
            epoch,
            pts_ns: seq * 16_666_667,
        };

        // Reject null VA and out-of-range capability slot.
        assert_eq!(ring.push(mk(0, 1, 0)).unwrap_err(), MediaRingError::NullAddress);
        let mut bad_cap = mk(0, 1, 0x1000_0000);
        bad_cap.pku_cap_slot = SEXOS_MAX_CAP_SLOTS;
        assert_eq!(ring.push(bad_cap).unwrap_err(), MediaRingError::InvalidCapSlot);

        // Push 4 contiguous frames across non-decreasing epochs.
        ring.push(mk(0, 1, 0x1000_0000)).unwrap();
        ring.push(mk(1, 1, 0x1200_0000)).unwrap();
        ring.push(mk(2, 2, 0x1400_0000)).unwrap();
        ring.push(mk(3, 2, 0x1600_0000)).unwrap();
        assert!(ring.is_full());
        assert_eq!(ring.push(mk(4, 2, 0x1800_0000)).unwrap_err(), MediaRingError::RingFull);

        // Pop 2 in strict FIFO order.
        let f0 = ring.pop().unwrap().unwrap();
        let f1 = ring.pop().unwrap().unwrap();
        assert_eq!(f0.sequence, 0);
        assert_eq!(f1.sequence, 1);
        assert_eq!(ring.len(), 2);

        // Sequence gap must be rejected.
        assert_eq!(
            ring.push(mk(5, 2, 0x1800_0000)).unwrap_err(),
            MediaRingError::SequenceGap { expected: 4, got: 5 }
        );
        // Epoch regression must be rejected.
        assert_eq!(
            ring.push(mk(4, 1, 0x1800_0000)).unwrap_err(),
            MediaRingError::EpochRegression { last: 2, got: 1 }
        );

        // Valid continuation succeeds.
        ring.push(mk(4, 3, 0x1800_0000)).unwrap();
        assert_eq!(ring.pop().unwrap().unwrap().sequence, 2);
        assert_eq!(ring.pop().unwrap().unwrap().sequence, 3);
        assert_eq!(ring.pop().unwrap().unwrap().sequence, 4);
        assert!(ring.pop().unwrap().is_none());
    }

    #[test]
    fn rt_pacer_periods_and_jitter_budgets() {
        assert_eq!(RtCadence::Video23_976.period_us(), 41_708);
        assert_eq!(RtCadence::Video24.period_us(), 41_667);
        assert_eq!(RtCadence::Video29_97.period_us(), 33_367);
        assert_eq!(RtCadence::Video30.period_us(), 33_333);
        assert_eq!(RtCadence::Video60.period_us(), 16_667);
        assert_eq!(RtCadence::Video120.period_us(), 8_333);
        assert_eq!(RtCadence::Audio48k128.period_us(), 2_667);
        assert_eq!(RtCadence::Audio48k64.period_us(), 1_333);

        // Custom periods clamp to SexOS sched.rs [500 us ..= 100 ms].
        assert_eq!(RtCadence::Custom { period_us: 100 }.period_us(), SCHED_MIN_PERIOD_US);
        assert_eq!(RtCadence::Custom { period_us: 500_000 }.period_us(), SCHED_MAX_PERIOD_US);

        // 4K120 pacer with 1,500 us jitter reserve -> 6,833 us work budget.
        let mut pacer = SexRtPacer::new(RtCadence::Video120, 1_500);
        assert_eq!(pacer.sched_deadline_period_us(), 8_333);
        assert_eq!(pacer.work_budget_us, 6_833);
        assert!(pacer.within_kernel_rt_cap(4_000));
        assert!(!pacer.within_kernel_rt_cap(5_500));

        assert_eq!(pacer.record_completion(4_000), PacingVerdict::OnTime { slack_us: 4_333 });
        assert_eq!(pacer.record_completion(7_500), PacingVerdict::JitterWarning { slack_us: 833 });
        assert_eq!(pacer.record_completion(9_000), PacingVerdict::DeadlineMiss { overrun_us: 667 });
        assert_eq!(pacer.ticks_completed, 3);
        assert_eq!(pacer.on_time_ticks, 1);
        assert_eq!(pacer.warning_ticks, 1);
        assert_eq!(pacer.missed_ticks, 1);
        assert_eq!(pacer.max_observed_us, 9_000);
        assert_eq!(pacer.cumulative_overrun_us, 667);

        // Drift-free 48 kHz / 128-sample timestamp over 375 blocks = exactly 1.000_000_000 s.
        assert_eq!(RtCadence::Audio48k128.tick_deadline_ns(0, 375), 1_000_000_000);
    }

    #[test]
    fn probe_sexos_gpu_returns_valid_info() {
        let info = probe_sexos_gpu();
        assert!(info.max_texture_dim >= 8192);
    }

    #[test]
    fn analog_composite_chain_packets_preserve_96b_wire_and_non_aliasing_vas() {
        let params = CompositeSignalParams {
            standard: AnalogStandard::Pal443,
            bandwidth_14mhz: 0.65,
            dot_crawl: 0.30,
            yc_crosstalk: 0.25,
            chroma_bleed: 0.40,
            burst_phase_deg: 22.5,
            hue_drift: 0.18,
            rgb_split_px: 3.5,
            voltage_fold: 0.35,
            fold_resonance: 0.50,
            loose_sync: 0.20,
            echo_decay: 0.55,
            rescan_feedback: 0.35,
            rescan_zoom: 1.025,
            rescan_rotate_deg: -1.5,
            time_sec: 2.25,
            mix: 0.90,
        };
        let src_va = 0x0000_4000_0000_0000;
        let scratch_a_va = 0x0000_4000_0200_0000;
        let scratch_b_va = 0x0000_4000_0400_0000;
        let hist_prev_va = 0x0000_4000_0600_0000;
        let dst_va = 0x0000_4000_0800_0000;

        let chain = SexGpuComputePacket::analog_composite_chain(
            SexGpuTarget::NvidiaQmd,
            7,
            1920,
            1080,
            src_va,
            scratch_a_va,
            scratch_b_va,
            hist_prev_va,
            dst_va,
            100,
            &params,
        );

        for (i, pkt) in chain.iter().enumerate() {
            let wire = pkt.encode();
            assert_eq!(wire.len(), SEXGPU_PACKET_BYTES);
            let decoded = SexGpuComputePacket::decode(&wire).expect("chain packet must decode");
            assert_eq!(decoded, *pkt);
            assert_eq!(decoded.op_code, 15);
            assert_eq!(decoded.sub_mode, 1);
            assert_eq!(decoded.pass_index() as usize, i);
            assert!(decoded.is_pal_443());
            assert_eq!(decoded.fence_seq, 100 + i as u64);
            assert_ne!(decoded.src_a_va, decoded.dst_va, "pass {i} must not alias src_a and dst");
            assert_ne!(decoded.src_b_va, decoded.dst_va, "pass {i} must not alias src_b and dst");
        }

        assert_eq!((chain[0].src_a_va, chain[0].dst_va), (src_va, scratch_a_va));
        assert!(chain[0].is_multi_pass_cont());
        assert_eq!((chain[1].src_a_va, chain[1].dst_va), (scratch_a_va, scratch_b_va));
        assert!(chain[1].is_multi_pass_cont());
        assert_eq!((chain[2].src_a_va, chain[2].dst_va), (scratch_b_va, scratch_a_va));
        assert!(chain[2].is_multi_pass_cont());
        assert_eq!((chain[3].src_a_va, chain[3].src_b_va, chain[3].dst_va), (scratch_a_va, hist_prev_va, dst_va));
        assert!(chain[3].has_history());
        assert!(!chain[3].is_multi_pass_cont());
        assert_eq!(chain[1].uniforms[4], 22.5);
        assert_eq!(chain[3].uniforms[0], 0.55);
    }

    #[test]
    fn dma_ring_submit_analog_chain_enforces_non_overlap_and_quarantine() {
        let base_va = 0x0000_5000_0000_0000u64;
        let iova_base = 0x0000_0001_0000_0000u64;
        let mut ring = SexDmaFrameRing::new(1280, 720, FramePixelFormat::Rgba8, 16, base_va, Some(8))
            .expect("720p RGBA8 ring should fit 8 slots");

        // Overlapping slot indices must be rejected without mutating ring state.
        let bad_slots = AnalogChainSlots {
            src_slot: 0,
            scratch_a_slot: 1,
            scratch_b_slot: 1,
            history_prev_slot: 2,
            dst_slot: 3,
        };
        assert_eq!(
            ring.submit_analog_chain(
                SexGpuTarget::AmdPm4,
                3,
                bad_slots,
                iova_base,
                1,
                &CompositeSignalParams::default(),
            )
            .unwrap_err(),
            DmaRingError::InvalidStateTransition
        );
        assert_eq!(ring.active_loans(), 0);

        let slots = AnalogChainSlots {
            src_slot: 0,
            scratch_a_slot: 1,
            scratch_b_slot: 2,
            history_prev_slot: 3,
            dst_slot: 4,
        };
        let pkts = ring
            .submit_analog_chain(
                SexGpuTarget::AmdPm4,
                3,
                slots,
                iova_base,
                50,
                &CompositeSignalParams::default(),
            )
            .expect("non-overlapping 5-slot chain should lend cleanly");
        assert_eq!(ring.active_loans(), 5);
        assert_eq!(pkts[3].fence_seq, 53);
        for idx in [0, 1, 2, 3, 4] {
            assert_eq!(ring.slots()[idx].state, DmaLoanState::Lent);
        }

        // Clean return restores all 5 slots to Free.
        ring.complete_analog_chain(slots, true).unwrap();
        assert_eq!(ring.active_loans(), 0);
        assert_eq!(ring.lent_bytes(), 0);

        // Unconfirmed return quarantines permanently.
        let _ = ring
            .submit_analog_chain(
                SexGpuTarget::IntelBlit,
                3,
                slots,
                iova_base,
                60,
                &CompositeSignalParams::default(),
            )
            .unwrap();
        ring.complete_analog_chain(slots, false).unwrap();
        assert_eq!(ring.active_loans(), 0);
        assert_eq!(ring.quarantined_loans(), 5);
        assert_eq!(ring.slots()[0].state, DmaLoanState::QuarantinedUncertain);
    }

    #[test]
    fn enqueue_paced_frame_records_rt_pacer_verdict() {
        let mut ring = SexMediaRing::new(4).unwrap();
        let mut pacer = SexRtPacer::new(RtCadence::Video60, 2_000);
        let e0 = MediaRingEntry {
            buffer_va: 0x1000_0000,
            byte_len: 1920 * 1080 * 4,
            pku_cap_slot: 4,
            kind: MediaPayloadKind::VideoFrame,
            flags: 0,
            sender_domain: 1,
            sequence: 0,
            epoch: 1,
            pts_ns: 0,
        };
        let v = enqueue_paced_frame(&mut ring, &mut pacer, e0, 3_500).unwrap();
        assert_eq!(v, PacingVerdict::OnTime { slack_us: 13_167 });
        assert_eq!(ring.len(), 1);
        assert_eq!(pacer.on_time_ticks, 1);
    }
}
