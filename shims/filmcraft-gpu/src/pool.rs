//! Persistent VRAM Buffer Pool (`VramPool`) for desktop `wgpu` compute passes.
//!
//! Caches and reuses persistent `wgpu::Buffer` slots (`uniform`, `src_a`, `src_b`, `dst`,
//! `readback`, `lut`, `yuv`, `intermediate_a`, `intermediate_b`, `history_analog`,
//! `history_datamosh`, `prev_interlace`) by byte capacity so repeated 60/120 fps frames
//! allocate **0** GPU buffers on the steady-state hot path and stacked temporal effects never
//! collide.

#![forbid(unsafe_code)]

struct Slot {
    buffer: wgpu::Buffer,
    capacity: u64,
}

/// Persistent GPU buffer pool for zero-allocation steady-state frame processing.
#[derive(Default)]
pub struct VramPool {
    uniform: Option<Slot>,
    src_a: Option<Slot>,
    src_b: Option<Slot>,
    dst: Option<Slot>,
    readback: Option<Slot>,
    lut: Option<Slot>,
    yuv: Option<Slot>,
    intermediate_a: Option<Slot>,
    intermediate_b: Option<Slot>,
    history_analog: [Option<Slot>; 2],
    history_analog_read_idx: usize,
    history_analog_populated: bool,
    history_analog_dims: (u32, u32),
    history_datamosh: Option<Slot>,
    history_datamosh_populated: bool,
    history_datamosh_dims: (u32, u32),
    prev_interlace: Option<Slot>,
    prev_interlace_populated: bool,
    prev_interlace_dims: (u32, u32),
    pub pool_hits: u64,
    pub pool_misses: u64,
}

impl VramPool {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn align_capacity(min_bytes: u64) -> u64 {
        let clamped = min_bytes.max(16);
        (clamped + 15) & !15
    }

    fn ensure_slot(
        slot: &mut Option<Slot>,
        hits: &mut u64,
        misses: &mut u64,
        device: &wgpu::Device,
        label: &str,
        usage: wgpu::BufferUsages,
        min_bytes: u64,
    ) -> bool {
        let required = Self::align_capacity(min_bytes);
        if let Some(existing) = slot.as_ref()
            && existing.capacity >= required
        {
            *hits += 1;
            return false;
        }
        *misses += 1;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: required,
            usage,
            mapped_at_creation: false,
        });
        *slot = Some(Slot { buffer, capacity: required });
        true
    }

    pub fn ensure_uniform(&mut self, device: &wgpu::Device, min_bytes: u64) {
        Self::ensure_slot(
            &mut self.uniform,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_uniform",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
    }

    pub fn ensure_src_a(&mut self, device: &wgpu::Device, min_bytes: u64) {
        Self::ensure_slot(
            &mut self.src_a,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_src_a",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            min_bytes,
        );
    }

    pub fn ensure_src_b(&mut self, device: &wgpu::Device, min_bytes: u64) {
        Self::ensure_slot(
            &mut self.src_b,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_src_b",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
    }

    pub fn ensure_dst(&mut self, device: &wgpu::Device, min_bytes: u64) {
        Self::ensure_slot(
            &mut self.dst,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_dst",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
    }

    pub fn ensure_readback(&mut self, device: &wgpu::Device, min_bytes: u64) {
        Self::ensure_slot(
            &mut self.readback,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_readback",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
    }

    pub fn ensure_lut(&mut self, device: &wgpu::Device, min_bytes: u64) {
        Self::ensure_slot(
            &mut self.lut,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_lut",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
    }

    pub fn ensure_yuv(&mut self, device: &wgpu::Device, min_bytes: u64) {
        Self::ensure_slot(
            &mut self.yuv,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_yuv",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
    }

    pub fn ensure_intermediate_a(&mut self, device: &wgpu::Device, min_bytes: u64) {
        Self::ensure_slot(
            &mut self.intermediate_a,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_intermediate_a",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
    }

    pub fn ensure_intermediate_b(&mut self, device: &wgpu::Device, min_bytes: u64) {
        Self::ensure_slot(
            &mut self.intermediate_b,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_intermediate_b",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
    }

    pub fn ensure_history_analog(&mut self, device: &wgpu::Device, min_bytes: u64, width: u32, height: u32) {
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let reallocated_0 = Self::ensure_slot(
            &mut self.history_analog[0],
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_history_analog_0",
            usage,
            min_bytes,
        );
        let reallocated_1 = Self::ensure_slot(
            &mut self.history_analog[1],
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_history_analog_1",
            usage,
            min_bytes,
        );
        if reallocated_0 || reallocated_1 || self.history_analog_dims != (width, height) {
            self.history_analog_populated = false;
            self.history_analog_read_idx = 0;
            self.history_analog_dims = (width, height);
        }
    }

    pub fn ensure_history_datamosh(&mut self, device: &wgpu::Device, min_bytes: u64, width: u32, height: u32) {
        let reallocated = Self::ensure_slot(
            &mut self.history_datamosh,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_history_datamosh",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
        if reallocated || self.history_datamosh_dims != (width, height) {
            self.history_datamosh_populated = false;
            self.history_datamosh_dims = (width, height);
        }
    }

    pub fn ensure_prev_interlace(&mut self, device: &wgpu::Device, min_bytes: u64, width: u32, height: u32) {
        let reallocated = Self::ensure_slot(
            &mut self.prev_interlace,
            &mut self.pool_hits,
            &mut self.pool_misses,
            device,
            "splicy_pool_prev_interlace",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            min_bytes,
        );
        if reallocated || self.prev_interlace_dims != (width, height) {
            self.prev_interlace_populated = false;
            self.prev_interlace_dims = (width, height);
        }
    }

    pub fn reset_analog_history(&mut self) {
        self.history_analog_populated = false;
        self.history_analog_read_idx = 0;
    }

    pub fn reset_datamosh_history(&mut self) {
        self.history_datamosh_populated = false;
    }

    pub fn reset_prev_interlace(&mut self) {
        self.prev_interlace_populated = false;
    }

    pub fn is_analog_history_populated(&self) -> bool {
        self.history_analog_populated
    }

    pub fn flip_analog_history(&mut self) {
        self.history_analog_read_idx ^= 1;
        self.history_analog_populated = true;
    }

    pub fn history_analog_pair(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer)> {
        let read_i = self.history_analog_read_idx & 1;
        let write_i = read_i ^ 1;
        let r = self.history_analog[read_i].as_ref()?;
        let w = self.history_analog[write_i].as_ref()?;
        Some((&r.buffer, &w.buffer))
    }

    pub fn is_datamosh_history_populated(&self) -> bool {
        self.history_datamosh_populated
    }

    pub fn mark_datamosh_history_populated(&mut self) {
        self.history_datamosh_populated = true;
    }

    pub fn is_prev_interlace_populated(&self) -> bool {
        self.prev_interlace_populated
    }

    pub fn mark_prev_interlace_populated(&mut self) {
        self.prev_interlace_populated = true;
    }

    pub fn uniform(&self) -> Option<&wgpu::Buffer> {
        self.uniform.as_ref().map(|s| &s.buffer)
    }

    pub fn src_a(&self) -> Option<&wgpu::Buffer> {
        self.src_a.as_ref().map(|s| &s.buffer)
    }

    pub fn src_b(&self) -> Option<&wgpu::Buffer> {
        self.src_b.as_ref().map(|s| &s.buffer)
    }

    pub fn dst(&self) -> Option<&wgpu::Buffer> {
        self.dst.as_ref().map(|s| &s.buffer)
    }

    pub fn readback(&self) -> Option<&wgpu::Buffer> {
        self.readback.as_ref().map(|s| &s.buffer)
    }

    pub fn lut(&self) -> Option<&wgpu::Buffer> {
        self.lut.as_ref().map(|s| &s.buffer)
    }

    pub fn yuv(&self) -> Option<&wgpu::Buffer> {
        self.yuv.as_ref().map(|s| &s.buffer)
    }

    pub fn intermediate_a(&self) -> Option<&wgpu::Buffer> {
        self.intermediate_a.as_ref().map(|s| &s.buffer)
    }

    pub fn intermediate_b(&self) -> Option<&wgpu::Buffer> {
        self.intermediate_b.as_ref().map(|s| &s.buffer)
    }

    pub fn history_datamosh(&self) -> Option<&wgpu::Buffer> {
        self.history_datamosh.as_ref().map(|s| &s.buffer)
    }

    pub fn prev_interlace(&self) -> Option<&wgpu::Buffer> {
        self.prev_interlace.as_ref().map(|s| &s.buffer)
    }
}
