//! Persistent VRAM Buffer Pool (`VramPool`) for desktop `wgpu` compute passes.
//!
//! Caches and reuses persistent `wgpu::Buffer` slots (`uniform`, `src_a`, `src_b`, `dst`,
//! `readback`, `lut`, `yuv`) by byte capacity so repeated 60/120 fps frames allocate **0** GPU
//! buffers on the steady-state hot path.

#![forbid(unsafe_code)]

struct PoolSlot {
    buffer: wgpu::Buffer,
    capacity: u64,
}

/// Persistent GPU buffer pool for zero-allocation steady-state frame processing.
#[derive(Default)]
pub struct VramPool {
    uniform: Option<PoolSlot>,
    src_a: Option<PoolSlot>,
    src_b: Option<PoolSlot>,
    dst: Option<PoolSlot>,
    readback: Option<PoolSlot>,
    lut: Option<PoolSlot>,
    yuv: Option<PoolSlot>,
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
        slot: &mut Option<PoolSlot>,
        hits: &mut u64,
        misses: &mut u64,
        device: &wgpu::Device,
        label: &str,
        usage: wgpu::BufferUsages,
        min_bytes: u64,
    ) {
        let required = Self::align_capacity(min_bytes);
        if let Some(existing) = slot.as_ref()
            && existing.capacity >= required
        {
            *hits += 1;
            return;
        }
        *misses += 1;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: required,
            usage,
            mapped_at_creation: false,
        });
        *slot = Some(PoolSlot { buffer, capacity: required });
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
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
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
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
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
}
