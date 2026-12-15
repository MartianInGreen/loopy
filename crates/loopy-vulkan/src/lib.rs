//! Native Vulkan matrix projections for Loopy's Inkling 2 forward pass.
mod device;
use anyhow::{ensure, Result};
use loopy_core::{inkling2_cpu_ref::InklingProjections, CoreError};
use loopy_gguf::{
    iq_grids::*,
    quant::{f8_e4m3_to_fp32, ue4m3_to_fp32_half, KVALUES_MXFP4},
    GgmlType, GgufFile,
};
use std::sync::{Arc, Mutex};

// Keep in sync with the offsets in matvec.comp. Expand once rather than
// unpacking each grid entry on every invocation.
fn tables() -> Vec<f32> {
    let mut t: Vec<_> = KSIGNS_IQ2XS.iter().map(|&v| v as f32).collect();
    t.extend(
        IQ2XS_GRID
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .map(f32::from),
    );
    t.extend(
        IQ2S_GRID
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .map(f32::from),
    );
    t.extend(
        IQ3XXS_GRID
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .map(f32::from),
    );
    t.extend(
        IQ3S_GRID
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .map(f32::from),
    );
    t.extend(KVALUES_IQ4NL.into_iter().map(f32::from));
    t.extend(KVALUES_MXFP4.into_iter().map(f32::from));
    assert_eq!(t.len(), 15520);
    t.extend((0..=255).map(ue4m3_to_fp32_half));
    t.extend((0..=255).map(f8_e4m3_to_fp32));
    t
}

pub struct Vulkan {
    // Pin the original mapping for the lifetime of the offset-keyed weight cache.
    source: Arc<GgufFile>,
    gpu: Mutex<device::Gpu>,
}
impl Vulkan {
    pub fn new(source: Arc<GgufFile>, index: usize) -> Result<Self> {
        Ok(Self {
            source,
            gpu: Mutex::new(device::Gpu::new(index, &tables())?),
        })
    }
    pub fn stats(&self) -> (usize, usize) {
        self.gpu.lock().unwrap().stats()
    }
    fn dispatch(
        &self,
        ty: GgmlType,
        data: &[u8],
        cols: usize,
        ids: &[usize],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        use GgmlType::*;
        ensure!(
            matches!(
                ty,
                F32 | F16
                    | BF16
                    | F8_E4M3
                    | Q8_0
                    | Q3_K
                    | Q4_K
                    | Q5_K
                    | Q6_K
                    | IQ2_XS
                    | IQ2_S
                    | IQ3_S
                    | IQ3_XXS
                    | IQ4_NL
                    | NVFP4
            ),
            "unsupported Vulkan projection {ty:?}"
        );
        let source = self.source.gguf_data_slice().as_ptr_range();
        let range = data.as_ptr_range();
        ensure!(
            range.start >= source.start && range.end <= source.end,
            "weights from another GGUF"
        );
        ensure!(
            !ids.is_empty()
                && ids.len() <= 16
                && out.len().is_multiple_of(ids.len())
                && !out.is_empty(),
            "invalid expert count or output shape"
        );
        ensure!(
            cols > 0 && cols <= 262144 && (x.len() == cols || x.len() == cols * ids.len()),
            "invalid projection input shape"
        );
        ensure!(
            out.len() <= 262144 && x.len() <= 262144 && data.len() <= u32::MAX as usize,
            "projection exceeds device limits"
        );
        let rows = out.len() / ids.len();
        let stride = ty.row_byte_size(cols as u64)?;
        let count = data.len() / (rows * stride);
        ensure!(ids.iter().all(|&id| id < count), "expert outside tensor");
        let mut params = [0u32; 20];
        params[..4].copy_from_slice(&[
            cols as u32,
            rows as u32,
            stride as u32,
            if x.len() == cols { 0 } else { cols as u32 },
        ]);
        for (dst, &id) in params[4..].iter_mut().zip(ids) {
            *dst = id as u32;
        }
        self.gpu
            .lock()
            .unwrap()
            .run(ty as u32, data, &params, ids.len() as u32, x, out)
    }
}
impl InklingProjections for Vulkan {
    fn project(
        &self,
        ty: GgmlType,
        data: &[u8],
        cols: usize,
        ids: &[usize],
        x: &[f32],
        out: &mut [f32],
    ) -> loopy_core::Result<()> {
        self.dispatch(ty, data, cols, ids, x, out)
            .map_err(|e| CoreError::InvalidArgument(format!("Vulkan {ty:?}: {e:#}")))
    }
}
