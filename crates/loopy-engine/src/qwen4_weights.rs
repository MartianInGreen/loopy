//! Qwen4-35B-A3B (`qwen4exp`) weights on Metal: zero-copy views of the GGUF mmap.
//!
//! Every GPU tensor is read in place from the GGUF file. The GPU set (about 11.8 GiB for the
//! IQ2_XS file) is split into no-copy `MTLBuffer` chunks of at most `min(maxBufferLength, 8 GiB)`,
//! and the per-layer token embedding table (PLE, `per_layer_token_embd.*`) is never wrapped: the
//! CPU gathers its rows per token (`Qwen4PleGather`). See `docs/qwen4_metal_port.md` section 3.

use std::any::Any;
use std::path::Path;
use std::sync::Arc;

use loopy_core::{ParamStats, Qwen4Config};
use loopy_gguf::{GgufFile, TensorInfo};
use loopy_metal::qwen4_quant::{Q4MoeWeights, Q4Weight};
use loopy_metal::{align_down, align_up, BufferView, MetalBuffer, MetalDevice, PipelineCache, QuantType, ResidencySet};

use crate::error::{EngineError, Result};

/// Largest gap between two GPU tensors that still shares one chunk. The PLE table (10.7 GiB)
/// sits between the output head and `token_embd`, so it always splits the set.
const CHUNK_GAP_SPLIT: usize = 64 << 20;
const MAX_CHUNK: usize = 8 << 30;

/// One raw GGUF tensor on the GPU.
#[derive(Clone, Debug)]
pub struct Qwen4Tensor {
    pub view: BufferView,
    pub ty: QuantType,
    /// `ne0` (input dim / row length), `ne1` (rows), `ne2` (experts) of the GGUF tensor.
    pub ne: [usize; 3],
}

impl Qwen4Tensor {
    pub fn cols(&self) -> u32 {
        self.ne[0] as u32
    }

    pub fn rows(&self) -> u32 {
        self.ne[1] as u32
    }

    pub fn q4w(&self) -> Q4Weight {
        Q4Weight { view: self.view.clone(), ty: self.ty }
    }
}

/// Hyper-connection pre-mix weights (`hc_{attn,ffn}_*`, `output_hc_*`, `nextn.hc_head_*`).
#[derive(Clone, Debug)]
pub struct Qwen4HcWeights {
    /// F32 `[hc_dim]`.
    pub norm: BufferView,
    /// `[hc_dim -> n_out]`: `n_lr + hc` rows (merged down + inject) or `n_lr` rows (heads).
    pub down: Qwen4Tensor,
    /// `[n_lr -> hc_dim]`.
    pub up: Qwen4Tensor,
}

#[derive(Clone, Debug)]
pub struct Qwen4GdnWeights {
    /// `attn_qkv_gate` `[d -> 12288]`.
    pub qkvz: Qwen4Tensor,
    /// `ssm_beta_alpha` `[d -> 64]`.
    pub ba: Qwen4Tensor,
    /// F32 `[8192][4]`.
    pub conv1d: BufferView,
    pub dt_bias: BufferView,
    pub ssm_a: BufferView,
    pub ssm_norm: BufferView,
    pub ssm_out: Qwen4Tensor,
}

#[derive(Clone, Debug)]
pub struct Qwen4IndexerWeights {
    pub q_proj: Qwen4Tensor,
    pub k_proj: Qwen4Tensor,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
}

#[derive(Clone, Debug)]
pub struct Qwen4QsaWeights {
    pub q: Qwen4Tensor,
    pub k: Qwen4Tensor,
    pub v: Qwen4Tensor,
    pub q_norm: BufferView,
    pub k_norm: BufferView,
    pub o: Qwen4Tensor,
    /// `Some` when the layer has indexer weights and `compress_ratio > 0`.
    pub indexer: Option<Qwen4IndexerWeights>,
}

#[derive(Clone, Debug)]
pub enum Qwen4AttnWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

#[derive(Clone, Debug)]
pub struct Qwen4PleWeights {
    pub key: Qwen4Tensor,
    pub value: Qwen4Tensor,
    pub norm_key: BufferView,
    pub norm_query: BufferView,
    pub norm_conv: BufferView,
    /// BF16 `[8192][4]`.
    pub conv1d: BufferView,
}

#[derive(Clone, Debug)]
pub struct Qwen4MoeLayerWeights {
    /// F32 router `[d -> n_experts]`.
    pub router: BufferView,
    pub moe: Q4MoeWeights,
}

#[derive(Clone, Debug)]
pub struct Qwen4LayerWeights {
    pub hc_attn: Qwen4HcWeights,
    pub hc_ffn: Qwen4HcWeights,
    pub attn: Qwen4AttnWeights,
    pub moe: Qwen4MoeLayerWeights,
    pub ple: Option<Qwen4PleWeights>,
}

#[derive(Clone, Debug)]
pub struct Qwen4MtpWeights {
    pub enorm: BufferView,
    pub hnorm: BufferView,
    pub eh_proj: Qwen4Tensor,
    pub layer: Qwen4LayerWeights,
    pub hc_head: Qwen4HcWeights,
}

/// GPU chunk of the GGUF mmap.
#[derive(Debug)]
struct Chunk {
    /// Absolute file offset of the chunk start (page aligned).
    start: usize,
    end: usize,
    buffer: Arc<MetalBuffer>,
}

pub struct Qwen4Weights {
    gguf: Arc<GgufFile>,
    config: Qwen4Config,
    param_stats: ParamStats,
    device: MetalDevice,
    pipelines: Arc<PipelineCache>,
    residency: Option<ResidencySet>,
    chunks: Vec<Chunk>,
    gpu_bytes: usize,
    pub token_embd: Qwen4Tensor,
    pub output: Qwen4Tensor,
    pub output_hc: Qwen4HcWeights,
    pub layers: Vec<Qwen4LayerWeights>,
    pub mtp: Option<Qwen4MtpWeights>,
}

fn is_cpu_only(name: &str) -> bool {
    name.starts_with("per_layer_token_embd")
}

impl Qwen4Weights {
    pub fn load_from_gguf(device: MetalDevice, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::load_from_gguf_file(device, gguf)
    }

    pub fn load_from_gguf_file(device: MetalDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        let config = Qwen4Config::from_gguf(&gguf)?;
        let param_stats = config.estimate_params(&gguf);
        let (chunks, gpu_bytes) = Self::map_chunks(&device, &gguf)?;

        let residency = if std::env::var("LOOPY_QWEN4_RESIDENCY").map_or(true, |v| v != "0") {
            match device.new_residency_set(chunks.len().max(1), Some("qwen4_weights")) {
                Ok(rs) => {
                    rs.add_buffers(chunks.iter().map(|c| c.buffer.as_ref()));
                    rs.commit();
                    rs.request_residency();
                    Some(rs)
                }
                Err(e) => {
                    if std::env::var_os("LOOPY_VERBOSE").is_some() {
                        eprintln!("[loopy] qwen4: residency set unavailable ({e}), running without");
                    }
                    None
                }
            }
        } else {
            None
        };

        let pipelines = Arc::new(PipelineCache::new(device.clone()));
        let l = Loader { gguf: &gguf, chunks: &chunks, config: &config };
        let token_embd = l.tensor("token_embd.weight")?;
        let output = match gguf.tensor("output.weight") {
            Some(_) => l.tensor("output.weight")?,
            None => token_embd.clone(),
        };
        let output_hc = l.hc("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")?;
        let mut layers = Vec::with_capacity(config.n_trunk_layers);
        for il in 0..config.n_trunk_layers {
            layers.push(l.layer(il)?);
        }
        let mtp = if config.has_mtp() {
            let m = config.n_trunk_layers;
            Some(Qwen4MtpWeights {
                enorm: l.f32_view(&format!("blk.{m}.nextn.enorm.weight"))?,
                hnorm: l.f32_view(&format!("blk.{m}.nextn.hnorm.weight"))?,
                eh_proj: l.tensor(&format!("blk.{m}.nextn.eh_proj.weight"))?,
                layer: l.layer(m)?,
                hc_head: l.hc(
                    &format!("blk.{m}.nextn.hc_head_norm.weight"),
                    &format!("blk.{m}.nextn.hc_head_down.weight"),
                    &format!("blk.{m}.nextn.hc_head_up.weight"),
                )?,
            })
        } else {
            None
        };
        Ok(Self {
            gguf: gguf.clone(),
            config: config.clone(),
            param_stats,
            device,
            pipelines,
            residency,
            chunks,
            gpu_bytes,
            token_embd,
            output,
            output_hc,
            layers,
            mtp,
        })
    }

    /// Splits the GPU tensors into no-copy chunks (see the module docs).
    fn map_chunks(device: &MetalDevice, gguf: &Arc<GgufFile>) -> Result<(Vec<Chunk>, usize)> {
        let page = device.page_size().max(16384);
        let max_len = align_down(device.max_buffer_length().min(MAX_CHUNK), page) - page;
        let data_off = gguf.data_offset();
        let mut ts: Vec<&TensorInfo> = gguf.tensors().iter().filter(|t| !is_cpu_only(&t.name)).collect();
        ts.sort_by_key(|t| t.byte_offset);
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut gpu_bytes = 0usize;
        for t in ts {
            let s = data_off + t.byte_offset as usize;
            let e = s + t.byte_size;
            gpu_bytes += t.byte_size;
            match ranges.last_mut() {
                Some((cs, ce))
                    if s <= *ce + CHUNK_GAP_SPLIT && align_up(e, page) - align_down(*cs, page) <= max_len =>
                {
                    *ce = (*ce).max(e);
                }
                _ => ranges.push((s, e)),
            }
        }
        let raw = gguf.raw_bytes();
        let owner: Arc<dyn Any + Send + Sync> = gguf.clone();
        let mut chunks = Vec::with_capacity(ranges.len());
        for (i, (s, e)) in ranges.into_iter().enumerate() {
            let start = align_down(s, page);
            let end = align_up(e, page).min(align_up(raw.len(), page));
            // Safety: the GGUF mmap is read-only and lives as long as `owner`.
            let buffer = unsafe {
                device.wrap_bytes_nocopy_raw(
                    raw.as_ptr().add(start),
                    end - start,
                    Some(owner.clone()),
                    Some(&format!("qwen4_weights_{i}")),
                )?
            };
            chunks.push(Chunk { start, end, buffer });
        }
        if std::env::var_os("LOOPY_VERBOSE").is_some() {
            for c in &chunks {
                eprintln!(
                    "[loopy] qwen4 weight chunk {:#x}..{:#x} ({:.2} GiB)",
                    c.start,
                    c.end,
                    (c.end - c.start) as f64 / (1u64 << 30) as f64
                );
            }
        }
        Ok((chunks, gpu_bytes))
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn pipelines(&self) -> &Arc<PipelineCache> {
        &self.pipelines
    }

    pub fn residency_set(&self) -> Option<&ResidencySet> {
        self.residency.as_ref()
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Bytes of GGUF tensors mapped for the GPU.
    pub fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    pub fn active_bytes_per_token(&self) -> usize {
        self.param_stats.active_bytes_per_token
    }

    pub fn buffer_count(&self) -> usize {
        self.chunks.len()
    }
}

struct Loader<'a> {
    gguf: &'a Arc<GgufFile>,
    chunks: &'a [Chunk],
    config: &'a Qwen4Config,
}

impl Loader<'_> {
    fn info(&self, name: &str) -> Result<&TensorInfo> {
        Ok(self.gguf.require_tensor(name)?)
    }

    fn view_of(&self, info: &TensorInfo) -> Result<BufferView> {
        let s = self.gguf.data_offset() + info.byte_offset as usize;
        let e = s + info.byte_size;
        let c = self
            .chunks
            .iter()
            .find(|c| c.start <= s && e <= c.end)
            .ok_or_else(|| EngineError::TensorError {
                name: info.name.clone(),
                reason: "tensor is not inside a GPU weight chunk".into(),
            })?;
        Ok(c.buffer.view(s - c.start, info.byte_size))
    }

    pub fn tensor(&self, name: &str) -> Result<Qwen4Tensor> {
        let info = self.info(name)?;
        let ty = QuantType::try_from(info.ggml_type).map_err(|e| EngineError::TensorError {
            name: name.to_string(),
            reason: format!("{e}"),
        })?;
        Ok(Qwen4Tensor {
            view: self.view_of(info)?,
            ty,
            ne: [info.dims[0] as usize, info.dims[1].max(1) as usize, info.dims[2].max(1) as usize],
        })
    }

    fn f32_view(&self, name: &str) -> Result<BufferView> {
        let t = self.tensor(name)?;
        if t.ty != QuantType::F32 {
            return Err(EngineError::TensorError { name: name.into(), reason: format!("expected F32, got {:?}", t.ty) });
        }
        Ok(t.view)
    }

    fn hc(&self, norm: &str, down: &str, up: &str) -> Result<Qwen4HcWeights> {
        Ok(Qwen4HcWeights { norm: self.f32_view(norm)?, down: self.tensor(down)?, up: self.tensor(up)? })
    }

    fn layer(&self, il: usize) -> Result<Qwen4LayerWeights> {
        let cfg = &self.config;
        let lcfg = &cfg.layers[il];
        let p = |s: &str| format!("blk.{il}.{s}");
        let hc_attn = self.hc(&p("hc_attn_norm.weight"), &p("hc_attn_down_inject.weight"), &p("hc_attn_up.weight"))?;
        let hc_ffn = self.hc(&p("hc_ffn_norm.weight"), &p("hc_ffn_down_inject.weight"), &p("hc_ffn_up.weight"))?;
        let attn = if lcfg.is_recurrent {
            Qwen4AttnWeights::Gdn(Qwen4GdnWeights {
                qkvz: self.tensor(&p("attn_qkv_gate.weight"))?,
                ba: self.tensor(&p("ssm_beta_alpha.weight"))?,
                conv1d: self.f32_view(&p("ssm_conv1d.weight"))?,
                dt_bias: self.f32_view(&p("ssm_dt.bias"))?,
                ssm_a: self.f32_view(&p("ssm_a"))?,
                ssm_norm: self.f32_view(&p("ssm_norm.weight"))?,
                ssm_out: self.tensor(&p("ssm_out.weight"))?,
            })
        } else {
            let indexer = if lcfg.compress_ratio > 0 && self.gguf.tensor(&p("indexer.q_proj.weight")).is_some() {
                Some(Qwen4IndexerWeights {
                    q_proj: self.tensor(&p("indexer.q_proj.weight"))?,
                    k_proj: self.tensor(&p("indexer.k_proj.weight"))?,
                    q_norm: self.f32_view(&p("indexer.q_norm.weight"))?,
                    k_norm: self.f32_view(&p("indexer.k_norm.weight"))?,
                })
            } else {
                None
            };
            Qwen4AttnWeights::Qsa(Qwen4QsaWeights {
                q: self.tensor(&p("attn_q.weight"))?,
                k: self.tensor(&p("attn_k.weight"))?,
                v: self.tensor(&p("attn_v.weight"))?,
                q_norm: self.f32_view(&p("attn_q_norm.weight"))?,
                k_norm: self.f32_view(&p("attn_k_norm.weight"))?,
                o: self.tensor(&p("attn_output.weight"))?,
                indexer,
            })
        };
        let gate = self.tensor(&p("ffn_gate_exps.weight"))?;
        let up = self.tensor(&p("ffn_up_exps.weight"))?;
        let down = self.tensor(&p("ffn_down_exps.weight"))?;
        let sh_gate = self.tensor(&p("ffn_gate_shexp.weight"))?;
        let sh_up = self.tensor(&p("ffn_up_shexp.weight"))?;
        let sh_down = self.tensor(&p("ffn_down_shexp.weight"))?;
        if gate.ty != up.ty || sh_gate.ty != sh_up.ty || sh_gate.ty != sh_down.ty {
            return Err(EngineError::Unsupported(format!(
                "layer {il}: gate/up or shared expert types differ ({:?}/{:?}, {:?}/{:?}/{:?})",
                gate.ty, up.ty, sh_gate.ty, sh_up.ty, sh_down.ty
            )));
        }
        if cfg.shared_expert_ff != cfg.expert_ff {
            return Err(EngineError::Unsupported("shared expert ff != expert ff".into()));
        }
        let moe = Qwen4MoeLayerWeights {
            router: self.f32_view(&p("ffn_gate_inp.weight"))?,
            moe: Q4MoeWeights {
                gate_exps: gate.view.clone(),
                up_exps: up.view.clone(),
                down_exps: down.view.clone(),
                gu_ty: gate.ty,
                down_ty: down.ty,
                sh_gate: sh_gate.view.clone(),
                sh_up: sh_up.view.clone(),
                sh_down: sh_down.view.clone(),
                sh_ty: sh_gate.ty,
                sh_inp: self.f32_view(&p("ffn_gate_inp_shexp.weight"))?,
                d: cfg.hidden_size as u32,
                ff: cfg.expert_ff as u32,
                n_experts: cfg.n_experts as u32,
                top_k: cfg.n_experts_used as u32,
            },
        };
        let ple = if lcfg.has_ple {
            Some(Qwen4PleWeights {
                key: self.tensor(&p("ple_key.weight"))?,
                value: self.tensor(&p("ple_value.weight"))?,
                norm_key: self.f32_view(&p("ple_norm_key.weight"))?,
                norm_query: self.f32_view(&p("ple_norm_query.weight"))?,
                norm_conv: self.f32_view(&p("ple_norm_conv.weight"))?,
                conv1d: self.tensor(&p("ple_conv1d.weight"))?.view,
            })
        } else {
            None
        };
        Ok(Qwen4LayerWeights { hc_attn, hc_ffn, attn, moe, ple })
    }
}
