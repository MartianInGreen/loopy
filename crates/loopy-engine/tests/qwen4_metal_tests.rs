//! Metal Qwen4 engine checks on the real model. Each test needs `LOOPY_QWEN4_GGUF` and skips
//! without it. Run on the Mac box under the GPU lock, one test at a time:
//! `cargo test --release -p loopy-engine --test qwen4_metal_tests -- --test-threads=1 --nocapture`.
#![cfg(target_os = "macos")]

use std::sync::Arc;

use loopy_engine::{EngineConfig, MetalQwen4Engine, Qwen4Weights, SamplingMode};
use loopy_metal::MetalDevice;

fn weights() -> Option<Arc<Qwen4Weights>> {
    let path = std::env::var("LOOPY_QWEN4_GGUF").ok()?;
    let dev = MetalDevice::system_default().unwrap();
    Some(Arc::new(Qwen4Weights::load_from_gguf(dev, path).unwrap()))
}

/// Prompt token ids of a bench prompt, from the llama.cpp baseline JSON.
fn prompt_tokens(id: &str) -> Vec<u32> {
    let path = std::env::var("LOOPY_QWEN4_BASELINE")
        .unwrap_or_else(|_| "../../bench/results/mac/llama_qwen4_mac_baseline.json".into());
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    v["reference_prompts"][id]["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn engine(w: &Arc<Qwen4Weights>, chunk: usize) -> MetalQwen4Engine {
    std::env::set_var("LOOPY_QWEN4_PREFILL_CHUNK", chunk.to_string());
    std::env::set_var("LOOPY_QWEN4_DEBUG_TAPS", "1");
    MetalQwen4Engine::new(w.clone(), EngineConfig::default()).unwrap()
}

fn rel_diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (x as f64 - y as f64).abs();
        num += d * d;
        den += (y as f64) * (y as f64);
        max = max.max(d);
    }
    ((num / den.max(1e-30)).sqrt(), max)
}

/// Prefill (GEMM path) against 16-token windows (decode kernels), layer by layer, on the last
/// prompt token. Both are f32; a real bug shows up as a jump in one block.
#[test]
fn prefill_matches_window_path_per_layer() {
    let Some(w) = weights() else { return };
    let id = std::env::var("LOOPY_QWEN4_PROMPT").unwrap_or_else(|_| "code_refactor".into());
    let toks = prompt_tokens(&id);
    let mut seq = engine(&w, 16);
    let a = seq.prefill(&toks, SamplingMode::Logits).unwrap();
    let taps_a = seq.read_debug_taps().unwrap();
    drop(seq);
    let mut pf = engine(&w, 512);
    let b = pf.prefill(&toks, SamplingMode::Logits).unwrap();
    let taps_b = pf.read_debug_taps().unwrap();
    println!("{id}: {} tokens, window path next {} / prefill path next {}", toks.len(), a.next_token_id, b.next_token_id);
    for (i, (ta, tb)) in taps_a.iter().zip(&taps_b).enumerate() {
        let (rel, max) = rel_diff(tb, ta);
        let kind = if i == taps_a.len() - 1 { "head".to_string() } else { format!("L{} {}", i / 2, if i % 2 == 0 { "attn" } else { "ffn" }) };
        println!("tap {i:3} {kind:<10} rel {rel:.3e} max {max:.3e}");
    }
    let (rel, _) = rel_diff(b.logits.as_ref().unwrap(), a.logits.as_ref().unwrap());
    println!("logits rel {rel:.3e}");
}

/// All-token `res_hc` after each of the first layers: prefill kernels vs decode kernels
/// (`LOOPY_QWEN4_PF_SEQ=all`) on one chunk. Prints the worst tokens per layer.
#[test]
fn prefill_vs_seq_all_tokens() {
    let Some(w) = weights() else { return };
    let id = std::env::var("LOOPY_QWEN4_PROMPT").unwrap_or_else(|_| "code_refactor".into());
    let toks = prompt_tokens(&id);
    let max_layers: usize = std::env::var("LOOPY_QWEN4_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let hcd = w.config().hc_dim();
    for nl in 1..=max_layers {
        std::env::set_var("LOOPY_QWEN4_PF_SEQ", "all");
        let mut a = engine(&w, 1024);
        let (ra, _) = a.debug_trunk_res_hc(&toks, nl).unwrap();
        drop(a);
        std::env::set_var("LOOPY_QWEN4_PF_SEQ", "");
        let mut b = engine(&w, 1024);
        let (rb, _) = b.debug_trunk_res_hc(&toks, nl).unwrap();
        drop(b);
        let mut per: Vec<(f64, usize)> = (0..toks.len())
            .map(|t| (rel_diff(&rb[t * hcd..(t + 1) * hcd], &ra[t * hcd..(t + 1) * hcd]).0, t))
            .collect();
        per.sort_by(|x, y| y.0.total_cmp(&x.0));
        let (all, _) = rel_diff(&rb, &ra);
        println!("layers {nl}: all rel {all:.3e}; worst tokens {:?}", &per[..6].iter().map(|(r, t)| format!("{t}:{r:.2e}")).collect::<Vec<_>>());
    }
}

/// Router probabilities of one token at one layer, from the FFN input `cur` of the decode-kernel
/// path and of the prefill path (`LOOPY_QWEN4_TOKEN`, `LOOPY_QWEN4_LAYER`).
#[test]
fn router_near_tie_probe() {
    let Some(w) = weights() else { return };
    let id = std::env::var("LOOPY_QWEN4_PROMPT").unwrap_or_else(|_| "code_refactor".into());
    let toks = prompt_tokens(&id);
    let tok: usize = std::env::var("LOOPY_QWEN4_TOKEN").ok().and_then(|v| v.parse().ok()).unwrap_or(47);
    let layer: usize = std::env::var("LOOPY_QWEN4_LAYER").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let d = w.config().hidden_size;
    let n_exp = w.config().n_experts;
    let gguf = w.gguf().clone();
    let router = gguf.dequantize_tensor(&format!("blk.{layer}.ffn_gate_inp.weight")).unwrap();
    for (label, seq) in [("decode kernels", "all"), ("prefill kernels", "")] {
        std::env::set_var("LOOPY_QWEN4_PF_SEQ", seq);
        let mut e = engine(&w, 1024);
        let (_, cur) = e.debug_trunk_res_hc(&toks, layer + 1).unwrap();
        let x = &cur[tok * d..(tok + 1) * d];
        let logits: Vec<f64> = (0..n_exp)
            .map(|r| (0..d).map(|i| router[r * d + i] as f64 * x[i] as f64).sum())
            .collect();
        let m = logits.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = logits.iter().map(|l| (l - m).exp()).sum();
        let mut p: Vec<(f64, usize)> = logits.iter().enumerate().map(|(i, l)| ((l - m).exp() / z, i)).collect();
        p.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!(
            "{label}: token {tok} layer {layer} top10 {:?}",
            p[6..10].iter().map(|(v, i)| format!("{i}:{v:.12}")).collect::<Vec<_>>()
        );
    }
}

/// Per-layer `res_hc` taps of the last prompt token against `CpuQwen4Model` (f64 dot products,
/// f16 KV like the engine) on a short prompt (`short_qa` by default), for both the prefill
/// kernels and the decode kernels (16-token windows).
#[test]
fn taps_match_cpu_reference() {
    let Some(w) = weights() else { return };
    let id = std::env::var("LOOPY_QWEN4_PROMPT").unwrap_or_else(|_| "short_qa".into());
    let toks = prompt_tokens(&id);
    std::env::set_var("LOOPY_REF_KV_F16", "1");
    loopy_core::set_ref_compute(10, true);
    let cpu = loopy_core::CpuQwen4Model::from_gguf(w.gguf().clone()).unwrap();
    let mut st = loopy_core::CpuQwen4State::new(cpu.config());
    st.taps = Some(Vec::new());
    let outs = cpu.forward_tokens(&toks, 0, &mut st).unwrap();
    let ref_taps = st.taps.take().unwrap();
    let ref_logits = &outs.last().unwrap().logits;
    for (label, chunk) in [("prefill kernels", 512usize), ("decode kernels", 16)] {
        std::env::set_var("LOOPY_QWEN4_PF_SEQ", "");
        let mut e = engine(&w, chunk);
        let out = e.prefill(&toks, SamplingMode::Logits).unwrap();
        let taps = e.read_debug_taps().unwrap();
        let mut worst = (0.0f64, 0usize);
        for (i, (g, r)) in taps.iter().zip(&ref_taps).enumerate() {
            let (rel, _) = rel_diff(g, r);
            if rel > worst.0 {
                worst = (rel, i);
            }
            if i % 10 == 0 || i + 1 == taps.len() {
                println!("{label}: tap {i:3} rel {rel:.3e}");
            }
        }
        let (lrel, lmax) = rel_diff(out.logits.as_ref().unwrap(), ref_logits);
        println!("{label}: worst tap {} rel {:.3e}; logits rel {lrel:.3e} max {lmax:.3e}", worst.1, worst.0);
        assert!(worst.0 < 1e-3, "{label}: tap {} rel {:.3e}", worst.1, worst.0);
    }
}
