#![cfg(not(target_os = "macos"))]
//! Batched Inkling 2 CUDA engine tests (F16 KV, FP8 KV, CUDA graph, B < 8 and B >= 8).

use std::sync::Arc;

use loopy_core::SamplingParams;
use loopy_engine::{
    BatchEngineConfig, BatchInkling2Engine, CudaInkling2Engine, Device, EngineConfig,
    GenerateConfig, Inkling2Weights, SamplingMode, SpecMode,
};
use loopy_gguf::{build_mini_inkling2_gguf, GgufFile, MiniInkling2Spec};

const LOGIT_TOL: f32 = 5e-2;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn test_tokens(n: usize, seed: usize, vocab: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 7 + 3 + seed * 13) % (vocab - 8)) as u32)
        .collect()
}

fn greedy_single_tokens(engine: &mut CudaInkling2Engine, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    let cfg = GenerateConfig {
        max_tokens,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        stop_token_ids: Vec::new(),
        eos_token_id: None,
        ..GenerateConfig::default()
    };
    let mut out_tokens = Vec::new();
    let res = engine
        .generate_with_callback(prompt, &cfg, |toks| {
            out_tokens.extend_from_slice(toks);
            true
        })
        .expect("single generate");
    assert_eq!(out_tokens, res.token_ids);
    res.token_ids
}

#[test]
fn test_inkling2_batch_matches_single_f16_kv() {
    let spec = MiniInkling2Spec::default();
    let gguf = Arc::new(
        GgufFile::from_bytes(build_mini_inkling2_gguf(&spec)).expect("parse synthetic gguf"),
    );
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Inkling2Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"),
    );

    let mut single = CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("single engine");

    let prompts = vec![
        test_tokens(5, 0, spec.vocab_size_unpadded),
        test_tokens(12, 1, spec.vocab_size_unpadded),
        test_tokens(20, 2, spec.vocab_size_unpadded),
        test_tokens(35, 3, spec.vocab_size_unpadded),
    ];
    let max_tokens = 8usize;

    let mut expected_tokens = Vec::with_capacity(prompts.len());
    let mut expected_logits = Vec::with_capacity(prompts.len());
    for p in &prompts {
        single.reset().expect("reset single");
        let pf = single.prefill(p, SamplingMode::Logits).expect("single prefill");
        expected_logits.push(pf.logits.expect("single logits"));
        expected_tokens.push(greedy_single_tokens(&mut single, p, max_tokens));
    }

    let mut batch = BatchInkling2Engine::with_fp8_kv(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 4,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        false,
    )
    .expect("batch engine f16 kv");

    // 1. Check B=1 with graph disabled and graph enabled against single prefill logits and decode.
    for graph_on in [false, true] {
        batch.set_graph_enabled(graph_on);
        batch.clear();
        let pf = batch
            .prefill_slot(0, &prompts[0], 0, SamplingMode::Logits)
            .expect("batch prefill b1");
        let blogits = pf.logits.as_ref().expect("batch logits");
        let diff = max_abs_diff(&expected_logits[0], blogits);
        assert!(diff < LOGIT_TOL, "graph={graph_on} short prefill logit diff {diff}");
        assert_eq!(pf.next_token_id, expected_tokens[0][0]);

        let mut gen = vec![pf.next_token_id];
        let mut cur = pf.next_token_id;
        for _ in 1..max_tokens {
            let step = batch.step_batch(&[(0, cur)]).expect("step b1");
            cur = step.slot_tokens[0].1;
            gen.push(cur);
        }
        assert_eq!(gen, expected_tokens[0], "b1 greedy mismatch (graph={graph_on})");
    }

    // 2. Check B=4 heterogeneous lengths (mix of <= 16 and > 16 fast prefill) with graph enabled.
    batch.set_graph_enabled(true);
    let p_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let stats = batch
        .generate_batch_greedy(&p_refs, max_tokens, None, &[], 0)
        .expect("generate_batch_greedy b4");
    assert_eq!(stats.streams.len(), 4);
    for (i, st) in stats.streams.iter().enumerate() {
        assert_eq!(
            st.generated, expected_tokens[i],
            "stream {i} (len={}) diverged from single-stream greedy",
            prompts[i].len()
        );
    }
}

#[test]
fn test_inkling2_batch_fp8_kv_and_b16() {
    let spec = MiniInkling2Spec::default();
    let gguf = Arc::new(
        GgufFile::from_bytes(build_mini_inkling2_gguf(&spec)).expect("parse synthetic gguf"),
    );
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Inkling2Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"),
    );

    let mut single = CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("single engine");

    let base_prompts: Vec<Vec<u32>> = (0..16)
        .map(|i| test_tokens(8 + (i % 4) * 9, i, spec.vocab_size_unpadded))
        .collect();
    let max_tokens = 6usize;

    let mut batch = BatchInkling2Engine::with_fp8_kv(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 16,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        true,
    )
    .expect("batch engine fp8 kv");
    assert!(batch.fp8_kv());
    batch.warmup().expect("warmup fp8 b16");

    // Verify long prompt fast prefill + FP8 quantization produces finite logits and close match.
    let long_p = test_tokens(28, 9, spec.vocab_size_unpadded);
    single.reset().expect("reset single");
    let single_pf = single.prefill(&long_p, SamplingMode::Logits).expect("single long");
    let batch_pf = batch
        .prefill_slot(0, &long_p, 0, SamplingMode::Logits)
        .expect("batch fp8 long");
    let bl = batch_pf.logits.as_ref().expect("fp8 logits");
    assert!(bl.iter().all(|v| v.is_finite()), "non-finite logits in fp8 prefill");
    let diff = max_abs_diff(single_pf.logits.as_ref().unwrap(), bl);
    assert!(diff < 0.25, "fp8 prefill logit drift {diff} too large");

    let p_refs: Vec<&[u32]> = base_prompts.iter().map(Vec::as_slice).collect();
    let stats = batch
        .generate_batch_greedy(&p_refs, max_tokens, None, &[], 0)
        .expect("generate_batch_greedy fp8 b16");
    assert_eq!(stats.streams.len(), 16);
    for (i, st) in stats.streams.iter().enumerate() {
        assert_eq!(st.generated.len(), max_tokens, "stream {i} token count");
        assert!(
            st.generated.iter().all(|&t| (t as usize) < spec.vocab_size_unpadded),
            "stream {i} invalid token id"
        );
    }
}

#[test]
#[ignore]
fn test_real_inkling2_mini_batch() {
    let Ok(path) = std::env::var("LOOPY_INKLING2_GGUF") else {
        eprintln!("LOOPY_INKLING2_GGUF is not set, skipping");
        return;
    };
    let gguf = Arc::new(GgufFile::open(&path).expect("open gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Inkling2Weights::load_from_gguf_file(device, gguf).expect("load weights"),
    );
    let vocab = weights.config().vocab_size_unpadded;

    let mut single = CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("single engine");
    let prompt = test_tokens(32, 7, vocab);
    let max_tokens = 16usize;
    let ref_tokens = greedy_single_tokens(&mut single, &prompt, max_tokens);
    drop(single);

    // B=8 F16 KV: must reproduce single-stream greedy on the real model.
    let mut b8 = BatchInkling2Engine::with_fp8_kv(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 8,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        false,
    )
    .expect("batch b8 f16");
    b8.warmup().expect("warmup b8");
    let prompts8 = vec![prompt.as_slice(); 8];
    let res8 = b8
        .generate_batch_greedy(&prompts8, max_tokens, None, &[], 0)
        .expect("generate b8");
    for (i, s) in res8.streams.iter().enumerate() {
        assert_eq!(s.generated, ref_tokens, "real model B=8 stream {i} diverged");
    }
    drop(b8);

    // B=32 auto FP8 KV: exercise large batching + FP8 KV + dynamic conv taps.
    let mut b32 = BatchInkling2Engine::from_weights(
        weights,
        BatchEngineConfig {
            max_batch: 32,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
    )
    .expect("batch b32 fp8");
    assert!(b32.fp8_kv());
    b32.warmup().expect("warmup b32");
    let prompts32 = vec![prompt.as_slice(); 32];
    let res32 = b32
        .generate_batch_greedy(&prompts32, max_tokens, None, &[], 0)
        .expect("generate b32");
    assert_eq!(res32.streams.len(), 32);
    eprintln!(
        "real Inkling 2 Mini B=32 FP8 KV: {:.1} agg decode tok/s",
        res32.agg_decode_tok_per_sec
    );
}
