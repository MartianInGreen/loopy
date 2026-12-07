#![cfg(not(target_os = "macos"))]

use std::path::PathBuf;
use std::sync::Arc;

use loopy_core::{greedy_argmax, CpuQwen4Model, CpuQwen4State, SamplingParams};
use loopy_engine::{
    BatchEngineConfig, BatchQwen4Engine, CudaQwen4Engine, Device, EngineConfig, GenerateConfig,
    Qwen4Weights, SamplingMode, SpecMode,
};
use loopy_gguf::{
    build_mini_qwen4_gguf, format_qwen4_chat, ChatMessage, GgufFile, MiniQwen4Spec, Tokenizer,
};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_cuda_synthetic_qwen4_cpu_ref_parity_and_spec_modes() {
    let spec = MiniQwen4Spec::default();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse synthetic qwen4 gguf"));

    let cpu_model = CpuQwen4Model::from_gguf(Arc::clone(&gguf)).expect("cpu qwen4 model");
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"));
    assert!(weights.has_mtp(), "MiniQwen4Spec must include built-in MTP");

    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");

    // 1. 16-token prompt crosses `indexer_top_k + kpool - 1 = 11` (tests BOTH dense and sparse QSA!).
    let prompt: Vec<u32> = (0..16).map(|i| ((i * 7 + 3) % (spec.vocab_size - 8)) as u32).collect();

    let mut cpu_state = CpuQwen4State::new(cpu_model.config());
    let cpu_outs = cpu_model
        .forward_tokens(&prompt, 0, &mut cpu_state)
        .expect("cpu prefill");
    let cpu_last = cpu_outs.last().unwrap();

    let gpu_pf = engine
        .prefill(&prompt, SamplingMode::Logits)
        .expect("gpu prefill");
    let gpu_logits = gpu_pf.logits.as_ref().expect("prefill logits");
    let pf_diff = max_abs_diff(&cpu_last.logits, gpu_logits);
    assert!(
        pf_diff < 5e-2,
        "prefill logits max_abs_diff too large: {pf_diff}"
    );
    assert_eq!(
        greedy_argmax(&cpu_last.logits),
        gpu_pf.next_token_id,
        "prefill greedy token mismatch"
    );

    // 2. Step-by-step decode parity vs CPU across 6 sparse-QSA decode steps (positions 16..22).
    let mut cur_tok = gpu_pf.next_token_id;
    for step in 0..6 {
        let pos = prompt.len() + step;
        let cpu_step = cpu_model
            .forward_token(cur_tok, pos, &mut cpu_state)
            .expect("cpu decode");
        let gpu_step = engine
            .forward_window(&[cur_tok], SamplingMode::Logits)
            .expect("gpu decode");
        let step_logits = gpu_step.logits.as_ref().expect("step logits");
        let diff = max_abs_diff(&cpu_step.logits, step_logits);
        assert!(
            diff < 5e-2,
            "decode step {step} (pos={pos}) max_abs_diff too large: {diff}"
        );
        assert_eq!(
            greedy_argmax(&cpu_step.logits),
            gpu_step.token_ids[0],
            "decode step {step} greedy mismatch"
        );
        cur_tok = gpu_step.token_ids[0];
    }

    // 3. Built-in MTP (`blk.4`) 2-step parity vs CpuQwen4Model::forward_mtp_step at pos=0,1.
    let mut cpu_mtp_state = CpuQwen4State::new(cpu_model.config());
    engine.reset().expect("reset before mtp check");
    let seed_h = cpu_last.h_nextn.clone();
    let tok0 = greedy_argmax(&cpu_last.logits);

    let cpu_m0 = cpu_model
        .forward_mtp_step(tok0, 0, &seed_h, &mut cpu_mtp_state)
        .expect("cpu mtp 0");
    let (gpu_m0_logits, gpu_m0_h) = engine
        .forward_mtp_step_logits(tok0, 0, &seed_h)
        .expect("gpu mtp 0");
    assert!(
        max_abs_diff(&cpu_m0.logits, &gpu_m0_logits) < 5e-2,
        "mtp step 0 logits mismatch"
    );
    assert!(
        max_abs_diff(&cpu_m0.h_nextn, &gpu_m0_h) < 5e-2,
        "mtp step 0 h_nextn mismatch"
    );
    let draft0 = greedy_argmax(&cpu_m0.logits);
    assert_eq!(draft0, greedy_argmax(&gpu_m0_logits));

    let cpu_m1 = cpu_model
        .forward_mtp_step(draft0, 1, &cpu_m0.h_nextn, &mut cpu_mtp_state)
        .expect("cpu mtp 1");
    let (gpu_m1_logits, gpu_m1_h) = engine
        .forward_mtp_step_logits(draft0, 1, &gpu_m0_h)
        .expect("gpu mtp 1");
    assert!(
        max_abs_diff(&cpu_m1.logits, &gpu_m1_logits) < 5e-2,
        "mtp step 1 logits mismatch"
    );
    assert!(
        max_abs_diff(&cpu_m1.h_nextn, &gpu_m1_h) < 5e-2,
        "mtp step 1 h_nextn mismatch"
    );
    assert_eq!(greedy_argmax(&cpu_m1.logits), greedy_argmax(&gpu_m1_logits));

    // 4. Speculative mode exact greedy parity: Off == Suffix == Mtp(3) == Auto!
    let run_mode = |eng: &mut CudaQwen4Engine, mode: SpecMode| -> Vec<u32> {
        let cfg = GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: mode,
            auto_mtp_draft_len: 3,
            ..GenerateConfig::default()
        };
        eng.generate_with_callback(&prompt, &cfg, |_| true)
            .expect("generate")
            .token_ids
    };

    let toks_off = run_mode(&mut engine, SpecMode::Off);
    let toks_suffix = run_mode(&mut engine, SpecMode::Suffix);
    let toks_mtp = run_mode(&mut engine, SpecMode::Mtp { draft_len: 3 });
    let toks_auto = run_mode(&mut engine, SpecMode::Auto);

    assert_eq!(toks_off.len(), 24);
    assert_eq!(toks_off, toks_suffix, "Suffix must match Off bit-for-bit");
    assert_eq!(toks_off, toks_mtp, "Mtp(3) must match Off bit-for-bit");
    assert_eq!(toks_off, toks_auto, "Auto must match Off bit-for-bit");

    // 5. BatchQwen4Engine Batch-4 & Batch-8 parity vs single-stream Off (including sparse QSA!).
    let batch_prompts: Vec<Vec<u32>> = (0..8)
        .map(|s| {
            let len = 6 + (s % 4) * 4; // lengths 6, 10, 14, 18 (mix of dense and sparse!)
            (0..len)
                .map(|i| (((i * 5 + s * 13 + 1) % (spec.vocab_size - 8)) as u32))
                .collect()
        })
        .collect();

    let mut single_refs = Vec::with_capacity(batch_prompts.len());
    for p in &batch_prompts {
        let cfg = GenerateConfig {
            max_tokens: 16,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        single_refs.push(
            engine
                .generate_with_callback(p, &cfg, |_| true)
                .expect("single ref")
                .token_ids,
        );
    }

    let mut batch_engine = BatchQwen4Engine::from_weights(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 8,
            initial_full_kv_capacity: 128,
            ..BatchEngineConfig::default()
        },
    )
    .expect("batch qwen4 engine");

    for &b in &[4usize, 8usize] {
        let slices: Vec<&[u32]> = batch_prompts[..b].iter().map(Vec::as_slice).collect();
        let stats = batch_engine
            .generate_batch_greedy(&slices, 16, None, &[], 64)
            .expect("batch generate");
        assert_eq!(stats.streams.len(), b);
        for (i, st) in stats.streams.iter().enumerate() {
            assert_eq!(
                st.generated, single_refs[i],
                "Batch-{b} stream {i} mismatch vs single-stream Off"
            );
        }
    }
}

#[test]
fn test_cuda_synthetic_qwen4_wide_verify_ntok_and_rollback() {
    // Wide synthetic model with `hc_dim = 4096` (`4 * 4096 = 16384 > QWEN4_SMEM_MAX_FLOATS`)
    // and `ssm_state_size = 128` (`qwen4_gdn_recurrence_k128_kernel`) to catch tail-tile SMEM
    // bugs (`n_tok = 5, 6, 7`) and GDN/PLE state-only replay bugs under partial acceptance.
    let spec = MiniQwen4Spec {
        n_trunk_layers: 2,
        nextn_predict_layers: 1,
        is_recurrent: vec![true, false, false],
        compress_ratios: vec![0, 4, 4],
        full_attention_interval: 2,
        hidden_size: 1024,
        hc_count: 4,
        hc_low_rank: 32,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rope_dim: 32,
        ssm_state_size: 128,
        ssm_group_count: 2,
        ssm_time_step_rank: 4,
        n_experts: 4,
        n_experts_used: 2,
        expert_ff: 256,
        shared_expert_ff: 64,
        indexer_n_heads: 2,
        indexer_head_dim: 32,
        indexer_top_k: 8,
        ple_layers: vec![1],
        ple_head_dim: 64,
        vocab_size: 288,
        ..MiniQwen4Spec::default()
    };
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse wide synthetic qwen4 gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load wide weights"),
    );

    let mut engine =
        CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default()).expect("wide engine");
    engine.warmup().expect("warmup");

    // Prompt length 10 sits right below `dense_limit = 11`, so drafting 4-5 tokens crosses the
    // dense -> sparse QSA boundary inside a single `draft_mtp_greedy` chain!
    let prompt: Vec<u32> = (0..10).map(|i| ((i * 11 + 5) % (spec.vocab_size - 8)) as u32).collect();

    let run_mode = |eng: &mut CudaQwen4Engine, mode: SpecMode| -> Vec<u32> {
        let cfg = GenerateConfig {
            max_tokens: 18,
            sampling: SamplingParams::greedy(),
            spec_mode: mode,
            auto_mtp_draft_len: 4,
            ..GenerateConfig::default()
        };
        eng.generate_with_callback(&prompt, &cfg, |_| true)
            .expect("generate")
            .token_ids
    };

    let toks_off = run_mode(&mut engine, SpecMode::Off);
    let toks_suffix = run_mode(&mut engine, SpecMode::Suffix);
    let toks_mtp4 = run_mode(&mut engine, SpecMode::Mtp { draft_len: 4 });
    let toks_mtp5 = run_mode(&mut engine, SpecMode::Mtp { draft_len: 5 });
    let toks_auto = run_mode(&mut engine, SpecMode::Auto);

    assert_eq!(toks_off.len(), 18);
    assert_eq!(toks_off, toks_suffix, "Wide Suffix != Off");
    assert_eq!(toks_off, toks_mtp4, "Wide Mtp(4) != Off");
    assert_eq!(toks_off, toks_mtp5, "Wide Mtp(5) != Off");
    assert_eq!(toks_off, toks_auto, "Wide Auto != Off");

    // Direct verify + partial rollback sweep over `n_verify in {2, 3, 5, 6, 7}` (covers `tc = 1, 2, 3`).
    let pf = engine
        .prefill(&prompt, SamplingMode::Greedy)
        .expect("prefill for direct verify");
    assert_eq!(pf.next_token_id, toks_off[0]);
    let mut emitted = vec![pf.next_token_id];
    let mut cur = pf.next_token_id;
    for &(n_verify, keep_cap) in &[(5usize, 2usize), (6, 1), (7, 3), (3, 2), (2, 1)] {
        let verify_start = engine.seq_len();
        let mut window = Vec::with_capacity(n_verify);
        window.push(cur);
        for d in 1..n_verify {
            // Mix real next token (for first `keep_cap - 1` drafts) and bogus token to force rollback.
            let tok = if d < keep_cap && emitted.len() + d - 1 < toks_off.len() {
                toks_off[emitted.len() + d - 1]
            } else {
                ((cur as usize + d * 17 + 3) % (spec.vocab_size - 8)) as u32
            };
            window.push(tok);
        }
        let vout = engine
            .forward_verify_with_replay(&window, SamplingMode::Greedy)
            .expect("forward_verify_with_replay");
        let mut accepted = 0usize;
        for i in 0..(n_verify - 1) {
            if vout.token_ids[i] == window[i + 1] {
                accepted += 1;
            } else {
                break;
            }
        }
        let bonus = vout.token_ids[accepted];
        let n_keep = accepted + 1;
        engine
            .commit_verify_replay(verify_start, n_verify, n_keep, &window[1..=accepted], false)
            .expect("commit_verify_replay");
        for &t in &window[1..=accepted] {
            emitted.push(t);
        }
        emitted.push(bonus);
        cur = bonus;
    }
    let cmp_len = emitted.len().min(toks_off.len());
    assert_eq!(
        &emitted[..cmp_len],
        &toks_off[..cmp_len],
        "Direct verify+rollback sweep diverged from Off"
    );
}

#[test]
#[ignore]
fn test_real_qwen4_35b_cuda_5090_suite() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    assert!(
        model_path.exists(),
        "Real Qwen4 GGUF not found at {}",
        model_path.display()
    );

    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let vram_gib = (weights.vram_bytes() as f64) / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "[qwen4-5090] Loaded weights: {:.2} GiB VRAM (has_mtp={})",
        vram_gib,
        weights.has_mtp()
    );
    assert!(
        vram_gib < 25.0,
        "VRAM usage {vram_gib:.2} GiB too high — PLE table must stay host-mmap'd!"
    );
    assert!(weights.has_mtp(), "Qwen4-35B-A3B must have built-in MTP");

    let tokenizer = Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");

    // 1. Short ChatML prompt parity across Off, Suffix, Mtp(3), Auto.
    let prompt_str = format_qwen4_chat(
        &[ChatMessage::user(
            "Explain why virtual memory uses multi-level page tables instead of a flat array.",
        )],
        false,
    );
    let prompt_toks = tokenizer
        .encode(&prompt_str, tokenizer.add_bos_token())
        .expect("encode");
    let eog = tokenizer.eog_token_ids().to_vec();
    let eos = Some(tokenizer.eos_token_id());

    let run = |eng: &mut CudaQwen4Engine, mode: SpecMode, max_toks: usize, toks: &[u32]| {
        let cfg = GenerateConfig {
            max_tokens: max_toks,
            sampling: SamplingParams::greedy(),
            spec_mode: mode,
            auto_mtp_draft_len: 3,
            stop_token_ids: eog.clone(),
            eos_token_id: eos,
            ..GenerateConfig::default()
        };
        eng.generate_with_callback(toks, &cfg, |_| true)
            .expect("generate")
    };

    let out_off = run(&mut engine, SpecMode::Off, 48, &prompt_toks);
    let out_suf = run(&mut engine, SpecMode::Suffix, 48, &prompt_toks);
    let out_mtp = run(&mut engine, SpecMode::Mtp { draft_len: 3 }, 48, &prompt_toks);
    let out_auto = run(&mut engine, SpecMode::Auto, 48, &prompt_toks);

    eprintln!(
        "[qwen4-5090] Short prompt: Off={:.1} tok/s, Mtp(3)={:.1} tok/s (mean_acc={:.2}), Auto={:.1} tok/s",
        out_off.decode_tok_s,
        out_mtp.decode_tok_s,
        out_mtp.spec_stats.mean_accept_len(),
        out_auto.decode_tok_s
    );
    assert_eq!(out_off.token_ids, out_suf.token_ids, "Real Suffix != Off");
    assert_eq!(out_off.token_ids, out_mtp.token_ids, "Real Mtp(3) != Off");
    assert_eq!(out_off.token_ids, out_auto.token_ids, "Real Auto != Off");

    // 2. Long prompt (> 2,051 tokens) crossing QSA Lightning Indexer boundary.
    let long_body = "The quick brown fox jumps over the lazy dog while systems engineers optimize GPU kernels for sparse attention and gated delta networks. ".repeat(110);
    let long_str = format_qwen4_chat(&[ChatMessage::user(long_body)], false);
    let long_toks = tokenizer
        .encode(&long_str, tokenizer.add_bos_token())
        .expect("encode long");
    assert!(
        long_toks.len() > 2060,
        "expected long prompt > 2060 tokens, got {}",
        long_toks.len()
    );
    let long_off = run(&mut engine, SpecMode::Off, 24, &long_toks);
    let long_mtp = run(&mut engine, SpecMode::Mtp { draft_len: 3 }, 24, &long_toks);
    eprintln!(
        "[qwen4-5090] Long ({} tok) sparse QSA: Off={:.1} tok/s (PP {:.0} tok/s), Mtp(3)={:.1} tok/s (mean_acc={:.2})",
        long_toks.len(),
        long_off.decode_tok_s,
        long_off.prefill_tok_s,
        long_mtp.decode_tok_s,
        long_mtp.spec_stats.mean_accept_len(),
    );
    // Verify windows use the same per-token arithmetic as 1-token decode (Q8_0/BF16/F32
    // GEMMs, split-K attention, sparse top-k), so MTP must reproduce Off exactly.
    assert_eq!(
        long_off.token_ids, long_mtp.token_ids,
        "Long sparse-QSA Mtp(3) != Off"
    );

    // 3. Batch-4 parity check vs single-stream Off.
    drop(engine);
    let mut batch_engine = BatchQwen4Engine::from_weights(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 4,
            initial_full_kv_capacity: 512,
            ..BatchEngineConfig::default()
        },
    )
    .expect("batch engine");
    let b_prompts = [
        prompt_toks.as_slice(),
        prompt_toks.as_slice(),
        prompt_toks.as_slice(),
        prompt_toks.as_slice(),
    ];
    let b_stats = batch_engine
        .generate_batch_greedy(&b_prompts, 48, eos, &eog, 2048)
        .expect("batch 4");
    eprintln!(
        "[qwen4-5090] Batch-4 agg decode: {:.1} tok/s",
        b_stats.agg_decode_tok_per_sec
    );
    for (i, st) in b_stats.streams.iter().enumerate() {
        assert_eq!(
            st.generated, out_off.token_ids,
            "Real Batch-4 slot {i} != single-stream Off"
        );
    }
}

/// Debug helper: prefill the comma-separated token ids in `LOOPY_DEBUG_TOKS` and print the top-8
/// next-token logits. Run twice with `LOOPY_QWEN4_MMQ=0/1` to compare prefill GEMM paths.
#[test]
#[ignore]
fn debug_real_qwen4_prefill_top_logits() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let toks_path = std::env::var("LOOPY_DEBUG_TOKS").expect("LOOPY_DEBUG_TOKS");
    let toks: Vec<u32> = std::fs::read_to_string(toks_path)
        .expect("read toks")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let mut ecfg = EngineConfig::default();
    if let Some(c) = std::env::var("LOOPY_DEBUG_CHUNK").ok().and_then(|v| v.parse().ok()) {
        ecfg.default_chunk_size = c;
    }
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), ecfg).expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");
    // LOOPY_DEBUG_STEPWISE=1: feed the prompt one token at a time through the decode path
    // (a reference for the batched prefill kernels).
    let stepwise = std::env::var("LOOPY_DEBUG_STEPWISE").is_ok_and(|v| v == "1");
    let logits = if stepwise {
        engine
            .prefill(&toks[..1], loopy_engine::SamplingMode::Greedy)
            .expect("prefill first token");
        let mut last = Vec::new();
        for &t in &toks[1..] {
            last = engine
                .forward_window(&[t], loopy_engine::SamplingMode::Logits)
                .expect("step")
                .logits
                .expect("logits");
        }
        last
    } else {
        engine
            .prefill(&toks, loopy_engine::SamplingMode::Logits)
            .expect("prefill")
            .logits
            .expect("logits")
    };
    if std::env::var("LOOPY_DEBUG_COMPARE").is_ok_and(|v| v == "1") {
        // Also run the stepwise decode reference in the same process and report the drift.
        engine.reset().expect("reset");
        engine
            .prefill(&toks[..1], loopy_engine::SamplingMode::Greedy)
            .expect("prefill first token");
        let mut reference = Vec::new();
        for &t in &toks[1..] {
            reference = engine
                .forward_window(&[t], loopy_engine::SamplingMode::Logits)
                .expect("step")
                .logits
                .expect("logits");
        }
        let n = reference.len() as f64;
        let mean = reference.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = reference.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let se = logits
            .iter()
            .zip(&reference)
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / n;
        eprintln!(
            "[debug] vs stepwise: max|diff|={:.4} rms diff={:.4} (logit std {:.3}) argmax {} vs {}",
            max_abs_diff(&logits, &reference),
            se.sqrt(),
            var.sqrt(),
            greedy_argmax(&logits),
            greedy_argmax(&reference)
        );
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let top: Vec<String> = idx[..8]
        .iter()
        .map(|&i| format!("{i}:{:.4}", logits[i]))
        .collect();
    eprintln!("[debug] n_tok={} top8 {}", toks.len(), top.join(" "));
}

/// The 2..16-token Q8_0 GEMM (decode batches, MTP verify) must agree with the 1-token GEMV
/// up to fp16/fp32 rounding, including a row count that is not a multiple of the 16-row tile.
#[test]
fn test_cuda_q8_0_ntok_gemm_matches_1tok_gemv() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x1234_5678_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    // One shape per 1-token dispatch class: wide (LANE_W 32), small_m (<= 512 rows),
    // LANE_W 16, LANE_W 4, and a K too large to stage x in SMEM for 8 tokens.
    // (8194, 256) and (259, 8192) hit the row-blocked kernels with partial row groups.
    for (rows, cols) in [
        (1000usize, 2048usize),
        (256, 2048),
        (300, 160),
        (100, 64),
        (520, 4096),
        (8194, 256),
        (259, 8192),
    ] {
        let qs: Vec<u8> = (0..rows * cols).map(|_| rnd() as u8).collect();
        // f16 bit patterns for 2^-8, 2^-7, 2^-6.
        let scale_bits = [0x1C00u16, 0x2000, 0x2400];
        let scales: Vec<u16> =
            (0..rows * cols / 32).map(|_| scale_bits[(rnd() % 3) as usize]).collect();
        let max_tok = 16usize;
        let x: Vec<f32> = (0..max_tok * cols)
            .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
            .collect();

        let as_bytes =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let w_buf = device.alloc_uninit(qs.len(), None).unwrap();
        w_buf.upload_sync(&stream, &qs).unwrap();
        let s_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let s_buf = device.alloc_uninit(s_bytes.len(), None).unwrap();
        s_buf.upload_sync(&stream, &s_bytes).unwrap();
        let x_buf = device.alloc_uninit(x.len() * 4, None).unwrap();
        x_buf.upload_sync(&stream, &as_bytes(&x)).unwrap();
        let out_buf = device.alloc_uninit(max_tok * rows * 4, None).unwrap();

        // Both LOOPY_QWEN4_PX modes: f16-staged x (0) and f32 x with exact weights (7). The
        // n_tok kernels must follow whichever mode is active.
        for px in [0i32, 7] {
        let prev_px = CudaKernels::qwen4_set_px_override(px);
        let mut reference = Vec::with_capacity(max_tok * rows);
        for t in 0..max_tok {
            kernels
                .q8_0_gemm_packed(
                    &stream,
                    w_buf.dev_ptr(),
                    s_buf.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    x_buf.dev_ptr() + (t * cols * 4) as u64,
                    1,
                    out_buf.dev_ptr(),
                )
                .unwrap();
            reference.extend(out_buf.read_f32(&stream, rows).unwrap());
        }

        for n_tok in [2usize, 3, 4, 8, 9, 12, 16] {
            kernels
                .q8_0_gemm_packed(
                    &stream,
                    w_buf.dev_ptr(),
                    s_buf.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    x_buf.dev_ptr(),
                    n_tok as u32,
                    out_buf.dev_ptr(),
                )
                .unwrap();
            let got = out_buf.read_f32(&stream, n_tok * rows).unwrap();
            let mismatches = got
                .iter()
                .zip(&reference[..n_tok * rows])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                mismatches, 0,
                "px={px} rows={rows} cols={cols} n_tok={n_tok}: {mismatches} outputs differ from the 1-token GEMV"
            );
        }
        if px != 0 {
            // PX is exact weights times f32 x with f32 sums, so token 0 must sit within f32 rounding
            // (relative to sum |terms|) of an f64 reference.
            let mut worst = 0.0f64;
            for r in 0..rows {
                let (mut exact, mut mag) = (0.0f64, 0.0f64);
                for c in 0..cols {
                    let d = half_bits_to_f32(scales[(r * cols + c) / 32]) as f64;
                    let term = d * (qs[r * cols + c] as i8 as f64) * x[c] as f64;
                    exact += term;
                    mag += term.abs();
                }
                worst = worst.max((reference[r] as f64 - exact).abs() / mag.max(1e-30));
            }
            assert!(worst < 4e-6, "px rows={rows} cols={cols}: rel error {worst:.3e} vs f64");
        }
        CudaKernels::qwen4_set_px_override(prev_px);
        }
    }
}

fn half_bits_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as f32;
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// The prompt GDN recurrences (v1 for 2..16 tokens, v2 above 16) must give the same output and
/// final state bits as running the 1-token decode kernel once per token. With that, the prefill
/// state that decode continues from does not depend on which recurrence kernel ran.
#[test]
fn test_cuda_gdn_prefill_recurrence_matches_1tok() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x51ED_2701_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut unit = move || (rnd() % 20001) as f32 / 10000.0 - 1.0;
    // Qwen4 35B GDN shape.
    let (h_k, h_v, dk, dv) = (16usize, 32usize, 128usize, 128usize);
    let max_tok = 72usize;
    let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let q: Vec<f32> = (0..max_tok * h_k * dk).map(|_| 0.09 * unit()).collect();
    let k: Vec<f32> = (0..max_tok * h_k * dk).map(|_| 0.09 * unit()).collect();
    let v: Vec<f32> = (0..max_tok * h_v * dv).map(|_| unit()).collect();
    // g is the log decay (<= 0), beta the write strength in (0, 1).
    let g: Vec<f32> = (0..max_tok * h_v).map(|_| -0.5 * (unit() + 1.0) - 0.01).collect();
    let beta: Vec<f32> = (0..max_tok * h_v).map(|_| 0.5 * (unit() + 1.0)).collect();
    let state0: Vec<f32> = (0..h_v * dv * dk).map(|_| 0.2 * unit()).collect();

    let upload = |data: &[f32]| {
        let b = device.alloc_uninit(data.len() * 4, None).unwrap();
        b.upload_sync(&stream, &as_bytes(data)).unwrap();
        b
    };
    let (q_buf, k_buf, v_buf) = (upload(&q), upload(&k), upload(&v));
    let (g_buf, b_buf) = (upload(&g), upload(&beta));
    let st_buf = device.alloc_uninit(state0.len() * 4, None).unwrap();
    let out_buf = device.alloc_uninit(max_tok * h_v * dv * 4, None).unwrap();

    // n_tok 8 and 16 run the v1 prompt kernel, 17 and up v2 (with a partial last tile).
    for n_tok in [8usize, 16, 17, 40, 72] {
        st_buf.upload_sync(&stream, &as_bytes(&state0)).unwrap();
        for t in 0..n_tok {
            kernels
                .qwen4_gdn_recurrence(
                    &stream,
                    q_buf.dev_ptr() + (t * h_k * dk * 4) as u64,
                    k_buf.dev_ptr() + (t * h_k * dk * 4) as u64,
                    v_buf.dev_ptr() + (t * h_v * dv * 4) as u64,
                    g_buf.dev_ptr() + (t * h_v * 4) as u64,
                    b_buf.dev_ptr() + (t * h_v * 4) as u64,
                    st_buf.dev_ptr(),
                    1,
                    h_k as u32,
                    h_v as u32,
                    dk as u32,
                    dv as u32,
                    0,
                    0,
                    out_buf.dev_ptr() + (t * h_v * dv * 4) as u64,
                )
                .unwrap();
        }
        let ref_out = out_buf.read_f32(&stream, n_tok * h_v * dv).unwrap();
        let ref_state = st_buf.read_f32(&stream, state0.len()).unwrap();

        st_buf.upload_sync(&stream, &as_bytes(&state0)).unwrap();
        kernels
            .qwen4_gdn_recurrence(
                &stream,
                q_buf.dev_ptr(),
                k_buf.dev_ptr(),
                v_buf.dev_ptr(),
                g_buf.dev_ptr(),
                b_buf.dev_ptr(),
                st_buf.dev_ptr(),
                n_tok as u32,
                h_k as u32,
                h_v as u32,
                dk as u32,
                dv as u32,
                0,
                0,
                out_buf.dev_ptr(),
            )
            .unwrap();
        let got_out = out_buf.read_f32(&stream, n_tok * h_v * dv).unwrap();
        let got_state = st_buf.read_f32(&stream, state0.len()).unwrap();
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(diff(&got_out, &ref_out), 0, "n_tok={n_tok}: GDN outputs differ from the 1-token kernel");
        assert_eq!(diff(&got_state, &ref_state), 0, "n_tok={n_tok}: GDN state differs from the 1-token kernel");
    }
}

/// The fused 1-token router (LOOPY_QWEN4_FUSE_ROUTER) must give the same logits, expert ids and
/// expert weights as the F32 GEMV + softmax top-k pair it replaces.
#[test]
fn test_cuda_router_fused_matches_unfused() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x0DDB_A11u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut unit = move || (rnd() % 20001) as f32 / 10000.0 - 1.0;
    let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let (d, top_k, iters) = (2048usize, 8usize, 40usize);
    for n_exp in [128usize, 256] {
        let w: Vec<f32> = (0..n_exp * d).map(|_| 0.05 * unit()).collect();
        let w_buf = device.alloc_uninit(w.len() * 4, None).unwrap();
        w_buf.upload_sync(&stream, &as_bytes(&w)).unwrap();
        let x_buf = device.alloc_uninit(d * 4, None).unwrap();
        let logits_a = device.alloc_uninit(n_exp * 4, None).unwrap();
        let logits_b = device.alloc_uninit(n_exp * 4, None).unwrap();
        let (ea, wa) = (device.alloc_uninit(top_k * 4, None).unwrap(), device.alloc_uninit(top_k * 4, None).unwrap());
        let (eb, wb) = (device.alloc_uninit(top_k * 4, None).unwrap(), device.alloc_uninit(top_k * 4, None).unwrap());
        let done = device.alloc_zeroed(16, None).unwrap();
        for it in 0..iters {
            let x: Vec<f32> = (0..d).map(|_| unit()).collect();
            x_buf.upload_sync(&stream, &as_bytes(&x)).unwrap();
            kernels
                .f32_gemm(&stream, w_buf.dev_ptr(), n_exp as u32, d as u32, x_buf.dev_ptr(), 1, logits_a.dev_ptr())
                .unwrap();
            kernels
                .qwen4_router_softmax_topk(&stream, logits_a.dev_ptr(), 1, n_exp as u32, top_k as u32, ea.dev_ptr(), wa.dev_ptr())
                .unwrap();
            let ran = kernels
                .qwen4_router_gemv_topk_f32(
                    &stream,
                    w_buf.dev_ptr(),
                    n_exp as u32,
                    d as u32,
                    x_buf.dev_ptr(),
                    logits_b.dev_ptr(),
                    top_k as u32,
                    eb.dev_ptr(),
                    wb.dev_ptr(),
                    done.dev_ptr(),
                )
                .unwrap();
            assert!(ran, "fused router declined n_exp={n_exp}");
            let la = logits_a.read_f32(&stream, n_exp).unwrap();
            let lb = logits_b.read_f32(&stream, n_exp).unwrap();
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
            assert_eq!(bits(&la), bits(&lb), "n_exp={n_exp} it={it}: router logits differ");
            let (ida, idb) = (ea.read_f32(&stream, top_k).unwrap(), eb.read_f32(&stream, top_k).unwrap());
            assert_eq!(bits(&ida), bits(&idb), "n_exp={n_exp} it={it}: expert ids differ");
            let (wwa, wwb) = (wa.read_f32(&stream, top_k).unwrap(), wb.read_f32(&stream, top_k).unwrap());
            assert_eq!(bits(&wwa), bits(&wwb), "n_exp={n_exp} it={it}: expert weights differ");
        }
    }
}

#[test]
fn test_cuda_q8_0_ntok_lm_head_argmax_matches_1tok() {
    // cols = 4096 makes the PX f32 x of 16 tokens too big for SMEM, so it covers the split
    // (two CTAs per row group, 8 + n_tok - 8 tokens) as well.
    lm_head_argmax_matches_1tok_case(40_003, 2048);
    lm_head_argmax_matches_1tok_case(20_011, 4096);
}

fn lm_head_argmax_matches_1tok_case(rows: usize, cols: usize) {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x9E37_79B9_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let max_tok = 16usize;
    let qs: Vec<u8> = (0..rows * cols).map(|_| rnd() as u8).collect();
    let scale_bits = [0x1C00u16, 0x2000, 0x2400];
    let scales: Vec<u16> = (0..rows * cols / 32).map(|_| scale_bits[(rnd() % 3) as usize]).collect();
    let x: Vec<f32> = (0..max_tok * cols)
        .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
        .collect();
    let w_buf = device.alloc_uninit(qs.len(), None).unwrap();
    w_buf.upload_sync(&stream, &qs).unwrap();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let s_buf = device.alloc_uninit(s_bytes.len(), None).unwrap();
    s_buf.upload_sync(&stream, &s_bytes).unwrap();
    let x_bytes: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
    let x_buf = device.alloc_uninit(x_bytes.len(), None).unwrap();
    x_buf.upload_sync(&stream, &x_bytes).unwrap();
    let pv = device.alloc_zeroed(max_tok * 2048 * 4, None).unwrap();
    let pi = device.alloc_zeroed(max_tok * 2048 * 4, None).unwrap();
    let out = device.alloc_zeroed(max_tok * 4, None).unwrap();

    let read_u32 = |n: usize| -> Vec<u32> {
        out.read_f32(&stream, n).unwrap().iter().map(|f| f.to_bits()).collect()
    };
    for px in [0i32, 7] {
    let prev_px = CudaKernels::qwen4_set_px_override(px);
    let mut reference = Vec::with_capacity(max_tok);
    for t in 0..max_tok {
        kernels
            .lm_head_q8_0_argmax(
                &stream,
                w_buf.dev_ptr(),
                s_buf.dev_ptr(),
                rows as u32,
                cols as u32,
                x_buf.dev_ptr() + (t * cols * 4) as u64,
                1,
                pv.dev_ptr(),
                pi.dev_ptr(),
                out.dev_ptr(),
                0,
                false,
            )
            .unwrap();
        reference.push(read_u32(1)[0]);
    }
    for n_tok in [2usize, 3, 5, 8, 11, 16] {
        kernels
            .lm_head_q8_0_argmax(
                &stream,
                w_buf.dev_ptr(),
                s_buf.dev_ptr(),
                rows as u32,
                cols as u32,
                x_buf.dev_ptr(),
                n_tok as u32,
                pv.dev_ptr(),
                pi.dev_ptr(),
                out.dev_ptr(),
                0,
                false,
            )
            .unwrap();
        assert_eq!(read_u32(n_tok), reference[..n_tok], "px={px} cols={cols} n_tok={n_tok} argmax differs from 1-token");
    }
    CudaKernels::qwen4_set_px_override(prev_px);
    }
}

/// Debug helper: on the long sparse-QSA prompt, compares the logits that predict Off token
/// `LOOPY_DEBUG_IDX` (default 8) from 1-token decode steps against 4-token verify windows.
#[test]
#[ignore]
fn debug_real_qwen4_long_sparse_margin() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let idx: usize = std::env::var("LOOPY_DEBUG_IDX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let tokenizer = Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");
    let reps = std::env::var("LOOPY_DEBUG_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(110usize);
    let long_body = "The quick brown fox jumps over the lazy dog while systems engineers optimize GPU kernels for sparse attention and gated delta networks. ".repeat(reps);
    let long_str = format_qwen4_chat(&[ChatMessage::user(long_body)], false);
    let toks = tokenizer
        .encode(&long_str, tokenizer.add_bos_token())
        .expect("encode long");
    let vocab = weights.config().vocab_size;
    let top3 = |row: &[f32]| -> String {
        let mut ids: Vec<usize> = (0..row.len()).collect();
        ids.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
        ids[..3]
            .iter()
            .map(|&i| format!("{i}:{:.4}", row[i]))
            .collect::<Vec<_>>()
            .join(" ")
    };

    // Off reference via 1-token steps.
    let pf = engine.prefill(&toks, SamplingMode::Greedy).expect("prefill");
    let mut off = vec![pf.next_token_id];
    let mut ref_rows: Vec<Vec<f32>> = Vec::new();
    for step in 0..idx {
        let out = engine
            .forward_window(&[off[step]], SamplingMode::Logits)
            .expect("step");
        let row = out.logits.expect("logits");
        let row = row[row.len() - vocab..].to_vec();
        off.push(greedy_argmax(&row));
        if step + 1 >= idx.saturating_sub(1) {
            eprintln!("[1tok] predicts idx {}: {}", step + 1, top3(&row));
        }
        ref_rows.push(row);
    }
    eprintln!("[1tok] off tokens {:?}", off);

    for w in [2usize, 4] {
        engine.reset().expect("reset");
        engine.prefill(&toks, SamplingMode::Greedy).expect("prefill");
        // Feed off[0..idx] in windows of size w ending exactly at off[idx-1].
        let inputs = &off[..idx];
        let mut start = 0usize;
        let first = inputs.len() % w;
        let mut bounds = Vec::new();
        if first > 0 {
            bounds.push((0, first));
            start = first;
        }
        while start < inputs.len() {
            bounds.push((start, start + w));
            start += w;
        }
        let mut last_rows = String::new();
        let mut diffs = Vec::new();
        for (a, b) in bounds {
            let out = engine
                .forward_window(&inputs[a..b], SamplingMode::Logits)
                .expect("window");
            let all = out.logits.expect("logits");
            let n = b - a;
            for j in 0..n {
                let row = &all[j * vocab..(j + 1) * vocab];
                diffs.push(max_abs_diff(row, &ref_rows[a + j]));
                if a + j + 1 >= idx.saturating_sub(1) {
                    last_rows.push_str(&format!(" | predicts idx {}: {}", a + j + 1, top3(row)));
                }
            }
        }
        let diffs: Vec<String> = diffs.iter().map(|d| format!("{d:.2e}")).collect();
        eprintln!("[win{w}] max|diff| per step [{}]{last_rows}", diffs.join(" "));
    }
}

/// Debug helper: replays Off output through verify windows with oracle drafts.
/// `LOOPY_DEBUG_CORRUPT=1` makes the last draft of each window wrong, which exercises
/// partial commits (state rollback). Prints the first position where the window path
/// disagrees with Off.
#[test]
#[ignore]
fn debug_real_qwen4_oracle_verify() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let toks: Vec<u32> = std::fs::read_to_string(std::env::var("LOOPY_DEBUG_TOKS").expect("toks"))
        .expect("read toks")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let corrupt = std::env::var("LOOPY_DEBUG_CORRUPT").is_ok_and(|v| v == "1");
    let ks: Vec<usize> = std::env::var("LOOPY_DEBUG_KS")
        .unwrap_or_else(|_| "3".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let mut step = 0usize;
    let n_gen = 128usize;
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let vocab = weights.config().vocab_size as u32;
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");

    if std::env::var("LOOPY_DEBUG_BENCH_WARMUP").is_ok_and(|v| v == "1") {
        // Same sequence as `loopy bench` runs before timed prompts (non-MTP modes).
        let warm: Vec<u32> = (0..32u32).map(|i| 10 + i).collect();
        let pf = engine.prefill_with_mtp(&warm, SamplingMode::Greedy, false).expect("warm");
        let _ = engine
            .forward_window(&[pf.next_token_id], SamplingMode::Greedy)
            .expect("warm step");
        engine.reset().expect("reset");
    }
    let cfg = GenerateConfig {
        max_tokens: n_gen,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        stop_token_ids: vec![],
        ..GenerateConfig::default()
    };
    let off = engine
        .generate_with_callback(&toks, &cfg, |_| true)
        .expect("off")
        .token_ids;

    eprintln!("[generate] Off tokens {:?}", off);
    for mode in [SpecMode::Suffix, SpecMode::Mtp { draft_len: 3 }, SpecMode::Auto] {
        let cfg_m = GenerateConfig {
            spec_mode: mode,
            ..cfg.clone()
        };
        let t = engine
            .generate_with_callback(&toks, &cfg_m, |_| true)
            .expect("spec")
            .token_ids;
        let d = (0..t.len().min(off.len())).find(|&j| t[j] != off[j]);
        eprintln!("[generate] {mode:?} vs Off first diff {d:?} (len {} vs {})", t.len(), off.len());
    }

    engine.reset().expect("reset");
    let pf = engine.prefill(&toks, SamplingMode::Greedy).expect("prefill");
    assert_eq!(pf.next_token_id, off[0]);
    let mut got = vec![off[0]];
    while got.len() < off.len() {
        let i = got.len() - 1;
        let cur = got[i];
        let k = ks[step % ks.len()];
        step += 1;
        if k == 0 {
            let out = engine
                .forward_window(&[cur], SamplingMode::Greedy)
                .expect("step");
            got.push(out.token_ids[0]);
            let n = got.len().min(off.len());
            if let Some(d) = (0..n).find(|&j| got[j] != off[j]) {
                eprintln!("[oracle] diverged at {d} after a 1-token step: off={} got={}", off[d], got[d]);
                return;
            }
            continue;
        }
        let mut drafts: Vec<u32> = off[i + 1..(i + 1 + k).min(off.len())].to_vec();
        if drafts.is_empty() {
            break;
        }
        if corrupt {
            let last = drafts.len() - 1;
            drafts[last] = (drafts[last] + 1) % vocab;
        }
        let start = engine.seq_len();
        let mut window = vec![cur];
        window.extend_from_slice(&drafts);
        let out = engine
            .forward_verify_with_replay(&window, SamplingMode::Greedy)
            .expect("verify");
        let mut accepted = 0;
        while accepted < drafts.len() && out.token_ids[accepted] == drafts[accepted] {
            accepted += 1;
        }
        let bonus = out.token_ids[accepted];
        got.extend_from_slice(&drafts[..accepted]);
        got.push(bonus);
        engine
            .commit_verify_replay(start, window.len(), accepted + 1, &drafts[..accepted], false)
            .expect("commit");
        let n = got.len().min(off.len());
        if let Some(d) = (0..n).find(|&j| got[j] != off[j]) {
            eprintln!(
                "[oracle] corrupt={corrupt} diverged at {d}: off={} got={} (window k={k} start pos {start}, accepted {accepted})",
                off[d], got[d]
            );
            return;
        }
    }
    eprintln!("[oracle] ks={ks:?} corrupt={corrupt} matched all {} tokens", off.len());
}

/// Prefill accuracy sweep: for each bench prompt (and several prefixes of the long ones),
/// compares chunked-prefill logits against a token-by-token decode reference.
/// The reference logits are cached in LOOPY_DEBUG_REF_DIR (default /tmp/loopy_prefill_ref) so
/// several prefill configurations (env toggles, one process each) share one reference pass.
/// Prints max|diff|, rms diff, argmax agreement and top-5 overlap per case plus an aggregate.
#[test]
#[ignore]
fn debug_real_qwen4_prefill_drift_suite() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let label = std::env::var("LOOPY_DEBUG_LABEL").unwrap_or_else(|_| "default".into());
    let ref_dir = PathBuf::from(
        std::env::var("LOOPY_DEBUG_REF_DIR").unwrap_or_else(|_| "/tmp/loopy_prefill_ref".into()),
    );
    std::fs::create_dir_all(&ref_dir).expect("ref dir");
    let prompts_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/prompts_qwen4.json");
    let pj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(prompts_path).expect("prompts json"))
            .expect("parse prompts");
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let tokenizer = Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let mut ecfg = EngineConfig::default();
    if let Some(c) = std::env::var("LOOPY_DEBUG_CHUNK").ok().and_then(|v| v.parse().ok()) {
        ecfg.default_chunk_size = c;
    }
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), ecfg).expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");

    let read_f32 = |p: &PathBuf| -> Option<Vec<f32>> {
        let b = std::fs::read(p).ok()?;
        Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    };
    let top_k = |v: &[f32], k: usize| -> Vec<usize> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap());
        idx.truncate(k);
        idx
    };

    let mut sum_se = 0.0f64;
    let mut sum_n = 0.0f64;
    let mut n_cases = 0usize;
    let mut n_argmax = 0usize;
    let mut max_all = 0.0f32;
    let mut rms_list = Vec::new();
    for p in pj["prompts"].as_array().expect("prompts array") {
        let id = p["id"].as_str().unwrap();
        let text = p["formatted_prompt"].as_str().unwrap();
        let toks = tokenizer.encode(text, tokenizer.add_bos_token()).expect("encode");
        let n = toks.len();
        let mut lens: Vec<usize> = [20usize, 28, 40, 56, 80, 112, 160, 224, 320, 448, 640, 900, 1280, 1800, 2500]
            .into_iter()
            .filter(|&l| l + 8 < n)
            .collect();
        lens.push(n);
        // Reference: one stepwise pass, logits saved at every checkpoint length.
        let paths: Vec<PathBuf> =
            lens.iter().map(|l| ref_dir.join(format!("{id}_{l}.f32"))).collect();
        if paths.iter().any(|p| !p.exists()) {
            engine.reset().expect("reset");
            engine
                .prefill(&toks[..1], SamplingMode::Greedy)
                .expect("prefill first token");
            for (i, &t) in toks.iter().enumerate().skip(1) {
                let lg = engine
                    .forward_window(&[t], SamplingMode::Logits)
                    .expect("step")
                    .logits
                    .expect("logits");
                if let Some(j) = lens.iter().position(|&l| l == i + 1) {
                    let bytes: Vec<u8> = lg.iter().flat_map(|f| f.to_le_bytes()).collect();
                    std::fs::write(&paths[j], bytes).expect("write ref");
                }
            }
        }
        for (j, &l) in lens.iter().enumerate() {
            let reference = read_f32(&paths[j]).expect("read ref");
            engine.reset().expect("reset");
            let logits = engine
                .prefill(&toks[..l], SamplingMode::Logits)
                .expect("prefill")
                .logits
                .expect("logits");
            let se: f64 = logits
                .iter()
                .zip(&reference)
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum();
            let rms = (se / logits.len() as f64).sqrt();
            let md = max_abs_diff(&logits, &reference);
            let am = greedy_argmax(&logits) == greedy_argmax(&reference);
            let t5a = top_k(&logits, 5);
            let t5b = top_k(&reference, 5);
            let overlap = t5a.iter().filter(|i| t5b.contains(i)).count();
            eprintln!(
                "[drift] {label} {id:14} len={l:5} max|diff|={md:.4} rms={rms:.4} argmax={} top5={overlap}/5",
                if am { "same" } else { "DIFF" }
            );
            sum_se += se;
            sum_n += logits.len() as f64;
            n_cases += 1;
            n_argmax += am as usize;
            max_all = max_all.max(md);
            rms_list.push(rms);
        }
    }
    rms_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "[drift-summary] {label} cases={n_cases} pooled_rms={:.4} median_rms={:.4} max|diff|={max_all:.4} argmax_same={n_argmax}/{n_cases}",
        (sum_se / sum_n).sqrt(),
        rms_list[rms_list.len() / 2]
    );
}

fn rel_err(a: &[f32], reference: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &r) in a.iter().zip(reference) {
        num += ((x - r) as f64).powi(2);
        den += (r as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

/// Per-layer cross-check of the CUDA engine against the high-precision CPU reference
/// (`CpuQwen4Model` with f64 dot-product accumulation). Feeds the comma-separated token ids in
/// `LOOPY_DEBUG_TOKS` to both engines. The CUDA side prefills the first `LOOPY_DEBUG_PREFILL`
/// tokens (default 1) in one chunk and then runs 1-token decode steps; the reference runs token
/// by token. For every token from `LOOPY_DEBUG_FROM` (default = prefill length) it compares the
/// residual streams after each attention/FFN block, the pre-LM-head hidden state and the logits,
/// and prints the mean relative error per tap, the argmax agreement and the reference margin.
/// `LOOPY_REF_ACCUM=f32` switches the reference to f32 accumulation. `LOOPY_REF_CACHE=<file>`
/// stores the reference taps and logits on the first run and reuses them afterwards (the file
/// is keyed only by the token list and LOOPY_DEBUG_FROM, so delete it when changing either).
#[test]
#[ignore]
fn debug_real_qwen4_ref_layers() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let toks: Vec<u32> = std::fs::read_to_string(std::env::var("LOOPY_DEBUG_TOKS").expect("toks"))
        .expect("read toks")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let n_prefill: usize = std::env::var("LOOPY_DEBUG_PREFILL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .clamp(1, toks.len());
    let from: usize = std::env::var("LOOPY_DEBUG_FROM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(n_prefill)
        .max(n_prefill - 1);
    let f64_accum = std::env::var("LOOPY_REF_ACCUM").map_or(true, |v| v != "f32");
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(12);
    loopy_core::set_ref_compute(threads, f64_accum);
    std::env::set_var("LOOPY_QWEN4_DEBUG_TAPS", "1");
    // LOOPY_REF_ONLY=1 with LOOPY_REF_CACHE: only build the CPU reference cache, no GPU use,
    // so the slow part can run outside a GPU job.
    let ref_only = std::env::var("LOOPY_REF_ONLY").is_ok_and(|v| v == "1");

    let mut engine = if ref_only {
        None
    } else {
        let device = Device::system_default().expect("cuda device");
        let weights =
            Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
        let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
            .expect("cuda qwen4 engine");
        engine.warmup().expect("warmup");
        engine.reset().expect("reset");
        Some(engine)
    };

    let gguf = Arc::new(GgufFile::open(&model_path).expect("gguf"));
    let cpu = CpuQwen4Model::from_gguf(Arc::clone(&gguf)).expect("cpu model");
    let mut st = CpuQwen4State::new(cpu.config());
    let n_layers = cpu.config().n_trunk_layers;
    let n_taps = 2 * n_layers + 1;
    let hc_dim = cpu.config().hc_dim();
    let vocab = cpu.config().vocab_size;
    let tap_len = |k: usize| if k + 1 == n_taps { cpu.config().hidden_size } else { hc_dim };
    let rec_len: usize = (0..n_taps).map(tap_len).sum::<usize>() + vocab;
    let key: Vec<u32> = [toks.len() as u32, from as u32]
        .into_iter()
        .chain(toks.iter().copied())
        .collect();
    let cache_path = std::env::var("LOOPY_REF_CACHE").ok();
    let mut cached: Option<Vec<f32>> = cache_path.as_ref().and_then(|p| {
        let bytes = std::fs::read(p).ok()?;
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if words.len() < key.len() || words[..key.len()] != key[..] {
            eprintln!("[ref-layers] cache {p} does not match these tokens, recomputing");
            return None;
        }
        eprintln!("[ref-layers] using cached reference {p}");
        Some(words[key.len()..].iter().map(|&w| f32::from_bits(w)).collect())
    });
    let mut to_cache: Vec<f32> = Vec::new();
    let mut cache_off = 0usize;

    let mut sum_err = vec![0.0f64; n_taps];
    let mut max_err = vec![0.0f64; n_taps];
    let mut n_meas = 0usize;
    let mut agree = 0usize;
    let mut logit_rms_sum = 0.0f64;
    let mut rows = Vec::new();
    for (i, &t) in toks.iter().enumerate() {
        let measure = i >= from && i >= n_prefill - 1;
        // Reference (from the cache when present).
        let (ref_taps, ref_logits): (Vec<Vec<f32>>, Vec<f32>) = if let Some(c) = cached.as_ref() {
            if measure {
                let mut taps = Vec::with_capacity(n_taps);
                for k in 0..n_taps {
                    taps.push(c[cache_off..cache_off + tap_len(k)].to_vec());
                    cache_off += tap_len(k);
                }
                let lg = c[cache_off..cache_off + vocab].to_vec();
                cache_off += vocab;
                (taps, lg)
            } else {
                (Vec::new(), Vec::new())
            }
        } else {
            st.taps = if measure { Some(Vec::new()) } else { None };
            let out = if measure {
                cpu.forward_token(t, i, &mut st).expect("cpu fwd")
            } else {
                cpu.forward_token_no_logits(t, i, &mut st).expect("cpu fwd")
            };
            let taps = st.taps.take().unwrap_or_default();
            if measure && cache_path.is_some() {
                for tp in &taps {
                    to_cache.extend_from_slice(tp);
                }
                to_cache.extend_from_slice(&out.logits);
            }
            (taps, out.logits)
        };
        // CUDA.
        let Some(engine) = engine.as_mut() else {
            continue;
        };
        let gpu_logits = if i + 1 < n_prefill {
            None
        } else if i + 1 == n_prefill {
            engine
                .prefill(&toks[..n_prefill], SamplingMode::Logits)
                .expect("prefill")
                .logits
        } else {
            engine
                .forward_window(&[t], SamplingMode::Logits)
                .expect("step")
                .logits
        };
        if !measure {
            continue;
        }
        let gpu_taps = engine.read_debug_taps().expect("taps").expect("taps enabled");
        let mut errs = Vec::with_capacity(n_taps);
        for k in 0..n_taps {
            let e = rel_err(&gpu_taps[k], &ref_taps[k]);
            sum_err[k] += e;
            max_err[k] = max_err[k].max(e);
            errs.push(e);
        }
        n_meas += 1;
        let gl = gpu_logits.expect("gpu logits");
        let rl = &ref_logits;
        let (r1, g1) = (greedy_argmax(rl), greedy_argmax(&gl));
        let mut sorted: Vec<f32> = rl.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let margin = sorted[0] - sorted[1];
        let lrms = (rl
            .iter()
            .zip(&gl)
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / rl.len() as f64)
            .sqrt();
        logit_rms_sum += lrms;
        if r1 == g1 {
            agree += 1;
        }
        rows.push(format!(
            "[ref-layers] tok#{i:5} ref={r1:6} gpu={g1:6} {} margin={margin:.3} gap={:.3} logit_rms={lrms:.4} hidden_rel={:.2e}",
            if r1 == g1 { "ok  " } else { "DIFF" },
            rl[r1 as usize] - rl[g1 as usize],
            errs[n_taps - 1],
        ));
    }
    if cached.take().is_none() {
        if let Some(p) = &cache_path {
            let mut bytes = Vec::with_capacity((key.len() + to_cache.len()) * 4);
            for w in &key {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            for v in &to_cache {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            std::fs::write(p, bytes).expect("write ref cache");
            eprintln!("[ref-layers] wrote reference cache {p} ({} records of {rec_len})", to_cache.len() / rec_len.max(1));
        }
    }
    for r in &rows {
        eprintln!("{r}");
    }
    let n = n_meas.max(1) as f64;
    for l in 0..n_layers {
        eprintln!(
            "[ref-layers] layer {l:2} attn mean={:.2e} max={:.2e} | ffn mean={:.2e} max={:.2e}",
            sum_err[2 * l] / n,
            max_err[2 * l],
            sum_err[2 * l + 1] / n,
            max_err[2 * l + 1]
        );
    }
    eprintln!(
        "[ref-layers] hidden mean={:.2e} max={:.2e}; argmax agree {agree}/{n_meas}; mean logit rms diff {:.4}",
        sum_err[n_taps - 1] / n,
        max_err[n_taps - 1],
        logit_rms_sum / n
    );
}
