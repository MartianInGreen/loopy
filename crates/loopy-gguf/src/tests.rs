use std::path::Path;

use half::f16;
use crate::{
    build_mini_gemma4_assistant_gguf, build_mini_gemma4_moe_gguf, build_mini_qwen4_gguf,
    dequantize_row, dequantize_row_mxfp4, dequantize_row_q2_k, dequantize_row_q3_k,
    dequantize_row_q4_0, dequantize_row_q4_1, dequantize_row_q4_k, dequantize_row_q5_0,
    dequantize_row_q6_k, dequantize_row_q8_0, dot_row_f32, format_gemma4_chat, format_qwen4_chat,
    format_qwen4_chat_with_options, gpt2_byte_to_char, gpt2_bytes_to_unicode, gpt2_char_to_byte,
    gpt2_unicode_to_bytes, quantize_row, strip_qwen4_thinking, ChatFormatOptions, ChatMessage,
    GgmlType, GgufArray, GgufBuilder, GgufFile, GgufValue, LoopyPack, MiniGemma4AssistantSpec,
    MiniGemma4MoeSpec, MiniQwen4Spec, PackedLayout, Tokenizer, TokenizerKind,
    LOOPY_PACK_PAGE_ALIGN,
};
use crate::tokenizer::for_each_qwen4_chunk;

#[test]
fn test_q4_0_exact_nibble_order() {
    let d = f16::from_f32(2.0);
    let mut blk = Vec::with_capacity(18);
    blk.extend_from_slice(&d.to_le_bytes());
    for j in 0..16u8 {
        // Low nibble = j (maps to 0..15 -> j - 8), High nibble = 15 - j (maps to 16..31 -> 7 - j)
        blk.push(j | ((15 - j) << 4));
    }
    let mut out = vec![0.0f32; 32];
    dequantize_row_q4_0(&blk, &mut out).unwrap();
    for j in 0..16 {
        assert_eq!(out[j], ((j as i32 - 8) as f32) * 2.0);
        assert_eq!(out[j + 16], ((7 - j as i32) as f32) * 2.0);
    }
}

#[test]
fn test_q8_0_exact() {
    let d = f16::from_f32(0.5);
    let mut blk = Vec::with_capacity(34);
    blk.extend_from_slice(&d.to_le_bytes());
    for j in 0..32i8 {
        blk.push((j - 16) as u8);
    }
    let mut out = vec![0.0f32; 32];
    dequantize_row_q8_0(&blk, &mut out).unwrap();
    for (j, &val) in out.iter().enumerate() {
        assert_eq!(val, ((j as i32 - 16) as f32) * 0.5);
    }
}

#[test]
fn test_q2_k_and_q3_k_exact_against_ggml_reference() {
    // Q2_K block: scales[16], qs[64], d=1.0, dmin=0.5
    let mut blk2 = Vec::with_capacity(84);
    for i in 0..16u8 {
        blk2.push((i + 1) | (((i % 3) + 1) << 4));
    }
    for i in 0..64u32 {
        blk2.push(((i * 17) & 0xFF) as u8);
    }
    blk2.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    blk2.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());

    let mut out2 = vec![0.0f32; 256];
    dequantize_row_q2_k(&blk2, &mut out2).unwrap();
    assert_eq!(out2[0], -0.5);
    assert_eq!(out2[1], 0.5);
    assert_eq!(out2[16], -1.0);
    assert_eq!(out2[32], -1.5);
    assert_eq!(out2[64], -1.0);
    assert_eq!(out2[96], -0.5);
    assert_eq!(out2[128], -1.5);
    assert_eq!(out2[255], -0.5);

    let x_exact: Vec<f32> = (0..256i32).map(|i| ((i % 7) - 3) as f32).collect();
    let ref_exact2: f32 = out2.iter().zip(x_exact.iter()).map(|(a, b)| a * b).sum();
    let fast_exact2 = dot_row_f32(GgmlType::Q2_K, &blk2, &x_exact).unwrap();
    assert_eq!(ref_exact2, fast_exact2);

    let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 100.0) * 0.03).collect();
    let ref_dot2: f32 = out2.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let fast_dot2 = dot_row_f32(GgmlType::Q2_K, &blk2, &x).unwrap();
    assert!(
        (ref_dot2 - fast_dot2).abs() < 1e-3,
        "Q2_K dot mismatch: ref={ref_dot2}, fast={fast_dot2}"
    );

    // Q3_K block: hmask[32], qs[64], scales[12], d=1.0
    let mut blk3 = Vec::with_capacity(110);
    for i in 0..32u8 {
        blk3.push(if i % 2 == 0 { 0xAA } else { 0x55 });
    }
    for i in 0..64u32 {
        blk3.push(((i * 29) & 0xFF) as u8);
    }
    for i in 0..12u8 {
        blk3.push(33 + i);
    }
    blk3.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());

    let mut out3 = vec![0.0f32; 256];
    dequantize_row_q3_k(&blk3, &mut out3).unwrap();
    assert_eq!(out3[0], 60.0);
    assert_eq!(out3[1], -15.0);
    assert_eq!(out3[16], -8.0);
    assert_eq!(out3[32], 0.0);
    assert_eq!(out3[64], -20.0);
    assert_eq!(out3[96], 0.0);
    assert_eq!(out3[128], -8.0);
    assert_eq!(out3[255], 120.0);

    let ref_exact3: f32 = out3.iter().zip(x_exact.iter()).map(|(a, b)| a * b).sum();
    let fast_exact3 = dot_row_f32(GgmlType::Q3_K, &blk3, &x_exact).unwrap();
    assert_eq!(ref_exact3, fast_exact3);

    let ref_dot3: f32 = out3.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let fast_dot3 = dot_row_f32(GgmlType::Q3_K, &blk3, &x).unwrap();
    assert!(
        (ref_dot3 - fast_dot3).abs() < 1e-3,
        "Q3_K dot mismatch: ref={ref_dot3}, fast={fast_dot3}"
    );
}

#[test]
fn test_q6_k_exact_against_ggml_reference() {
    let mut blk = vec![0u8; 210];
    // ql[0]=0x21, ql[32]=0x43, qh[0]=0xE4, scales[0..16]=1..16, d=1.0
    blk[0] = 0x21;
    blk[32] = 0x43;
    blk[128] = 0xE4;
    for s in 0..16 {
        blk[192 + s] = (s + 1) as u8;
    }
    blk[208..210].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());

    let mut out = vec![0.0f32; 256];
    dequantize_row_q6_k(&blk, &mut out).unwrap();
    assert_eq!(out[0], -31.0);
    assert_eq!(out[32], -39.0);
    assert_eq!(out[64], 10.0);
    assert_eq!(out[96], 140.0);
    assert_eq!(out[16], -64.0);
    assert_eq!(out[48], -128.0);
    assert_eq!(out[80], -192.0);
    assert_eq!(out[112], -256.0);
    assert_eq!(out[128], -288.0);
}

#[test]
fn test_q4_k_exact_against_ggml_reference() {
    let mut blk = vec![0u8; 144];
    blk[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    blk[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    let scales = [1u8, 2, 3, 4, 1, 1, 1, 1, 0x55, 0x66, 0x77, 0x88];
    blk[4..16].copy_from_slice(&scales);
    blk[16] = 0x21; // qs[0]
    blk[16 + 32] = 0x43; // qs[32]

    let mut out = vec![0.0f32; 256];
    dequantize_row_q4_k(&blk, &mut out).unwrap();
    assert_eq!(out[0], 0.5);
    assert_eq!(out[32], 3.5);
    assert_eq!(out[64], 8.5);
    assert_eq!(out[96], 15.5);
    assert_eq!(out[128], -2.5);
    assert_eq!(out[160], -3.0);
}

#[test]
fn test_mxfp4_exact_against_ggml_reference() {
    let mut blk = vec![0u8; 17];
    blk[0] = 127; // E8M0 scale = 1.0 (half = 0.5 applied to doubled kvalues)
    for j in 0..16u8 {
        blk[1 + j as usize] = j | ((15 - j) << 4);
    }
    let mut out = vec![0.0f32; 32];
    dequantize_row_mxfp4(&blk, &mut out).unwrap();
    let expected = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0,
    ];
    assert_eq!(out.as_slice(), &expected);

    // Check e=0 and e=128
    let mut blk2 = vec![0u8; 17];
    blk2[0] = 128;
    blk2[1] = 0x21;
    dequantize_row_mxfp4(&blk2, &mut out).unwrap();
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1], 0.0);
    assert_eq!(out[16], 2.0);
}

#[test]
fn test_quant_roundtrip_and_dot_row_f32() {
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.013).collect();
    let w: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.17).sin() * 1.5).collect();

    for ty in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q6_K,
        GgmlType::MXFP4,
    ] {
        let q = quantize_row(ty, &w).unwrap();
        let mut dq = vec![0.0f32; 256];
        dequantize_row(ty, &q, &mut dq).unwrap();

        let ref_dot: f32 = dq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fast_dot = dot_row_f32(ty, &q, &x).unwrap();
        assert!(
            (ref_dot - fast_dot).abs() < 1e-4,
            "dot mismatch for {ty:?}: ref={ref_dot} fast={fast_dot}"
        );
    }
}

#[test]
fn test_gguf_metadata_types_and_mmap() {
    let mut b = GgufBuilder::new()
        .kv_u32("test.u32", 42)
        .kv_i32("test.i32", -7)
        .kv_f32("test.f32", 3.25)
        .kv_bool("test.bool", true)
        .kv_str("test.str", "hello")
        .kv_array("test.arr_bool", GgufArray::Bool(vec![true, false, true]))
        .kv_array("test.arr_i32", GgufArray::I32(vec![8, 8, 2]))
        .kv_array("test.arr_str", GgufArray::String(vec!["a".into(), "b".into()]));
    b.add_f32_tensor("vec", &[4], &[1.0, 2.0, 3.0, 4.0]);
    let bytes = b.build();

    let path = std::env::temp_dir().join(format!("loopy_gguf_test_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(gguf.version(), 3);
    assert_eq!(gguf.get_u32("test.u32"), Some(42));
    assert_eq!(gguf.get_i32("test.i32"), Some(-7));
    assert_eq!(gguf.get_f32("test.f32"), Some(3.25));
    assert_eq!(gguf.get_bool("test.bool"), Some(true));
    assert_eq!(gguf.get_str("test.str"), Some("hello"));
    assert_eq!(
        gguf.get_metadata("test.arr_bool")
            .and_then(GgufValue::as_bool_vec),
        Some(vec![true, false, true])
    );
    assert_eq!(
        gguf.get_metadata("test.arr_i32")
            .and_then(GgufValue::as_i32_vec),
        Some(vec![8, 8, 2])
    );
    assert_eq!(gguf.dequantize_tensor("vec").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(gguf.gguf_data_slice().len(), 16);
}

#[test]
fn test_synthetic_moe_and_assistant_gguf_roundtrip() {
    let moe_spec = MiniGemma4MoeSpec::default();
    let moe_bytes = build_mini_gemma4_moe_gguf(&moe_spec);
    let moe_gguf = GgufFile::from_bytes(moe_bytes).unwrap();
    assert_eq!(moe_gguf.get_str("general.architecture"), Some("gemma4"));
    assert_eq!(moe_gguf.get_u32("gemma4.block_count"), Some(2));
    assert!(moe_gguf.tensor("blk.0.attn_v.weight").is_some());
    assert!(moe_gguf.tensor("blk.1.attn_v.weight").is_none()); // k_eq_v on full layer
    assert_eq!(
        moe_gguf.require_tensor("token_embd.weight").unwrap().ggml_type,
        GgmlType::Q6_K
    );

    let asst_spec = MiniGemma4AssistantSpec::for_main(&moe_spec);
    let asst_bytes = build_mini_gemma4_assistant_gguf(&asst_spec);
    let asst_gguf = GgufFile::from_bytes(asst_bytes).unwrap();
    assert_eq!(
        asst_gguf.get_str("general.architecture"),
        Some("gemma4-assistant")
    );
    assert_eq!(
        asst_gguf.get_u32("gemma4-assistant.embedding_length_out"),
        Some(256)
    );
    assert!(asst_gguf.tensor("nextn.pre_projection.weight").is_some());
    assert!(asst_gguf.tensor("nextn.post_projection.weight").is_some());

    let tok = Tokenizer::from_gguf(&moe_gguf).unwrap();
    assert_eq!(tok.bos_token_id(), 2);
    assert_eq!(tok.eos_token_id(), 1);
    assert!(tok.is_stop_token(1));
    assert!(tok.is_stop_token(106));

    let formatted = format_gemma4_chat(
        &[ChatMessage::user("hello")],
        ChatFormatOptions::default(),
    );
    assert_eq!(
        formatted,
        "<|turn>user\nhello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
    let ids = tok.encode(&formatted, true).unwrap();
    assert_eq!(ids[0], 2);
    assert_eq!(ids[1], 105);
    assert!(ids.contains(&106));
}

#[test]
fn test_real_gemma4_tokenizer_and_bench_prompts_if_present() {
    let mtp_path = Path::new("~/.cache/loopy/models/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf");
    let prompts_path = Path::new("~/dev/open-source/loopy/bench/prompts.json");
    if !mtp_path.exists() || !prompts_path.exists() {
        return;
    }
    let gguf = GgufFile::open(mtp_path).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tok.vocab_size(), 262_144);
    assert_eq!(tok.bos_token_id(), 2);
    assert_eq!(tok.eos_token_id(), 1);
    assert_eq!(tok.turn_end_id(), Some(106));
    assert!(tok.is_stop_token(106));

    // Exact reference token IDs posted by @bench-baseline for `short_qa`
    let short_raw = "Explain why virtual memory uses multi-level page tables instead of a flat array, covering TLB hits and 4-level translation.";
    assert_eq!(
        tok.encode(short_raw, false).unwrap(),
        vec![
            155122, 3217, 9144, 6571, 6178, 5074, 236772, 5909, 3104, 11740, 5205, 529, 496,
            6648, 3499, 236764, 14086, 34147, 236799, 16737, 532, 236743, 236812, 236772, 5909,
            13959, 236761
        ]
    );

    let formatted = format_gemma4_chat(
        &[ChatMessage::user(short_raw)],
        ChatFormatOptions::default(),
    );
    assert_eq!(
        tok.encode(&formatted, true).unwrap(),
        vec![
            2, 105, 2364, 107, 155122, 3217, 9144, 6571, 6178, 5074, 236772, 5909, 3104, 11740,
            5205, 529, 496, 6648, 3499, 236764, 14086, 34147, 236799, 16737, 532, 236743, 236812,
            236772, 5909, 13959, 236761, 106, 107, 105, 4368, 107, 100, 45518, 107, 101
        ]
    );

    // Verify all 4 prompts in bench/prompts.json match expected lengths & chat template formatting
    let json_text = std::fs::read_to_string(prompts_path).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json_text).unwrap();
    for p in v["prompts"].as_array().unwrap() {
        let prompt = p["prompt"].as_str().unwrap();
        let expected_formatted = p["formatted_prompt"].as_str().unwrap();
        let expected_len = p["expected_prompt_tokens"].as_u64().unwrap() as usize;
        let mine_fmt = format_gemma4_chat(
            &[ChatMessage::user(prompt)],
            ChatFormatOptions::default(),
        );
        assert_eq!(mine_fmt, expected_formatted, "chat template mismatch for {}", p["id"]);
        let encoded = tok.encode(&mine_fmt, true).unwrap();
        assert_eq!(encoded.len(), expected_len, "token count mismatch for {}", p["id"]);
    }

    // Verify round-trip decode on ASCII + unicode + emojis + byte fallback
    let sample = "Hello, world!\n  foo\t🚀 café \u{00a0} 1234";
    let ids = tok.encode(sample, false).unwrap();
    let dec = tok.decode(&ids, true).unwrap();
    assert_eq!(dec, sample);

    // Verify incremental TokenStreamDecoder buffers partial UTF-8 bytes cleanly
    let rocket_ids = tok.encode("🚀", false).unwrap();
    let mut stream = tok.stream_decoder(true);
    let mut collected = String::new();
    for id in rocket_ids {
        collected.push_str(&stream.push(id));
    }
    collected.push_str(&stream.finish());
    assert_eq!(collected, "🚀");

    // Verify multi-turn Gemma 4 chat template strips thinking from prior model turns
    let conv = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("Hi"),
        ChatMessage::assistant("<|channel>thought\nsecret<channel|>Hello!"),
        ChatMessage::user("Next"),
    ];
    let formatted_conv = format_gemma4_chat(&conv, ChatFormatOptions::default());
    assert_eq!(
        formatted_conv,
        "<|turn>system\nBe concise.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nNext<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
}

#[test]
fn test_loopy_pack_v1_bit_exact_roundtrip_and_mmap_cache() {
    let spec = MiniGemma4MoeSpec::default();
    let gguf_bytes = build_mini_gemma4_moe_gguf(&spec);
    let gguf = GgufFile::from_bytes(gguf_bytes).unwrap();

    let pack_path =
        std::env::temp_dir().join(format!("loopy_pack_test_{}.lpack", std::process::id()));
    let _ = std::fs::remove_file(&pack_path);

    let (pack, used_path, built1) = LoopyPack::open_or_build(&gguf, Some(&pack_path)).unwrap();
    assert!(built1);
    assert_eq!(used_path, pack_path);

    // Second open_or_build must hit existing cache without rebuilding
    let (pack2, _, built2) = LoopyPack::open_or_build(&gguf, Some(&pack_path)).unwrap();
    assert!(!built2);
    assert_eq!(pack2.source_fingerprint(), pack.source_fingerprint());
    let _ = std::fs::remove_file(&pack_path);

    // 16 KiB file offset alignment and OS-page-aligned mmap data pointer (16 KiB on macOS, 4 KiB on Linux)
    assert_eq!(pack.data_offset() % LOOPY_PACK_PAGE_ALIGN, 0);
    let os_page_align = if cfg!(target_os = "macos") {
        LOOPY_PACK_PAGE_ALIGN
    } else {
        4096
    };
    assert_eq!(pack.data_ptr() as usize % os_page_align, 0);
    for e in pack.entries() {
        assert_eq!(e.layout.base_offset() % 16, 0, "unaligned entry {}", e.name);
    }

    // Bit-exact Q6_K token_embd equivalence
    let raw_embd = gguf.dequantize_tensor("token_embd.weight").unwrap();
    let packed_embd = pack.dequantize_entry_to_f32("token_embd.weight").unwrap();
    assert_eq!(raw_embd, packed_embd);

    // Bit-exact LoopyQ4_0 equivalence on dense/attn matrices
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_output.weight",
    ] {
        assert!(matches!(
            pack.entry(name).unwrap().layout,
            PackedLayout::LoopyQ4_0 { .. }
        ));
        let raw = gguf.dequantize_tensor(name).unwrap();
        let packed = pack.dequantize_entry_to_f32(name).unwrap();
        assert_eq!(raw, packed, "bit-exact mismatch on {name}");
    }

    // Router F32 -> F16 equivalence
    for layer in 0..2 {
        let rname = format!("blk.{layer}.ffn_gate_inp.weight");
        assert!(matches!(
            pack.entry(&rname).unwrap().layout,
            PackedLayout::RouterF16 { .. }
        ));
        let raw = gguf.dequantize_tensor(&rname).unwrap();
        let packed = pack.dequantize_entry_to_f32(&rname).unwrap();
        assert_eq!(raw.len(), packed.len());
        for (a, b) in raw.iter().zip(packed.iter()) {
            assert_eq!(f16::from_f32(*a).to_f32(), *b);
        }
    }

    // Bit-exact LoopyMoeQ4_0 expert slab equivalence
    let d = spec.hidden_size;
    let moe_ff = spec.expert_feed_forward_length;
    for layer in 0..2 {
        assert!(pack.moe_entry(layer).is_some());
        let raw_gu = gguf
            .dequantize_tensor(&format!("blk.{layer}.ffn_gate_up_exps.weight"))
            .unwrap();
        let raw_down = gguf
            .dequantize_tensor(&format!("blk.{layer}.ffn_down_exps.weight"))
            .unwrap();
        for exp in 0..spec.n_experts {
            let (g, u, dn) = pack.dequantize_moe_expert(layer, exp).unwrap();
            let gu_base = exp * (d * 2 * moe_ff);
            assert_eq!(g.as_slice(), &raw_gu[gu_base..gu_base + d * moe_ff]);
            assert_eq!(
                u.as_slice(),
                &raw_gu[gu_base + d * moe_ff..gu_base + 2 * d * moe_ff]
            );
            let dn_base = exp * (moe_ff * d);
            assert_eq!(dn.as_slice(), &raw_down[dn_base..dn_base + moe_ff * d]);
        }
    }
}

#[test]
fn test_q5_0_and_q4_1_exact_against_ggml_reference() {
    // Q5_0: 22 bytes / 32 elems = f16 d + u32 qh + u8 qs[16]
    let d5 = f16::from_f32(0.25);
    // Alternate high bits across low half (bits 0..16) and high half (bits 16..32)
    let qh: u32 = 0xA5A5_5A5A;
    let mut blk5 = Vec::with_capacity(22);
    blk5.extend_from_slice(&d5.to_le_bytes());
    blk5.extend_from_slice(&qh.to_le_bytes());
    for j in 0..16u8 {
        blk5.push(j | ((15 - j) << 4));
    }
    let mut out5 = vec![0.0f32; 32];
    dequantize_row_q5_0(&blk5, &mut out5).unwrap();
    for j in 0..16usize {
        let hi0 = ((qh >> j) & 1) << 4;
        let hi1 = ((qh >> (j + 16)) & 1) << 4;
        let q0 = ((j as u32) | hi0) as i32 - 16;
        let q1 = (((15 - j) as u32) | hi1) as i32 - 16;
        assert_eq!(out5[j], (q0 as f32) * 0.25);
        assert_eq!(out5[j + 16], (q1 as f32) * 0.25);
    }
    let x_exact: Vec<f32> = (0..32i32).map(|i| ((i % 7) - 3) as f32).collect();
    let ref_dot5: f32 = out5.iter().zip(x_exact.iter()).map(|(a, b)| a * b).sum();
    let fast_dot5 = dot_row_f32(GgmlType::Q5_0, &blk5, &x_exact).unwrap();
    assert_eq!(ref_dot5, fast_dot5);

    // Q4_1: 20 bytes / 32 elems = f16 d + f16 m + u8 qs[16]
    let d41 = f16::from_f32(0.5);
    let m41 = f16::from_f32(-3.25);
    let mut blk41 = Vec::with_capacity(20);
    blk41.extend_from_slice(&d41.to_le_bytes());
    blk41.extend_from_slice(&m41.to_le_bytes());
    for j in 0..16u8 {
        blk41.push(j | ((15 - j) << 4));
    }
    let mut out41 = vec![0.0f32; 32];
    dequantize_row_q4_1(&blk41, &mut out41).unwrap();
    for j in 0..16usize {
        assert_eq!(out41[j], (j as f32) * 0.5 - 3.25);
        assert_eq!(out41[j + 16], ((15 - j) as f32) * 0.5 - 3.25);
    }
    let ref_dot41: f32 = out41.iter().zip(x_exact.iter()).map(|(a, b)| a * b).sum();
    let fast_dot41 = dot_row_f32(GgmlType::Q4_1, &blk41, &x_exact).unwrap();
    assert_eq!(ref_dot41, fast_dot41);

    // Verify is_supported_cpu_dequant
    assert!(GgmlType::Q5_0.is_supported_cpu_dequant());
    assert!(GgmlType::Q4_1.is_supported_cpu_dequant());
}

#[test]
fn test_gpt2_byte_unicode_bijection() {
    assert_eq!(gpt2_byte_to_char(0x00), '\u{0100}');
    assert_eq!(gpt2_byte_to_char(b'\n'), 'Ċ');
    assert_eq!(gpt2_byte_to_char(b' '), 'Ġ');
    assert_eq!(gpt2_byte_to_char(b'!'), '!');
    assert_eq!(gpt2_byte_to_char(b'~'), '~');
    assert_eq!(gpt2_byte_to_char(0x7F), '\u{0121}');
    assert_eq!(gpt2_byte_to_char(0xA0), '\u{0142}');
    assert_eq!(gpt2_byte_to_char(0xAD), '\u{0143}');
    assert_eq!(gpt2_byte_to_char(0xFF), 'ÿ');

    let all_bytes: Vec<u8> = (0u8..=255u8).collect();
    let encoded = gpt2_bytes_to_unicode(&all_bytes);
    assert_eq!(encoded.chars().count(), 256);
    let decoded = gpt2_unicode_to_bytes(&encoded);
    assert_eq!(decoded, all_bytes);

    for b in 0u8..=255u8 {
        let ch = gpt2_byte_to_char(b);
        assert_eq!(gpt2_char_to_byte(ch), Some(b));
    }
    assert_eq!(gpt2_char_to_byte(' '), None);
    assert_eq!(gpt2_char_to_byte('\u{0144}'), None);
}

#[test]
fn test_qwen4_pretokenizer_chunks() {
    let split = |s: &str| -> Vec<String> {
        let mut out = Vec::new();
        for_each_qwen4_chunk(s, |c| out.push(c.to_string()));
        out
    };

    assert_eq!(
        split("don't I've we'LL he'D IT'S they'RE I'm"),
        vec![
            "don", "'t", " I", "'ve", " we", "'LL", " he", "'D", " IT", "'S", " they", "'RE",
            " I", "'m"
        ]
    );
    assert_eq!(
        split("hello, world!\n"),
        vec!["hello", ",", " world", "!\n"]
    );
    assert_eq!(split("1234"), vec!["1", "2", "3", "4"]);
    assert_eq!(split("   123"), vec!["  ", " ", "1", "2", "3"]);
    assert_eq!(split("   \n\n  foo"), vec!["   \n\n", " ", " foo"]);
    assert_eq!(split("foo  "), vec!["foo", "  "]);
    assert_eq!(split("a + b"), vec!["a", " +", " b"]);
    assert_eq!(split("a++b"), vec!["a", "++", "b"]);
    assert_eq!(split("  .foo"), vec![" ", " .", "foo"]);
    assert_eq!(split("\t.foo"), vec!["\t", ".foo"]);
    assert_eq!(
        split("café e\u{0301} 你好42"),
        vec!["café", " e\u{0301}", " 你好", "4", "2"]
    );
}

#[test]
fn test_gpt2_bpe_ignore_merges_specials_and_streaming() {
    // Build a minimal GPT-2 BPE vocab where "Ġdirect" is in vocab WITHOUT any merge rule creating it.
    // With pre="qwen4", ignore_merges=true MUST emit its single token ID directly.
    // With pre="default", ignore_merges=false MUST fall back to byte/merge encoding.
    let mut tokens = Vec::new();
    let mut ttypes = Vec::new();
    for b in 0u8..=255u8 {
        tokens.push(gpt2_byte_to_char(b).to_string());
        ttypes.push(1i32);
    }
    let pad_id = tokens.len() as u32;
    tokens.push("<|endoftext|>".to_string());
    ttypes.push(3);
    let im_start_id = tokens.len() as u32;
    tokens.push("<|im_start|>".to_string());
    ttypes.push(3);
    let eos_id = tokens.len() as u32;
    tokens.push("<|im_end|>".to_string());
    ttypes.push(3);
    let short_sp_id = tokens.len() as u32;
    tokens.push("<|sp|>".to_string());
    ttypes.push(4);
    let long_sp_id = tokens.len() as u32;
    tokens.push("<|sp|>long".to_string());
    ttypes.push(4);
    let direct_id = tokens.len() as u32;
    tokens.push("Ġdirect".to_string());
    ttypes.push(1);
    let merged_hi_id = tokens.len() as u32;
    tokens.push("hi".to_string());
    ttypes.push(1);

    let build_tok = |pre: &str| {
        let bytes = GgufBuilder::new()
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_str("tokenizer.ggml.pre", pre)
            .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens.clone()))
            .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes.clone()))
            .kv_array(
                "tokenizer.ggml.merges",
                GgufArray::String(vec!["h i".to_string()]),
            )
            .kv_u32("tokenizer.ggml.eos_token_id", eos_id)
            .kv_u32("tokenizer.ggml.padding_token_id", pad_id)
            .kv_bool("tokenizer.ggml.add_bos_token", false)
            .build();
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        Tokenizer::from_gguf(&gguf).unwrap()
    };

    let tok_qwen4 = build_tok("qwen4");
    assert_eq!(tok_qwen4.kind(), TokenizerKind::Gpt2Bpe);
    assert!(tok_qwen4.ignore_merges());
    assert!(!tok_qwen4.add_bos_token());
    assert!(tok_qwen4.is_stop_token(eos_id));
    assert!(tok_qwen4.is_stop_token(pad_id));
    assert!(tok_qwen4.is_eog_token(eos_id));
    assert!(tok_qwen4.is_eog_token(pad_id));

    // ignore_merges=true emits direct_id for " direct" even with no merge rule
    let ids = tok_qwen4.encode("hi direct", false).unwrap();
    assert_eq!(ids, vec![merged_hi_id, direct_id]);
    assert_eq!(tok_qwen4.decode(&ids, true).unwrap(), "hi direct");

    // ignore_merges=false does NOT short-circuit " direct"
    let tok_default = build_tok("default");
    assert!(!tok_default.ignore_merges());
    let ids_default = tok_default.encode("hi direct", false).unwrap();
    assert_eq!(ids_default[0], merged_hi_id);
    assert_eq!(ids_default.len(), 1 + 7); // "hi" + 7 raw bytes for " direct"
    assert_eq!(tok_default.decode(&ids_default, true).unwrap(), "hi direct");

    // Longest-first special token matching
    let sp_ids = tok_qwen4
        .encode("<|im_start|><|sp|>long<|sp|><|im_end|>", false)
        .unwrap();
    assert_eq!(sp_ids, vec![im_start_id, long_sp_id, short_sp_id, eos_id]);
    assert_eq!(tok_qwen4.decode(&sp_ids, true).unwrap(), "");
    assert_eq!(
        tok_qwen4.decode(&sp_ids, false).unwrap(),
        "<|im_start|><|sp|>long<|sp|><|im_end|>"
    );

    // Lossless streaming UTF-8 decode across split multi-byte emoji + CJK tokens
    let utf8_sample = "Hello 🚀 你好 café!\n";
    let utf8_ids = tok_qwen4.encode(utf8_sample, false).unwrap();
    assert_eq!(tok_qwen4.decode(&utf8_ids, true).unwrap(), utf8_sample);
    let mut stream = tok_qwen4.stream_decoder(true);
    let mut streamed = String::new();
    for id in utf8_ids {
        streamed.push_str(&stream.push(id));
    }
    streamed.push_str(&stream.finish());
    assert_eq!(streamed, utf8_sample);
}

#[test]
fn test_qwen4_chat_template_and_strip_thinking() {
    let msgs = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("What is 2+2?"),
        ChatMessage::assistant("<think>2+2=4</think>4"),
        ChatMessage::user("And 3+3?"),
    ];

    let no_think = format_qwen4_chat(&msgs, false);
    assert_eq!(
        no_think,
        "<|im_start|>system\nBe concise.<|im_end|>\n\
         <|im_start|>user\nWhat is 2+2?<|im_end|>\n\
         <|im_start|>assistant\n<think>2+2=4</think>4<|im_end|>\n\
         <|im_start|>user\nAnd 3+3?<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    );

    let with_think = format_qwen4_chat(&msgs, true);
    assert!(with_think.ends_with("<|im_start|>assistant\n<think>"));

    let no_gen = format_qwen4_chat_with_options(
        &[ChatMessage::user("Hi")],
        ChatFormatOptions {
            add_generation_prompt: false,
            enable_thinking: false,
            include_bos_token: false,
        },
    );
    assert_eq!(no_gen, "<|im_start|>user\nHi<|im_end|>\n");

    assert_eq!(strip_qwen4_thinking("<think>scratchpad</think>Final answer"), "Final answer");
}

#[test]
fn test_synthetic_mini_qwen4_gguf_roundtrip() {
    let spec = MiniQwen4Spec::default();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = GgufFile::from_bytes(bytes).unwrap();

    assert_eq!(gguf.get_str("general.architecture"), Some("qwen4exp"));
    assert_eq!(gguf.get_u32("qwen4exp.block_count"), Some(5));
    assert_eq!(gguf.get_u32("qwen4exp.nextn_predict_layers"), Some(1));
    assert_eq!(gguf.get_u32("qwen4exp.embedding_length"), Some(256));
    assert_eq!(gguf.get_u32("qwen4exp.hyper_connection.count"), Some(4));
    assert_eq!(gguf.get_u32("qwen4exp.attention.indexer.top_k"), Some(8));
    assert_eq!(
        gguf.require_tensor("per_layer_token_embd.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q5_0
    );
    assert_eq!(
        gguf.require_tensor("blk.1.ple_conv1d.weight")
            .unwrap()
            .ggml_type,
        GgmlType::F16
    );
    assert_eq!(
        gguf.require_tensor("output_hc_down.weight")
            .unwrap()
            .ggml_type,
        GgmlType::BF16
    );
    assert_eq!(
        gguf.require_tensor("blk.0.ffn_gate_exps.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q4_K
    );
    assert_eq!(
        gguf.require_tensor("blk.2.ffn_gate_exps.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q6_K
    );
    assert_eq!(
        gguf.require_tensor("blk.3.ffn_up_exps.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q8_0
    );
    assert_eq!(
        gguf.require_tensor("blk.4.ffn_gate_exps.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q4_0
    );
    assert!(gguf.tensor("blk.0.attn_qkv_gate.weight").is_some());
    assert!(gguf.tensor("blk.3.attn_q.weight").is_some());
    assert!(gguf.tensor("blk.3.indexer.q_proj.weight").is_some());
    assert!(gguf.tensor("blk.4.nextn.eh_proj.weight").is_some());
    assert!(gguf.tensor("blk.4.nextn.hc_head_up.weight").is_some());

    // Dequantize PLE Q5_0 table and verify finite values
    let ple_f32 = gguf.dequantize_tensor("per_layer_token_embd.weight").unwrap();
    assert_eq!(ple_f32.len(), 64 * (37 + 41 + 43 + 47));
    assert!(ple_f32.iter().all(|v| v.is_finite()));

    // Verify tokenizer + chat template round-trip on synthetic Qwen4 GGUF
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tok.kind(), TokenizerKind::Gpt2Bpe);
    assert!(tok.ignore_merges());
    assert!(!tok.add_bos_token());
    let prompt = format_qwen4_chat(&[ChatMessage::user("hello world!")], false);
    let ids = tok.encode(&prompt, false).unwrap();
    assert_eq!(tok.decode(&ids, false).unwrap(), prompt);

    // Compact d=128 spec also builds and validates cleanly
    let compact_gguf = GgufFile::from_bytes(build_mini_qwen4_gguf(&MiniQwen4Spec::compact_d128()))
        .unwrap();
    assert_eq!(compact_gguf.get_u32("qwen4exp.embedding_length"), Some(128));
    assert_eq!(
        compact_gguf
            .require_tensor("per_layer_token_embd.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q5_0
    );
}

#[test]
fn test_qwen4_pack_layouts_roundtrip_bit_exact() {
    fn deterministic_blocks(ty: GgmlType, total_elems: usize, mut seed: u64) -> Vec<u8> {
        let be = ty.block_size();
        let bb = ty.type_size();
        let nb = total_elems / be;
        let mut out = vec![0u8; nb * bb];
        let d_bits = f16::from_f32(0.0625).to_le_bytes();
        let dmin_bits = f16::from_f32(0.03125).to_le_bytes();
        for b in 0..nb {
            let blk = &mut out[b * bb..(b + 1) * bb];
            for byte in blk.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *byte = (seed >> 32) as u8;
            }
            match ty {
                GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::Q4_0 => {
                    blk[0..2].copy_from_slice(&d_bits);
                }
                GgmlType::Q4_K | GgmlType::Q5_K => {
                    blk[0..2].copy_from_slice(&d_bits);
                    blk[2..4].copy_from_slice(&dmin_bits);
                }
                GgmlType::Q6_K => {
                    blk[208..210].copy_from_slice(&d_bits);
                }
                _ => {}
            }
        }
        out
    }

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "qwen4exp")
        .kv_u32("qwen4exp.embedding_length", 256);

    // CPU-only PLE must be excluded from Qwen4 packs.
    let ple_bytes = deterministic_blocks(GgmlType::Q4_0, 32 * 4, 1);
    b.add_raw_tensor("per_layer_token_embd.weight", &[32, 4], GgmlType::Q4_0, ple_bytes);

    // HC down stream-major (Q5_K & Q6_K)
    let hc_dn_q5k = deterministic_blocks(GgmlType::Q5_K, 1024 * 8, 2);
    let hc_dn_q6k = deterministic_blocks(GgmlType::Q6_K, 1024 * 4, 3);
    let hc_dn_q4k = deterministic_blocks(GgmlType::Q4_K, 1024 * 4, 4);
    b.add_raw_tensor("blk.0.hc_attn_down_inject.weight", &[1024, 8], GgmlType::Q5_K, hc_dn_q5k);
    b.add_raw_tensor("output_hc_down.weight", &[1024, 4], GgmlType::Q6_K, hc_dn_q6k);
    b.add_raw_tensor("blk.1.nextn.hc_head_down.weight", &[1024, 4], GgmlType::Q4_K, hc_dn_q4k);

    // HC up column-major (Q5_K & Q6_K)
    let hc_up_q5k = deterministic_blocks(GgmlType::Q5_K, 256 * 16, 5);
    let hc_up_q6k = deterministic_blocks(GgmlType::Q6_K, 256 * 16, 6);
    b.add_raw_tensor("blk.0.hc_attn_up.weight", &[256, 16], GgmlType::Q5_K, hc_up_q5k);
    b.add_raw_tensor("output_hc_up.weight", &[256, 16], GgmlType::Q6_K, hc_up_q6k);

    // MoE layer 0: IQ2_S gate+up, IQ3_XXS down, F32 router (must stay F32 Raw), Q6_K shared expert
    let n_exp = 3usize;
    let d = 256usize;
    let ff = 4usize;
    let g0 = deterministic_blocks(GgmlType::IQ2_S, d * ff * n_exp, 7);
    let u0 = deterministic_blocks(GgmlType::IQ2_S, d * ff * n_exp, 8);
    let dn0 = deterministic_blocks(GgmlType::IQ3_XXS, d * ff * n_exp, 9);
    let router0: Vec<u8> = (0..(d * n_exp))
        .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
        .collect();
    let sh0 = deterministic_blocks(GgmlType::Q6_K, d * ff, 10);
    b.add_raw_tensor(
        "blk.0.ffn_gate_exps.weight",
        &[d as u64, ff as u64, n_exp as u64],
        GgmlType::IQ2_S,
        g0,
    );
    b.add_raw_tensor(
        "blk.0.ffn_up_exps.weight",
        &[d as u64, ff as u64, n_exp as u64],
        GgmlType::IQ2_S,
        u0,
    );
    b.add_raw_tensor(
        "blk.0.ffn_down_exps.weight",
        &[d as u64, ff as u64, n_exp as u64],
        GgmlType::IQ3_XXS,
        dn0,
    );
    b.add_raw_tensor("blk.0.ffn_gate_inp.weight", &[d as u64, n_exp as u64], GgmlType::F32, router0);
    b.add_raw_tensor("blk.0.ffn_gate_shexp.weight", &[d as u64, ff as u64], GgmlType::Q6_K, sh0);

    // MoE layer 1: IQ2_XS gate+up and down
    let g1 = deterministic_blocks(GgmlType::IQ2_XS, d * ff * 2, 11);
    let u1 = deterministic_blocks(GgmlType::IQ2_XS, d * ff * 2, 12);
    let dn1 = deterministic_blocks(GgmlType::IQ2_XS, d * ff * 2, 13);
    b.add_raw_tensor(
        "blk.1.ffn_gate_exps.weight",
        &[d as u64, ff as u64, 2],
        GgmlType::IQ2_XS,
        g1,
    );
    b.add_raw_tensor(
        "blk.1.ffn_up_exps.weight",
        &[d as u64, ff as u64, 2],
        GgmlType::IQ2_XS,
        u1,
    );
    b.add_raw_tensor(
        "blk.1.ffn_down_exps.weight",
        &[d as u64, ff as u64, 2],
        GgmlType::IQ2_XS,
        dn1,
    );

    let gguf = GgufFile::from_bytes(b.build()).unwrap();
    let packed_bytes = LoopyPack::build_to_bytes(&gguf).unwrap();
    let pack = LoopyPack::from_bytes(packed_bytes).unwrap();

    assert!(pack.entry("per_layer_token_embd.weight").is_none());
    assert!(matches!(
        pack.entry("blk.0.ffn_gate_inp.weight").unwrap().layout,
        PackedLayout::Raw { ggml_type: GgmlType::F32, .. }
    ));

    for name in [
        "blk.0.hc_attn_down_inject.weight",
        "output_hc_down.weight",
        "blk.1.nextn.hc_head_down.weight",
    ] {
        assert!(matches!(pack.entry(name).unwrap().layout, PackedLayout::Qwen4HcDownStream { .. }));
        assert_eq!(gguf.dequantize_tensor(name).unwrap(), pack.dequantize_entry_to_f32(name).unwrap());
    }
    for name in ["blk.0.hc_attn_up.weight", "output_hc_up.weight"] {
        assert!(matches!(pack.entry(name).unwrap().layout, PackedLayout::Qwen4HcUpColMajor { .. }));
        assert_eq!(gguf.dequantize_tensor(name).unwrap(), pack.dequantize_entry_to_f32(name).unwrap());
    }
    assert_eq!(
        gguf.dequantize_tensor("blk.0.ffn_gate_inp.weight").unwrap(),
        pack.dequantize_entry_to_f32("blk.0.ffn_gate_inp.weight").unwrap()
    );
    assert_eq!(
        gguf.dequantize_tensor("blk.0.ffn_gate_shexp.weight").unwrap(),
        pack.dequantize_entry_to_f32("blk.0.ffn_gate_shexp.weight").unwrap()
    );

    for (layer, ne) in [(0usize, 3usize), (1usize, 2usize)] {
        let raw_g = gguf.dequantize_tensor(&format!("blk.{layer}.ffn_gate_exps.weight")).unwrap();
        let raw_u = gguf.dequantize_tensor(&format!("blk.{layer}.ffn_up_exps.weight")).unwrap();
        let raw_dn = gguf.dequantize_tensor(&format!("blk.{layer}.ffn_down_exps.weight")).unwrap();
        let mat_elems = d * ff;
        for e in 0..ne {
            let (pg, pu) = pack.dequantize_qwen4_moe_gate_up(layer, e).unwrap();
            let pdn = pack.dequantize_qwen4_moe_down(layer, e).unwrap();
            assert_eq!(pg.as_slice(), &raw_g[e * mat_elems..(e + 1) * mat_elems]);
            assert_eq!(pu.as_slice(), &raw_u[e * mat_elems..(e + 1) * mat_elems]);
            assert_eq!(pdn.as_slice(), &raw_dn[e * mat_elems..(e + 1) * mat_elems]);
        }
    }

    // Packing MiniQwen4Spec also excludes PLE and preserves every GPU tensor.
    let mini_gguf = GgufFile::from_bytes(build_mini_qwen4_gguf(&MiniQwen4Spec::default())).unwrap();
    let mini_pack = LoopyPack::from_bytes(LoopyPack::build_to_bytes(&mini_gguf).unwrap()).unwrap();
    assert!(mini_pack.entry("per_layer_token_embd.weight").is_none());
    assert!(mini_pack.entry("token_embd.weight").is_some());
}
