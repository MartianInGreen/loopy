use crate::gguf::{GgufArray, GgufValue, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC};
use crate::quant::{quantize_row, GgmlType};
use crate::tokenizer::gpt2_byte_to_char;

pub struct GgufBuilder {
    alignment: usize,
    kv: Vec<(String, GgufValue)>,
    tensors: Vec<PendingTensor>,
}

struct PendingTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            alignment: GGUF_DEFAULT_ALIGNMENT,
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn kv_str(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.kv.push((k.into(), GgufValue::String(v.into())));
        self
    }

    pub fn kv_u32(mut self, k: impl Into<String>, v: u32) -> Self {
        self.kv.push((k.into(), GgufValue::U32(v)));
        self
    }

    pub fn kv_i32(mut self, k: impl Into<String>, v: i32) -> Self {
        self.kv.push((k.into(), GgufValue::I32(v)));
        self
    }

    pub fn kv_f32(mut self, k: impl Into<String>, v: f32) -> Self {
        self.kv.push((k.into(), GgufValue::F32(v)));
        self
    }

    pub fn kv_bool(mut self, k: impl Into<String>, v: bool) -> Self {
        self.kv.push((k.into(), GgufValue::Bool(v)));
        self
    }

    pub fn kv_array(mut self, k: impl Into<String>, arr: GgufArray) -> Self {
        self.kv.push((k.into(), GgufValue::Array(arr)));
        self
    }

    pub fn add_f32_tensor(&mut self, name: impl Into<String>, dims: &[u64], values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push(PendingTensor {
            name: name.into(),
            dims: dims.to_vec(),
            ggml_type: GgmlType::F32,
            data: bytes,
        });
    }

    pub fn add_quantized_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ggml_type: GgmlType,
        values: &[f32],
    ) {
        let ne0 = dims[0] as usize;
        let n_rows: usize = dims[1..].iter().map(|&d| d as usize).product::<usize>().max(1);
        assert_eq!(values.len(), ne0 * n_rows);
        let mut bytes = Vec::new();
        for r in 0..n_rows {
            let row = &values[r * ne0..(r + 1) * ne0];
            let q = quantize_row(ggml_type, row).expect("valid row size for quantize_row");
            bytes.extend_from_slice(&q);
        }
        self.tensors.push(PendingTensor {
            name: name.into(),
            dims: dims.to_vec(),
            ggml_type,
            data: bytes,
        });
    }

    pub fn add_raw_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) {
        self.tensors.push(PendingTensor {
            name: name.into(),
            dims: dims.to_vec(),
            ggml_type,
            data,
        });
    }

    pub fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());

        for (k, v) in &self.kv {
            write_str(&mut out, k);
            write_value(&mut out, v);
        }

        let mut cur_offset = 0u64;
        for t in &self.tensors {
            let rem = (cur_offset as usize) % self.alignment;
            if rem != 0 {
                cur_offset += (self.alignment - rem) as u64;
            }
            write_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
            out.extend_from_slice(&cur_offset.to_le_bytes());
            cur_offset += t.data.len() as u64;
        }

        if !self.tensors.is_empty() {
            let rem = out.len() % self.alignment;
            if rem != 0 {
                out.resize(out.len() + (self.alignment - rem), 0);
            }
        }
        let data_start = out.len();
        let mut written_off = 0usize;
        for t in &self.tensors {
            let rem = written_off % self.alignment;
            if rem != 0 {
                let pad = self.alignment - rem;
                out.resize(out.len() + pad, 0);
                written_off += pad;
            }
            out.extend_from_slice(&t.data);
            written_off += t.data.len();
        }
        debug_assert_eq!(out.len(), data_start + written_off);
        out
    }
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn gguf_val_type(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_value(out: &mut Vec<u8>, v: &GgufValue) {
    out.extend_from_slice(&gguf_val_type(v).to_le_bytes());
    write_value_body(out, v);
}

fn write_value_body(out: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::String(s) => write_str(out, s),
        GgufValue::Array(arr) => write_array_body(out, arr),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

fn write_array_body(out: &mut Vec<u8>, arr: &GgufArray) {
    match arr {
        GgufArray::U8(v) => {
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v);
        }
        GgufArray::I8(v) => {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                out.push(x as u8);
            }
        }
        GgufArray::U16(v) => {
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I16(v) => {
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::U32(v) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I32(v) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::F32(v) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::Bool(v) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                out.push(u8::from(x));
            }
        }
        GgufArray::String(v) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for s in v {
                write_str(out, s);
            }
        }
        GgufArray::U64(v) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I64(v) => {
            out.extend_from_slice(&11u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::F64(v) => {
            out.extend_from_slice(&12u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::Nested(v) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for item in v {
                write_array_body(out, item);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct MiniGemma4MoeSpec {
    pub hidden_size: usize,
    pub feed_forward_length: usize,
    pub expert_feed_forward_length: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub n_heads: usize,
    pub n_kv_swa: usize,
    pub head_dim_swa: usize,
    pub n_kv_full: usize,
    pub head_dim_full: usize,
    pub is_swa: Vec<bool>,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub context_length: usize,
    pub token_embd_type: GgmlType,
    pub weight_type: GgmlType,
    pub seed: u64,
}

impl Default for MiniGemma4MoeSpec {
    /// Default spec uses `hidden_size = 256` so `token_embd.weight` is valid `Q6_K` (`ne0 % 256 == 0`).
    fn default() -> Self {
        Self {
            hidden_size: 256,
            feed_forward_length: 128,
            expert_feed_forward_length: 64,
            n_experts: 8,
            n_experts_used: 2,
            n_heads: 4,
            n_kv_swa: 2,
            head_dim_swa: 32,
            n_kv_full: 1,
            head_dim_full: 64,
            is_swa: vec![true, false],
            vocab_size: 256,
            sliding_window: 1024,
            context_length: 4096,
            token_embd_type: GgmlType::Q6_K,
            weight_type: GgmlType::Q4_0,
            seed: 0x6E_6D_4A_42,
        }
    }
}

impl MiniGemma4MoeSpec {
    /// Compact `d=128` spec using `Q8_0` for `token_embd` (since `Q6_K` requires `ne0 % 256 == 0`).
    pub fn d128_q8_embd() -> Self {
        Self {
            hidden_size: 128,
            token_embd_type: GgmlType::Q8_0,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct MiniGemma4AssistantSpec {
    pub hidden_size: usize,
    pub hidden_size_out: usize,
    pub feed_forward_length: usize,
    pub n_heads: usize,
    pub n_kv_swa: usize,
    pub head_dim_swa: usize,
    pub n_kv_full: usize,
    pub head_dim_full: usize,
    pub is_swa: Vec<bool>,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub context_length: usize,
    pub weight_type: GgmlType,
    pub seed: u64,
}

impl Default for MiniGemma4AssistantSpec {
    fn default() -> Self {
        Self {
            hidden_size: 64,
            hidden_size_out: 256,
            feed_forward_length: 128,
            n_heads: 4,
            n_kv_swa: 2,
            head_dim_swa: 32,
            n_kv_full: 1,
            head_dim_full: 64,
            is_swa: vec![true, false],
            vocab_size: 256,
            sliding_window: 1024,
            context_length: 4096,
            weight_type: GgmlType::Q8_0,
            seed: 0x41_53_53_54,
        }
    }
}

impl MiniGemma4AssistantSpec {
    pub fn for_main(main: &MiniGemma4MoeSpec) -> Self {
        Self {
            hidden_size_out: main.hidden_size,
            n_heads: main.n_heads,
            n_kv_swa: main.n_kv_swa,
            head_dim_swa: main.head_dim_swa,
            n_kv_full: main.n_kv_full,
            head_dim_full: main.head_dim_full,
            vocab_size: main.vocab_size,
            sliding_window: main.sliding_window,
            context_length: main.context_length,
            ..Self::default()
        }
    }
}

struct DetRng(u64);

impl DetRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_sym(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_sym(scale)).collect()
    }

    fn norm_vec(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| 0.9 + self.next_sym(0.15)).collect()
    }
}

fn synthetic_vocab(vocab_size: usize) -> (Vec<String>, Vec<f32>, Vec<i32>, Vec<String>) {
    assert!(vocab_size >= 256);
    let mut tokens = vec![String::new(); vocab_size];
    let mut scores = vec![-1.0f32; vocab_size];
    let mut ttypes = vec![1i32; vocab_size];

    for (i, tok) in tokens.iter_mut().enumerate() {
        *tok = format!("<unused{i}>");
    }

    let mut set_tok = |id: usize, s: &str, ty: i32, sc: f32| {
        tokens[id] = s.to_string();
        ttypes[id] = ty;
        scores[id] = sc;
    };

    set_tok(0, "<pad>", 3, -1000.0);
    set_tok(1, "<eos>", 3, -1000.0);
    set_tok(2, "<bos>", 3, -1000.0);
    set_tok(3, "<unk>", 3, -1000.0);
    set_tok(4, "<mask>", 3, -1000.0);
    set_tok(98, "<|think|>", 3, -1000.0);
    set_tok(100, "<|channel>", 4, -1000.0);
    set_tok(101, "<channel|>", 4, -1000.0);
    set_tok(105, "<|turn>", 3, -1000.0);
    set_tok(106, "<turn|>", 3, -1000.0);
    set_tok(107, "\n", 1, -1.0);
    set_tok(108, "\n\n", 1, -0.5);
    set_tok(109, "\t", 1, -1.0);
    set_tok(110, "▁", 1, -1.0);
    set_tok(111, "▁▁", 1, -0.5);

    // Printable ASCII single characters in slots 120..215 (95 chars: 0x20..=0x7E, skip space mapped to ▁)
    let mut next_id = 120usize;
    for byte in 0x21u8..=0x7Eu8 {
        if next_id < 250 {
            let ch = byte as char;
            if ch != ' ' {
                set_tok(next_id, &ch.to_string(), 1, -1.0);
                next_id += 1;
            }
        }
    }

    // Common subwords + merges in remaining slots up to 255
    let merges = vec![
        "▁ ▁".to_string(),
        "\n \n".to_string(),
        "h e".to_string(),
        "l l".to_string(),
        "ll o".to_string(),
        "he llo".to_string(),
        "▁ h".to_string(),
        "▁h e".to_string(),
        "t h".to_string(),
        "th e".to_string(),
        "▁ t".to_string(),
        "▁t he".to_string(),
    ];
    let merged_pieces = ["he", "ll", "llo", "hello", "▁h", "▁he", "th", "the", "▁t", "▁the"];
    for piece in merged_pieces {
        if next_id < vocab_size {
            set_tok(next_id, piece, 1, -0.2);
            next_id += 1;
        }
    }

    (tokens, scores, ttypes, merges)
}

fn add_tokenizer_kv(mut b: GgufBuilder, vocab_size: usize) -> GgufBuilder {
    let (tokens, scores, ttypes, merges) = synthetic_vocab(vocab_size);
    b = b
        .kv_str("tokenizer.ggml.model", "gemma4")
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens))
        .kv_array("tokenizer.ggml.scores", GgufArray::F32(scores))
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes))
        .kv_array("tokenizer.ggml.merges", GgufArray::String(merges))
        .kv_u32("tokenizer.ggml.bos_token_id", 2)
        .kv_u32("tokenizer.ggml.eos_token_id", 1)
        .kv_u32("tokenizer.ggml.unknown_token_id", 3)
        .kv_u32("tokenizer.ggml.padding_token_id", 0)
        .kv_u32("tokenizer.ggml.mask_token_id", 4)
        .kv_bool("tokenizer.ggml.add_space_prefix", false)
        .kv_bool("tokenizer.ggml.add_bos_token", true);
    b
}

pub fn build_mini_gemma4_moe_gguf(spec: &MiniGemma4MoeSpec) -> Vec<u8> {
    let n_layers = spec.is_swa.len();
    let head_counts_kv: Vec<i32> = spec
        .is_swa
        .iter()
        .map(|&s| if s { spec.n_kv_swa as i32 } else { spec.n_kv_full as i32 })
        .collect();

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_str("general.name", "mini-gemma4-moe")
        .kv_u32("gemma4.block_count", n_layers as u32)
        .kv_u32("gemma4.context_length", spec.context_length as u32)
        .kv_u32("gemma4.embedding_length", spec.hidden_size as u32)
        .kv_u32("gemma4.feed_forward_length", spec.feed_forward_length as u32)
        .kv_u32(
            "gemma4.expert_feed_forward_length",
            spec.expert_feed_forward_length as u32,
        )
        .kv_u32("gemma4.expert_count", spec.n_experts as u32)
        .kv_u32("gemma4.expert_used_count", spec.n_experts_used as u32)
        .kv_u32("gemma4.attention.head_count", spec.n_heads as u32)
        .kv_array("gemma4.attention.head_count_kv", GgufArray::I32(head_counts_kv))
        .kv_u32("gemma4.attention.key_length", spec.head_dim_full as u32)
        .kv_u32("gemma4.attention.value_length", spec.head_dim_full as u32)
        .kv_u32("gemma4.attention.key_length_swa", spec.head_dim_swa as u32)
        .kv_u32("gemma4.attention.value_length_swa", spec.head_dim_swa as u32)
        .kv_u32("gemma4.rope.dimension_count", spec.head_dim_full as u32)
        .kv_u32("gemma4.rope.dimension_count_swa", spec.head_dim_swa as u32)
        .kv_f32("gemma4.rope.freq_base", 1_000_000.0)
        .kv_f32("gemma4.rope.freq_base_swa", 10_000.0)
        .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("gemma4.final_logit_softcapping", 30.0)
        .kv_u32("gemma4.attention.sliding_window", spec.sliding_window as u32)
        .kv_u32("gemma4.attention.shared_kv_layers", 0)
        .kv_u32("gemma4.embedding_length_per_layer_input", 0)
        .kv_array(
            "gemma4.attention.sliding_window_pattern",
            GgufArray::Bool(spec.is_swa.clone()),
        );
    b = add_tokenizer_kv(b, spec.vocab_size);

    let mut rng = DetRng(spec.seed);
    let d = spec.hidden_size;
    let ff = spec.feed_forward_length;
    let moe_ff = spec.expert_feed_forward_length;
    let n_exp = spec.n_experts;

    let output_norm = rng.norm_vec(d);
    b.add_f32_tensor("output_norm.weight", &[d as u64], &output_norm);

    let rope_len = spec.head_dim_full / 2;
    let rot_pairs = (rope_len / 4).max(1);
    let rope_freqs: Vec<f32> = (0..rope_len)
        .map(|i| if i < rot_pairs { 1.0 } else { 1.0e30 })
        .collect();
    b.add_f32_tensor("rope_freqs.weight", &[rope_len as u64], &rope_freqs);

    let tok_embd = rng.vec(d * spec.vocab_size, 0.25);
    b.add_quantized_tensor(
        "token_embd.weight",
        &[d as u64, spec.vocab_size as u64],
        spec.token_embd_type,
        &tok_embd,
    );

    for (i, &is_swa) in spec.is_swa.iter().enumerate() {
        let hd = if is_swa { spec.head_dim_swa } else { spec.head_dim_full };
        let n_kv = if is_swa { spec.n_kv_swa } else { spec.n_kv_full };
        let q_out = spec.n_heads * hd;
        let kv_out = n_kv * hd;
        let wty = spec.weight_type;

        let attn_norm = rng.norm_vec(d);
        b.add_f32_tensor(format!("blk.{i}.attn_norm.weight"), &[d as u64], &attn_norm);

        let wq = rng.vec(d * q_out, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_q.weight"),
            &[d as u64, q_out as u64],
            wty,
            &wq,
        );
        let q_norm = rng.norm_vec(hd);
        b.add_f32_tensor(format!("blk.{i}.attn_q_norm.weight"), &[hd as u64], &q_norm);

        let wk = rng.vec(d * kv_out, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_k.weight"),
            &[d as u64, kv_out as u64],
            wty,
            &wk,
        );
        let k_norm = rng.norm_vec(hd);
        b.add_f32_tensor(format!("blk.{i}.attn_k_norm.weight"), &[hd as u64], &k_norm);

        if is_swa {
            let wv = rng.vec(d * kv_out, 0.12);
            b.add_quantized_tensor(
                format!("blk.{i}.attn_v.weight"),
                &[d as u64, kv_out as u64],
                wty,
                &wv,
            );
        }

        let wo = rng.vec(q_out * d, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_output.weight"),
            &[q_out as u64, d as u64],
            wty,
            &wo,
        );
        let post_attn_norm = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_attention_norm.weight"),
            &[d as u64],
            &post_attn_norm,
        );

        let ffn_norm = rng.norm_vec(d);
        b.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), &[d as u64], &ffn_norm);
        let ffn_gate = rng.vec(d * ff, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_gate.weight"),
            &[d as u64, ff as u64],
            wty,
            &ffn_gate,
        );
        let ffn_up = rng.vec(d * ff, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_up.weight"),
            &[d as u64, ff as u64],
            wty,
            &ffn_up,
        );
        let ffn_down = rng.vec(ff * d, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_down.weight"),
            &[ff as u64, d as u64],
            wty,
            &ffn_down,
        );
        let post_ffw_1 = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_ffw_norm_1.weight"),
            &[d as u64],
            &post_ffw_1,
        );

        let gate_inp_scale = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.ffn_gate_inp.scale"),
            &[d as u64],
            &gate_inp_scale,
        );
        let gate_inp_w = rng.vec(d * n_exp, 0.2);
        b.add_f32_tensor(
            format!("blk.{i}.ffn_gate_inp.weight"),
            &[d as u64, n_exp as u64],
            &gate_inp_w,
        );

        let pre_ffw_2 = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.pre_ffw_norm_2.weight"),
            &[d as u64],
            &pre_ffw_2,
        );
        let gu_exps = rng.vec(d * (2 * moe_ff) * n_exp, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_gate_up_exps.weight"),
            &[d as u64, (2 * moe_ff) as u64, n_exp as u64],
            wty,
            &gu_exps,
        );
        let down_exps = rng.vec(moe_ff * d * n_exp, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_down_exps.weight"),
            &[moe_ff as u64, d as u64, n_exp as u64],
            wty,
            &down_exps,
        );
        let down_scales: Vec<f32> = (0..n_exp).map(|_| 0.8 + rng.next_sym(0.2)).collect();
        b.add_f32_tensor(
            format!("blk.{i}.ffn_down_exps.scale"),
            &[n_exp as u64],
            &down_scales,
        );
        let post_ffw_2 = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_ffw_norm_2.weight"),
            &[d as u64],
            &post_ffw_2,
        );

        let post_ffw = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_ffw_norm.weight"),
            &[d as u64],
            &post_ffw,
        );
        b.add_f32_tensor(
            format!("blk.{i}.layer_output_scale.weight"),
            &[1],
            &[0.5 + rng.next_sym(0.1)],
        );
    }

    b.build()
}

pub fn build_mini_gemma4_assistant_gguf(spec: &MiniGemma4AssistantSpec) -> Vec<u8> {
    let n_layers = spec.is_swa.len();
    let head_counts_kv: Vec<i32> = spec
        .is_swa
        .iter()
        .map(|&s| if s { spec.n_kv_swa as i32 } else { spec.n_kv_full as i32 })
        .collect();

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4-assistant")
        .kv_str("general.name", "mini-gemma4-assistant")
        .kv_u32("gemma4-assistant.block_count", n_layers as u32)
        .kv_u32("gemma4-assistant.context_length", spec.context_length as u32)
        .kv_u32("gemma4-assistant.embedding_length", spec.hidden_size as u32)
        .kv_u32(
            "gemma4-assistant.embedding_length_out",
            spec.hidden_size_out as u32,
        )
        .kv_u32(
            "gemma4-assistant.feed_forward_length",
            spec.feed_forward_length as u32,
        )
        .kv_u32("gemma4-assistant.attention.head_count", spec.n_heads as u32)
        .kv_array(
            "gemma4-assistant.attention.head_count_kv",
            GgufArray::I32(head_counts_kv),
        )
        .kv_u32("gemma4-assistant.attention.key_length", spec.head_dim_full as u32)
        .kv_u32(
            "gemma4-assistant.attention.value_length",
            spec.head_dim_full as u32,
        )
        .kv_u32(
            "gemma4-assistant.attention.key_length_swa",
            spec.head_dim_swa as u32,
        )
        .kv_u32(
            "gemma4-assistant.attention.value_length_swa",
            spec.head_dim_swa as u32,
        )
        .kv_u32("gemma4-assistant.rope.dimension_count", spec.head_dim_full as u32)
        .kv_u32(
            "gemma4-assistant.rope.dimension_count_swa",
            spec.head_dim_swa as u32,
        )
        .kv_f32("gemma4-assistant.rope.freq_base", 1_000_000.0)
        .kv_f32("gemma4-assistant.rope.freq_base_swa", 10_000.0)
        .kv_f32("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_u32(
            "gemma4-assistant.attention.sliding_window",
            spec.sliding_window as u32,
        )
        .kv_u32("gemma4-assistant.attention.shared_kv_layers", n_layers as u32)
        .kv_u32("gemma4-assistant.nextn_predict_layers", n_layers as u32)
        .kv_u32("gemma4-assistant.embedding_length_per_layer_input", 0)
        .kv_array(
            "gemma4-assistant.attention.sliding_window_pattern",
            GgufArray::Bool(spec.is_swa.clone()),
        );
    b = add_tokenizer_kv(b, spec.vocab_size);

    let mut rng = DetRng(spec.seed);
    let d = spec.hidden_size;
    let d_out = spec.hidden_size_out;
    let ff = spec.feed_forward_length;
    let wty = spec.weight_type;

    let rope_len = spec.head_dim_full / 2;
    let rot_pairs = (rope_len / 4).max(1);
    let rope_freqs: Vec<f32> = (0..rope_len)
        .map(|i| if i < rot_pairs { 1.0 } else { 1.0e30 })
        .collect();
    b.add_f32_tensor("rope_freqs.weight", &[rope_len as u64], &rope_freqs);

    let tok_embd = rng.vec(d * spec.vocab_size, 0.25);
    b.add_quantized_tensor(
        "token_embd.weight",
        &[d as u64, spec.vocab_size as u64],
        wty,
        &tok_embd,
    );

    for (i, &is_swa) in spec.is_swa.iter().enumerate() {
        let hd = if is_swa { spec.head_dim_swa } else { spec.head_dim_full };
        let q_out = spec.n_heads * hd;

        let attn_norm = rng.norm_vec(d);
        b.add_f32_tensor(format!("blk.{i}.attn_norm.weight"), &[d as u64], &attn_norm);

        let wq = rng.vec(d * q_out, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_q.weight"),
            &[d as u64, q_out as u64],
            wty,
            &wq,
        );
        let q_norm = rng.norm_vec(hd);
        b.add_f32_tensor(format!("blk.{i}.attn_q_norm.weight"), &[hd as u64], &q_norm);

        let wo = rng.vec(q_out * d, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_output.weight"),
            &[q_out as u64, d as u64],
            wty,
            &wo,
        );
        let post_attn_norm = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_attention_norm.weight"),
            &[d as u64],
            &post_attn_norm,
        );

        let ffn_norm = rng.norm_vec(d);
        b.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), &[d as u64], &ffn_norm);
        let ffn_gate = rng.vec(d * ff, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_gate.weight"),
            &[d as u64, ff as u64],
            wty,
            &ffn_gate,
        );
        let ffn_up = rng.vec(d * ff, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_up.weight"),
            &[d as u64, ff as u64],
            wty,
            &ffn_up,
        );
        let ffn_down = rng.vec(ff * d, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_down.weight"),
            &[ff as u64, d as u64],
            wty,
            &ffn_down,
        );
        let post_ffw = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_ffw_norm.weight"),
            &[d as u64],
            &post_ffw,
        );
        b.add_f32_tensor(
            format!("blk.{i}.layer_output_scale.weight"),
            &[1],
            &[0.5 + rng.next_sym(0.1)],
        );
    }

    let output_norm = rng.norm_vec(d);
    b.add_f32_tensor("output_norm.weight", &[d as u64], &output_norm);

    let pre_proj = rng.vec((2 * d_out) * d, 0.12);
    b.add_quantized_tensor(
        "nextn.pre_projection.weight",
        &[(2 * d_out) as u64, d as u64],
        wty,
        &pre_proj,
    );
    let post_proj = rng.vec(d * d_out, 0.12);
    b.add_quantized_tensor(
        "nextn.post_projection.weight",
        &[d as u64, d_out as u64],
        wty,
        &post_proj,
    );

    b.build()
}

/// Configurable synthetic specification for building an in-memory `qwen4exp` GGUF.
#[derive(Clone, Debug)]
pub struct MiniQwen4Spec {
    pub n_trunk_layers: usize,
    pub nextn_predict_layers: usize,
    pub is_recurrent: Vec<bool>,
    pub compress_ratios: Vec<u32>,
    pub full_attention_interval: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub expert_ff: usize,
    pub shared_expert_ff: usize,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub ple_layers: Vec<u32>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_head_dim: usize,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub vocab_size: usize,
    pub context_length: usize,
    pub ple_weight_type: GgmlType,
    pub seed: u64,
}

impl Default for MiniQwen4Spec {
    /// Default synthetic Qwen4 spec (`d=256`, `expert_ff=256`, `ple_head_dim=64`) exercises every
    /// quant type in `Qwen4-35B-A3B-Q4_K_M.gguf` (`Q5_0` PLE, `Q4_K`/`Q6_K`/`Q8_0`/`Q4_0` MoE,
    /// `Q8_0` dense/LM-head, `Q4_0` built-in MTP `blk.4`, `BF16` indexer & final HC, `F16` PLE conv,
    /// `F32` norms/routers), with `indexer_top_k = 8` so prompts `<= 11` tokens test dense QSA and
    /// prompts `>= 12` tokens test Lightning Indexer sparse QSA.
    fn default() -> Self {
        Self {
            n_trunk_layers: 4,
            nextn_predict_layers: 1,
            is_recurrent: vec![true, true, true, false, false],
            compress_ratios: vec![0, 0, 0, 4, 4],
            full_attention_interval: 4,
            hidden_size: 256,
            hc_count: 4,
            hc_low_rank: 32,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            rope_dim: 16,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_group_count: 2,
            ssm_time_step_rank: 4,
            n_experts: 8,
            n_experts_used: 2,
            expert_ff: 256,
            shared_expert_ff: 64,
            indexer_n_heads: 2,
            indexer_head_dim: 32,
            indexer_top_k: 8,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_conv_kernel: 4,
            ple_head_dim: 64,
            ple_head_vocab_sizes: vec![37, 41, 43, 47],
            vocab_size: 288,
            context_length: 4096,
            ple_weight_type: GgmlType::Q5_0,
            seed: 0x51_57_45_4E_34,
        }
    }
}

impl MiniQwen4Spec {
    /// Smaller `d=128` spec with `ple_head_dim=32` (`Q5_0` PLE still exact) for ultra-fast CPU tests.
    pub fn compact_d128() -> Self {
        Self {
            hidden_size: 128,
            expert_ff: 64,
            shared_expert_ff: 32,
            ple_head_dim: 32,
            ..Self::default()
        }
    }
}

fn select_quant_for_ne0(preferred: GgmlType, ne0: usize) -> GgmlType {
    if ne0 % preferred.block_size() == 0 {
        preferred
    } else if ne0 % 32 == 0 {
        GgmlType::Q8_0
    } else {
        GgmlType::F32
    }
}

/// Builds a synthetic Qwen4 GPT-2 byte-level BPE vocabulary (`model="gpt2"`, `pre="qwen4"`).
/// Returns `(tokens, token_types, merges, eos_id, pad_id, image_pad_id)`.
fn synthetic_qwen4_vocab(vocab_size: usize) -> (Vec<String>, Vec<i32>, Vec<String>, u32, u32, u32) {
    assert!(vocab_size >= 256);
    let mut tokens = vec![String::new(); vocab_size];
    let mut ttypes = vec![1i32; vocab_size];

    let (eos_id, pad_id, im_start_id, think_start_id, think_end_id, image_pad_id, mut next_id) =
        if vocab_size >= 272 {
            // Full 256 GPT-2 byte-level tokens at 0..256 for lossless UTF-8 round-trip.
            for (b, slot) in tokens.iter_mut().enumerate().take(256) {
                *slot = gpt2_byte_to_char(b as u8).to_string();
                ttypes[b] = 1;
            }
            (258u32, 256u32, 257u32, 259u32, 260u32, 261u32, 262usize)
        } else {
            // Compact 256-slot layout: printable ASCII + whitespace + special tokens.
            for (i, slot) in tokens.iter_mut().enumerate() {
                *slot = format!("<unused{i}>");
            }
            let mut cursor = 0usize;
            for b in [b'\t', b'\n', b'\r', b' '] {
                tokens[cursor] = gpt2_byte_to_char(b).to_string();
                cursor += 1;
            }
            for b in 0x21u8..=0x7Eu8 {
                tokens[cursor] = gpt2_byte_to_char(b).to_string();
                cursor += 1;
            }
            (246u32, 244u32, 245u32, 247u32, 248u32, 249u32, cursor)
        };

    for (i, slot) in tokens.iter_mut().enumerate().skip(next_id) {
        if slot.is_empty() {
            *slot = format!("<unused{i}>");
        }
    }

    let mut set_special = |id: u32, s: &str, ty: i32| {
        tokens[id as usize] = s.to_string();
        ttypes[id as usize] = ty;
    };
    set_special(pad_id, "<|endoftext|>", 3);
    set_special(im_start_id, "<|im_start|>", 3);
    set_special(eos_id, "<|im_end|>", 3);
    set_special(think_start_id, "<think>", 4);
    set_special(think_end_id, "</think>", 4);
    set_special(image_pad_id, "<|image_pad|>", 3);

    // Common merges + subwords using GPT-2 space ('Ġ')
    let merge_pairs: &[(&str, &str)] = &[
        ("h", "e"),
        ("l", "l"),
        ("ll", "o"),
        ("he", "llo"),
        ("Ġ", "h"),
        ("Ġh", "e"),
        ("Ġhe", "llo"),
        ("t", "h"),
        ("th", "e"),
        ("Ġ", "t"),
        ("Ġt", "he"),
        ("w", "o"),
        ("wo", "r"),
        ("wor", "l"),
        ("worl", "d"),
        ("Ġ", "w"),
        ("Ġw", "orld"),
        ("'", "s"),
        ("'", "t"),
    ];
    let mut merges = Vec::new();
    for &(l, r) in merge_pairs {
        while next_id < vocab_size && ttypes[next_id] != 1 {
            next_id += 1;
        }
        if next_id >= vocab_size || next_id >= pad_id as usize && vocab_size < 272 {
            break;
        }
        let combined = format!("{l}{r}");
        tokens[next_id] = combined;
        ttypes[next_id] = 1;
        merges.push(format!("{l} {r}"));
        next_id += 1;
    }

    (tokens, ttypes, merges, eos_id, pad_id, image_pad_id)
}

/// Builds a valid in-memory `qwen4exp` GGUF matching `docs/qwen4_35b_a3b_spec.md` §2–§3.
pub fn build_mini_qwen4_gguf(spec: &MiniQwen4Spec) -> Vec<u8> {
    let n_trunk = spec.n_trunk_layers;
    let n_nextn = spec.nextn_predict_layers;
    let block_count = n_trunk + n_nextn;
    assert!(block_count > 0);
    assert!(spec.rope_dim <= spec.head_dim && spec.rope_dim % 2 == 0);
    assert!(spec.rope_dim <= spec.indexer_head_dim);
    assert!(spec.ple_ngram_size >= 2);

    let mut is_recurrent = spec.is_recurrent.clone();
    while is_recurrent.len() < block_count {
        let idx = is_recurrent.len();
        is_recurrent.push(idx < n_trunk && (idx + 1) % spec.full_attention_interval != 0);
    }
    is_recurrent.truncate(block_count);

    let mut compress_ratios = spec.compress_ratios.clone();
    while compress_ratios.len() < block_count {
        let idx = compress_ratios.len();
        compress_ratios.push(if is_recurrent[idx] { 0 } else { 4 });
    }
    compress_ratios.truncate(block_count);

    let ple_n_heads = (spec.ple_ngram_size - 1) * spec.ple_heads_per_ngram;
    assert_eq!(
        spec.ple_head_vocab_sizes.len(),
        ple_n_heads,
        "ple_head_vocab_sizes length must equal (ple_ngram_size - 1) * ple_heads_per_ngram"
    );
    let mut ple_head_offsets = Vec::with_capacity(ple_n_heads);
    let mut total_ple_rows = 0u64;
    for &sz in &spec.ple_head_vocab_sizes {
        ple_head_offsets.push(total_ple_rows);
        total_ple_rows += sz;
    }

    let (tokens, ttypes, merges, eos_id, pad_id, image_pad_id) =
        synthetic_qwen4_vocab(spec.vocab_size);

    let d = spec.hidden_size;
    let hc = spec.hc_count;
    let hc_dim = d * hc;
    let hc_lr = spec.hc_low_rank;
    let ssm_inner = spec.ssm_state_size * spec.ssm_time_step_rank;
    let rope_pairs = (spec.rope_dim / 2) as i32;
    let s0 = (rope_pairs + 2) / 3;
    let s1 = (rope_pairs - s0 + 1) / 2;
    let s2 = rope_pairs - s0 - s1;
    let ple_multipliers = vec![23_703_573_157_769u64, 20_109_073_645_365u64, 8_052_911_324_071u64];

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "qwen4exp")
        .kv_str("general.name", "mini-qwen4-35b-a3b")
        .kv_u32("qwen4exp.block_count", block_count as u32)
        .kv_u32("qwen4exp.nextn_predict_layers", n_nextn as u32)
        .kv_u32("qwen4exp.context_length", spec.context_length as u32)
        .kv_u32("qwen4exp.embedding_length", d as u32)
        .kv_u32("qwen4exp.attention.head_count", spec.n_heads as u32)
        .kv_u32("qwen4exp.attention.head_count_kv", spec.n_kv_heads as u32)
        .kv_u32("qwen4exp.attention.key_length", spec.head_dim as u32)
        .kv_u32("qwen4exp.attention.value_length", spec.head_dim as u32)
        .kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", spec.rms_norm_eps)
        .kv_array(
            "qwen4exp.attention.recurrent_layers",
            GgufArray::Bool(is_recurrent.clone()),
        )
        .kv_u32(
            "qwen4exp.full_attention_interval",
            spec.full_attention_interval as u32,
        )
        .kv_u32("qwen4exp.rope.dimension_count", spec.rope_dim as u32)
        .kv_f32("qwen4exp.rope.freq_base", spec.rope_theta)
        .kv_array(
            "qwen4exp.rope.dimension_sections",
            GgufArray::I32(vec![s0, s1, s2, 0]),
        )
        .kv_u32("qwen4exp.expert_count", spec.n_experts as u32)
        .kv_u32("qwen4exp.expert_used_count", spec.n_experts_used as u32)
        .kv_u32("qwen4exp.expert_feed_forward_length", spec.expert_ff as u32)
        .kv_u32(
            "qwen4exp.expert_shared_feed_forward_length",
            spec.shared_expert_ff as u32,
        )
        .kv_u32("qwen4exp.ssm.conv_kernel", spec.ssm_conv_kernel as u32)
        .kv_u32("qwen4exp.ssm.state_size", spec.ssm_state_size as u32)
        .kv_u32("qwen4exp.ssm.group_count", spec.ssm_group_count as u32)
        .kv_u32(
            "qwen4exp.ssm.time_step_rank",
            spec.ssm_time_step_rank as u32,
        )
        .kv_u32("qwen4exp.ssm.inner_size", ssm_inner as u32)
        .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
        .kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32)
        .kv_u32(
            "qwen4exp.attention.indexer.head_count",
            spec.indexer_n_heads as u32,
        )
        .kv_u32(
            "qwen4exp.attention.indexer.key_length",
            spec.indexer_head_dim as u32,
        )
        .kv_u32("qwen4exp.attention.indexer.top_k", spec.indexer_top_k as u32)
        .kv_array(
            "qwen4exp.attention.compress_ratios",
            GgufArray::U32(compress_ratios),
        )
        .kv_array("qwen4exp.ple.layers", GgufArray::U32(spec.ple_layers.clone()))
        .kv_u32("qwen4exp.ple.ngram_size", spec.ple_ngram_size as u32)
        .kv_u32(
            "qwen4exp.ple.heads_per_ngram",
            spec.ple_heads_per_ngram as u32,
        )
        .kv_u32("qwen4exp.ple.conv_kernel", spec.ple_conv_kernel as u32)
        .kv_u32("qwen4exp.ple.eos_token_id", pad_id)
        .kv_u32("qwen4exp.ple.image_token_id", image_pad_id)
        .kv_u32(
            "qwen4exp.embedding_length_per_layer_input",
            spec.ple_head_dim as u32,
        )
        .kv_array(
            "qwen4exp.ple.layer_multipliers",
            GgufArray::U64(ple_multipliers),
        )
        .kv_array("qwen4exp.ple.head_offsets", GgufArray::U64(ple_head_offsets))
        .kv_array(
            "qwen4exp.ple.head_vocab_sizes",
            GgufArray::U64(spec.ple_head_vocab_sizes.clone()),
        )
        .kv_f32("general.sampling.temp", 1.0)
        .kv_u32("general.sampling.top_k", 20)
        .kv_f32("general.sampling.top_p", 0.95)
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", "qwen4")
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens))
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes))
        .kv_array("tokenizer.ggml.merges", GgufArray::String(merges))
        .kv_u32("tokenizer.ggml.eos_token_id", eos_id)
        .kv_u32("tokenizer.ggml.padding_token_id", pad_id)
        .kv_bool("tokenizer.ggml.add_bos_token", false)
        .kv_bool("tokenizer.ggml.add_eos_token", false)
        .kv_bool("tokenizer.ggml.clean_spaces", false);

    let mut rng = DetRng(spec.seed);

    // Global tensors
    let embd_ty = select_quant_for_ne0(GgmlType::Q8_0, d);
    let tok_embd = rng.vec(d * spec.vocab_size, 0.25);
    b.add_quantized_tensor(
        "token_embd.weight",
        &[d as u64, spec.vocab_size as u64],
        embd_ty,
        &tok_embd,
    );

    let ple_ty = select_quant_for_ne0(spec.ple_weight_type, spec.ple_head_dim);
    let ple_embd = rng.vec(spec.ple_head_dim * (total_ple_rows as usize), 0.20);
    b.add_quantized_tensor(
        "per_layer_token_embd.weight",
        &[spec.ple_head_dim as u64, total_ple_rows],
        ple_ty,
        &ple_embd,
    );

    let out_hc_norm = rng.norm_vec(hc_dim);
    b.add_f32_tensor("output_hc_norm.weight", &[hc_dim as u64], &out_hc_norm);
    let out_hc_down = rng.vec(hc_dim * hc_lr, 0.10);
    b.add_quantized_tensor(
        "output_hc_down.weight",
        &[hc_dim as u64, hc_lr as u64],
        GgmlType::BF16,
        &out_hc_down,
    );
    let out_hc_up = rng.vec(hc_lr * hc_dim, 0.10);
    b.add_quantized_tensor(
        "output_hc_up.weight",
        &[hc_lr as u64, hc_dim as u64],
        GgmlType::BF16,
        &out_hc_up,
    );

    let out_w = rng.vec(d * spec.vocab_size, 0.12);
    b.add_quantized_tensor(
        "output.weight",
        &[d as u64, spec.vocab_size as u64],
        embd_ty,
        &out_w,
    );

    let ple_emb_dim = ple_n_heads * spec.ple_head_dim;

    for (il, &recurrent) in is_recurrent.iter().enumerate() {
        let is_mtp = il >= n_trunk;
        let dense_pref = if is_mtp { GgmlType::Q4_0 } else { GgmlType::Q8_0 };
        let dense_d = select_quant_for_ne0(dense_pref, d);
        let dense_hc = select_quant_for_ne0(dense_pref, hc_dim);
        let dense_lr = select_quant_for_ne0(dense_pref, hc_lr);
        let dense_shexp_down = select_quant_for_ne0(dense_pref, spec.shared_expert_ff);

        // PLE fusion tensors on configured layers (default: blk.1)
        if spec.ple_layers.contains(&(il as u32)) {
            let ple_k_ty = select_quant_for_ne0(GgmlType::Q8_0, ple_emb_dim);
            let ple_key = rng.vec(ple_emb_dim * hc_dim, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.ple_key.weight"),
                &[ple_emb_dim as u64, hc_dim as u64],
                ple_k_ty,
                &ple_key,
            );
            let ple_val = rng.vec(ple_emb_dim * d, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.ple_value.weight"),
                &[ple_emb_dim as u64, d as u64],
                ple_k_ty,
                &ple_val,
            );
            let ple_nk = rng.norm_vec(hc_dim);
            b.add_f32_tensor(format!("blk.{il}.ple_norm_key.weight"), &[hc_dim as u64], &ple_nk);
            let ple_nq = rng.norm_vec(hc_dim);
            b.add_f32_tensor(
                format!("blk.{il}.ple_norm_query.weight"),
                &[hc_dim as u64],
                &ple_nq,
            );
            let ple_nc = rng.norm_vec(hc_dim);
            b.add_f32_tensor(
                format!("blk.{il}.ple_norm_conv.weight"),
                &[hc_dim as u64],
                &ple_nc,
            );
            let ple_conv = rng.vec(spec.ple_conv_kernel * hc_dim, 0.20);
            b.add_quantized_tensor(
                format!("blk.{il}.ple_conv1d.weight"),
                &[spec.ple_conv_kernel as u64, hc_dim as u64],
                GgmlType::F16,
                &ple_conv,
            );
        }

        // Hyper-connection attn & ffn tensors
        for prefix in ["hc_attn", "hc_ffn"] {
            let norm = rng.norm_vec(hc_dim);
            b.add_f32_tensor(format!("blk.{il}.{prefix}_norm.weight"), &[hc_dim as u64], &norm);
            let down_inj = rng.vec(hc_dim * (hc_lr + hc), 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.{prefix}_down_inject.weight"),
                &[hc_dim as u64, (hc_lr + hc) as u64],
                dense_hc,
                &down_inj,
            );
            let up = rng.vec(hc_lr * hc_dim, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.{prefix}_up.weight"),
                &[hc_lr as u64, hc_dim as u64],
                dense_lr,
                &up,
            );
        }

        if recurrent {
            // Gated DeltaNet layer
            let key_dim = spec.ssm_group_count * spec.ssm_state_size;
            let val_dim = spec.ssm_time_step_rank * spec.ssm_state_size;
            let conv_ch = key_dim * 2 + val_dim;
            let qkvz_out = conv_ch + val_dim;

            let qkv_gate = rng.vec(d * qkvz_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_qkv_gate.weight"),
                &[d as u64, qkvz_out as u64],
                dense_d,
                &qkv_gate,
            );
            let ba = rng.vec(d * (2 * spec.ssm_time_step_rank), 0.10);
            b.add_f32_tensor(
                format!("blk.{il}.ssm_beta_alpha.weight"),
                &[d as u64, (2 * spec.ssm_time_step_rank) as u64],
                &ba,
            );
            let conv1d = rng.vec(spec.ssm_conv_kernel * conv_ch, 0.20);
            b.add_f32_tensor(
                format!("blk.{il}.ssm_conv1d.weight"),
                &[spec.ssm_conv_kernel as u64, conv_ch as u64],
                &conv1d,
            );
            let dt_bias = rng.vec(spec.ssm_time_step_rank, 0.30);
            b.add_f32_tensor(
                format!("blk.{il}.ssm_dt.bias"),
                &[spec.ssm_time_step_rank as u64],
                &dt_bias,
            );
            // Pre-negated -exp(A_log) < 0
            let ssm_a: Vec<f32> = (0..spec.ssm_time_step_rank)
                .map(|_| -0.65 + rng.next_sym(0.35))
                .collect();
            b.add_f32_tensor(
                format!("blk.{il}.ssm_a"),
                &[spec.ssm_time_step_rank as u64],
                &ssm_a,
            );
            let ssm_norm = rng.norm_vec(spec.ssm_state_size);
            b.add_f32_tensor(
                format!("blk.{il}.ssm_norm.weight"),
                &[spec.ssm_state_size as u64],
                &ssm_norm,
            );
            let ssm_out_ty = select_quant_for_ne0(dense_pref, val_dim);
            let ssm_out = rng.vec(val_dim * d, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.ssm_out.weight"),
                &[val_dim as u64, d as u64],
                ssm_out_ty,
                &ssm_out,
            );
        } else {
            // QSA full attention layer (trunk or MTP)
            let q_out = spec.n_heads * spec.head_dim;
            let q_gate_out = q_out * 2;
            let kv_out = spec.n_kv_heads * spec.head_dim;
            let idx_q_out = spec.indexer_n_heads * spec.indexer_head_dim;

            let wq = rng.vec(d * q_gate_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_q.weight"),
                &[d as u64, q_gate_out as u64],
                dense_d,
                &wq,
            );
            let wk = rng.vec(d * kv_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_k.weight"),
                &[d as u64, kv_out as u64],
                dense_d,
                &wk,
            );
            let wv = rng.vec(d * kv_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_v.weight"),
                &[d as u64, kv_out as u64],
                dense_d,
                &wv,
            );
            let q_norm = rng.norm_vec(spec.head_dim);
            b.add_f32_tensor(
                format!("blk.{il}.attn_q_norm.weight"),
                &[spec.head_dim as u64],
                &q_norm,
            );
            let k_norm = rng.norm_vec(spec.head_dim);
            b.add_f32_tensor(
                format!("blk.{il}.attn_k_norm.weight"),
                &[spec.head_dim as u64],
                &k_norm,
            );
            let o_ty = select_quant_for_ne0(dense_pref, q_out);
            let wo = rng.vec(q_out * d, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_output.weight"),
                &[q_out as u64, d as u64],
                o_ty,
                &wo,
            );

            let idx_q = rng.vec(d * idx_q_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.indexer.q_proj.weight"),
                &[d as u64, idx_q_out as u64],
                GgmlType::BF16,
                &idx_q,
            );
            let idx_k = rng.vec(d * spec.indexer_head_dim, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.indexer.k_proj.weight"),
                &[d as u64, spec.indexer_head_dim as u64],
                GgmlType::BF16,
                &idx_k,
            );
            let idx_qn = rng.norm_vec(spec.indexer_head_dim);
            b.add_f32_tensor(
                format!("blk.{il}.indexer.q_norm.weight"),
                &[spec.indexer_head_dim as u64],
                &idx_qn,
            );
            let idx_kn = rng.norm_vec(spec.indexer_head_dim);
            b.add_f32_tensor(
                format!("blk.{il}.indexer.k_norm.weight"),
                &[spec.indexer_head_dim as u64],
                &idx_kn,
            );
        }

        // MoE router + routed experts + shared expert
        let router = rng.vec(d * spec.n_experts, 0.15);
        b.add_f32_tensor(
            format!("blk.{il}.ffn_gate_inp.weight"),
            &[d as u64, spec.n_experts as u64],
            &router,
        );

        let (gate_pref, up_pref, down_pref) = if is_mtp {
            (GgmlType::Q4_0, GgmlType::Q4_0, GgmlType::Q4_0)
        } else {
            match il % 4 {
                0 => (GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q4_K),
                1 => (GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q4_K),
                2 => (GgmlType::Q6_K, GgmlType::Q4_K, GgmlType::Q6_K),
                _ => (GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::Q8_0),
            }
        };
        let gate_ty = select_quant_for_ne0(gate_pref, d);
        let up_ty = select_quant_for_ne0(up_pref, d);
        let down_ty = select_quant_for_ne0(down_pref, spec.expert_ff);

        let gate_exps = rng.vec(d * spec.expert_ff * spec.n_experts, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_gate_exps.weight"),
            &[d as u64, spec.expert_ff as u64, spec.n_experts as u64],
            gate_ty,
            &gate_exps,
        );
        let up_exps = rng.vec(d * spec.expert_ff * spec.n_experts, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_up_exps.weight"),
            &[d as u64, spec.expert_ff as u64, spec.n_experts as u64],
            up_ty,
            &up_exps,
        );
        let down_exps = rng.vec(spec.expert_ff * d * spec.n_experts, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_down_exps.weight"),
            &[spec.expert_ff as u64, d as u64, spec.n_experts as u64],
            down_ty,
            &down_exps,
        );

        let shexp_gate_inp = rng.vec(d, 0.10);
        b.add_f32_tensor(
            format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[d as u64],
            &shexp_gate_inp,
        );
        let shexp_g = rng.vec(d * spec.shared_expert_ff, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_gate_shexp.weight"),
            &[d as u64, spec.shared_expert_ff as u64],
            dense_d,
            &shexp_g,
        );
        let shexp_u = rng.vec(d * spec.shared_expert_ff, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_up_shexp.weight"),
            &[d as u64, spec.shared_expert_ff as u64],
            dense_d,
            &shexp_u,
        );
        let shexp_dn = rng.vec(spec.shared_expert_ff * d, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_down_shexp.weight"),
            &[spec.shared_expert_ff as u64, d as u64],
            dense_shexp_down,
            &shexp_dn,
        );

        // Built-in MTP extra tensors
        if is_mtp {
            let enorm = rng.norm_vec(d);
            b.add_f32_tensor(format!("blk.{il}.nextn.enorm.weight"), &[d as u64], &enorm);
            let hnorm = rng.norm_vec(hc_dim);
            b.add_f32_tensor(
                format!("blk.{il}.nextn.hnorm.weight"),
                &[hc_dim as u64],
                &hnorm,
            );
            let eh_ty = select_quant_for_ne0(GgmlType::Q4_0, 2 * d);
            let eh_proj = rng.vec((2 * d) * d, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.nextn.eh_proj.weight"),
                &[(2 * d) as u64, d as u64],
                eh_ty,
                &eh_proj,
            );
            let hc_head_norm = rng.norm_vec(hc_dim);
            b.add_f32_tensor(
                format!("blk.{il}.nextn.hc_head_norm.weight"),
                &[hc_dim as u64],
                &hc_head_norm,
            );
            let hc_head_down = rng.vec(hc_dim * hc_lr, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.nextn.hc_head_down.weight"),
                &[hc_dim as u64, hc_lr as u64],
                dense_hc,
                &hc_head_down,
            );
            let hc_head_up = rng.vec(hc_lr * hc_dim, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.nextn.hc_head_up.weight"),
                &[hc_lr as u64, hc_dim as u64],
                dense_lr,
                &hc_head_up,
            );
        }
    }

    b.build()
}
