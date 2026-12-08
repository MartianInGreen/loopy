use std::collections::HashMap;

use crate::error::{GgufError, Result};
use crate::gguf::GgufFile;
use crate::unicode_tables::{is_decimal_digit, is_letter_or_mark};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    Gemma4Bpe,
    SentencePiece,
    Gpt2Bpe,
}

const GPT2_BYTE_TO_CHAR: [char; 256] = {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    let mut b = 0usize;
    while b < 256 {
        let direct =
            (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        let cp = if direct {
            b as u32
        } else {
            let c = 256 + n;
            n += 1;
            c
        };
        table[b] = match char::from_u32(cp) {
            Some(ch) => ch,
            None => '\0',
        };
        b += 1;
    }
    table
};

const GPT2_CHAR_TO_BYTE: [i16; 324] = {
    let mut table = [-1i16; 324];
    let mut b = 0usize;
    while b < 256 {
        let cp = GPT2_BYTE_TO_CHAR[b] as usize;
        table[cp] = b as i16;
        b += 1;
    }
    table
};

/// Maps a raw UTF-8 byte to its canonical GPT-2 byte-level BPE Unicode character.
#[inline]
pub fn gpt2_byte_to_char(b: u8) -> char {
    GPT2_BYTE_TO_CHAR[b as usize]
}

/// Maps a GPT-2 byte-level BPE Unicode character back to its original raw byte.
#[inline]
pub fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let cp = ch as usize;
    if cp < GPT2_CHAR_TO_BYTE.len() {
        let v = GPT2_CHAR_TO_BYTE[cp];
        if v >= 0 {
            return Some(v as u8);
        }
    }
    None
}

/// Encodes raw bytes into a GPT-2 byte-level BPE Unicode string.
pub fn gpt2_bytes_to_unicode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(gpt2_byte_to_char(b));
    }
    out
}

/// Decodes a GPT-2 byte-level BPE Unicode string back into raw bytes.
pub fn gpt2_unicode_to_bytes(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut utf8_buf = [0u8; 4];
    for ch in s.chars() {
        if let Some(b) = gpt2_char_to_byte(ch) {
            out.push(b);
        } else {
            out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
        }
    }
    out
}

pub struct Tokenizer {
    kind: TokenizerKind,
    tokens: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    char_to_id: HashMap<char, u32>,
    byte_tokens: [Option<u32>; 256],
    /// Maps `((left_id as u64) << 32) | (right_id as u64)` -> `(rank, merged_id)`.
    merge_ranks: HashMap<u64, (u32, u32)>,
    /// `(token_str, token_id)` sorted by descending byte length for longest-first matching.
    special_tokens: Vec<(String, u32)>,
    bos_token_id: u32,
    eos_token_id: u32,
    unk_token_id: u32,
    pad_token_id: u32,
    turn_start_id: Option<u32>,
    turn_end_id: Option<u32>,
    stop_token_ids: Vec<u32>,
    eog_token_ids: Vec<u32>,
    add_bos_token: bool,
    add_space_prefix: bool,
    ignore_merges: bool,
    pre_type: Option<String>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = gguf
            .require_metadata("tokenizer.ggml.tokens")?
            .as_str_slice()
            .ok_or_else(|| GgufError::MetadataTypeMismatch {
                key: "tokenizer.ggml.tokens".into(),
                expected: "string array",
            })?
            .to_vec();

        let n_vocab = tokens.len();
        if n_vocab == 0 {
            return Err(GgufError::TokenizerError("empty vocabulary".into()));
        }

        let scores = match gguf.get_metadata("tokenizer.ggml.scores") {
            Some(v) => v
                .as_f32_slice()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "tokenizer.ggml.scores".into(),
                    expected: "f32 array",
                })?
                .to_vec(),
            None => vec![0.0; n_vocab],
        };

        let token_types = match gguf.get_metadata("tokenizer.ggml.token_type") {
            Some(v) => v
                .as_i32_vec()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "tokenizer.ggml.token_type".into(),
                    expected: "i32 array",
                })?,
            None => vec![1; n_vocab],
        };

        let merges = match gguf.get_metadata("tokenizer.ggml.merges") {
            Some(v) => v
                .as_str_slice()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "tokenizer.ggml.merges".into(),
                    expected: "string array",
                })?,
            None => &[],
        };

        let model_kind = gguf.get_str("tokenizer.ggml.model").unwrap_or("gemma4");
        let pre_type = gguf.get_str("tokenizer.ggml.pre").map(ToOwned::to_owned);
        let kind = if model_kind == "gpt2" {
            TokenizerKind::Gpt2Bpe
        } else if !merges.is_empty() || model_kind == "gemma4" {
            TokenizerKind::Gemma4Bpe
        } else {
            TokenizerKind::SentencePiece
        };

        let ignore_merges = matches!(kind, TokenizerKind::Gpt2Bpe)
            && matches!(pre_type.as_deref(), Some("qwen4" | "qwen35"));

        let pad_token_id_opt = gguf.get_u32("tokenizer.ggml.padding_token_id");
        let pad_token_id = pad_token_id_opt.unwrap_or(0);
        let eos_token_id = gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(1);
        let bos_token_id = gguf
            .get_u32("tokenizer.ggml.bos_token_id")
            .unwrap_or(if matches!(kind, TokenizerKind::Gpt2Bpe) {
                pad_token_id
            } else {
                2
            });
        let unk_token_id = gguf
            .get_u32("tokenizer.ggml.unknown_token_id")
            .unwrap_or(if matches!(kind, TokenizerKind::Gpt2Bpe) {
                pad_token_id
            } else {
                3
            });
        let default_add_bos = !matches!(kind, TokenizerKind::Gpt2Bpe);
        let add_bos_token = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(default_add_bos);
        let add_space_prefix = gguf
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(false);

        let mut token_to_id = HashMap::with_capacity(n_vocab);
        let mut char_to_id = HashMap::new();
        let mut byte_tokens = [None; 256];
        let mut special_tokens = Vec::new();

        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            let ty = token_types.get(idx).copied().unwrap_or(1);
            token_to_id.insert(tok.clone(), id);

            if ty == 6 || (tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>')) {
                if let Some(b) = parse_byte_token(tok) {
                    byte_tokens[b as usize] = Some(id);
                }
            } else if ty == 3 || ty == 4 {
                if !tok.is_empty() {
                    special_tokens.push((tok.clone(), id));
                }
            } else {
                let mut chars = tok.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    char_to_id.insert(ch, id);
                }
            }
        }

        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            if let Some((left, right)) = m.split_once(' ') {
                if let (Some(&lid), Some(&rid)) = (token_to_id.get(left), token_to_id.get(right)) {
                    let mut combined = String::with_capacity(left.len() + right.len());
                    combined.push_str(left);
                    combined.push_str(right);
                    if let Some(&mid) = token_to_id.get(&combined) {
                        let key = ((lid as u64) << 32) | (rid as u64);
                        merge_ranks.entry(key).or_insert((rank as u32, mid));
                    }
                }
            }
        }

        let turn_start_id = token_to_id.get("<|turn>").copied();
        let turn_end_id = token_to_id.get("<turn|>").copied();
        let tool_resp_id = token_to_id.get("<|tool_response>").copied();

        let mut stop_token_ids = vec![eos_token_id];
        let push_unique = |vec: &mut Vec<u32>, tid: u32| {
            if !vec.contains(&tid) {
                vec.push(tid);
            }
        };
        if let Some(tid) = turn_end_id {
            push_unique(&mut stop_token_ids, tid);
        }
        if matches!(kind, TokenizerKind::Gpt2Bpe) {
            if let Some(pid) = pad_token_id_opt {
                push_unique(&mut stop_token_ids, pid);
            }
            if let Some(eot) = gguf.get_u32("tokenizer.ggml.eot_token_id") {
                push_unique(&mut stop_token_ids, eot);
            }
            if let Some(&tid) = token_to_id.get("<|im_end|>") {
                push_unique(&mut stop_token_ids, tid);
            }
            if let Some(&tid) = token_to_id.get("<|endoftext|>") {
                push_unique(&mut stop_token_ids, tid);
            }
        }

        let mut eog_token_ids = stop_token_ids.clone();
        if let Some(tid) = tool_resp_id {
            push_unique(&mut eog_token_ids, tid);
        }

        Ok(Self {
            kind,
            tokens,
            scores,
            token_types,
            token_to_id,
            char_to_id,
            byte_tokens,
            merge_ranks,
            special_tokens,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            pad_token_id,
            turn_start_id,
            turn_end_id,
            stop_token_ids,
            eog_token_ids,
            add_bos_token,
            add_space_prefix,
            ignore_merges,
            pre_type,
        })
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn unk_token_id(&self) -> u32 {
        self.unk_token_id
    }

    pub fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    pub fn turn_start_id(&self) -> Option<u32> {
        self.turn_start_id
    }

    pub fn turn_end_id(&self) -> Option<u32> {
        self.turn_end_id
    }

    pub fn stop_token_ids(&self) -> &[u32] {
        &self.stop_token_ids
    }

    pub fn eog_token_ids(&self) -> &[u32] {
        &self.eog_token_ids
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_token_ids.contains(&id)
    }

    #[inline]
    pub fn is_eog_token(&self, id: u32) -> bool {
        self.eog_token_ids.contains(&id)
    }

    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    pub fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    pub fn ignore_merges(&self) -> bool {
        self.ignore_merges
    }

    pub fn pre_type(&self) -> Option<&str> {
        self.pre_type.as_deref()
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    pub fn token_type(&self, id: u32) -> Option<i32> {
        self.token_types.get(id as usize).copied()
    }

    pub fn token_score(&self, id: u32) -> Option<f32> {
        self.scores.get(id as usize).copied()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn is_special_token(&self, id: u32) -> bool {
        matches!(self.token_type(id), Some(3 | 4))
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>> {
        self.encode_with_options(text, add_bos, true)
    }

    pub fn encode_with_options(
        &self,
        text: &str,
        add_bos: bool,
        parse_special: bool,
    ) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_token_id);
        }
        if text.is_empty() {
            return Ok(out);
        }

        if !parse_special || self.special_tokens.is_empty() {
            self.encode_segment(text, true, &mut out);
            return Ok(out);
        }

        let mut pos = 0usize;
        let mut is_first_seg = true;
        while pos < text.len() {
            let rest = &text[pos..];
            if let Some((_, sid)) = self
                .special_tokens
                .iter()
                .find(|(sp, _)| rest.starts_with(sp.as_str()))
            {
                let sp_len = self.tokens[*sid as usize].len();
                out.push(*sid);
                pos += sp_len;
                is_first_seg = false;
                continue;
            }

            let mut next_special = text.len();
            for (sp, _) in &self.special_tokens {
                if let Some(rel) = rest.find(sp.as_str()) {
                    let abs = pos + rel;
                    if abs < next_special {
                        next_special = abs;
                    }
                }
            }
            self.encode_segment(&text[pos..next_special], is_first_seg, &mut out);
            pos = next_special;
            is_first_seg = false;
        }
        Ok(out)
    }

    fn encode_segment(&self, seg: &str, is_first: bool, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        if self.kind == TokenizerKind::Gpt2Bpe {
            self.encode_gpt2_bpe(seg, out);
            return;
        }

        let mut normalized = String::with_capacity(seg.len() + 4);
        if self.add_space_prefix && is_first && !seg.starts_with(' ') && !seg.starts_with('▁') {
            normalized.push('▁');
        }
        for ch in seg.chars() {
            if ch == ' ' {
                normalized.push('▁');
            } else {
                normalized.push(ch);
            }
        }

        match self.kind {
            TokenizerKind::Gemma4Bpe if !self.merge_ranks.is_empty() => {
                self.encode_gemma4_bpe(&normalized, out);
            }
            _ => {
                self.encode_sentencepiece_dp(&normalized, out);
            }
        }
    }

    fn encode_gpt2_bpe(&self, seg: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<Symbol> = Vec::with_capacity(32);
        let mut word = String::with_capacity(64);
        for_each_qwen4_chunk(seg, |chunk| {
            word.clear();
            for &b in chunk.as_bytes() {
                word.push(gpt2_byte_to_char(b));
            }
            if self.ignore_merges {
                if let Some(&id) = self.token_to_id.get(&word) {
                    out.push(id);
                    return;
                }
            }

            syms.clear();
            for ch in word.chars() {
                if let Some(&id) = self.char_to_id.get(&ch) {
                    syms.push(Symbol::Tok(id));
                } else {
                    syms.push(Symbol::FallbackChar(ch));
                }
            }

            while syms.len() > 1 {
                let mut best_idx = usize::MAX;
                let mut best_rank = u32::MAX;
                let mut best_merged = 0u32;

                for idx in 0..(syms.len() - 1) {
                    if let (Symbol::Tok(a), Symbol::Tok(b)) = (syms[idx], syms[idx + 1]) {
                        let key = ((a as u64) << 32) | (b as u64);
                        if let Some(&(rank, merged)) = self.merge_ranks.get(&key) {
                            if rank < best_rank {
                                best_rank = rank;
                                best_idx = idx;
                                best_merged = merged;
                            }
                        }
                    }
                }

                if best_idx == usize::MAX {
                    break;
                }
                syms[best_idx] = Symbol::Tok(best_merged);
                syms.remove(best_idx + 1);
            }

            for sym in &syms {
                match *sym {
                    Symbol::Tok(id) => out.push(id),
                    Symbol::FallbackChar(_) => out.push(self.unk_token_id),
                }
            }
        });
    }

    fn encode_gemma4_bpe(&self, normalized: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<Symbol> = Vec::with_capacity(32);
        for_each_gemma4_chunk(normalized, |chunk| {
            syms.clear();
            for ch in chunk.chars() {
                if let Some(&id) = self.char_to_id.get(&ch) {
                    syms.push(Symbol::Tok(id));
                } else {
                    syms.push(Symbol::FallbackChar(ch));
                }
            }

            while syms.len() > 1 {
                let mut best_idx = usize::MAX;
                let mut best_rank = u32::MAX;
                let mut best_merged = 0u32;

                for idx in 0..(syms.len() - 1) {
                    if let (Symbol::Tok(a), Symbol::Tok(b)) = (syms[idx], syms[idx + 1]) {
                        let key = ((a as u64) << 32) | (b as u64);
                        if let Some(&(rank, merged)) = self.merge_ranks.get(&key) {
                            if rank < best_rank {
                                best_rank = rank;
                                best_idx = idx;
                                best_merged = merged;
                            }
                        }
                    }
                }

                if best_idx == usize::MAX {
                    break;
                }
                syms[best_idx] = Symbol::Tok(best_merged);
                syms.remove(best_idx + 1);
            }

            for sym in &syms {
                match *sym {
                    Symbol::Tok(id) => out.push(id),
                    Symbol::FallbackChar(ch) => self.push_char_fallback(ch, out),
                }
            }
        });
    }

    fn encode_sentencepiece_dp(&self, normalized: &str, out: &mut Vec<u32>) {
        let n = normalized.len();
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut prev_pos = vec![0usize; n + 1];
        let mut prev_tok = vec![self.unk_token_id; n + 1];
        best_score[0] = 0.0;

        for start in 0..n {
            if !normalized.is_char_boundary(start) || best_score[start] == f32::NEG_INFINITY {
                continue;
            }
            let first_ch = normalized[start..].chars().next().unwrap();
            let first_end = start + first_ch.len_utf8();

            let mut matched_any = false;
            let mut end = first_end;
            while end <= n {
                if normalized.is_char_boundary(end) {
                    let sub = &normalized[start..end];
                    if let Some(&id) = self.token_to_id.get(sub) {
                        let ty = self.token_types.get(id as usize).copied().unwrap_or(1);
                        if ty != 3 && ty != 4 {
                            let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                            let cand = best_score[start] + sc;
                            if cand > best_score[end] {
                                best_score[end] = cand;
                                prev_pos[end] = start;
                                prev_tok[end] = id;
                            }
                            if end == first_end {
                                matched_any = true;
                            }
                        }
                    }
                }
                if end == n {
                    break;
                }
                end += normalized[end..].chars().next().unwrap().len_utf8();
            }

            if !matched_any {
                let cand = best_score[start] - 100.0;
                if cand > best_score[first_end] {
                    best_score[first_end] = cand;
                    prev_pos[first_end] = start;
                    prev_tok[first_end] = u32::MAX; // sentinel: fallback char bytes
                }
            }
        }

        let mut rev = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let p = prev_pos[cur];
            let tid = prev_tok[cur];
            rev.push((p, cur, tid));
            cur = p;
        }
        for &(start, end, tid) in rev.iter().rev() {
            if tid == u32::MAX {
                for ch in normalized[start..end].chars() {
                    self.push_char_fallback(ch, out);
                }
            } else {
                out.push(tid);
            }
        }
    }

    fn push_char_fallback(&self, ch: char, out: &mut Vec<u32>) {
        let mut buf = [0u8; 4];
        let encoded = ch.encode_utf8(&mut buf);
        for &b in encoded.as_bytes() {
            if let Some(btid) = self.byte_tokens[b as usize] {
                out.push(btid);
            } else {
                out.push(self.unk_token_id);
            }
        }
    }

    pub fn token_to_bytes(&self, id: u32, skip_special: bool) -> Vec<u8> {
        let idx = id as usize;
        if idx >= self.tokens.len() {
            return Vec::new();
        }
        let ty = self.token_types.get(idx).copied().unwrap_or(1);
        let tok = &self.tokens[idx];

        if skip_special && (ty == 3 || ty == 4) {
            return Vec::new();
        }
        if self.kind == TokenizerKind::Gpt2Bpe {
            if ty == 3 || ty == 4 {
                return tok.as_bytes().to_vec();
            }
            return gpt2_unicode_to_bytes(tok);
        }
        if ty == 6 || (tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>')) {
            if let Some(b) = parse_byte_token(tok) {
                return vec![b];
            }
        }
        if !tok.contains('▁') {
            return tok.as_bytes().to_vec();
        }
        let mut s = String::with_capacity(tok.len());
        for ch in tok.chars() {
            if ch == '▁' {
                s.push(' ');
            } else {
                s.push(ch);
            }
        }
        s.into_bytes()
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(&self.token_to_bytes(id, skip_special));
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn stream_decoder(&self, skip_special: bool) -> TokenStreamDecoder<'_> {
        TokenStreamDecoder {
            tokenizer: self,
            skip_special,
            preserved_special_ids: Vec::new(),
            pending: Vec::with_capacity(8),
        }
    }

    /// Streams tokens with special tokens skipped except for explicit control tags such as `<think>` or `<tool_call>`.
    pub fn stream_decoder_preserving(&self, preserve_tags: &[&str]) -> TokenStreamDecoder<'_> {
        let mut preserved_special_ids = Vec::with_capacity(preserve_tags.len());
        for tag in preserve_tags {
            if let Some(id) = self.token_to_id(tag) {
                if !preserved_special_ids.contains(&id) {
                    preserved_special_ids.push(id);
                }
            }
        }
        TokenStreamDecoder {
            tokenizer: self,
            skip_special: true,
            preserved_special_ids,
            pending: Vec::with_capacity(8),
        }
    }
}

/// Incremental UTF-8 decoder that holds incomplete multi-byte sequences (e.g. `<0xXX>` byte
/// fallback tokens or split emojis) until complete UTF-8 characters can be emitted.
pub struct TokenStreamDecoder<'a> {
    tokenizer: &'a Tokenizer,
    skip_special: bool,
    preserved_special_ids: Vec<u32>,
    pending: Vec<u8>,
}

impl<'a> TokenStreamDecoder<'a> {
    pub fn push(&mut self, id: u32) -> String {
        let skip = if self.preserved_special_ids.contains(&id) {
            false
        } else {
            self.skip_special
        };
        let piece = self.tokenizer.token_to_bytes(id, skip);
        if piece.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(&piece);
        self.drain_valid_utf8()
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }

    fn drain_valid_utf8(&mut self) -> String {
        match std::str::from_utf8(&self.pending) {
            Ok(valid) => {
                let s = valid.to_owned();
                self.pending.clear();
                s
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if err.error_len().is_none() {
                    // Incomplete trailing UTF-8 sequence; emit prefix and retain tail.
                    let prefix = std::str::from_utf8(&self.pending[..valid_up_to])
                        .unwrap_or("")
                        .to_owned();
                    self.pending.drain(..valid_up_to);
                    prefix
                } else {
                    // Invalid byte sequence; emit lossily up through invalid bytes and continue.
                    let up_to = valid_up_to + err.error_len().unwrap_or(1);
                    let prefix = String::from_utf8_lossy(&self.pending[..up_to]).into_owned();
                    self.pending.drain(..up_to);
                    let mut out = prefix;
                    out.push_str(&self.drain_valid_utf8());
                    out
                }
            }
        }
    }
}

#[derive(Copy, Clone)]
enum Symbol {
    Tok(u32),
    FallbackChar(char),
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    let inner = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if inner.len() != 2 {
        return None;
    }
    u8::from_str_radix(inner, 16).ok()
}

#[inline]
fn is_gemma4_other(ch: char) -> bool {
    ch != '▁' && !is_letter_or_mark(ch) && !is_decimal_digit(ch) && !ch.is_whitespace()
}

/// Exact Gemma 4 pre-tokenizer splitter operating on the space->`▁` normalized string.
fn for_each_gemma4_chunk<'a>(s: &'a str, mut f: impl FnMut(&'a str)) {
    let mut i = 0usize;
    let n = s.len();
    while i < n {
        let mut iter = s[i..].chars();
        let c = iter.next().unwrap();
        let c_end = i + c.len_utf8();

        // 1. Two or more '▁' stay together (not attached to following word/punctuation).
        if c == '▁' {
            if let Some('▁') = iter.next() {
                let mut j = c_end + '▁'.len_utf8();
                while j < n {
                    let nxt = s[j..].chars().next().unwrap();
                    if nxt == '▁' {
                        j += nxt.len_utf8();
                    } else {
                        break;
                    }
                }
                f(&s[i..j]);
                i = j;
                continue;
            }
        }

        // 2. Optional single '▁' followed by 1+ Unicode letters/marks (L | M).
        if c == '▁' {
            if let Some(nxt) = s[c_end..].chars().next() {
                if is_letter_or_mark(nxt) {
                    let mut j = c_end + nxt.len_utf8();
                    while j < n {
                        let ch = s[j..].chars().next().unwrap();
                        if is_letter_or_mark(ch) {
                            j += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    f(&s[i..j]);
                    i = j;
                    continue;
                }
            }
        }
        if is_letter_or_mark(c) {
            let mut j = c_end;
            while j < n {
                let ch = s[j..].chars().next().unwrap();
                if is_letter_or_mark(ch) {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 3. Single decimal digit (\p{Nd}).
        if is_decimal_digit(c) {
            f(&s[i..c_end]);
            i = c_end;
            continue;
        }

        // 4. Optional single '▁' followed by 1+ punctuation/symbol/other non-ws chars.
        if c == '▁' {
            if let Some(nxt) = s[c_end..].chars().next() {
                if is_gemma4_other(nxt) {
                    let mut j = c_end + nxt.len_utf8();
                    while j < n {
                        let ch = s[j..].chars().next().unwrap();
                        if is_gemma4_other(ch) {
                            j += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    f(&s[i..j]);
                    i = j;
                    continue;
                }
            }
        }
        if is_gemma4_other(c) {
            let mut j = c_end;
            while j < n {
                let ch = s[j..].chars().next().unwrap();
                if is_gemma4_other(ch) {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 5. Consecutive newlines (\n+).
        if c == '\n' {
            let mut j = c_end;
            while j < n && s.as_bytes()[j] == b'\n' {
                j += 1;
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 6. Consecutive tabs (\t+).
        if c == '\t' {
            let mut j = c_end;
            while j < n && s.as_bytes()[j] == b'\t' {
                j += 1;
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 7. Single character fallback (\r, single '▁' before digit/newline/EOF, etc.).
        f(&s[i..c_end]);
        i = c_end;
    }
}

#[inline]
fn is_qwen4_punct_other(ch: char) -> bool {
    !ch.is_whitespace() && !is_letter_or_mark(ch) && !ch.is_numeric()
}

#[inline]
fn match_qwen4_contraction(rest: &[u8]) -> Option<usize> {
    if rest.len() < 2 || rest[0] != b'\'' {
        return None;
    }
    match rest[1] {
        b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D' => Some(2),
        b'r' | b'R' if rest.len() >= 3 && matches!(rest[2], b'e' | b'E') => Some(3),
        b'v' | b'V' if rest.len() >= 3 && matches!(rest[2], b'e' | b'E') => Some(3),
        b'l' | b'L' if rest.len() >= 3 && matches!(rest[2], b'l' | b'L') => Some(3),
        _ => None,
    }
}

/// Exact Qwen4 / `LLAMA_VOCAB_PRE_TYPE_QWEN35` pre-tokenizer splitter implementing:
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub(crate) fn for_each_qwen4_chunk<'a>(s: &'a str, mut f: impl FnMut(&'a str)) {
    let bytes = s.as_bytes();
    let n = s.len();
    let mut i = 0usize;

    while i < n {
        // 1. English contractions: (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
        if let Some(len) = match_qwen4_contraction(&bytes[i..]) {
            f(&s[i..i + len]);
            i += len;
            continue;
        }

        let c = s[i..].chars().next().unwrap();
        let c_end = i + c.len_utf8();

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter_or_mark(c) {
            let mut j = c_end;
            while j < n {
                let ch = s[j..].chars().next().unwrap();
                if is_letter_or_mark(ch) {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            f(&s[i..j]);
            i = j;
            continue;
        }
        if c != '\r' && c != '\n' && !c.is_numeric() {
            if let Some(nxt) = s[c_end..].chars().next() {
                if is_letter_or_mark(nxt) {
                    let mut j = c_end + nxt.len_utf8();
                    while j < n {
                        let ch = s[j..].chars().next().unwrap();
                        if is_letter_or_mark(ch) {
                            j += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    f(&s[i..j]);
                    i = j;
                    continue;
                }
            }
        }

        // 3. Single Unicode numeric character (\p{N}).
        if c.is_numeric() {
            f(&s[i..c_end]);
            i = c_end;
            continue;
        }

        // 4. Optional ASCII space followed by 1+ non-ws/letter/mark/number chars, plus trailing [\r\n]*.
        if c == ' ' {
            if let Some(nxt) = s[c_end..].chars().next() {
                if is_qwen4_punct_other(nxt) {
                    let mut j = c_end + nxt.len_utf8();
                    while j < n {
                        let ch = s[j..].chars().next().unwrap();
                        if is_qwen4_punct_other(ch) {
                            j += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    while j < n && matches!(bytes[j], b'\r' | b'\n') {
                        j += 1;
                    }
                    f(&s[i..j]);
                    i = j;
                    continue;
                }
            }
        }
        if is_qwen4_punct_other(c) {
            let mut j = c_end;
            while j < n {
                let ch = s[j..].chars().next().unwrap();
                if is_qwen4_punct_other(ch) {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            while j < n && matches!(bytes[j], b'\r' | b'\n') {
                j += 1;
            }
            f(&s[i..j]);
            i = j;
            continue;
        }

        // 5, 6, 7. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c.is_whitespace() {
            let mut ws_end = c_end;
            let mut prev_ws_end = i;
            let mut last_rn_end = if c == '\r' || c == '\n' { c_end } else { 0 };
            while ws_end < n {
                let ch = s[ws_end..].chars().next().unwrap();
                if ch.is_whitespace() {
                    prev_ws_end = ws_end;
                    ws_end += ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_rn_end = ws_end;
                    }
                } else {
                    break;
                }
            }

            if last_rn_end > i {
                // Branch 5: \s*[\r\n]+
                f(&s[i..last_rn_end]);
                i = last_rn_end;
            } else if ws_end == n {
                // Branch 6 at end of segment: \s+(?!\S) consumes entire run
                f(&s[i..ws_end]);
                i = ws_end;
            } else if prev_ws_end > i {
                // Branch 6 before \S: \s+(?!\S) consumes all but the final whitespace char
                f(&s[i..prev_ws_end]);
                i = prev_ws_end;
            } else {
                // Branch 7: single whitespace char before \S
                f(&s[i..ws_end]);
                i = ws_end;
            }
            continue;
        }

        // Safety fallback (unreachable for well-formed Unicode since branches 2-7 partition all chars).
        f(&s[i..c_end]);
        i = c_end;
    }
}
