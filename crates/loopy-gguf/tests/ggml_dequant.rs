//! Bit-exact dequantization against ggml for IQ2_XS, IQ2_S, IQ3_XXS and Q5_K.
//!
//! The fixtures in `tests/fixtures/ggml_dequant` come from `tools/ggml_dequant_fixtures.c`, built
//! against llama.cpp 56354d96's libggml-base on the Mac box: random block bytes, ggml-quantized
//! gaussian rows, and three real rows of the Qwen4-35B-A3B IQ2_XS GGUF per type. Each `.f32` file
//! is ggml's own `to_float` output for the matching `.blocks` file.

use std::path::PathBuf;

use loopy_gguf::{dequantize_row, dot_row_f32, GgmlType};

fn fixture(name: &str) -> (Vec<u8>, Vec<f32>) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml_dequant");
    let blocks = std::fs::read(dir.join(format!("{name}.blocks"))).expect("blocks fixture");
    let raw = std::fs::read(dir.join(format!("{name}.f32"))).expect("f32 fixture");
    let floats = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (blocks, floats)
}

fn check(ty: GgmlType, stem: &str) {
    for kind in ["random", "quant", "model"] {
        let name = format!("{stem}_{kind}");
        let (blocks, want) = fixture(&name);
        assert_eq!(
            blocks.len() / ty.type_size() * 256,
            want.len(),
            "{name}: fixture sizes"
        );
        let mut got = vec![0.0f32; want.len()];
        dequantize_row(ty, &blocks, &mut got).unwrap();
        let bad: Vec<usize> = (0..want.len())
            .filter(|&i| got[i].to_bits() != want[i].to_bits())
            .collect();
        assert!(
            bad.is_empty(),
            "{name}: {} of {} values differ from ggml, first at {}: got {} want {}",
            bad.len(),
            want.len(),
            bad[0],
            got[bad[0]],
            want[bad[0]]
        );

        // dot_row_f32 must agree with an f64 dot over the same exact weights.
        let x: Vec<f32> = (0..want.len())
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let dot = dot_row_f32(ty, &blocks, &x).unwrap() as f64;
        let exact: f64 = want
            .iter()
            .zip(&x)
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum();
        let scale: f64 = want
            .iter()
            .zip(&x)
            .map(|(&w, &v)| (w as f64 * v as f64).abs())
            .sum();
        assert!(
            (dot - exact).abs() <= 1e-5 * scale.max(1e-30),
            "{name}: dot_row_f32 {dot} vs exact {exact}"
        );
    }
}

#[test]
fn iq2_xs_matches_ggml() {
    check(GgmlType::IQ2_XS, "iq2_xs");
}

#[test]
fn iq2_s_matches_ggml() {
    check(GgmlType::IQ2_S, "iq2_s");
}

#[test]
fn iq3_xxs_matches_ggml() {
    check(GgmlType::IQ3_XXS, "iq3_xxs");
}

#[test]
fn q5_k_matches_ggml() {
    check(GgmlType::Q5_K, "q5_k");
}
