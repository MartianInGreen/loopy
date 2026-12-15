use anyhow::Result;
use loopy_core::{greedy_argmax, inkling2_cpu_ref::InklingProjections, CpuInkling2Model};
use loopy_gguf::{build_mini_inkling2_gguf, dequantize_row, GgufFile, MiniInkling2Spec};
use loopy_vulkan::Vulkan;
use std::sync::Arc;

#[test]
#[ignore = "requires a Vulkan device"]
fn forward_parity() -> Result<()> {
    let gguf = Arc::new(GgufFile::from_bytes(build_mini_inkling2_gguf(
        &MiniInkling2Spec::default(),
    ))?);
    let cpu = CpuInkling2Model::from_gguf(gguf.clone())?;
    let gpu = CpuInkling2Model::from_gguf(gguf.clone())?
        .with_projections(Arc::new(Vulkan::new(gguf, 0)?));
    let mut a = cpu.new_state();
    let mut b = gpu.new_state();
    for (pos, id) in [5, 32, 14, 9, 83].into_iter().enumerate() {
        let expected = cpu.forward_token(id, pos, &mut a)?.logits;
        let actual = gpu.forward_token(id, pos, &mut b)?.logits;
        assert_eq!(greedy_argmax(&expected), greedy_argmax(&actual));
        for (u, v) in expected.iter().zip(actual) {
            assert!((u - v).abs() < 0.001, "pos={pos}: {u} vs {v}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan and LOOPY_TEST_GGUF"]
fn packed_rows() -> Result<()> {
    let file = Arc::new(GgufFile::open(std::env::var("LOOPY_TEST_GGUF")?)?);
    let gpu = Vulkan::new(file.clone(), 0)?;
    let mut seen = Vec::new();
    for t in file.tensors() {
        let ty = t.ggml_type;
        let cols = t.dims[0] as usize;
        if seen.contains(&ty) || t.n_elements() / cols < 12 || cols < 32 {
            continue;
        }
        let stride = ty.row_byte_size(cols as u64)?;
        let data = &file.tensor_data(t)[..stride * 12];
        let mut row = vec![0.; cols];
        let x: Vec<_> = (0..cols * 2).map(|i| (i as f32 * 0.387).sin()).collect();
        let mut actual = [0.; 8];
        gpu.project(ty, data, cols, &[2, 0], &x, &mut actual)?;
        for (idx, &value) in actual.iter().enumerate() {
            let start = ([2, 0][idx / 4] * 4 + idx % 4) * stride;
            dequantize_row(ty, &data[start..start + stride], &mut row)?;
            let expected = row
                .iter()
                .zip(&x[(idx / 4) * cols..])
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum::<f64>() as f32;
            assert!(
                (expected - value).abs() < 0.0002 * (1. + expected.abs()),
                "{ty:?} row {idx}: expected {expected}, got {value}"
            );
        }
        eprintln!("{ty:?}: {cols} columns OK");
        seen.push(ty);
    }
    assert!(!seen.is_empty());
    Ok(())
}
