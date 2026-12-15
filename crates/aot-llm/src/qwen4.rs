use anyhow::{ensure, Context, Result};
use aot_gguf::Gguf;
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

// The output layer comes first in the offload order, followed by a suffix
// of dense blocks. Spend any remaining space on whole groups of experts.
fn plans(dense: &[u64], experts: &[u64], head: u64, mtp: u64, limit: u64) -> Vec<(u64, usize, u64)> {
    let mut result = vec![(0, dense.len(), 0)];
    let mut bytes = head;
    if bytes > limit {
        return result;
    }
    let mut gpu = 1 + mtp;
    result.push((gpu, dense.len(), bytes));
    for &cost in dense.iter().rev() {
        if cost > limit - bytes {
            break;
        }
        bytes += cost;
        gpu += 1;
        result.push((gpu, dense.len(), bytes));
    }
    for (i, &cost) in experts.iter().enumerate().rev().take((gpu - 1 - mtp) as usize) {
        if cost > limit - bytes {
            break;
        }
        bytes += cost;
        result.push((gpu, i, bytes));
    }
    result
}

#[test]
fn placement_respects_budget_and_skips_mtp() {
    let plan = |limit| plans(&[3, 2], &[8, 7], 5, 1, limit).pop().unwrap();
    assert_eq!(plan(4), (0, 2, 0));
    assert_eq!(plan(7), (3, 2, 7));
    assert_eq!(plan(16), (4, 2, 10));
    assert_eq!(plan(17), (4, 1, 17));
    assert_eq!(plan(25), (4, 0, 25));
}

pub fn compile(model: &Path, output: &Path, vram: u32, src: &Path, lib: &Path) -> Result<()> {
    let name = model.file_name().and_then(|x| x.to_str()).context("expected a UTF-8 filename")?;
    let stem = name.strip_suffix("-00001-of-00002.gguf").context("expected the first of two GGUF shards")?;
    let second = model.with_file_name(format!("{stem}-00002-of-00002.gguf"));
    let first = Gguf::open(model)?;
    let table = Gguf::open(&second)?;
    let f = first.file();
    ensure!(f.get_str("general.architecture")? == "qwen4exp", "expected qwen4exp");
    for (i, shard) in [f, table.file()].iter().enumerate() {
        ensure!(shard.get_u64("split.count")? == 2 && shard.get_u64("split.no")? == i as u64, "wrong split metadata");
    }
    table.file().require_tensor("per_layer_token_embd.weight")?;
    let blocks = f.get_u64("qwen4exp.block_count")?;
    let mtp = f.get_u64("qwen4exp.nextn_predict_layers")?;
    ensure!(blocks > mtp && blocks <= 1024, "invalid block count");
    let layers = (blocks - mtp) as usize;
    // Input embeddings stay on the host. Skip optional next-token prediction blocks.
    let mut dense = vec![0u64; layers];
    let mut experts = vec![0u64; layers];
    for t in &f.tensors {
        if let Some((index, key)) = t.name.strip_prefix("blk.").and_then(|s| s.split_once('.')) {
            let i: usize = index.parse()?;
            if i < layers {
                let sizes = if key.ends_with("_exps.weight") { &mut experts } else { &mut dense };
                sizes[i] += t.n_bytes();
            }
        }
    }
    ensure!(experts.iter().all(|&n| n > 0), "missing MoE weights");
    let head = f.require_tensor("output.weight")?.n_bytes();
    let reserve = 1536u64 << 20;
    let options = plans(&dense, &experts, head, mtp, (u64::from(vram) << 30) - reserve);
    let path = model.canonicalize()?;
    let path = path.to_str().context("expected a UTF-8 path")?.trim_start_matches(r"\\?\");
    let path = path.bytes().map(|b| b.to_string()).collect::<Vec<_>>().join(",");
    let mut cc = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "g++".into()));
    cc.args(["-std=c++17", "-O2", "-I"]).arg(src.join("include")).arg("-I").arg(src.join("ggml/include"));
    cc.args(["-x", "c++", "-", "-x", "none", "-o"]).arg(output);
    if cfg!(windows) {
        cc.args(["-municode", "-static"]);
        for dll in ["llama.dll", "ggml.dll", "ggml-base.dll"] {
            cc.arg(lib.join(dll));
        }
    } else {
        cc.arg("-L").arg(lib).args(["-llama", "-lggml", "-lggml-base"]);
    }
    let mut child = cc.stdin(Stdio::piped()).spawn().context("starting C++ compiler")?;
    let mut input = child.stdin.take().unwrap();
    writeln!(input, "constexpr unsigned budget = {vram}, layers = {layers};")?;
    writeln!(input, "constexpr unsigned long long reserve_bytes = {reserve};")?;
    writeln!(input, "constexpr struct Plan {{ int gpu_layers, cpu_experts; unsigned long long bytes; }} plans[] = {{")?;
    for (gpu, cpu, bytes) in options {
        writeln!(input, "{{{gpu}, {cpu}, {bytes}}},")?;
    }
    writeln!(input, "}};")?;
    // Numeric byte literals avoid injecting a user-controlled path into C++.
    writeln!(input, "constexpr unsigned char model_path[] = {{{path},0}};")?;
    input.write_all(include_bytes!("qwen4.cpp"))?;
    drop(input);
    ensure!(child.wait()?.success(), "C++ build failed");
    Ok(())
}
