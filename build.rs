use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

struct Variant {
    name: String,
    src: &'static str,
    defines: Vec<String>,
}

fn collect_variants() -> Vec<Variant> {
    let mut out = Vec::with_capacity(600);
    let mut add = |name: String, src: &'static str, defines: Vec<String>| {
        out.push(Variant { name, src, defines });
    };

    let qtypes = ["Q4_K", "Q6_K", "Q8_0", "Q5_0", "Q2_0", "IQ1_S", "NVFP4", "BF16", "F16"];
    for t in qtypes {
        for lpr in [4u32, 8, 16] {
            for r in [1u32, 2] {
                for nt in [1u32, 8] {
                    for epi in [0u32, 1, 2] {
                        add(
                            format!("mvq_{t}_n{nt}_e{epi}_l{lpr}_r{r}"),
                            "mvq.comp",
                            vec![
                                format!("-DTYPE_{t}"),
                                format!("-DNT={nt}"),
                                format!("-DEPI={epi}"),
                                format!("-DLPR={lpr}"),
                                format!("-DR={r}"),
                            ],
                        );
                    }
                    add(
                        format!("moe_down_{t}_n{nt}_l{lpr}_r{r}"),
                        "moe_down_q.comp",
                        vec![
                            format!("-DTYPE_{t}"),
                            format!("-DNT={nt}"),
                            format!("-DLPR={lpr}"),
                            format!("-DR={r}"),
                        ],
                    );
                }
                add(
                    format!("moe_down_mm_{t}_l{lpr}_r{r}"),
                    "moe_down_mm.comp",
                    vec![
                        format!("-DTYPE_{t}"),
                        "-DNT=8".into(),
                        format!("-DLPR={lpr}"),
                        format!("-DR={r}"),
                    ],
                );
            }
            add(
                format!("moe_gu_{t}_l{lpr}"),
                "moe_gu_q.comp",
                vec![format!("-DTYPE_{t}"), format!("-DLPR={lpr}")],
            );
            add(
                format!("moe_gu_mm_{t}_l{lpr}"),
                "moe_gu_mm.comp",
                vec![format!("-DTYPE_{t}"), "-DNT=4".into(), format!("-DLPR={lpr}")],
            );
        }
        add(format!("mm_dense_{t}"), "mm_xmx.comp", vec![format!("-DTYPE_{t}")]);
        add(format!("moe_gu_xmx_{t}"), "moe_gu_xmx.comp", vec![format!("-DTYPE_{t}")]);
        add(format!("moe_down_xmx_{t}"), "moe_down_xmx.comp", vec![format!("-DTYPE_{t}")]);
    }

    // native 34-byte Q8_0 layout for zero-repack streamed MoE experts
    for lpr in [4u32, 8, 16] {
        for r in [1u32, 2] {
            for nt in [1u32, 8] {
                add(
                    format!("moe_down_Q8_0_RAW_n{nt}_l{lpr}_r{r}"),
                    "moe_down_q.comp",
                    vec![
                        "-DTYPE_Q8_0_RAW".into(),
                        format!("-DNT={nt}"),
                        format!("-DLPR={lpr}"),
                        format!("-DR={r}"),
                    ],
                );
            }
            add(
                format!("moe_down_mm_Q8_0_RAW_l{lpr}_r{r}"),
                "moe_down_mm.comp",
                vec![
                    "-DTYPE_Q8_0_RAW".into(),
                    "-DNT=8".into(),
                    format!("-DLPR={lpr}"),
                    format!("-DR={r}"),
                ],
            );
        }
        add(
            format!("moe_gu_Q8_0_RAW_l{lpr}"),
            "moe_gu_q.comp",
            vec!["-DTYPE_Q8_0_RAW".into(), format!("-DLPR={lpr}")],
        );
        add(
            format!("moe_gu_mm_Q8_0_RAW_l{lpr}"),
            "moe_gu_mm.comp",
            vec!["-DTYPE_Q8_0_RAW".into(), "-DNT=4".into(), format!("-DLPR={lpr}")],
        );
    }
    add("moe_gu_xmx_Q8_0_RAW".into(), "moe_gu_xmx.comp", vec!["-DTYPE_Q8_0_RAW".into()]);
    add("moe_down_xmx_Q8_0_RAW".into(), "moe_down_xmx.comp", vec!["-DTYPE_Q8_0_RAW".into()]);

    add("to_f16".into(), "to_f16.comp", vec![]);
    add("router_n1".into(), "router.comp", vec!["-DTYPE_F32".into(), "-DNT=1".into(), "-DLPR=16".into(), "-DR=2".into()]);
    add("router_n8".into(), "router.comp", vec!["-DTYPE_F32".into(), "-DNT=8".into(), "-DLPR=16".into(), "-DR=1".into()]);
    add("router_mm".into(), "router_mm.comp", vec!["-DTYPE_F32".into(), "-DNT=8".into(), "-DLPR=16".into(), "-DR=2".into()]);
    add("topk".into(), "topk.comp", vec![]);
    add("moe_route".into(), "moe_route.comp", vec![]);
    add("moe_combine".into(), "moe_combine.comp", vec![]);
    add("stream".into(), "stream.comp", vec![]);
    add("mix".into(), "mix.comp", vec![]);
    add("norm".into(), "mix.comp", vec!["-DMODE_NORM".into()]);

    for tt in [1u32, 8] {
        add(format!("ctrl_down_t{tt}"), "ctrl.comp", vec!["-DPHASE=0".into(), format!("-DTT={tt}u")]);
        add(format!("ctrl_apply_t{tt}"), "ctrl.comp", vec!["-DPHASE=1".into(), format!("-DTT={tt}u")]);
    }
    add("ctrl_down_xmx".into(), "ctrl_xmx.comp", vec!["-DPHASE=0".into()]);
    add("ctrl_apply_xmx".into(), "ctrl_xmx.comp", vec!["-DPHASE=1".into()]);

    let kv_modes: [(&str, Option<&str>); 3] = [("f16", None), ("tq4", Some("-DKV_TQ=4")), ("tq3", Some("-DKV_TQ=3"))];
    for (kv, def) in kv_modes {
        let defs: Vec<String> = def.into_iter().map(String::from).collect();
        add(format!("attn_prep_{kv}"), "attn_prep.comp", defs.clone());
        add(format!("attn_{kv}"), "attn.comp", defs.clone());
        add(format!("attn_combine_{kv}"), "attn_combine.comp", defs);
    }
    add("attn_prefill_f16".into(), "attn_prefill_f16.comp", vec![]);

    // DSpark speculative drafter shaders
    add("dspark_mix".into(), "dspark_mix.comp", vec![]);
    add("dspark_kv_store".into(), "dspark_kv_store.comp", vec![]);
    add("dspark_qk_rope".into(), "dspark_qk_rope.comp", vec![]);
    add("dspark_attn".into(), "dspark_attn.comp", vec![]);
    add("dspark_attn_combine".into(), "dspark_attn_combine.comp", vec![]);
    add("dspark_elem_norm".into(), "dspark_elem.comp", vec!["-DOP=0".into()]);
    add("dspark_elem_swiglu".into(), "dspark_elem.comp", vec!["-DOP=1".into()]);
    add("dspark_elem_fold".into(), "dspark_elem.comp", vec!["-DOP=2".into()]);
    add("dspark_rnn_static".into(), "dspark_rnn.comp", vec!["-DPHASE=0".into()]);
    add("dspark_rnn_step".into(), "dspark_rnn.comp", vec!["-DPHASE=1".into()]);
    for p in 0..4 {
        add(format!("dspark_markov_p{p}"), "dspark_markov_sample.comp", vec![format!("-DPHASE={p}")]);
    }

    // DFlash2 speculative drafter shaders
    add("dflash_concat_q8".into(), "dflash_concat_q8.comp", vec![]);
    add("dflash_conv".into(), "dflash_conv.comp", vec![]);
    add("dflash_qk_rope".into(), "dspark_qk_rope.comp", vec!["-DN_HEAD=32u".into()]);
    add("dflash_attn".into(), "dspark_attn.comp", vec!["-DN_HEAD=32u".into()]);
    add("dflash_attn_combine".into(), "dspark_attn_combine.comp", vec!["-DN_HEAD=32u".into()]);
    add("dflash_elem_swiglu".into(), "dspark_elem.comp", vec!["-DOP=1".into(), "-DN_FF=6912u".into()]);

    // 2DSD tree runner and loop-context DSpark drafter shaders
    add("tree_gather_f32".into(), "tree_ops.comp", vec!["-DOP=0".into()]);
    add("tree_scatter_f32".into(), "tree_ops.comp", vec!["-DOP=1".into()]);
    add("tree_softcap_argmax".into(), "tree_ops.comp", vec!["-DOP=3".into()]);
    add("attn_prep_tree_p0".into(), "attn_prep_tree.comp", vec!["-DPHASE=0".into()]);
    add("conv_res_tree_p0".into(), "conv_res_tree.comp", vec!["-DPHASE=0".into()]);
    add("conv_res_tree_p1".into(), "conv_res_tree.comp", vec!["-DPHASE=1".into()]);
    for (kv, def) in kv_modes {
        let mut d_commit = vec!["-DOP=2".to_string()];
        let mut d_prep = vec!["-DPHASE=1".to_string()];
        let mut d_attn = Vec::new();
        if let Some(d) = def {
            d_commit.push(d.into());
            d_prep.push(d.into());
            d_attn.push(d.into());
        }
        add(format!("tree_commit_{kv}"), "tree_ops.comp", d_commit);
        add(format!("attn_prep_tree_p1_{kv}"), "attn_prep_tree.comp", d_prep);
        add(format!("attn_tree_{kv}"), "attn_tree.comp", d_attn);
    }
    add("twodsd_fc_quant".into(), "twodsd_drafter_ops.comp", vec!["-DOP=0".into()]);
    add("twodsd_kv_rope_store".into(), "twodsd_drafter_ops.comp", vec!["-DOP=1".into()]);
    add("twodsd_qk_rope_var".into(), "twodsd_drafter_ops.comp", vec!["-DOP=2".into()]);
    add("twodsd_attn".into(), "twodsd_drafter_ops.comp", vec!["-DOP=3".into()]);
    add("twodsd_markov_p0".into(), "twodsd_markov.comp", vec!["-DPHASE=0".into()]);
    add("twodsd_markov_p1".into(), "twodsd_markov.comp", vec!["-DPHASE=1".into()]);
    add("twodsd_markov_gate".into(), "twodsd_markov.comp", vec!["-DPHASE=2".into()]);

    out
}

fn mtime(p: &Path) -> SystemTime {
    fs::metadata(p).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH)
}

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let spv_dir = out_dir.join("spv");
    fs::create_dir_all(&spv_dir).expect("failed to create spv dir");

    let inc_files = ["common.glsl", "quant.glsl", "quantq.glsl", "attn_layout.glsl", "turboquant.glsl"];
    let mut max_inc_mtime = mtime(&manifest_dir.join("build.rs"));
    for f in inc_files {
        let mt = mtime(&shader_dir.join(f));
        if mt > max_inc_mtime {
            max_inc_mtime = mt;
        }
    }

    let variants = collect_variants();
    let glslc = env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    let next = AtomicUsize::new(0);
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    std::thread::scope(|s| {
        let handles: Vec<_> = (0..n_threads)
            .map(|_| {
                let variants = &variants;
                let next = &next;
                let shader_dir = &shader_dir;
                let spv_dir = &spv_dir;
                let glslc = &glslc;
                s.spawn(move || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= variants.len() {
                            break;
                        }
                        let v = &variants[i];
                        let src_path = shader_dir.join(v.src);
                        let out_path = spv_dir.join(format!("{}.spv", v.name));
                        let need_build = if out_path.exists() {
                            let out_mt = mtime(&out_path);
                            let src_mt = mtime(&src_path);
                            out_mt < src_mt || out_mt < max_inc_mtime
                        } else {
                            true
                        };
                        if !need_build {
                            continue;
                        }
                        let output = Command::new(glslc)
                            .arg("--target-env=vulkan1.3")
                            .arg("-O")
                            .args(&v.defines)
                            .arg("-o")
                            .arg(&out_path)
                            .arg(&src_path)
                            .output()
                            .unwrap_or_else(|e| panic!("failed to run `{glslc}` for {}: {e}", v.name));
                        if !output.status.success() {
                            panic!(
                                "glslc failed for {} ({}):\n{}",
                                v.name,
                                v.src,
                                String::from_utf8_lossy(&output.stderr)
                            );
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("shader compiler worker panicked");
        }
    });

    let mut reg = String::with_capacity(variants.len() * 128);
    reg.push_str("#[repr(C, align(4))]\nstruct AlignedBytes<const N: usize>([u8; N]);\n\n");
    reg.push_str("pub const SHADER_BLOBS: &[(&str, &[u8])] = &[\n");
    for v in &variants {
        let p = spv_dir.join(format!("{}.spv", v.name));
        let len = fs::metadata(&p).expect("missing compiled spv").len();
        assert!(len % 4 == 0, "SPIR-V {} size {} not a multiple of 4", v.name, len);
        reg.push_str(&format!(
            "    (\"{name}\", &AlignedBytes::<{len}>(*include_bytes!(concat!(env!(\"OUT_DIR\"), \"/spv/{name}.spv\"))).0),\n",
            name = v.name,
            len = len,
        ));
    }
    reg.push_str("];\n");

    let reg_path = out_dir.join("shader_registry.rs");
    let write_reg = fs::read_to_string(&reg_path).map(|old| old != reg).unwrap_or(true);
    if write_reg {
        fs::write(&reg_path, reg).expect("failed to write shader_registry.rs");
    }
}
