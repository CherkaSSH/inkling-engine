use std::collections::HashSet;
use std::env;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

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

    let qtypes = [
        "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q5_0", "Q2_0", "Q2_K", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
        "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "NVFP4", "BF16", "F16",
    ];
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
                        "-DNT=4".into(),
                        format!("-DLPR={lpr}"),
                        format!("-DR={r}"),
                    ],
                );
            }
            for nt in [4u32, 5] {
                add(
                    format!("mvq_{t}_n{nt}_e0_l{lpr}_r1"),
                    "mvq.comp",
                    vec![
                        format!("-DTYPE_{t}"),
                        format!("-DNT={nt}"),
                        "-DEPI=0".into(),
                        format!("-DLPR={lpr}"),
                        "-DR=1".into(),
                    ],
                );
            }
            add(
                format!("moe_gu_{t}_l{lpr}"),
                "moe_gu_q.comp",
                vec![format!("-DTYPE_{t}"), format!("-DLPR={lpr}")],
            );
            // qwen4exp: SwiGLU experts and a plain weighted down sum
            add(
                format!("moe_gu_silu_{t}_l{lpr}"),
                "moe_gu_q.comp",
                vec![format!("-DTYPE_{t}"), format!("-DLPR={lpr}"), "-DACT_SILU".into()],
            );
            for r in [1u32, 2] {
                for nt in [1u32, 8] {
                    add(
                        format!("moe_down_plain_{t}_n{nt}_l{lpr}_r{r}"),
                        "moe_down_q.comp",
                        vec![
                            format!("-DTYPE_{t}"),
                            format!("-DNT={nt}"),
                            format!("-DLPR={lpr}"),
                            format!("-DR={r}"),
                            "-DPLAIN".into(),
                        ],
                    );
                }
            }
            add(
                format!("moe_gu_mm_{t}_l{lpr}"),
                "moe_gu_mm.comp",
                vec![format!("-DTYPE_{t}"), "-DNT=2".into(), format!("-DLPR={lpr}")],
            );
            add(
                format!("moe_gu_mm_silu_{t}_l{lpr}"),
                "moe_gu_mm.comp",
                vec![format!("-DTYPE_{t}"), "-DNT=2".into(), format!("-DLPR={lpr}"), "-DACT_SILU".into()],
            );
        }
        add(format!("mm_dense_{t}"), "mm_xmx.comp", vec![format!("-DTYPE_{t}")]);
        add(format!("nano_moe_up_{t}"), "nano_moe.comp", vec![format!("-DTYPE_{t}"), "-DUP".into()]);
        add(format!("nano_moe_down_{t}"), "nano_moe.comp", vec![format!("-DTYPE_{t}")]);
        add(format!("moe_gu_xmx_{t}"), "moe_gu_xmx.comp", vec![format!("-DTYPE_{t}")]);
        add(format!("moe_gu_xmx_silu_{t}"), "moe_gu_xmx.comp", vec![format!("-DTYPE_{t}"), "-DACT_SILU".into()]);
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
    add("mtp_select".into(), "mtp_select.comp", vec![]);
    add("dflash_concat_f16".into(), "dflash_concat_f16.comp", vec![]);
    add("router_n1".into(), "router.comp", vec!["-DTYPE_F32".into(), "-DNT=1".into(), "-DLPR=16".into(), "-DR=2".into()]);
    add("router_n8".into(), "router.comp", vec!["-DTYPE_F32".into(), "-DNT=8".into(), "-DLPR=16".into(), "-DR=1".into()]);
    add("router_mm".into(), "router_mm.comp", vec!["-DTYPE_F32".into(), "-DNT=8".into(), "-DLPR=16".into(), "-DR=2".into()]);
    add("topk".into(), "topk.comp", vec![]);
    add("moe_route".into(), "moe_route.comp", vec![]);
    add("nano_route_counts".into(), "moe_route.comp", vec!["-DCOUNTS_ONLY".into()]);
    add("nano_route_list".into(), "moe_route.comp", vec!["-DSTABLE_LIST".into()]);
    add("moe_route_guard".into(), "moe_route.comp", vec!["-DWITH_GUARD".into()]);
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
    add("attn_prefill_tq4".into(), "attn_prefill_f16.comp", vec!["-DKV_TQ=4".into()]);
    for tg in [4u32, 8] {
        add(format!("attn_tq4_g{tg}"), "attn_group.comp", vec!["-DKV_TQ=4".into(), format!("-DTG={tg}u")]);
    }

    add("glimmer_norm".into(), "glimmer_norm.comp", vec![]);
    add("glimmer_norm_q".into(), "glimmer_norm.comp", vec!["-DQUANT".into()]);
    add("glimmer_quant".into(), "glimmer_quant.comp", vec![]);
    add("glimmer_mm".into(), "glimmer_mm.comp", vec![]);
    for nt in [1, 4, 6, 8, 12, 16] {
        add(format!("glimmer_mv{nt}"), "glimmer_mv.comp", vec![format!("-DNT={nt}u")]);
    }
    add("glimmer_logits".into(), "glimmer_logits.comp", vec![]);
    add("glimmer_merge".into(), "glimmer_merge.comp", vec![]);
    for (kv, def) in [("f16", vec![]), ("q4", vec!["-DKV_Q4".to_owned()])] {
        add(format!("glimmer_prep_{kv}"), "glimmer_prep.comp", def.clone());
        add(format!("glimmer_attn_{kv}"), "glimmer_attn.comp", def.clone());
        let mut xmx = def;
        xmx.push("-DXMX".into());
        add(format!("glimmer_attn_{kv}_xmx"), "glimmer_attn.comp", xmx);
    }
    for (name, src) in [
        ("glimmer_draft_rope", "glimmer_draft_rope.comp"),
        ("glimmer_draft_attn", "glimmer_draft_attn.comp"),
        ("glimmer_draft_conv", "glimmer_draft_conv.comp"),
        ("glimmer_draft_select", "glimmer_draft_select.comp"),
        ("glimmer_vision_ops", "glimmer_vision_ops.comp"),
        ("glimmer_vision_norm", "glimmer_vision_norm.comp"),
        ("glimmer_vision_attn", "glimmer_vision_attn.comp"),
        ("glimmer_vision_mm", "glimmer_vision_mm.comp"),
    ] {
        add(name.into(), src, vec![]);
        if matches!(name, "glimmer_vision_mm" | "glimmer_vision_attn") {
            add(format!("{name}_xmx"), src, vec!["-DXMX".into()]);
        }
    }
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

    for (i, op) in ["read", "write", "relu2", "pair"].iter().enumerate() {
        add(format!("nano_{op}"), "nano.comp", vec![format!("-DOP={i}")]);
    }
    add("nano_moe_topk".into(), "nano_moe_topk.comp", vec![]);
    add("nano_moe_up_MXFP4".into(), "nano_moe.comp", vec!["-DTYPE_MXFP4".into(), "-DUP".into()]);
    add("nano_moe_down_MXFP4".into(), "nano_moe.comp", vec!["-DTYPE_MXFP4".into()]);
    add("nano_gdp_conv".into(), "nano_gdp_conv.comp", vec![]);
    add("nano_gdp_recur".into(), "nano_gdp_recur.comp", vec![]);
    add("nano_gdp_norm".into(), "nano_gdp_norm.comp", vec![]);
    add("nano_attn_norm".into(), "nano_attn_norm.comp", vec![]);
    add("nano_attn_score".into(), "nano_attn_score.comp", vec![]);
    add("nano_attn_topk".into(), "nano_attn_topk.comp", vec![]);
    add("nano_attn_cache".into(), "nano_attn_cache.comp", vec![]);
    add("nano_attn_merge".into(), "nano_attn_cache.comp", vec!["-DMERGE".into()]);
    add("nano_attn_f16".into(), "nano_attn.comp", vec![]);
    add("nano_attn_tq4".into(), "nano_attn.comp", vec!["-DKV_TQ=4".into()]);
    add("nano_vision_mm".into(), "nano_vision_mm.comp", vec![]);
    add("nano_vision_ops".into(), "nano_vision_ops.comp", vec![]);
    add("nano_vision_rope".into(), "nano_vision_rope.comp", vec![]);
    add("nano_vision_attn".into(), "nano_vision_attn.comp", vec![]);
    add("nano_vision_attn_xmx".into(), "nano_vision_attn.comp", vec!["-DXMX".into()]);

    // qwen4exp element-wise kernels
    let q4x_ops = [
        "rms", "quant", "silu", "hc_pre", "hc_post", "bcast", "gdn_conv", "", "mv_f32", "route", "swiglu", "shexp_add", "gnorm",
        "ple_gate", "ple_gated", "ple_conv", "add2", "moe_sum", "cat2", "hc_mean", "hc_post_rms", "mv_bf16",
    ];
    for (i, op) in q4x_ops.iter().enumerate() {
        if !op.is_empty() {
            add(format!("q4x_{op}"), "q4x.comp", vec![format!("-DOP={i}")]);
        }
    }
    for s in [64u32, 128] {
        add(format!("gdn_recur_s{s}"), "gdn_recur.comp", vec![format!("-DS={s}u")]);
    }
    for (i, op) in ["qk", "idx", "pool", "score", "select"].iter().enumerate() {
        add(format!("qsa_{op}"), "qsa.comp", vec![format!("-DOP={i}")]);
    }
    // qsa_attn_{kv}_g{G}: G query heads of one KV head per workgroup share every unpacked K/V row (G divides nh / nkv)
    for (kv, def) in [("f16", None), ("tq4", Some("-DKV_TQ4"))] {
        for g in [1u32, 2, 4, 8] {
            let mut defs = vec!["-DOP=5".to_string(), format!("-DHG={g}")];
            defs.extend(def.map(String::from));
            add(format!("qsa_attn_{kv}_g{g}"), "qsa.comp", defs);
        }
    }

    // DFlash2 speculative drafter shaders
    add("dflash_concat_q8".into(), "dflash_concat_q8.comp", vec![]);
    add("dflash_conv".into(), "dflash_conv.comp", vec![]);
    add("dflash_qk_rope".into(), "dspark_qk_rope.comp", vec!["-DN_HEAD=32u".into()]);
    add("dflash_attn".into(), "dspark_attn.comp", vec!["-DN_HEAD=32u".into()]);
    add("dflash_attn_combine".into(), "dspark_attn_combine.comp", vec!["-DN_HEAD=32u".into()]);
    add("dflash_elem_swiglu".into(), "dspark_elem.comp", vec!["-DOP=1".into(), "-DN_FF=6912u".into()]);
    // Qwen3.8-Flash-Next DFlash2 variants (N_EMBD=2560, N_FF=7680, N_TAPS=5)
    add("dflash_concat_q8_q4".into(), "dflash_concat_q8.comp", vec!["-DN_EMBD=2560u".into(), "-DN_TAPS=5u".into()]);
    add("dflash_conv_q4".into(), "dflash_conv.comp", vec!["-DN_EMBD=2560u".into()]);
    add("dflash_elem_norm_q4".into(), "dspark_elem.comp", vec!["-DOP=0".into(), "-DN_EMBD=2560u".into()]);
    add("dflash_elem_swiglu_q4".into(), "dspark_elem.comp", vec!["-DOP=1".into(), "-DN_FF=7680u".into()]);
    // Qwen4-35B-A3B DFlash2 variants (N_EMBD=2048, N_HEAD=16, N_HEAD_KV=2, N_FF=6144, N_TAPS=5, causal)
    add("dflash_concat_q8_q4_2048".into(), "dflash_concat_q8.comp", vec!["-DN_EMBD=2048u".into(), "-DN_TAPS=5u".into()]);
    add("dflash_conv_q4_2048".into(), "dflash_conv.comp", vec!["-DN_EMBD=2048u".into()]);
    add("dflash_elem_norm_q4_2048".into(), "dspark_elem.comp", vec!["-DOP=0".into(), "-DN_EMBD=2048u".into()]);
    add("dflash_elem_swiglu_q4_6144".into(), "dspark_elem.comp", vec!["-DOP=1".into(), "-DN_FF=6144u".into()]);
    add("dflash_kv_store_kv2".into(), "dspark_kv_store.comp", vec!["-DN_HEAD_KV=2u".into()]);
    add("dflash_qk_rope_h16_kv2".into(), "dspark_qk_rope.comp", vec!["-DN_HEAD=16u".into(), "-DN_HEAD_KV=2u".into()]);
    add("dflash_attn_h16_kv2".into(), "dspark_attn.comp", vec!["-DN_HEAD=16u".into(), "-DN_HEAD_KV=2u".into()]);
    add(
        "dflash_attn_h16_kv2_causal".into(),
        "dspark_attn.comp",
        vec!["-DN_HEAD=16u".into(), "-DN_HEAD_KV=2u".into(), "-DBLOCK_CAUSAL".into()],
    );
    add("dflash_attn_combine_h16".into(), "dspark_attn_combine.comp", vec!["-DN_HEAD=16u".into()]);
    add("dflash_topk16_p0".into(), "dflash_topk16.comp", vec!["-DPHASE=0".into()]);
    add("dflash_topk16_p1".into(), "dflash_topk16.comp", vec!["-DPHASE=1".into()]);
    add("draft_gather_rows".into(), "draft_gather_rows.comp", vec![]);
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

/// Persistent SPIR-V cache shared by every profile and check (`target/spv-cache`): a variant is keyed by its
/// source, every shared include, its defines and the compiler flags, so only changed variants recompile and a
/// warm cache builds without glslc.
fn cache_dir(manifest_dir: &Path) -> PathBuf {
    let target = env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| manifest_dir.join("target"));
    let target = if target.is_absolute() { target } else { manifest_dir.join(target) };
    target.join("spv-cache")
}

const GLSLC_ARGS: [&str; 2] = ["--target-env=vulkan1.3", "-O"];

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=GLSLC");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let spv_dir = cache_dir(&manifest_dir);
    fs::create_dir_all(&spv_dir).expect("failed to create spv cache dir");

    // every .glsl include feeds every key: shaders include them freely
    let mut inc: Vec<PathBuf> = fs::read_dir(&shader_dir)
        .expect("read shaders dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "glsl"))
        .collect();
    inc.sort();
    let mut base = DefaultHasher::new();
    GLSLC_ARGS.hash(&mut base);
    for p in &inc {
        p.file_name().hash(&mut base);
        fs::read(p).expect("read include").hash(&mut base);
    }

    let variants = collect_variants();
    let mut src_text = std::collections::HashMap::new();
    for v in &variants {
        src_text.entry(v.src).or_insert_with(|| fs::read(shader_dir.join(v.src)).expect("read shader source"));
    }
    let files: Vec<String> = variants
        .iter()
        .map(|v| {
            let mut h = base.clone();
            src_text[v.src].hash(&mut h);
            v.defines.hash(&mut h);
            format!("{}-{:016x}.spv", v.name, h.finish())
        })
        .collect();

    let glslc = env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    let next = AtomicUsize::new(0);
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= variants.len() {
                        break;
                    }
                    let v = &variants[i];
                    let out_path = spv_dir.join(&files[i]);
                    if out_path.exists() {
                        continue;
                    }
                    // compile to a temp name, then rename: an interrupted build never leaves a truncated hit
                    let tmp = spv_dir.join(format!("{}.tmp{}", files[i], std::process::id()));
                    let output = Command::new(&glslc)
                        .args(GLSLC_ARGS)
                        .args(&v.defines)
                        .arg("-o")
                        .arg(&tmp)
                        .arg(shader_dir.join(v.src))
                        .output()
                        .unwrap_or_else(|e| panic!("failed to run `{glslc}` for {}: {e}", v.name));
                    if !output.status.success() {
                        panic!("glslc failed for {} ({}):\n{}", v.name, v.src, String::from_utf8_lossy(&output.stderr));
                    }
                    fs::rename(&tmp, &out_path).expect("failed to move compiled spv into cache");
                }
            });
        }
    });

    // drop cache entries no current variant uses (old sources, renamed variants)
    let live: HashSet<&str> = files.iter().map(String::as_str).collect();
    for e in fs::read_dir(&spv_dir).expect("read spv cache").flatten() {
        let name = e.file_name();
        if name.to_str().is_none_or(|n| n.ends_with(".spv") && !live.contains(n)) {
            let _ = fs::remove_file(e.path());
        }
    }

    let mut reg = String::with_capacity(variants.len() * 128);
    reg.push_str("#[repr(C, align(4))]\nstruct AlignedBytes<const N: usize>([u8; N]);\n\n");
    reg.push_str("pub const SHADER_BLOBS: &[(&str, &[u8])] = &[\n");
    for (v, file) in variants.iter().zip(&files) {
        let p = spv_dir.join(file);
        let len = fs::metadata(&p).expect("missing compiled spv").len();
        assert!(len.is_multiple_of(4), "SPIR-V {} size {} not a multiple of 4", v.name, len);
        reg.push_str(&format!(
            "    (\"{name}\", &AlignedBytes::<{len}>(*include_bytes!({path:?})).0),\n",
            name = v.name,
            path = p,
        ));
    }
    reg.push_str("];\n");

    let reg_path = out_dir.join("shader_registry.rs");
    let write_reg = fs::read_to_string(&reg_path).map(|old| old != reg).unwrap_or(true);
    if write_reg {
        fs::write(&reg_path, reg).expect("failed to write shader_registry.rs");
    }
}
