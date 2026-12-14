//! GPU tests of the expert-routing kernels at qwen4exp sizes (512 experts, 10 used) against CPU references.
//! They need a Vulkan device; run inside the project's nix-shell.

use std::sync::Arc;

use crate::engine::{
    DMmPush, DownPush, GuMmPush, GuPush, MV_WG, MvPush, R_ROWS, RoutePush, TopkPush, XmxPush, blob, lpr_for, moe_tname, tname,
};
use crate::gguf::{
    T_IQ1_M, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ3_S, T_IQ3_XXS, T_IQ4_NL, T_IQ4_XS, T_Q2_K, T_Q5_K, qtype,
};
use crate::iq_grids::pack_iq_grids;
use crate::model::{GpuMat, dequant_row, mat_plane_sizes};
use crate::util::{f32_to_fp16, fp16_to_f32};
use crate::shaders::find_shader;
use crate::util::as_bytes;
use crate::vk::{VkBuffer, VkContext};

const N_EXPERT: usize = 512;
const N_USED: usize = 10;
const N_TOK: usize = 37;

/// xorshift64*: deterministic test data without a dependency
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn buf(vk: &Arc<VkContext>, bytes: usize) -> VkBuffer {
    vk.alloc(bytes.max(256), "test", true)
}

fn write<T: Copy>(b: &VkBuffer, v: &[T]) {
    // SAFETY: test buffers are host-mapped and at least v's size
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, b.host, std::mem::size_of_val(v)) };
}

fn read<T: Copy + Default>(b: &VkBuffer, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    // SAFETY: as above; the GPU has finished
    unsafe { std::ptr::copy_nonoverlapping(b.host, v.as_mut_ptr() as *mut u8, n * size_of::<T>()) };
    v
}

fn run3<P: Copy>(vk: &Arc<VkContext>, name: &str, wg: Option<u32>, sg: u32, p: &P, g: [u32; 3]) {
    let spec = wg.as_ref().map(std::slice::from_ref).unwrap_or(&[]);
    let pipe = vk.pipeline(name, find_shader(name).unwrap(), 192, spec, sg);
    let mut push = [0u8; 192];
    let src = as_bytes(p);
    push[..src.len()].copy_from_slice(src);
    let cb = vk.begin(true);
    vk.dispatch_bytes(cb, &pipe, &push, g[0], g[1], g[2]);
    vk.end(cb);
    vk.submit_wait(cb);
    vk.free_cmd(cb);
}

fn run<P: Copy>(vk: &Arc<VkContext>, name: &str, wg: u32, sg: u32, p: &P, gx: u32) {
    run3(vk, name, Some(wg), sg, p, [gx, 1, 1]);
}

#[test]
fn topk_512_experts_10_used() {
    let vk = VkContext::init(false);
    let mut rng = Rng(0x1234_5678);
    // distinct, well-separated scores: a shuffled ramp keeps the CPU and GPU sigmoid orders identical
    let mut logits = vec![0f32; N_TOK * N_EXPERT];
    for t in 0..N_TOK {
        let mut perm: Vec<usize> = (0..N_EXPERT).collect();
        for i in (1..N_EXPERT).rev() {
            perm.swap(i, rng.next() as usize % (i + 1));
        }
        for (e, &p) in perm.iter().enumerate() {
            logits[t * N_EXPERT + e] = (p as f32 - 256.0) / 64.0;
        }
    }
    let bias: Vec<f32> = (0..N_EXPERT).map(|_| rng.f32() * 1e-3).collect();
    let (bl, bb, bi, bw) = (buf(&vk, logits.len() * 4), buf(&vk, N_EXPERT * 4), buf(&vk, N_TOK * N_USED * 4), buf(&vk, N_TOK * N_USED * 4));
    write(&bl, &logits);
    write(&bb, &bias);
    let scale = 2.5f32;
    let p = TopkPush {
        logits: bl.addr,
        bias: bb.addr,
        ids: bi.addr,
        wts: bw.addr,
        n_expert: N_EXPERT as u32,
        scale,
        n_used: N_USED as u32,
        pad: 0,
    };
    run(&vk, "topk", 32, 32, &p, N_TOK as u32);
    let ids: Vec<u32> = read(&bi, N_TOK * N_USED);
    let wts: Vec<f32> = read(&bw, N_TOK * N_USED);

    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    for t in 0..N_TOK {
        let row = &logits[t * N_EXPERT..(t + 1) * N_EXPERT];
        let mut order: Vec<usize> = (0..N_EXPERT).collect();
        order.sort_by(|&a, &b| (sig(row[b]) + bias[b]).total_cmp(&(sig(row[a]) + bias[a])));
        let sum: f32 = order[..N_USED].iter().map(|&e| sig(row[e])).sum();
        for k in 0..N_USED {
            assert_eq!(ids[t * N_USED + k] as usize, order[k], "token {t} rank {k}");
            let want = sig(row[order[k]]) * scale / sum;
            assert!((wts[t * N_USED + k] - want).abs() < 1e-5, "token {t} rank {k}: {} vs {want}", wts[t * N_USED + k]);
        }
    }
}

#[test]
fn moe_route_512_experts_10_used() {
    let vk = VkContext::init(false);
    let mut rng = Rng(0x9e37_79b9);
    let n_tok = 300;
    let n_entries = n_tok * N_USED;
    // skewed choice so some experts get several 64-entry tiles and many get none
    let ids: Vec<u32> = (0..n_entries)
        .map(|_| {
            let r = rng.f32();
            ((r * r * r) * N_EXPERT as f32) as u32 % N_EXPERT as u32
        })
        .collect();
    let (b_ids, b_cnt, b_off, b_list) = (buf(&vk, n_entries * 4), buf(&vk, N_EXPERT * 4), buf(&vk, N_EXPERT * 4), buf(&vk, n_entries * 4));
    let b_tiles = buf(&vk, (n_entries / 64 + N_EXPERT + 16) * 4);
    let b_ind = buf(&vk, 64);
    write(&b_ids, &ids);
    let p = RoutePush {
        ids: b_ids.addr,
        cnt: b_cnt.addr,
        off: b_off.addr,
        list: b_list.addr,
        tiles: b_tiles.addr,
        ind: b_ind.addr,
        n_entries: n_entries as u32,
        n_expert: N_EXPERT as u32,
        n_gu_blk: 7,
        n_dn_blk: 9,
    };
    run(&vk, "moe_route", 256, 32, &p, 1);

    let cnt: Vec<u32> = read(&b_cnt, N_EXPERT);
    let off: Vec<u32> = read(&b_off, N_EXPERT);
    let list: Vec<u32> = read(&b_list, n_entries);
    let ind: Vec<u32> = read(&b_ind, 6);
    let mut want_cnt = vec![0u32; N_EXPERT];
    for &e in &ids {
        want_cnt[e as usize] += 1;
    }
    assert_eq!(cnt, want_cnt);
    let (mut acc, mut tiles) = (0u32, 0u32);
    let tile_list: Vec<u32> = read(&b_tiles, n_entries / 64 + N_EXPERT);
    for e in 0..N_EXPERT {
        assert_eq!(off[e], acc, "offset of expert {e}");
        // every list entry of expert e routes to e, and each (token, slot) entry appears once overall
        let mut members: Vec<u32> = list[acc as usize..(acc + cnt[e]) as usize].to_vec();
        assert!(members.iter().all(|&i| ids[i as usize] as usize == e));
        members.sort();
        members.dedup();
        assert_eq!(members.len() as u32, cnt[e]);
        for (k, j0) in (0..cnt[e]).step_by(64).enumerate() {
            assert_eq!(tile_list[tiles as usize + k], ((e as u32) << 16) | j0, "tile {k} of expert {e}");
        }
        acc += cnt[e];
        tiles += cnt[e].div_ceil(64);
    }
    assert_eq!(ind, vec![7, tiles, 1, 9, tiles, 1]);
}

// Pruning can redirect enough slots to give one expert two tiles. Dispatch
// each tile alone: equal writes in a combined dispatch would hide the race.
#[test]
fn pruned_expert_projections_write_only_the_selected_tile() {
    const ENTRIES: usize = 9 * 8;
    let vk = VkContext::init(false);
    let (cnt, off, list, tile) = (buf(&vk, 8), buf(&vk, 8), buf(&vk, ENTRIES * 4), buf(&vk, 4));
    write(&list, &(0..ENTRIES as u32).collect::<Vec<_>>());
    let k = 256;
    let stride = blob(k);
    let zero = buf(&vk, 64 * 84); // 64 Q2_K rows of one block each
    write(&zero, &[0u8; 64 * 84]);
    let input = buf(&vk, ENTRIES * stride as usize);
    write(&input, &vec![0u8; ENTRIES * stride as usize]);
    let out = buf(&vk, ENTRIES * blob(32) as usize);
    let gu = GuMmPush {
        wq: zero.addr, x: input.addr, act: out.addr, cnt: cnt.addr, off: off.addr,
        list: list.addr, tiles: tile.addr, k, n_ff: 32, blk_row: 1, n_used: 8,
        xstride: stride, astride: blob(32), ..Default::default()
    };
    let down = crate::engine::DMmPush {
        wq: zero.addr, act: input.addr, mo: out.addr, cnt: cnt.addr, off: off.addr,
        list: list.addr, tiles: tile.addr, k, m: 8, blk_row: 1, astride: stride,
        ..Default::default()
    };
    for count in [64, 65] {
        let base = ENTRIES - count;
        write(&cnt, &[base as u32, count as u32]);
        write(&off, &[0u32, base as u32]);
        for j in (0..count).step_by(64) {
            write(&tile, &[(1u32 << 16) | j as u32]);
            for gate in [true, false] {
                let width = if gate { blob(32) as usize } else { 8 * 4 };
                write(&out, &vec![0xa5u8; ENTRIES * width]);
                if gate {
                    run(&vk, "moe_gu_mm_silu_Q2_K_l8", 256, 16, &gu, 1);
                } else {
                    run(&vk, "moe_down_mm_Q2_K_l8_r1", 64, 16, &down, 1);
                }
                let bytes = read::<u8>(&out, ENTRIES * width);
                for (entry, row) in bytes.chunks_exact(width).enumerate() {
                    let expected = if (base + j..base + j + 64).contains(&entry) { 0 } else { 0xa5 };
                    assert!(row.iter().all(|&b| b == expected), "gate={gate}, count={count}, tile={j}, entry={entry}");
                }
            }
        }
    }
}

/// Build an exact int8 activation blob for `x_f32` (`ntok` rows of `k` elements) where each f32 value is
/// already `d * q` so GPU DP4A and CPU dequant dot products agree without activation quantization noise.
fn make_exact_q8_blob(rng: &mut Rng, ntok: usize, k: usize) -> (Vec<f32>, Vec<u8>, Vec<u16>) {
    let xstride = blob(k as u32) as usize;
    let mut xf32 = vec![0f32; ntok * k];
    let mut xblob = vec![0u8; ntok * xstride];
    let mut xf16 = vec![0u16; ntok * k];
    for t in 0..ntok {
        let row = &mut xblob[t * xstride..(t + 1) * xstride];
        for b in 0..k / 32 {
            let d = 0.005 + rng.f32() * 0.02;
            let mut s16 = [0i32; 2];
            for i in 0..32 {
                let q = ((rng.next() % 255) as i32 - 127) as i8;
                row[b * 32 + i] = q as u8;
                s16[i / 16] += q as i32;
                let v = d * q as f32;
                xf32[t * k + b * 32 + i] = v;
                xf16[t * k + b * 32 + i] = f32_to_fp16(v);
            }
            for g in 0..2 {
                let off = k + (b * 2 + g) * 8;
                row[off..off + 4].copy_from_slice(&d.to_le_bytes());
                row[off + 4..off + 8].copy_from_slice(&(d * s16[g] as f32).to_le_bytes());
            }
        }
    }
    (xf32, xblob, xf16)
}

fn make_q2k_matrix(rng: &mut Rng, m: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let nb = k / 256;
    let mut raw = vec![0u8; m * nb * 84];
    let mut ref_w = vec![0f32; m * k];
    for r in 0..m {
        for b in 0..nb {
            let blk = &mut raw[(r * nb + b) * 84..(r * nb + b + 1) * 84];
            for s in 0..16 {
                let sc = ((rng.next() % 15) + 1) as u8;
                let mn = (rng.next() % 16) as u8;
                blk[s] = sc | (mn << 4);
            }
            for q in &mut blk[16..80] {
                *q = (rng.next() & 0xFF) as u8;
            }
            let d = f32_to_fp16(0.01 + rng.f32() * 0.05);
            let dmin = f32_to_fp16(0.005 + rng.f32() * 0.04);
            blk[80..82].copy_from_slice(&d.to_le_bytes());
            blk[82..84].copy_from_slice(&dmin.to_le_bytes());
        }
        dequant_row(T_Q2_K, &raw[r * nb * 84..(r + 1) * nb * 84], &mut ref_w[r * k..(r + 1) * k], k);
    }
    (raw, ref_w)
}

#[test]
fn q2_k_dp4a_and_xmx_match_cpu_dequant() {
    let vk = VkContext::init(false);
    let mut rng = Rng(0xC0DE_2B17);
    let (k, m, ntok) = (2048usize, 64usize, 5usize);
    let (raw_w, ref_w) = make_q2k_matrix(&mut rng, m, k);
    let (xf32, xblob, xf16) = make_exact_q8_blob(&mut rng, ntok, k);
    let xstride = blob(k as u32);

    let mut want = vec![0f32; ntok * m];
    for t in 0..ntok {
        for r in 0..m {
            let mut acc = 0f64;
            for j in 0..k {
                acc += ref_w[r * k + j] as f64 * xf32[t * k + j] as f64;
            }
            want[t * m + r] = acc as f32;
        }
    }

    let bw = buf(&vk, raw_w.len());
    let bx = buf(&vk, xblob.len());
    let bx16 = buf(&vk, xf16.len() * 2);
    let by = buf(&vk, ntok * m * 4);
    write(&bw, &raw_w);
    write(&bx, &xblob);
    write(&bx16, &xf16);

    // 1. DP4A single-token decode (mvq_Q2_K_n1_e0_l8_r2)
    let p1 = MvPush {
        wq: bw.addr,
        x0: bx.addr,
        x1: bx.addr,
        x2: bx.addr,
        y: by.addr,
        k: k as u32,
        m: m as u32,
        b1: m as u32,
        b2: m as u32,
        xstride,
        ystride: m as u32,
        blk_row: (k / 256) as u32,
        ntok: 1,
        ..Default::default()
    };
    run3(&vk, "mvq_Q2_K_n1_e0_l8_r2", Some(64), 16, &p1, [(m as u32).div_ceil(16), 1, 1]);
    let got1: Vec<f32> = read(&by, m);
    for r in 0..m {
        let diff = (got1[r] - want[r]).abs();
        let tol = 1e-3 + 1e-4 * want[r].abs();
        assert!(diff <= tol, "mvq n1 row {r}: got {} want {} (diff {diff})", got1[r], want[r]);
    }

    // 2. DP4A multi-token batch (mvq_Q2_K_n8_e0_l8_r1)
    let p5 = MvPush { ntok: ntok as u32, ..p1 };
    run3(&vk, "mvq_Q2_K_n8_e0_l8_r1", Some(64), 16, &p5, [(m as u32).div_ceil(8), 1, 1]);
    let got5: Vec<f32> = read(&by, ntok * m);
    for i in 0..ntok * m {
        let diff = (got5[i] - want[i]).abs();
        let tol = 1e-3 + 1e-4 * want[i].abs();
        assert!(diff <= tol, "mvq n8 idx {i}: got {} want {} (diff {diff})", got5[i], want[i]);
    }

    // 3. XMX f16 cooperative-matrix prefill (mm_dense_Q2_K)
    if vk.has_coopmat {
        let px = XmxPush {
            wq: bw.addr,
            x: bx16.addr,
            y: by.addr,
            k: k as u32,
            m: m as u32,
            blk_row: (k / 256) as u32,
            ntok: ntok as u32,
            xstride: k as u32,
            ystride: m as u32,
            yoff: 0,
            r_begin: 0,
            ..Default::default()
        };
        run3(&vk, "mm_dense_Q2_K", None, 8, &px, [(ntok as u32).div_ceil(128), (m as u32).div_ceil(64), 1]);
        let gotx: Vec<f32> = read(&by, ntok * m);
        for t in 0..ntok {
            for r in 0..m {
                let mut want_h = 0f64;
                for j in 0..k {
                    let wh = fp16_to_f32(f32_to_fp16(ref_w[r * k + j]));
                    let xh = fp16_to_f32(xf16[t * k + j]);
                    want_h += wh as f64 * xh as f64;
                }
                let diff = (gotx[t * m + r] - want_h as f32).abs();
                let tol = 5e-3 + 2e-3 * want_h.abs() as f32;
                assert!(diff <= tol, "mm_dense_Q2_K t={t} r={r}: got {} want {want_h} (diff {diff})", gotx[t * m + r]);
            }
        }
    }

    // 4. MoE SwiGLU gate/up single-token (moe_gu_silu_Q2_K_l8) & batched (moe_gu_mm_silu_Q2_K_l8)
    let n_ff = 32usize;
    let (raw_gu, ref_gu) = make_q2k_matrix(&mut rng, 2 * n_ff, k);
    let es_q = raw_gu.len() as u64;
    let bgu = buf(&vk, raw_gu.len());
    let bact1 = buf(&vk, blob(n_ff as u32) as usize);
    let bact_mm = buf(&vk, ntok * blob(n_ff as u32) as usize);
    let bids = buf(&vk, ntok * 4);
    let bcnt = buf(&vk, 4);
    let boff = buf(&vk, 4);
    let blist = buf(&vk, ntok * 4);
    let btiles = buf(&vk, 4);
    write(&bgu, &raw_gu);
    write(&bids, &vec![0u32; ntok]);
    write(&bcnt, &[ntok as u32]);
    write(&boff, &[0u32]);
    write(&blist, &(0..ntok as u32).collect::<Vec<u32>>());
    write(&btiles, &[0u32]);

    let gp = GuPush {
        wq: bgu.addr,
        x: bx.addr,
        act: bact1.addr,
        ids: bids.addr,
        es_q,
        k: k as u32,
        n_ff: n_ff as u32,
        blk_row: (k / 256) as u32,
        n_used: 1,
        xstride,
        astride: blob(n_ff as u32),
        ..Default::default()
    };
    run3(&vk, "moe_gu_silu_Q2_K_l8", Some(128), 16, &gp, [(n_ff / 32) as u32, 1, 1]);

    let gmp = GuMmPush {
        wq: bgu.addr,
        x: bx.addr,
        act: bact_mm.addr,
        cnt: bcnt.addr,
        off: boff.addr,
        list: blist.addr,
        tiles: btiles.addr,
        es_q,
        k: k as u32,
        n_ff: n_ff as u32,
        blk_row: (k / 256) as u32,
        n_used: 1,
        xstride,
        astride: blob(n_ff as u32),
        ..Default::default()
    };
    run3(&vk, "moe_gu_mm_silu_Q2_K_l8", Some(256), 16, &gmp, [(n_ff / 32) as u32, 1, 1]);

    let act1: Vec<u8> = read(&bact1, blob(n_ff as u32) as usize);
    let act_mm: Vec<u8> = read(&bact_mm, ntok * blob(n_ff as u32) as usize);
    // token 0 of moe_gu_mm must match moe_gu_q, and every token must match CPU SwiGLU
    let astride = blob(n_ff as u32) as usize;
    for t in 0..ntok {
        let mut ref_act = vec![0f32; n_ff];
        for r in 0..n_ff {
            let (mut g, mut u) = (0f64, 0f64);
            for j in 0..k {
                let x = xf32[t * k + j] as f64;
                g += ref_gu[r * k + j] as f64 * x;
                u += ref_gu[(n_ff + r) * k + j] as f64 * x;
            }
            let gf = g as f32;
            ref_act[r] = (gf / (1.0 + (-gf).exp())) * u as f32;
        }
        let amax = ref_act.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let want_d = amax / 127.0;
        let blob_row = &act_mm[t * astride..(t + 1) * astride];
        let got_d = f32::from_le_bytes(blob_row[n_ff..n_ff + 4].try_into().unwrap());
        assert!((got_d - want_d).abs() <= 1e-4 + 1e-3 * want_d, "moe_gu_mm t={t} scale: got {got_d} want {want_d}");
        for r in 0..n_ff {
            let got_v = (blob_row[r] as i8) as f32 * got_d;
            let tol = 1.5 * want_d + 1e-3;
            assert!((got_v - ref_act[r]).abs() <= tol, "moe_gu_mm t={t} r={r}: got {got_v} want {}", ref_act[r]);
            if t == 0 {
                let got1_d = f32::from_le_bytes(act1[n_ff..n_ff + 4].try_into().unwrap());
                let got1_v = (act1[r] as i8) as f32 * got1_d;
                assert!((got1_v - ref_act[r]).abs() <= tol, "moe_gu_q r={r}: got {got1_v} want {}", ref_act[r]);
            }
        }
    }
}

fn make_quant_matrix(rng: &mut Rng, ty: u32, m: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let qi = qtype(ty);
    let bb = qi.block_bytes as usize;
    let nb = k / qi.block_elems as usize;
    let mut raw = vec![0u8; m * nb * bb];
    let mut ref_w = vec![0f32; m * k];
    for r in 0..m {
        for b in 0..nb {
            let blk = &mut raw[(r * nb + b) * bb..(r * nb + b + 1) * bb];
            for byte in blk.iter_mut() {
                *byte = (rng.next() & 0xFF) as u8;
            }
            let d = f32_to_fp16(0.005 + rng.f32() * 0.03);
            match ty {
                T_IQ4_NL => {
                    let signed = if b.is_multiple_of(2) { d } else { d | 0x8000 };
                    blk[..2].copy_from_slice(&signed.to_le_bytes());
                }
                T_IQ1_M => {
                    // d is spread across top 4 bits of the four u16 scale words at blk[48..56]
                    for i in 0..4 {
                        let mut w = u16::from_le_bytes([blk[48 + 2 * i], blk[48 + 2 * i + 1]]) & 0x0FFF;
                        w |= ((d >> (4 * i)) & 0xF) << 12;
                        blk[48 + 2 * i..48 + 2 * i + 2].copy_from_slice(&w.to_le_bytes());
                    }
                }
                T_Q5_K => {
                    let dmin = f32_to_fp16(0.003 + rng.f32() * 0.02);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    blk[2..4].copy_from_slice(&dmin.to_le_bytes());
                }
                _ => {
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                }
            }
        }
        dequant_row(ty, &raw[r * nb * bb..(r + 1) * nb * bb], &mut ref_w[r * k..(r + 1) * k], k);
    }
    (raw, ref_w)
}

#[test]
fn iq4_nl_down_matches_cpu_dequant() {
    let vk = VkContext::init(false);
    let mut rng = Rng(0xB1A5_0012);
    const M: usize = 128;
    const NT: usize = 5;
    let ids = buf(&vk, 4);
    let wts = buf(&vk, 4);
    let cnt = buf(&vk, 8);
    let off = buf(&vk, 8);
    let list = buf(&vk, NT * 4);
    let tiles = buf(&vk, 4);
    let slots = buf(&vk, 16);
    let y = buf(&vk, NT * M * 4);
    let ring = buf(&vk, M * 4);
    let zeros = buf(&vk, M * 16);
    write(&ids, &[1u32]);
    write(&wts, &[1.0f32]);
    write(&cnt, &[0u32, NT as u32]);
    write(&off, &[0u32, 0]);
    write(&list, &[2u32, 4, 3, 0, 1]);
    write(&tiles, &[1u32 << 16]);
    write(&zeros, &[0.0f32; M * 4]);

    // Inkling down K, then three blocks to exercise the half-filled final XMX tile.
    for k in [1152usize, 96] {
        let (blk_row, es_q, es_s, es_h) = mat_plane_sizes(T_IQ4_NL, k as u32, M as u32, "down");
        let w = GpuMat { ty: T_IQ4_NL, k: k as u32, m: M as u32, blk_row, es_q, es_s, es_h, ..Default::default() };
        let tn = moe_tname(&w);
        let lpr = lpr_for(w.ty, w.k);
        let (raw, weights) = make_quant_matrix(&mut rng, w.ty, 2 * M, k);
        let (xf, xq, xh) = make_exact_q8_blob(&mut rng, NT, k);
        let bw = buf(&vk, raw.len());
        let bx = buf(&vk, xq.len());
        let bx16 = buf(&vk, xh.len() * 2);
        write(&bw, &raw);
        write(&bx, &xq);
        write(&bx16, &xh);
        // Slot 1 points at physical expert 0, not at resident expert 1.
        write(&slots, &[bw.addr + es_q, bw.addr]);
        let check = |got: &[f32], expert: usize, half: bool, kernel: &str| {
            for (i, &value) in got.iter().enumerate() {
                let row = (expert * M + i % M) * k;
                let x = (i / M) * k;
                let mut want = 0f64;
                for j in 0..k {
                    let a = weights[row + j];
                    let (a, b) = if half {
                        (fp16_to_f32(f32_to_fp16(a)), fp16_to_f32(xh[x + j]))
                    } else {
                        (a, xf[x + j])
                    };
                    want += a as f64 * b as f64;
                }
                let tol = 2e-3 + 2e-4 * want.abs();
                assert!((value as f64 - want).abs() <= tol, "{kernel} K={k} i={i}: got {value}, want {want}");
            }
        };

        let dp = DownPush {
            wq: bw.addr, act: bx.addr, ids: ids.addr, wts: wts.addr, y: y.addr, es_q, ring_addr: ring.addr,
            cw: zeros.addr, res: zeros.addr, k: w.k, m: w.m, blk_row, n_used: 1, ntok: 1, ring: 1,
            ring_stride: w.m, astride: blob(w.k), ..Default::default()
        };
        let name = format!("moe_down_{tn}_n1_l{lpr}_r{R_ROWS}");
        write(&ring, &[f32::NAN; M]);
        run(&vk, &name, 16, 16, &dp, w.m.div_ceil(16 / lpr * R_ROWS));
        // Inkling writes the raw dot to the ring before convolution and residual scaling.
        check(&read(&ring, M), 1, false, &name);

        let mm = DMmPush {
            wq: bw.addr, act: bx.addr, mo: y.addr, cnt: cnt.addr, off: off.addr, list: list.addr, tiles: tiles.addr,
            es_q, slot: slots.addr, k: w.k, m: w.m, blk_row, astride: blob(w.k), ..Default::default()
        };
        let name = format!("moe_down_mm_{tn}_l{lpr}_r{R_ROWS}");
        write(&y, &[f32::NAN; NT * M]);
        run(&vk, &name, MV_WG, 16, &mm, w.m.div_ceil(MV_WG / lpr * R_ROWS));
        check(&read(&y, NT * M), 0, false, &name);
        if vk.has_coopmat {
            let xm = DMmPush { act: bx16.addr, astride: w.k, ..mm };
            let name = format!("moe_down_xmx_{tn}");
            write(&y, &[f32::NAN; NT * M]);
            run3(&vk, &name, None, 8, &xm, [w.m.div_ceil(128), 1, 1]);
            check(&read(&y, NT * M), 0, true, &name);
        }
    }
}

#[test]
fn iq2_s_all_8_quant_types_match_cpu_dequant() {
    check_quant_types(&[T_Q5_K, T_IQ4_XS, T_IQ1_M, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S], 512);
}

#[test]
fn iq4_nl_dense_and_gate_match_cpu_dequant() {
    check_quant_types(&[T_IQ4_NL], 1152);
}

fn check_quant_types(types: &[u32], k: usize) {
    let vk = VkContext::init(false);
    let mut rng = Rng(0x1025_9502_CAFE_BABEu64);
    let grids = pack_iq_grids();
    let bgrids = buf(&vk, grids.len());
    write(&bgrids, &grids);

    let (m, ntok) = (64usize, 5usize);
    let (xf32, xblob, xf16) = make_exact_q8_blob(&mut rng, ntok, k);
    let xstride = blob(k as u32);
    let bx = buf(&vk, xblob.len());
    let bx16 = buf(&vk, xf16.len() * 2);
    let by = buf(&vk, ntok * m * 4);
    write(&bx, &xblob);
    write(&bx16, &xf16);

    let bids = buf(&vk, ntok * 4);
    let bwts = buf(&vk, ntok * 4);
    let bcnt = buf(&vk, 4);
    let boff = buf(&vk, 4);
    let blist = buf(&vk, ntok * 4);
    let btiles = buf(&vk, 4);
    write(&bids, &vec![0u32; ntok]);
    write(&bwts, &vec![1.0f32; ntok]);
    write(&bcnt, &[ntok as u32]);
    write(&boff, &[0u32]);
    write(&blist, &(0..ntok as u32).collect::<Vec<u32>>());
    write(&btiles, &[0u32]);

    for &ty in types {
        let tn = tname(ty);
        let (blk_row, _, _, _) = mat_plane_sizes(ty, k as u32, m as u32, tn);
        let (raw_w, ref_w) = make_quant_matrix(&mut rng, ty, m, k);
        let bw = buf(&vk, raw_w.len());
        write(&bw, &raw_w);

        let mut want = vec![0f32; ntok * m];
        for t in 0..ntok {
            for r in 0..m {
                let mut acc = 0f64;
                for j in 0..k {
                    acc += ref_w[r * k + j] as f64 * xf32[t * k + j] as f64;
                }
                want[t * m + r] = acc as f32;
            }
        }

        // 1. DP4A single-token decode (mvq_{tn}_n1_e0_l8_r2)
        let p1 = MvPush {
            wq: bw.addr,
            wg: bgrids.addr,
            x0: bx.addr,
            x1: bx.addr,
            x2: bx.addr,
            y: by.addr,
            k: k as u32,
            m: m as u32,
            b1: m as u32,
            b2: m as u32,
            xstride,
            ystride: m as u32,
            blk_row,
            ntok: 1,
            ..Default::default()
        };
        run3(&vk, &format!("mvq_{tn}_n1_e0_l8_r2"), Some(64), 16, &p1, [(m as u32).div_ceil(16), 1, 1]);
        let got1: Vec<f32> = read(&by, m);
        for r in 0..m {
            let diff = (got1[r] - want[r]).abs();
            let tol = 2e-3 + 2e-4 * want[r].abs();
            assert!(diff <= tol, "{tn} mvq n1 row {r}: got {} want {} (diff {diff})", got1[r], want[r]);
        }

        // 2. DP4A multi-token batch (mvq_{tn}_n8_e0_l8_r1)
        let p5 = MvPush { ntok: ntok as u32, ..p1 };
        run3(&vk, &format!("mvq_{tn}_n8_e0_l8_r1"), Some(64), 16, &p5, [(m as u32).div_ceil(8), 1, 1]);
        let got5: Vec<f32> = read(&by, ntok * m);
        for i in 0..ntok * m {
            let diff = (got5[i] - want[i]).abs();
            let tol = 2e-3 + 2e-4 * want[i].abs();
            assert!(diff <= tol, "{tn} mvq n8 idx {i}: got {} want {} (diff {diff})", got5[i], want[i]);
        }

        // 3. XMX f16 cooperative-matrix prefill (mm_dense_{tn})
        if vk.has_coopmat {
            let px = XmxPush {
                wq: bw.addr,
                wg: bgrids.addr,
                x: bx16.addr,
                y: by.addr,
                k: k as u32,
                m: m as u32,
                blk_row,
                ntok: ntok as u32,
                xstride: k as u32,
                ystride: m as u32,
                ..Default::default()
            };
            run3(&vk, &format!("mm_dense_{tn}"), None, 8, &px, [(ntok as u32).div_ceil(128), (m as u32).div_ceil(64), 1]);
            let gotx: Vec<f32> = read(&by, ntok * m);
            for t in 0..ntok {
                for r in 0..m {
                    let mut want_h = 0f64;
                    for j in 0..k {
                        let wh = fp16_to_f32(f32_to_fp16(ref_w[r * k + j]));
                        let xh = fp16_to_f32(xf16[t * k + j]);
                        want_h += wh as f64 * xh as f64;
                    }
                    let diff = (gotx[t * m + r] - want_h as f32).abs();
                    let tol = 5e-3 + 3e-3 * want_h.abs() as f32;
                    assert!(diff <= tol, "mm_dense_{tn} t={t} r={r}: got {} want {want_h} (diff {diff})", gotx[t * m + r]);
                }
            }
        }

        // 4. MoE down single-token (moe_down_plain_{tn}_n1_l8_r1)
        let dp = DownPush {
            wq: bw.addr,
            wg: bgrids.addr,
            act: bx.addr,
            ids: bids.addr,
            wts: bwts.addr,
            y: by.addr,
            es_q: raw_w.len() as u64,
            k: k as u32,
            m: m as u32,
            blk_row,
            n_used: 1,
            ntok: 1,
            astride: xstride,
            ..Default::default()
        };
        run3(&vk, &format!("moe_down_plain_{tn}_n1_l8_r1"), Some(16), 16, &dp, [(m as u32).div_ceil(2), 1, 1]);
        let gotd: Vec<f32> = read(&by, m);
        for r in 0..m {
            let diff = (gotd[r] - want[r]).abs();
            let tol = 2e-3 + 2e-4 * want[r].abs();
            assert!(diff <= tol, "moe_down_plain_{tn} row {r}: got {} want {} (diff {diff})", gotd[r], want[r]);
        }

        // 5. MoE SwiGLU gate/up single-token (moe_gu_silu_{tn}_l8) & batched (moe_gu_mm_silu_{tn}_l8)
        let n_ff = 32usize;
        let (raw_gu, ref_gu) = make_quant_matrix(&mut rng, ty, 2 * n_ff, k);
        let es_q = raw_gu.len() as u64;
        let bgu = buf(&vk, raw_gu.len());
        let bact1 = buf(&vk, blob(n_ff as u32) as usize);
        let bact_mm = buf(&vk, ntok * blob(n_ff as u32) as usize);
        write(&bgu, &raw_gu);

        let gp = GuPush {
            wq: bgu.addr,
            wg: bgrids.addr,
            x: bx.addr,
            act: bact1.addr,
            ids: bids.addr,
            es_q,
            k: k as u32,
            n_ff: n_ff as u32,
            blk_row,
            n_used: 1,
            xstride,
            astride: blob(n_ff as u32),
            ..Default::default()
        };
        run3(&vk, &format!("moe_gu_silu_{tn}_l8"), Some(128), 16, &gp, [(n_ff / 32) as u32, 1, 1]);

        let gmp = GuMmPush {
            wq: bgu.addr,
            wg: bgrids.addr,
            x: bx.addr,
            act: bact_mm.addr,
            cnt: bcnt.addr,
            off: boff.addr,
            list: blist.addr,
            tiles: btiles.addr,
            es_q,
            k: k as u32,
            n_ff: n_ff as u32,
            blk_row,
            n_used: 1,
            xstride,
            astride: blob(n_ff as u32),
            ..Default::default()
        };
        run3(&vk, &format!("moe_gu_mm_silu_{tn}_l8"), Some(256), 16, &gmp, [(n_ff / 32) as u32, 1, 1]);

        let act1: Vec<u8> = read(&bact1, blob(n_ff as u32) as usize);
        let act_mm: Vec<u8> = read(&bact_mm, ntok * blob(n_ff as u32) as usize);
        let astride = blob(n_ff as u32) as usize;
        for t in 0..ntok {
            let mut ref_act = vec![0f32; n_ff];
            for r in 0..n_ff {
                let (mut g, mut u) = (0f64, 0f64);
                for j in 0..k {
                    let x = xf32[t * k + j] as f64;
                    g += ref_gu[r * k + j] as f64 * x;
                    u += ref_gu[(n_ff + r) * k + j] as f64 * x;
                }
                let gf = g as f32;
                ref_act[r] = (gf / (1.0 + (-gf).exp())) * u as f32;
            }
            let amax = ref_act.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let want_d = amax / 127.0;
            let blob_row = &act_mm[t * astride..(t + 1) * astride];
            let got_d = f32::from_le_bytes(blob_row[n_ff..n_ff + 4].try_into().unwrap());
            assert!((got_d - want_d).abs() <= 1e-4 + 2e-3 * want_d, "{tn} moe_gu_mm t={t} scale: got {got_d} want {want_d}");
            for r in 0..n_ff {
                let got_v = (blob_row[r] as i8) as f32 * got_d;
                let tol = 1.5 * want_d + 2e-3;
                assert!((got_v - ref_act[r]).abs() <= tol, "{tn} moe_gu_mm t={t} r={r}: got {got_v} want {}", ref_act[r]);
                if t == 0 {
                    let got1_d = f32::from_le_bytes(act1[n_ff..n_ff + 4].try_into().unwrap());
                    let got1_v = (act1[r] as i8) as f32 * got1_d;
                    assert!((got1_v - ref_act[r]).abs() <= tol, "{tn} moe_gu_q r={r}: got {got1_v} want {}", ref_act[r]);
                }
            }
        }
        eprintln!("PASS {tn}: mvq_n1, mvq_n8, mm_dense, moe_down_plain, moe_gu_silu, moe_gu_mm_silu");
    }
}
