//! GPU tests of the expert-routing kernels at qwen4exp sizes (512 experts, 10 used) against CPU references.
//! They need a Vulkan device; run inside the project's nix-shell.

use std::sync::Arc;

use crate::engine::{RoutePush, TopkPush};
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

fn run<P: Copy>(vk: &Arc<VkContext>, name: &str, wg: u32, sg: u32, p: &P, gx: u32) {
    let pipe = vk.pipeline(name, find_shader(name).unwrap(), 192, &[wg], sg);
    let mut push = [0u8; 192];
    let src = as_bytes(p);
    push[..src.len()].copy_from_slice(src);
    let cb = vk.begin(true);
    vk.dispatch_bytes(cb, &pipe, &push, gx, 1, 1);
    vk.end(cb);
    vk.submit_wait(cb);
    vk.free_cmd(cb);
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
