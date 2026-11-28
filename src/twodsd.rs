//! 2DSD FinalizedTreeExecutor: Stage 1 / Stage 2a / Stage 2b speculative decoding for looped Inkling 2.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::die;
use crate::engine::Engine;
use crate::model::Model;
use crate::sampler::SamplerParams;
use crate::twodsd_drafter::{TwodsdDraftReq, TwodsdDrafter};
use crate::twodsd_runner::{TwodsdNodeReg, TwodsdRunner};
use crate::util::{Mt19937_64, now_s};

#[derive(Clone, Debug)]
pub struct TwodsdOptions {
    /// "stage1", "stage2a", "stage2b"
    pub stage: String,
    /// Block width including anchor (1 = depth-only, no drafter).
    pub k: usize,
    /// Stage 1 review depth in [1..R].
    pub d1: i32,
    /// Stage 2 review depth in (d1..R).
    pub d2: i32,
    /// 0 = off; >0 cuts draft block before first slot with conf < threshold.
    pub draft_confidence: f32,
    /// Keep d1-rejected suffix as frozen candidate (false only for greedy stage1).
    pub frozen_suffix: bool,
    /// <0 = "argmax" gate; [0, 1) = probability decrease threshold.
    pub stage2_gate_tau: f32,
}

impl Default for TwodsdOptions {
    fn default() -> Self {
        Self {
            stage: "stage2b".to_string(),
            k: 8,
            d1: 1,
            d2: 2,
            draft_confidence: 0.0,
            frozen_suffix: true,
            stage2_gate_tau: -1.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
#[allow(non_snake_case)]
pub struct TwodsdStats {
    pub calls: i32,
    pub cells: i32,
    pub max_live_nodes: i32,
    /// Total output tokens (including initial token after prefill).
    pub generated: i32,
    pub committed_decode_tokens: i32,
    pub accepted_candidates: i32,
    pub bonus_tokens: i32,
    pub stage1_blocks: i32,
    pub stage1_progress_tokens: i32,
    pub stage2_reviews: i32,
    pub stage2_disagreements: i32,
    pub frozen_created: i32,
    pub frozen_tokens: i32,
    pub promotions: i32,
    pub promotion_reused_tokens: i32,
    pub promoted_heads_committed: i32,
    pub previously_frozen_tokens_committed: i32,
    pub forks: i32,
    pub pruned_nodes: i32,
    pub drafter_batches: i32,
    pub drafter_calls: i32,
    pub draft_slots: i32,
    pub draft_slots_cut: i32,
    pub commit_main: i32,
    pub commit_frozen: i32,
    pub commit_fork: i32,
    pub commit_bonus: i32,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub S_count: f64,
    pub stage1_mean_progress: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TwodsdResult {
    pub output_ids: Vec<i32>,
    pub stats: TwodsdStats,
}

/// Compute readout depths required by a 2DSD schedule for target loop count R.
pub fn twodsd_readout_depths(opts: &TwodsdOptions, r: i32) -> Vec<i32> {
    if opts.stage != "stage1" && opts.stage != "stage2a" && opts.stage != "stage2b" {
        die!("2dsd: unknown stage '{}' (expected stage1, stage2a, or stage2b)", opts.stage);
    }
    if opts.k < 1 || opts.k > 16 {
        die!("2dsd: k={} must be in [1, 16]", opts.k);
    }
    if opts.d1 < 1 || opts.d1 > r {
        die!("2dsd: d1={} must be in [1, {}]", opts.d1, r);
    }
    if opts.stage != "stage1" && !(opts.d1 < opts.d2 && opts.d2 < r) {
        die!(
            "2dsd: stage '{}' requires d1 < d2 < R ({} < {} < {})",
            opts.stage,
            opts.d1,
            opts.d2,
            r
        );
    }
    let mut depths = vec![opts.d1, r];
    if opts.stage != "stage1" {
        depths.push(opts.d2);
    }
    depths.sort_unstable();
    depths.dedup();
    depths
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Role {
    Main = 0,
    Frozen = 1,
    Fork = 2,
}

#[derive(Clone, Debug)]
struct Node {
    node_id: i32,
    parent_id: i32,
    token: i32,
    position: i32,
    depth: i32,
    children: BTreeMap<i32, i32>,
    registered: bool,
    role: Role,
    #[allow(dead_code)]
    origin: String,
    growing: bool,
    ever_frozen: bool,
    promoted: bool,
    proposal_depth: i32,
    readouts: BTreeMap<i32, i32>,
    frozen_suffix: Vec<i32>,
    // Sampling only:
    dists: BTreeMap<i32, Vec<f32>>,
    proposal_dist: Vec<f32>,
}

struct DraftEvent {
    head_id: i32,
    parent_position: i32,
    depth: i32,
    #[allow(dead_code)]
    cause: String,
}

pub struct TwodsdExecutor {
    opts: TwodsdOptions,
    sp: SamplerParams,
    n_vocab: usize,
    has_drafter: bool,
    sampling: bool,
    rng: Mt19937_64,

    nodes: HashMap<i32, Node>,
    next_id: i32,
    cursor_id: i32,
    /// head_id -> [head_id, s1, s2, ...]
    blocks: BTreeMap<i32, Vec<i32>>,
    events: Vec<DraftEvent>,

    r: i32,
    prefix_length: i32,
    max_new_limit: usize,
    output_limit: i32,
    eos: HashSet<i32>,
    output: Vec<i32>,
    stats: TwodsdStats,
}

impl TwodsdExecutor {
    pub fn new(opts: TwodsdOptions, sp: SamplerParams, n_vocab: usize, has_drafter: bool) -> Self {
        let sampling = sp.temp > 0.0;
        if opts.k > 1 && !has_drafter {
            die!("2dsd: k={} > 1 requires a drafter", opts.k);
        }
        if !opts.frozen_suffix && (opts.stage != "stage1" || sampling) {
            die!("2dsd: --2dsd-no-frozen is only valid for greedy stage1");
        }
        if opts.draft_confidence < 0.0 || opts.draft_confidence > 1.0 {
            die!("2dsd: draft_confidence={:.3} must be in [0, 1]", opts.draft_confidence);
        }
        let rng = Mt19937_64::from_seed_or_entropy(sp.seed);
        Self {
            opts,
            sp,
            n_vocab,
            has_drafter,
            sampling,
            rng,
            nodes: HashMap::new(),
            next_id: 0,
            cursor_id: -1,
            blocks: BTreeMap::new(),
            events: Vec::new(),
            r: 0,
            prefix_length: 0,
            max_new_limit: 0,
            output_limit: 0,
            eos: HashSet::new(),
            output: Vec::new(),
            stats: TwodsdStats::default(),
        }
    }

    /// Checks that depend on the runner / drafter instances (constructor-time in the C++ original).
    fn validate(&self, runner: &TwodsdRunner, drafter: Option<&TwodsdDrafter>) {
        let req_depths = twodsd_readout_depths(&self.opts, runner.r);
        if req_depths != runner.readout_depths {
            die!("2dsd: runner readout depths do not match schedule");
        }
        if self.opts.k > 1 && drafter.is_none() {
            die!("2dsd: k={} > 1 requires a drafter", self.opts.k);
        }
        if let Some(d) = drafter {
            if self.opts.k > d.block_size {
                die!("2dsd: k={} exceeds drafter block_size={}", self.opts.k, d.block_size);
            }
            if self.opts.draft_confidence > 0.0 && !d.has_confidence {
                die!("2dsd: draft_confidence requires a drafter with a confidence head");
            }
        }
    }

    fn node(&self, id: i32) -> &Node {
        self.nodes.get(&id).expect("2dsd: missing node")
    }

    fn node_mut(&mut self, id: i32) -> &mut Node {
        self.nodes.get_mut(&id).expect("2dsd: missing node")
    }

    fn reset_candidates(&mut self) {
        self.nodes.clear();
        self.next_id = 0;
        self.cursor_id = -1;
        self.blocks.clear();
        self.events.clear();
    }

    fn make_child(&mut self, parent_id: i32, token: i32, role: Role, origin: &str, proposal_depth: i32) -> i32 {
        if parent_id >= 0
            && let Some(&c) = self.node(parent_id).children.get(&token) {
                return c;
            }
        let id = self.next_id;
        self.next_id += 1;
        let position = if parent_id < 0 { self.prefix_length } else { self.node(parent_id).position + 1 };
        self.nodes.insert(
            id,
            Node {
                node_id: id,
                parent_id,
                token,
                position,
                depth: 0,
                children: BTreeMap::new(),
                registered: false,
                role,
                origin: origin.to_string(),
                growing: true,
                ever_frozen: false,
                promoted: false,
                proposal_depth,
                readouts: BTreeMap::new(),
                frozen_suffix: Vec::new(),
                dists: BTreeMap::new(),
                proposal_dist: Vec::new(),
            },
        );
        if parent_id >= 0 {
            self.node_mut(parent_id).children.insert(token, id);
        }
        id
    }

    fn collect_descendants(&self, root_id: i32, out: &mut HashSet<i32>) {
        let mut st = vec![root_id];
        while let Some(cur) = st.pop() {
            if !out.insert(cur) {
                continue;
            }
            if let Some(n) = self.nodes.get(&cur) {
                st.extend(n.children.values().copied());
            }
        }
    }

    fn path_ids(&self, nid: i32) -> Vec<i32> {
        let mut res = Vec::new();
        let mut cur = nid;
        while cur >= 0 {
            res.push(cur);
            match self.nodes.get(&cur) {
                Some(n) => cur = n.parent_id,
                None => break,
            }
        }
        res.reverse();
        res
    }

    fn drop_nodes(&mut self, runner: &mut TwodsdRunner, removed: &HashSet<i32>) {
        if removed.is_empty() {
            return;
        }
        let reg: Vec<i32> = removed
            .iter()
            .copied()
            .filter(|id| self.nodes.get(id).is_some_and(|n| n.registered))
            .collect();
        if !reg.is_empty() {
            runner.release(&reg);
        }
        for id in removed {
            let Some(n) = self.nodes.get(id) else { continue };
            let (pid, tok) = (n.parent_id, n.token);
            if pid >= 0
                && let Some(p) = self.nodes.get_mut(&pid) {
                    p.children.remove(&tok);
                }
        }
        for id in removed {
            self.nodes.remove(id);
        }
        self.stats.pruned_nodes += removed.len() as i32;
    }

    fn register_pending(&mut self, runner: &mut TwodsdRunner) {
        let mut pending: Vec<(i32, i32)> =
            self.nodes.values().filter(|n| !n.registered).map(|n| (n.position, n.node_id)).collect();
        pending.sort_unstable();
        if !pending.is_empty() {
            let mut regs = Vec::with_capacity(pending.len());
            for &(_, id) in &pending {
                let n = self.node_mut(id);
                regs.push(TwodsdNodeReg { node_id: n.node_id, parent_id: n.parent_id, token: n.token });
                n.registered = true;
            }
            runner.register_many(&regs);
        }
        self.stats.max_live_nodes = self.stats.max_live_nodes.max(self.nodes.len() as i32);
    }

    fn queue_event(&mut self, parent_id: i32, head_id: i32, depth: i32, cause: &str) {
        if self.node(head_id).position >= self.output_limit {
            return;
        }
        let parent_position = self.node(parent_id).position;
        self.events.push(DraftEvent { head_id, parent_position, depth, cause: cause.to_string() });
    }

    fn new_anchor_greedy(&mut self, parent_id: i32, depth: i32, cause: &str, role: Role) -> i32 {
        let parent = self.node(parent_id);
        let token = parent.readouts[&depth];
        if parent.children.contains_key(&token) {
            die!("2dsd: new anchor duplicates existing proposal");
        }
        let head_id = self.make_child(parent_id, token, role, cause, depth);
        self.queue_event(parent_id, head_id, depth, cause);
        head_id
    }

    fn freeze_suffix(&mut self, suffix: &[i32]) {
        if suffix.is_empty() {
            return;
        }
        {
            let head = self.node_mut(suffix[0]);
            head.role = Role::Frozen;
            head.frozen_suffix = suffix.to_vec();
        }
        for &id in suffix {
            let n = self.node_mut(id);
            n.growing = false;
            n.ever_frozen = true;
        }
        self.stats.frozen_created += 1;
        self.stats.frozen_tokens += suffix.len() as i32;
    }

    fn scan_greedy(
        &mut self,
        runner: &mut TwodsdRunner,
        head_id: i32,
        suffix: &[i32],
        depth: i32,
        cause: &str,
    ) -> i32 {
        let mut parent_id = head_id;
        let mut passed = 0;
        self.node_mut(head_id).growing = true;
        for (idx, &cid) in suffix.iter().enumerate() {
            let child = self.node(cid);
            if child.parent_id != parent_id || child.depth < depth {
                die!("2dsd: block suffix lost ancestry or review readout");
            }
            let child_tok = child.token;
            if self.node(parent_id).readouts[&depth] != child_tok {
                if self.opts.frozen_suffix {
                    self.freeze_suffix(&suffix[idx..]);
                } else {
                    let mut rem = HashSet::new();
                    self.collect_descendants(cid, &mut rem);
                    self.drop_nodes(runner, &rem);
                }
                self.new_anchor_greedy(parent_id, depth, &format!("{cause}_reject"), Role::Main);
                return passed;
            }
            let child = self.node_mut(cid);
            child.growing = true;
            child.proposal_depth = depth;
            child.origin = format!("{cause}_accepted");
            parent_id = cid;
            passed += 1;
        }
        if self.node(parent_id).position + 1 < self.output_limit {
            self.new_anchor_greedy(parent_id, depth, &format!("{cause}_frontier"), Role::Main);
        }
        passed
    }

    /// Pops blocks whose head reached d1; returns full id chains of growing ones (sampled path).
    fn take_d1_blocks(&mut self) -> Vec<Vec<i32>> {
        let keys: Vec<i32> = self.blocks.keys().copied().collect();
        let mut chains = Vec::new();
        for head_id in keys {
            let Some(head) = self.nodes.get(&head_id) else {
                self.blocks.remove(&head_id);
                continue;
            };
            if head.depth < self.opts.d1 {
                continue;
            }
            let (growing, depth) = (head.growing, head.depth);
            let ids = self.blocks.remove(&head_id).unwrap_or_default();
            if !growing {
                continue;
            }
            if depth != self.opts.d1 {
                die!("2dsd: growing block missed d1 review");
            }
            chains.push(ids);
        }
        chains
    }

    fn stage1_greedy(&mut self, runner: &mut TwodsdRunner) {
        if self.opts.d1 == self.r {
            return;
        }
        let keys: Vec<i32> = self.blocks.keys().copied().collect();
        for head_id in keys {
            let Some(head) = self.nodes.get(&head_id) else {
                self.blocks.remove(&head_id);
                continue;
            };
            if head.depth < self.opts.d1 {
                continue;
            }
            let (growing, depth) = (head.growing, head.depth);
            let ids = self.blocks.remove(&head_id).unwrap_or_default();
            if !growing {
                continue;
            }
            if depth != self.opts.d1 {
                die!("2dsd: growing block missed d1 review");
            }
            let passed = self.scan_greedy(runner, head_id, &ids[1..], self.opts.d1, "d1");
            self.stats.stage1_blocks += 1;
            self.stats.stage1_progress_tokens += 1 + passed;
        }
    }

    fn main_and_frozen(&self, parent: &Node) -> (i32, i32) {
        let (mut main_id, mut frozen_id) = (-1, -1);
        for &cid in parent.children.values() {
            match self.node(cid).role {
                Role::Main => main_id = cid,
                Role::Frozen => frozen_id = cid,
                Role::Fork => {}
            }
        }
        (main_id, frozen_id)
    }

    fn stage2_greedy(&mut self, runner: &mut TwodsdRunner, advanced: &[i32]) {
        if self.opts.stage == "stage1" {
            return;
        }
        let d2 = self.opts.d2;
        let mut handled: HashSet<i32> = HashSet::new();
        for &pid in advanced {
            let Some(parent) = self.nodes.get(&pid) else { continue };
            if parent.depth != d2 || !parent.growing || handled.contains(&pid) {
                continue;
            }
            let (main_id, frozen_id) = self.main_and_frozen(parent);
            if main_id < 0 {
                continue;
            }
            let predicted = parent.readouts[&d2];
            let parent_position = parent.position;
            let has_pred_child = parent.children.contains_key(&predicted);
            self.stats.stage2_reviews += 1;
            if predicted == self.node(main_id).token {
                continue;
            }
            self.stats.stage2_disagreements += 1;
            if frozen_id >= 0 && predicted == self.node(frozen_id).token {
                let ids = self.node(frozen_id).frozen_suffix.clone();
                if ids.is_empty() || ids[0] != frozen_id {
                    die!("2dsd: promotion has no frozen block suffix");
                }
                for &id in &ids {
                    if self.node(id).depth != d2 {
                        die!("2dsd: promotion suffix not at d2");
                    }
                    handled.insert(id);
                }
                let frozen = self.node_mut(frozen_id);
                frozen.promoted = true;
                frozen.frozen_suffix.clear();
                self.stats.promotions += 1;
                let passed = self.scan_greedy(runner, frozen_id, &ids[1..], d2, "promotion");
                self.stats.promotion_reused_tokens += 1 + passed;
            } else if self.opts.stage == "stage2b" && parent_position + 1 < self.output_limit {
                if has_pred_child {
                    die!("2dsd: d2 fork duplicates existing proposal");
                }
                self.new_anchor_greedy(pid, d2, "d2_fork", Role::Fork);
                self.stats.forks += 1;
            }
        }
    }

    /// Shared bookkeeping after choosing a child at the cursor. Returns true if generation must stop.
    fn accept_step<F: FnMut(i32) -> bool>(
        &mut self,
        cur_id: i32,
        chosen_id: i32,
        source: i32,
        accepted: &mut Vec<i32>,
        removed: &mut HashSet<i32>,
        on_token: &mut F,
    ) -> bool {
        let siblings: Vec<i32> =
            self.node(cur_id).children.values().copied().filter(|&s| s != chosen_id).collect();
        for sid in siblings {
            self.collect_descendants(sid, removed);
        }
        accepted.push(cur_id);
        self.cursor_id = chosen_id;
        let chosen_tok = self.node(chosen_id).token;
        self.output.push(chosen_tok);
        self.stats.committed_decode_tokens += 1;
        match source {
            0 => self.stats.commit_main += 1,
            1 => self.stats.commit_frozen += 1,
            2 => self.stats.commit_fork += 1,
            _ => self.stats.commit_bonus += 1,
        }
        let cont = on_token(chosen_tok);
        if !cont || self.eos.contains(&chosen_tok) || self.output.len() >= self.max_new_limit {
            return true;
        }
        if source == 3 {
            let r = self.r;
            self.queue_event(cur_id, chosen_id, r, "bonus");
        }
        false
    }

    /// Stats for a chosen existing candidate; returns its commit source.
    fn chosen_source(&mut self, chosen_id: i32) -> i32 {
        let chosen = self.node(chosen_id);
        let mut source = chosen.role as i32;
        if chosen.role == Role::Main && chosen.ever_frozen && chosen.proposal_depth == 0 {
            source = Role::Frozen as i32;
        }
        let (promoted, ever_frozen) = (chosen.promoted, chosen.ever_frozen);
        self.stats.accepted_candidates += 1;
        if promoted {
            self.stats.promoted_heads_committed += 1;
        }
        if ever_frozen {
            self.stats.previously_frozen_tokens_committed += 1;
        }
        source
    }

    fn finish_verify(
        &mut self,
        e: &mut Engine,
        runner: &mut TwodsdRunner,
        drafter: Option<&mut TwodsdDrafter>,
        accepted: &[i32],
        removed: &HashSet<i32>,
    ) {
        if accepted.is_empty() {
            return;
        }
        self.drop_nodes(runner, removed);
        runner.commit(e, accepted, drafter);
        self.prefix_length = runner.prefix_length as i32;
        let cursor = self.cursor_id;
        self.node_mut(cursor).parent_id = -1;
        for id in accepted {
            self.nodes.remove(id);
        }
        let nodes = &self.nodes;
        self.blocks.retain(|k, _| nodes.contains_key(k));
    }

    fn verify_greedy<F: FnMut(i32) -> bool>(
        &mut self,
        e: &mut Engine,
        runner: &mut TwodsdRunner,
        drafter: Option<&mut TwodsdDrafter>,
        on_token: &mut F,
    ) -> bool {
        let mut accepted = Vec::new();
        let mut removed = HashSet::new();
        let mut stopped = false;
        let r = self.r;

        while self.node(self.cursor_id).depth == r {
            let cur_id = self.cursor_id;
            let current = self.node(cur_id);
            let token = current.readouts[&r];
            let (chosen_id, source) = match current.children.get(&token).copied() {
                None => {
                    let id = self.make_child(cur_id, token, Role::Main, "bonus", r);
                    self.stats.bonus_tokens += 1;
                    (id, 3)
                }
                Some(id) => (id, self.chosen_source(id)),
            };
            if self.accept_step(cur_id, chosen_id, source, &mut accepted, &mut removed, on_token) {
                stopped = true;
                break;
            }
        }

        self.finish_verify(e, runner, drafter, &accepted, &removed);
        stopped
    }

    // ---- Sampling (exact recursive rejection sampling) -----------------------------------------

    /// `std::uniform_real_distribution<double>(0, 1)` over `std::mt19937_64` (libstdc++ generate_canonical).
    fn next_uniform(&mut self) -> f64 {
        let r = self.rng.next_u64() as f64 / 18446744073709551616.0;
        if r >= 1.0 { 1.0 - f64::EPSILON / 2.0 } else { r }
    }

    fn build_dist(&self, logits: &[f32], dist: &mut Vec<f32>) {
        let n_vocab = self.n_vocab;
        let k = if self.sp.top_k > 0 { (self.sp.top_k as usize).min(n_vocab) } else { n_vocab };
        let mut cand: Vec<(f32, usize)> = logits[..n_vocab].iter().copied().zip(0..).collect();
        let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0);
        if k < n_vocab {
            cand.select_nth_unstable_by(k - 1, cmp);
            cand.truncate(k);
        }
        cand.sort_unstable_by(cmp);
        let mx = cand[0].0;
        let mut sum = 0.0f64;
        for c in cand.iter_mut() {
            c.0 = ((c.0 - mx) / self.sp.temp).exp();
            sum += c.0 as f64;
        }
        for c in cand.iter_mut() {
            c.0 = (c.0 as f64 / sum) as f32;
        }

        let mut keep = cand.len();
        if self.sp.min_p > 0.0 {
            let floor = self.sp.min_p * cand[0].0;
            if let Some(i) = (1..cand.len()).find(|&i| cand[i].0 < floor) {
                keep = i;
            }
        }
        if self.sp.top_p < 1.0 {
            let mut cum = 0.0f64;
            for (i, c) in cand.iter().enumerate().take(keep) {
                cum += c.0 as f64;
                if cum >= self.sp.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
        }
        cand.truncate(keep);
        let tot: f64 = cand.iter().map(|c| c.0 as f64).sum();
        let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };

        dist.clear();
        dist.resize(n_vocab, 0.0);
        for c in &cand {
            dist[c.1] = (c.0 as f64 * inv) as f32;
        }
    }

    fn draw_from(&mut self, weights: &[f32]) -> i32 {
        let tot: f64 = weights.iter().map(|&w| w as f64).sum();
        if tot <= 0.0 {
            return 0;
        }
        let mut r = self.next_uniform() * tot;
        let mut last_nz = 0;
        for (i, &w) in weights[..self.n_vocab].iter().enumerate() {
            if w > 0.0 {
                last_nz = i as i32;
                r -= w as f64;
                if r <= 0.0 {
                    return i as i32;
                }
            }
        }
        last_nz
    }

    fn draw_excluding(&mut self, dist: &[f32], excl: i32) -> i32 {
        let n = self.n_vocab;
        let tot: f64 = (0..n).filter(|&i| i as i32 != excl).map(|i| dist[i] as f64).sum();
        if tot <= 0.0 {
            return -1;
        }
        let mut r = self.next_uniform() * tot;
        let mut last_nz = -1;
        for (i, &p) in dist.iter().enumerate().take(n) {
            if i as i32 != excl && p > 0.0 {
                last_nz = i as i32;
                r -= p as f64;
                if r <= 0.0 {
                    return i as i32;
                }
            }
        }
        last_nz
    }

    fn proposal_of<'a>(&'a self, child: &'a Node) -> Option<&'a [f32]> {
        if !child.proposal_dist.is_empty() {
            return Some(&child.proposal_dist);
        }
        if child.proposal_depth == 0 {
            return None;
        }
        Some(&self.node(child.parent_id).dists[&child.proposal_depth])
    }

    fn review_sampled(&mut self, chains: &[Vec<i32>], depth: i32, cause: &str) -> Vec<i32> {
        let mut out_passed = Vec::with_capacity(chains.len());
        for chain in chains {
            let head_id = chain[0];
            self.node_mut(head_id).growing = true;
            let mut parent_id = head_id;
            let mut passed = 0;
            let mut rejected = false;
            for idx in 1..chain.len() {
                let cid = chain[idx];
                let child = self.node(cid);
                if child.parent_id != parent_id || child.depth < depth {
                    die!("2dsd: block suffix lost ancestry or review readout");
                }
                let child_tok = child.token;
                let prob = self.node(parent_id).dists[&depth][child_tok as usize];
                if prob < 1.0 - 1e-7 && self.next_uniform() >= prob as f64 {
                    self.freeze_suffix(&chain[idx..]);
                    let dist = std::mem::take(self.node_mut(parent_id).dists.get_mut(&depth).unwrap());
                    let tok = self.draw_excluding(&dist, child_tok);
                    *self.node_mut(parent_id).dists.get_mut(&depth).unwrap() = dist;
                    if tok >= 0 && !self.node(parent_id).children.contains_key(&tok) {
                        let origin = format!("{cause}_reject");
                        let new_head = self.make_child(parent_id, tok, Role::Main, &origin, depth);
                        self.queue_event(parent_id, new_head, depth, &origin);
                    }
                    rejected = true;
                    break;
                }
                let child = self.node_mut(cid);
                child.growing = true;
                child.proposal_depth = depth;
                child.origin = format!("{cause}_accepted");
                parent_id = cid;
                passed += 1;
            }
            if !rejected && self.node(parent_id).position + 1 < self.output_limit {
                let dist = std::mem::take(self.node_mut(parent_id).dists.get_mut(&depth).unwrap());
                let tok = self.draw_from(&dist);
                *self.node_mut(parent_id).dists.get_mut(&depth).unwrap() = dist;
                if !self.node(parent_id).children.contains_key(&tok) {
                    let origin = format!("{cause}_frontier");
                    let new_head = self.make_child(parent_id, tok, Role::Main, &origin, depth);
                    self.queue_event(parent_id, new_head, depth, &origin);
                }
            }
            out_passed.push(passed);
        }
        out_passed
    }

    fn stage1_sampled(&mut self) {
        if self.opts.d1 == self.r {
            return;
        }
        let chains = self.take_d1_blocks();
        if chains.is_empty() {
            return;
        }
        for p in self.review_sampled(&chains, self.opts.d1, "d1") {
            self.stats.stage1_blocks += 1;
            self.stats.stage1_progress_tokens += 1 + p;
        }
    }

    fn stage2_sampled(&mut self, advanced: &[i32]) {
        if self.opts.stage == "stage1" {
            return;
        }
        let (d1, d2) = (self.opts.d1, self.opts.d2);
        let mut evs: Vec<(i32, i32, i32)> = Vec::new();
        for &pid in advanced {
            let Some(parent) = self.nodes.get(&pid) else { continue };
            if parent.depth != d2 || !parent.growing {
                continue;
            }
            let (main_id, frozen_id) = self.main_and_frozen(parent);
            if main_id >= 0 {
                evs.push((pid, main_id, frozen_id));
            }
        }
        if evs.is_empty() {
            return;
        }
        self.stats.stage2_reviews += evs.len() as i32;

        let mut promo_frozen: Vec<i32> = Vec::new();
        let mut forks: Vec<(i32, i32, i32)> = Vec::new();
        for &(pid, main_id, frozen_id) in &evs {
            let parent = self.node(pid);
            let m_tok = self.node(main_id).token;
            let f_tok = if frozen_id >= 0 { self.node(frozen_id).token } else { -1 };
            let (promote, do_fork);
            if self.opts.stage2_gate_tau < 0.0 {
                let mode = parent.readouts[&d2];
                promote = frozen_id >= 0 && mode == f_tok;
                do_fork = !promote && mode != m_tok;
            } else {
                let deep = parent.dists[&d2][m_tok as usize];
                let shallow = parent.dists[&d1][m_tok as usize];
                let tau = self.opts.stage2_gate_tau;
                let gate = if tau == 0.0 { deep < shallow } else { deep <= (1.0 - tau) * shallow };
                let f_deep = if frozen_id >= 0 { parent.dists[&d2][f_tok as usize] } else { -1.0 };
                promote = frozen_id >= 0 && f_deep > deep && (tau == 0.0 || gate);
                do_fork = !promote && gate;
            }
            let parent_position = parent.position;
            if promote {
                promo_frozen.push(frozen_id);
            } else if do_fork {
                self.stats.stage2_disagreements += 1;
                if self.opts.stage == "stage2b" && parent_position + 1 < self.output_limit {
                    forks.push((pid, main_id, frozen_id));
                }
            }
        }
        self.stats.stage2_disagreements += promo_frozen.len() as i32;

        if !promo_frozen.is_empty() {
            let mut chains = Vec::with_capacity(promo_frozen.len());
            for &fid in &promo_frozen {
                let ids = self.node(fid).frozen_suffix.clone();
                if ids.is_empty() || ids[0] != fid {
                    die!("2dsd: promotion has no frozen suffix");
                }
                for &id in &ids {
                    if self.node(id).depth != d2 {
                        die!("2dsd: promotion suffix not at d2");
                    }
                }
                let frozen = self.node_mut(fid);
                frozen.promoted = true;
                frozen.frozen_suffix.clear();
                self.stats.promotions += 1;
                chains.push(ids);
            }
            for p in self.review_sampled(&chains, d2, "promotion") {
                self.stats.promotion_reused_tokens += 1 + p;
            }
        }

        let n_vocab = self.n_vocab;
        for (pid, main_id, frozen_id) in forks {
            let parent = self.node(pid);
            let p_d2 = &parent.dists[&d2];
            let p_d1 = &parent.dists[&d1];
            let mut residual = vec![0.0f32; n_vocab];
            let mut tot = 0.0f64;
            for i in 0..n_vocab {
                let r = (p_d2[i] - p_d1[i]).max(0.0);
                residual[i] = r;
                tot += r as f64;
            }
            let m_tok = self.node(main_id).token as usize;
            tot -= residual[m_tok] as f64;
            residual[m_tok] = 0.0;
            if frozen_id >= 0 {
                let f_tok = self.node(frozen_id).token as usize;
                tot -= residual[f_tok] as f64;
                residual[f_tok] = 0.0;
            }
            if tot <= 1e-12 {
                continue;
            }
            let inv = (1.0 / tot) as f32;
            for v in residual.iter_mut() {
                *v *= inv;
            }
            let tok = self.draw_from(&residual);
            if self.node(pid).children.contains_key(&tok) {
                continue;
            }
            let head_id = self.make_child(pid, tok, Role::Fork, "d2_fork", d2);
            self.node_mut(head_id).proposal_dist = residual;
            self.queue_event(pid, head_id, d2, "d2_fork");
            self.stats.forks += 1;
        }
    }

    fn verify_sampled<F: FnMut(i32) -> bool>(
        &mut self,
        e: &mut Engine,
        runner: &mut TwodsdRunner,
        drafter: Option<&mut TwodsdDrafter>,
        on_token: &mut F,
    ) -> bool {
        let mut accepted = Vec::new();
        let mut removed = HashSet::new();
        let mut stopped = false;
        let r = self.r;
        let n_vocab = self.n_vocab;

        while self.node(self.cursor_id).depth == r {
            let cur_id = self.cursor_id;
            let mut target = self.node(cur_id).dists[&r].clone();

            let mut cands: Vec<i32> = self.node(cur_id).children.values().copied().collect();
            // Stable sort keeps token order within equal roles (std::sort ties are unspecified).
            cands.sort_by_key(|id| self.node(*id).role);

            let mut chosen_id = -1;
            for cid in cands {
                let child_tok = self.node(cid).token as usize;
                let has_prop = self.proposal_of(self.node(cid)).is_some();
                let ratio = match self.proposal_of(self.node(cid)) {
                    None => target[child_tok] as f64,
                    Some(prop) => {
                        let t = target[child_tok] as f64;
                        let g = prop[child_tok] as f64;
                        if g <= 0.0 {
                            die!("2dsd: candidate has zero mass in its proposal");
                        }
                        t / g
                    }
                };
                if self.next_uniform() < ratio {
                    chosen_id = cid;
                    break;
                }
                let mut sum = 0.0f64;
                if !has_prop {
                    target[child_tok] = 0.0;
                    sum = target.iter().map(|&v| v as f64).sum();
                } else {
                    let prop = self.proposal_of(self.node(cid)).unwrap();
                    for i in 0..n_vocab {
                        target[i] = (target[i] - prop[i]).max(0.0);
                        sum += target[i] as f64;
                    }
                }
                if sum > 1e-12 {
                    let inv = (1.0 / sum) as f32;
                    for v in target.iter_mut() {
                        *v *= inv;
                    }
                } else {
                    target.clone_from(&self.node(cur_id).dists[&r]);
                }
            }

            let source;
            if chosen_id < 0 {
                let tok = self.draw_from(&target);
                chosen_id = self.make_child(cur_id, tok, Role::Main, "bonus", r);
                source = 3;
                self.stats.bonus_tokens += 1;
            } else {
                source = self.chosen_source(chosen_id);
            }

            if self.accept_step(cur_id, chosen_id, source, &mut accepted, &mut removed, on_token) {
                stopped = true;
                break;
            }
        }

        self.finish_verify(e, runner, drafter, &accepted, &removed);
        stopped
    }

    fn draft_events(
        &mut self,
        m: &Model,
        e: &mut Engine,
        runner: &mut TwodsdRunner,
        drafter: Option<&mut TwodsdDrafter>,
    ) {
        let evs = std::mem::take(&mut self.events);

        let mut seen: HashSet<i32> = HashSet::new();
        let mut plan_heads: Vec<i32> = Vec::new();
        let mut reqs: Vec<TwodsdDraftReq> = Vec::new();
        let mut spans: Vec<(i32, Vec<i32>)> = Vec::new();

        let mut remaining_cap = (TwodsdRunner::MAX_NODES as i32 - self.nodes.len() as i32 - 2).max(0);

        for ev in &evs {
            let Some(head) = self.nodes.get(&ev.head_id) else { continue };
            if !head.growing {
                continue;
            }
            if !seen.insert(ev.head_id) || !head.children.is_empty() {
                die!("2dsd: anchor scheduled to draft twice");
            }
            let (head_pos, head_tok) = (head.position, head.token);
            let mut width = (self.opts.k as i32).min(self.output_limit - head_pos);
            self.blocks.insert(ev.head_id, vec![ev.head_id]);
            if width <= 1 || drafter.is_none() {
                continue;
            }
            width = width.min(remaining_cap + 1);
            if width <= 1 {
                continue;
            }
            remaining_cap -= width - 1;

            let mut path = self.path_ids(ev.head_id);
            if self.prefix_length + path.len() as i32 != head_pos + 1 || ev.parent_position + 1 != head_pos {
                die!("2dsd: draft anchor and conditioning parent positions differ");
            }
            path.pop(); // span is [cursor .. parent]

            let at_r = ev.depth == self.r;
            reqs.push(TwodsdDraftReq {
                head: head_tok,
                k: width as usize,
                span_off: 0,
                span_len: if at_r { 0 } else { path.len() },
            });
            spans.push((ev.depth, if at_r { Vec::new() } else { path }));
            plan_heads.push(ev.head_id);
        }

        if !reqs.is_empty() {
            let d = drafter.expect("2dsd: drafter required");
            let span_offs = runner.gather_span_features(e, &spans, d.span_feat_addr());
            for (req, &off) in reqs.iter_mut().zip(&span_offs) {
                req.span_off = off;
            }

            let outs = d.draft_many(m, e, runner.prefix_length, &reqs, self.opts.draft_confidence);

            for (&head_id, out) in plan_heads.iter().zip(&outs) {
                let toks = &out.tokens;
                let conf = &out.confidence;
                let mut keep = toks.len();
                if self.opts.draft_confidence > 0.0 {
                    if let Some(s) = conf.iter().position(|&c| c < self.opts.draft_confidence) {
                        keep = s;
                    }
                    self.stats.draft_slots_cut += (toks.len() - keep) as i32;
                }
                let mut parent_id = head_id;
                for &t in &toks[..keep] {
                    parent_id = self.make_child(parent_id, t, Role::Main, "raw_draft", 0);
                    self.blocks.entry(head_id).or_default().push(parent_id);
                }
                self.stats.draft_slots += keep as i32;
            }
            self.stats.drafter_batches += 1;
            self.stats.drafter_calls += reqs.len() as i32;
        }

        self.register_pending(runner);
    }

    /// Run prefill + 2DSD decode for up to max_new tokens, invoking on_token(tok) for each committed token.
    /// Stops early if tok is in eos_ids or on_token returns false.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<F: FnMut(i32) -> bool>(
        &mut self,
        m: &mut Model,
        e: &mut Engine,
        runner: &mut TwodsdRunner,
        mut drafter: Option<&mut TwodsdDrafter>,
        prompt_ids: &[i32],
        max_new: usize,
        eos_ids: &HashSet<i32>,
        mut on_token: F,
    ) -> TwodsdResult {
        self.validate(runner, drafter.as_deref());
        debug_assert!(self.has_drafter == drafter.is_some() || self.opts.k <= 1);
        if prompt_ids.is_empty() || max_new < 1 || prompt_ids.len() + max_new > runner.max_len {
            die!(
                "2dsd: invalid prompt ({}) or max_new ({}) for ctx={}",
                prompt_ids.len(),
                max_new,
                runner.max_len
            );
        }

        self.reset_candidates();
        runner.reset();
        if let Some(d) = drafter.as_deref_mut() {
            d.reset();
        }
        self.r = runner.r;
        self.max_new_limit = max_new;
        self.output_limit = (prompt_ids.len() + max_new) as i32;
        self.eos = eos_ids.clone();
        self.output.clear();
        self.output.reserve(max_new);
        self.stats = TwodsdStats::default();
        let r = self.r;
        let n_vocab = self.n_vocab;

        let t0 = now_s();
        let first = {
            let last_logits = runner.prefill(m, e, prompt_ids, drafter.as_deref_mut());
            if self.sampling {
                let mut dist = Vec::new();
                self.build_dist(last_logits, &mut dist);
                self.draw_from(&dist)
            } else {
                argmax_first(&last_logits[..n_vocab])
            }
        };
        self.prefix_length = runner.prefix_length as i32;
        let t1 = now_s();

        self.output.push(first);
        self.cursor_id = self.make_child(-1, first, Role::Main, "initial", r);
        let cont = on_token(first);
        let mut stopped = !cont || self.eos.contains(&first) || max_new == 1;

        if !stopped {
            self.events.push(DraftEvent {
                head_id: self.cursor_id,
                parent_position: prompt_ids.len() as i32 - 1,
                depth: r,
                cause: "initial".to_string(),
            });
            self.draft_events(m, e, runner, drafter.as_deref_mut());
        }

        while !stopped {
            let mut active: Vec<(i32, i32)> =
                self.nodes.values().filter(|n| n.depth < r).map(|n| (n.position, n.node_id)).collect();
            if active.is_empty() {
                die!("2dsd: finalized tree has no executable cursor");
            }
            active.sort_unstable();
            let active: Vec<i32> = active.into_iter().map(|(_, id)| id).collect();

            let all_fresh = self.opts.stage == "stage1"
                && self.opts.d1 == r
                && active.iter().all(|id| self.node(*id).depth == 0);
            if all_fresh {
                self.stats.calls += r;
                self.stats.cells += active.len() as i32 * r;

                let out = runner.advance_full(m, e, &active, self.sampling);
                for (i, &id) in active.iter().enumerate() {
                    let dist = if self.sampling {
                        let mut d = Vec::new();
                        self.build_dist(&out.logits[i * n_vocab..(i + 1) * n_vocab], &mut d);
                        Some(d)
                    } else {
                        None
                    };
                    let node = self.node_mut(id);
                    node.depth = r;
                    node.readouts.insert(r, out.argmax[i]);
                    if let Some(d) = dist {
                        node.dists.insert(r, d);
                    }
                }
            } else {
                let loops: Vec<i32> = active.iter().map(|id| self.node(*id).depth).collect();

                self.stats.calls += 1;
                self.stats.cells += active.len() as i32;

                let out = runner.advance_nodes(m, e, &active, &loops, self.sampling);
                for &id in &active {
                    self.node_mut(id).depth += 1;
                }

                for (row, &ro) in out.readout_rows.iter().enumerate() {
                    let dist = if self.sampling {
                        let mut d = Vec::new();
                        self.build_dist(&out.logits[row * n_vocab..(row + 1) * n_vocab], &mut d);
                        Some(d)
                    } else {
                        None
                    };
                    let node = self.node_mut(active[ro]);
                    let depth = node.depth;
                    node.readouts.insert(depth, out.argmax[row]);
                    if let Some(d) = dist {
                        node.dists.insert(depth, d);
                    }
                }
            }

            if self.sampling {
                stopped = self.verify_sampled(e, runner, drafter.as_deref_mut(), &mut on_token);
                if !stopped {
                    self.stage2_sampled(&active);
                    self.stage1_sampled();
                    self.draft_events(m, e, runner, drafter.as_deref_mut());
                }
            } else {
                stopped = self.verify_greedy(e, runner, drafter.as_deref_mut(), &mut on_token);
                if !stopped {
                    self.stage2_greedy(runner, &active);
                    self.stage1_greedy(runner);
                    self.draft_events(m, e, runner, drafter.as_deref_mut());
                }
            }
        }

        let t2 = now_s();
        let stats = &mut self.stats;
        stats.generated = self.output.len() as i32;
        stats.prefill_s = t1 - t0;
        stats.decode_s = t2 - t1;
        stats.S_count = r as f64 * (stats.generated - 1).max(0) as f64 / stats.calls.max(1) as f64;
        stats.stage1_mean_progress = stats.stage1_progress_tokens as f64 / stats.stage1_blocks.max(1) as f64;

        let res = TwodsdResult { output_ids: std::mem::take(&mut self.output), stats: self.stats.clone() };
        self.reset_candidates();
        res
    }
}

/// Index of the first maximum (matches `std::max_element`).
fn argmax_first(v: &[f32]) -> i32 {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as i32
}
