//! **Exact Higgott–Gidney Sparse Blossom MWPM Solver**
//!
//! Pure-Rust, zero-steady-state-allocation CSR implementation of Sparse Blossom
//! (arXiv:2303.15933) using exact even-integer dual arithmetic (`i64`):
//! - Generation-stamped node arrays (`node_gen`, `gen`) eliminate `O(|V|)` clears per shot.
//! - Quantizes every edge weight `w` to an even positive integer `2 * round(w * 512)` so
//!   Edmonds' parity theorem guarantees every `+`/`+` collision occurs at an exact integer
//!   time tick with zero floating-point drift.
//! - Full alternating-tree Matcher with:
//!   1. `+` hits `0` (grow alternating tree)
//!   2. `+` hits `+` across trees (augment & shatter both trees)
//!   3. `+` hits boundary (augment & shatter tree)
//!   4. `+` hits `+` same tree (LCA odd-cycle blossom contraction)
//!   5. `-` blossom hits `radius == 0` with empty `shell_area` (expand blossom)
//! - Exact LIFO `shell_area` unwinding for `-` regions (atomic `-` regions may safely
//!   shrink to negative dual radius while retaining ownership of their defect node).
//! - Recursive blossom unpacking yields both exact `obs_mask: u64` and exact matched
//!   CSR edge indices for dual-to-primary correlated decoding.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

const NONE: u32 = u32::MAX;
const WEIGHT_HALF_SCALE: f32 = 512.0;

#[inline(always)]
fn quantize_even_weight(w: f32) -> i64 {
    let clamped = w.clamp(1e-4, 1e7);
    ((clamped * WEIGHT_HALF_SCALE).round().max(1.0) as i64) * 2
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AltState {
    Outer,
    Inner,
    Matched,
    BoundaryMatched,
}

#[derive(Clone, Copy, Debug)]
struct CompressedEdge {
    /// Atomic defect region IDs (`0..m`, or `NONE` for virtual boundary) — never evicted!
    reg_u: u32,
    reg_v: u32,
    /// Precomputed XOR observable mask along the exact graph path from `reg_u` to `reg_v`
    /// (or from `reg_u` to the virtual boundary).
    obs_mask: u64,
    /// Slice `(path_start, path_len)` inside `SparseBlossomWorkspace::path_arena`
    /// (populated only when `solve_obs_and_edges` is called).
    path_start: u32,
    path_len: u32,
}

impl CompressedEdge {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            reg_u: NONE,
            reg_v: NONE,
            obs_mask: 0,
            path_start: 0,
            path_len: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BlossomChild {
    region: u32,
    /// Edge connecting `self.region` (`loc_u`) to the next child `(i + 1) % k` (`loc_v`).
    next_edge: CompressedEdge,
}

#[derive(Clone, Debug)]
struct Region {
    blossom_parent: u32,
    radius_at_zero: i64,
    grow_rate: i8,
    /// Non-defect graph nodes directly flooded by this region while top-level (strictly
    /// increasing `node_reached_at`, so `-` shrinking unwinds them in LIFO order).
    shell_area: Vec<u32>,
    /// Underlying defect graph node for atomic regions (`NONE` for blossoms).
    defect_node: u32,
    /// Odd cycle of child regions for blossoms (empty for atomic regions).
    blossom_children: Vec<BlossomChild>,
    /// Alternating-tree Matcher state.
    alt_state: AltState,
    tree_root: u32,
    tree_parent: u32,
    tree_parent_edge: CompressedEdge,
    match_partner: u32,
    match_edge: CompressedEdge,
    tree_children: Vec<u32>,
}

impl Region {
    #[inline(always)]
    fn radius(&self, t: i64) -> i64 {
        self.radius_at_zero + (self.grow_rate as i64) * t
    }

    #[inline(always)]
    fn set_grow_rate(&mut self, new_rate: i8, t: i64) {
        if self.grow_rate != new_rate {
            let cur = self.radius_at_zero + (self.grow_rate as i64) * t;
            self.grow_rate = new_rate;
            self.radius_at_zero = cur - (new_rate as i64) * t;
        }
    }

    #[inline(always)]
    fn is_blossom(&self) -> bool {
        !self.blossom_children.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EventKind {
    /// Active `+` region edge `(src -> dst)` via `edge_idx`.
    HitNode {
        src: u32,
        dst: u32,
        edge_idx: u32,
    },
    /// Shrinking `-` region evicts outermost node `node` from its `shell_area`.
    RegionShrink {
        region: u32,
        node: u32,
        reached_at: i64,
    },
    /// Shrinking `-` blossom with empty `shell_area` reaches radius `0` and expands.
    BlossomExpand {
        region: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeapEvent {
    time: i64,
    seq: u32,
    kind: EventKind,
}

impl Ord for HeapEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by time, then FIFO by sequence number for deterministic tie-breaking.
        other
            .time
            .cmp(&self.time)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for HeapEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Reusable zero-steady-state-allocation workspace for exact CSR Sparse Blossom MWPM.
#[derive(Clone, Debug)]
pub struct SparseBlossomWorkspace {
    node_gen: Vec<u32>,
    gen: u32,
    node_owner: Vec<u32>,
    node_origin: Vec<u32>,
    node_obs: Vec<u64>,
    node_reached_at: Vec<i64>,
    node_parent: Vec<u32>,
    node_parent_edge: Vec<u32>,
    regions: Vec<Region>,
    heap: BinaryHeap<HeapEvent>,
    seq: u32,
    /// Optional flat arena storing exact CSR edge lists for `solve_obs_and_edges`.
    path_arena: Vec<u32>,
    /// Scratch buffers reused across contraction/extraction/BFS.
    path_u: Vec<u32>,
    path_v: Vec<u32>,
    visit_gen: Vec<u32>,
    visit_cur: u32,
    stack_buf: Vec<u32>,
    /// Tracks top-level `Outer` / `Inner` regions cleanly without scanning all regions.
    active_trees: usize,
    /// Total dual weight accumulated across the last solved instance (debug / tests).
    pub last_dual_weight_int: i64,
}

impl SparseBlossomWorkspace {
    pub fn empty() -> Self {
        Self {
            node_gen: Vec::new(),
            gen: 0,
            node_owner: Vec::new(),
            node_origin: Vec::new(),
            node_obs: Vec::new(),
            node_reached_at: Vec::new(),
            node_parent: Vec::new(),
            node_parent_edge: Vec::new(),
            regions: Vec::new(),
            heap: BinaryHeap::new(),
            seq: 0,
            path_arena: Vec::new(),
            path_u: Vec::new(),
            path_v: Vec::new(),
            visit_gen: Vec::new(),
            visit_cur: 0,
            stack_buf: Vec::new(),
            active_trees: 0,
            last_dual_weight_int: 0,
        }
    }

    pub fn new(num_nodes: usize) -> Self {
        let n = num_nodes + 1;
        Self {
            node_gen: vec![0; n],
            gen: 0,
            node_owner: vec![NONE; n],
            node_origin: vec![NONE; n],
            node_obs: vec![0; n],
            node_reached_at: vec![0; n],
            node_parent: vec![NONE; n],
            node_parent_edge: vec![NONE; n],
            regions: Vec::with_capacity(64),
            heap: BinaryHeap::with_capacity(256),
            seq: 0,
            path_arena: Vec::new(),
            path_u: Vec::with_capacity(32),
            path_v: Vec::with_capacity(32),
            visit_gen: Vec::with_capacity(64),
            visit_cur: 0,
            stack_buf: Vec::with_capacity(32),
            active_trees: 0,
            last_dual_weight_int: 0,
        }
    }

    #[inline(always)]
    fn ensure_nodes(&mut self, num_nodes: usize) {
        let n = num_nodes + 1;
        if self.node_gen.len() < n {
            self.node_gen.resize(n, 0);
            self.node_owner.resize(n, NONE);
            self.node_origin.resize(n, NONE);
            self.node_obs.resize(n, 0);
            self.node_reached_at.resize(n, 0);
            self.node_parent.resize(n, NONE);
            self.node_parent_edge.resize(n, NONE);
        }
    }

    #[inline(always)]
    fn next_gen(&mut self) -> u32 {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.node_gen.fill(0);
            self.gen = 1;
        }
        self.gen
    }

    #[inline(always)]
    fn next_visit(&mut self) -> u32 {
        self.visit_cur = self.visit_cur.wrapping_add(1);
        if self.visit_cur == 0 {
            self.visit_gen.fill(0);
            self.visit_cur = 1;
        }
        if self.visit_gen.len() < self.regions.len() {
            self.visit_gen.resize(self.regions.len() + 16, 0);
        }
        self.visit_cur
    }

    #[inline(always)]
    fn push_event(&mut self, time: i64, kind: EventKind) {
        let seq = self.seq;
        self.seq = self.seq.wrapping_add(1);
        self.heap.push(HeapEvent { time, seq, kind });
    }

    #[inline(always)]
    fn edge_w_int(
        ei: usize,
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        use_ovr: bool,
    ) -> i64 {
        let wf = if use_ovr && ovr_gen[ei] == cur_ovr_gen {
            ovr_w[ei]
        } else {
            prior_w[ei]
        };
        quantize_even_weight(wf)
    }

    /// Walk up `blossom_parent` from `node_owner[u]`, returning `(top_region, y(u, t))`.
    #[inline(always)]
    fn top_region_and_y(&self, u: usize, t: i64) -> (u32, i64) {
        let mut r = self.node_owner[u];
        let mut y = -self.node_reached_at[u];
        loop {
            let reg = &self.regions[r as usize];
            y += reg.radius_at_zero + (reg.grow_rate as i64) * t;
            if reg.blossom_parent == NONE {
                return (r, y);
            }
            r = reg.blossom_parent;
        }
    }

    /// Return the direct child of `ancestor` that contains atomic defect region `atom_r`
    /// (or `atom_r` itself if `ancestor == NONE`).
    #[inline]
    fn sub_region_containing_reg(&self, mut r: u32, ancestor: u32) -> u32 {
        while self.regions[r as usize].blossom_parent != ancestor {
            r = self.regions[r as usize].blossom_parent;
            debug_assert_ne!(r, NONE);
        }
        r
    }

    /// Check whether region `target` is equal to or an ancestor of atomic defect region `atom_r`.
    #[inline]
    fn region_contains_reg(&self, target: u32, mut r: u32) -> bool {
        while r != NONE {
            if r == target {
                return true;
            }
            r = self.regions[r as usize].blossom_parent;
        }
        false
    }

    #[inline]
    fn endpoints_for_regions(&self, e: CompressedEdge, r_a: u32, r_b: u32) -> (u32, u32) {
        if self.region_contains_reg(r_a, e.reg_u) {
            debug_assert!(e.reg_v == NONE || self.region_contains_reg(r_b, e.reg_v));
            (e.reg_u, e.reg_v)
        } else {
            debug_assert!(self.region_contains_reg(r_a, e.reg_v));
            debug_assert!(self.region_contains_reg(r_b, e.reg_u));
            (e.reg_v, e.reg_u)
        }
    }

    /// Capture a collision `CompressedEdge` right at collision time (while both `src`
    /// and optional `dst` are still claimed and un-evicted!).
    fn make_collision_edge(
        &mut self,
        src: usize,
        dst_opt: Option<usize>,
        edge_idx: u32,
        edge_obs_masks: &[u64],
        collect_edges: bool,
    ) -> CompressedEdge {
        let reg_u = self.node_origin[src];
        let mut obs_mask = self.node_obs[src] ^ edge_obs_masks[edge_idx as usize];
        let reg_v = if let Some(dst) = dst_opt {
            obs_mask ^= self.node_obs[dst];
            self.node_origin[dst]
        } else {
            NONE
        };
        let (path_start, path_len) = if collect_edges {
            let start = self.path_arena.len() as u32;
            self.path_arena.push(edge_idx);
            let mut cur = src as u32;
            while self.node_parent[cur as usize] != NONE {
                self.path_arena.push(self.node_parent_edge[cur as usize]);
                cur = self.node_parent[cur as usize];
            }
            if let Some(dst) = dst_opt {
                let mut cur_d = dst as u32;
                while self.node_parent[cur_d as usize] != NONE {
                    self.path_arena.push(self.node_parent_edge[cur_d as usize]);
                    cur_d = self.node_parent[cur_d as usize];
                }
            }
            let len = (self.path_arena.len() as u32) - start;
            (start, len)
        } else {
            (0, 0)
        };
        CompressedEdge {
            reg_u,
            reg_v,
            obs_mask,
            path_start,
            path_len,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_node_edges(
        &mut self,
        u: usize,
        top_u: u32,
        y_u: i64,
        t: i64,
        b_idx: usize,
        g: u32,
        adj_ptr: &[u32],
        adj_edge: &[u32],
        adj_nbr: &[u32],
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        use_ovr: bool,
    ) {
        let s = adj_ptr[u] as usize;
        let e = adj_ptr[u + 1] as usize;
        for idx in s..e {
            let ei = adj_edge[idx] as usize;
            let v = adj_nbr[idx] as usize;
            let w_int = Self::edge_w_int(ei, prior_w, ovr_w, ovr_gen, cur_ovr_gen, use_ovr);
            if v == b_idx || self.node_gen[v] != g {
                let dt = w_int - y_u;
                debug_assert!(dt >= 0, "negative slack to unclaimed/boundary: dt={dt}");
                self.push_event(
                    t + dt.max(0),
                    EventKind::HitNode {
                        src: u as u32,
                        dst: v as u32,
                        edge_idx: ei as u32,
                    },
                );
            } else {
                let (top_v, y_v) = self.top_region_and_y(v, t);
                if top_v == top_u {
                    continue;
                }
                let rv = self.regions[top_v as usize].grow_rate;
                if rv == 0 {
                    let dt = w_int - y_u - y_v;
                    debug_assert!(dt >= 0, "negative slack to matched region: dt={dt}");
                    self.push_event(
                        t + dt.max(0),
                        EventKind::HitNode {
                            src: u as u32,
                            dst: v as u32,
                            edge_idx: ei as u32,
                        },
                    );
                } else if rv == 1 {
                    let rem = w_int - y_u - y_v;
                    debug_assert!(rem >= 0, "negative slack to + region: u={u} v={v} top_u={top_u} top_v={top_v} y_u={y_u} y_v={y_v} w_int={w_int} t={t} rem={rem}");
                    debug_assert!(rem % 2 == 0, "odd slack between two + regions: rem={rem}");
                    self.push_event(
                        t + (rem.max(0) / 2),
                        EventKind::HitNode {
                            src: u as u32,
                            dst: v as u32,
                            edge_idx: ei as u32,
                        },
                    );
                }
                // If rv == -1: slack is constant while top_u grows and top_v shrinks.
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_region_frontier(
        &mut self,
        root_r: u32,
        t: i64,
        b_idx: usize,
        g: u32,
        adj_ptr: &[u32],
        adj_edge: &[u32],
        adj_nbr: &[u32],
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        use_ovr: bool,
    ) {
        self.stack_buf.clear();
        self.stack_buf.push(root_r);
        while let Some(r) = self.stack_buf.pop() {
            let def_node = self.regions[r as usize].defect_node;
            if def_node != NONE {
                let u = def_node as usize;
                let (tu, yu) = self.top_region_and_y(u, t);
                self.emit_node_edges(
                    u, tu, yu, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w, ovr_gen,
                    cur_ovr_gen, use_ovr,
                );
            }
            let sa_len = self.regions[r as usize].shell_area.len();
            for i in 0..sa_len {
                let u = self.regions[r as usize].shell_area[i] as usize;
                if self.node_gen[u] == g && self.node_owner[u] == r {
                    let (tu, yu) = self.top_region_and_y(u, t);
                    self.emit_node_edges(
                        u, tu, yu, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w,
                        ovr_gen, cur_ovr_gen, use_ovr,
                    );
                }
            }
            let ch_len = self.regions[r as usize].blossom_children.len();
            for i in 0..ch_len {
                let ch = self.regions[r as usize].blossom_children[i].region;
                self.stack_buf.push(ch);
            }
        }
    }

    /// Schedule the next shrink or expand event for a top-level `-` (Inner) region `r`.
    fn schedule_inner_event(&mut self, r: u32, t: i64) {
        let reg = &self.regions[r as usize];
        debug_assert!(reg.blossom_parent == NONE && reg.grow_rate == -1);
        if let Some(&w) = reg.shell_area.last() {
            let reached = self.node_reached_at[w as usize];
            let dt = reg.radius(t) - reached;
            debug_assert!(dt >= 0, "region {r} already shrunk past shell node {w}: dt={dt}");
            self.push_event(
                t + dt.max(0),
                EventKind::RegionShrink {
                    region: r,
                    node: w,
                    reached_at: reached,
                },
            );
        } else if reg.is_blossom() {
            let dt = reg.radius(t);
            debug_assert!(dt >= 0, "blossom {r} already shrunk past 0: dt={dt}");
            self.push_event(t + dt.max(0), EventKind::BlossomExpand { region: r });
        }
    }

    /// Flip matchings along the alternating tree path from `r` up to `r`'s tree root.
    /// (Assumes `r` is `Outer` and its `match_partner` has already been updated or is about
    /// to be overwritten by the caller.)
    fn flip_tree_to_root(&mut self, start_r: u32, new_partner: u32, new_edge: CompressedEdge) {
        let mut cur = start_r;
        let mut next_partner = new_partner;
        let mut next_edge = new_edge;
        while cur != NONE {
            let old_match = self.regions[cur as usize].match_partner;
            if old_match == NONE {
                // Reached tree root!
                self.regions[cur as usize].match_partner = next_partner;
                self.regions[cur as usize].match_edge = next_edge;
                break;
            }
            let inner = old_match;
            let parent_outer = self.regions[inner as usize].tree_parent;
            let parent_edge = self.regions[inner as usize].tree_parent_edge;

            self.regions[cur as usize].match_partner = next_partner;
            self.regions[cur as usize].match_edge = next_edge;
            self.regions[inner as usize].match_partner = parent_outer;
            self.regions[inner as usize].match_edge = parent_edge;

            next_partner = inner;
            next_edge = parent_edge;
            cur = parent_outer;
        }
    }

    /// Notify all adjacent top-level `+1` neighbor nodes when a region `root_r` stops
    /// growing or shrinking (`grow_rate -> 0`), scheduling fresh `+`/`0` collision events.
    #[allow(clippy::too_many_arguments)]
    fn notify_plus_neighbors_of_stopped_region(
        &mut self,
        root_r: u32,
        t: i64,
        b_idx: usize,
        g: u32,
        adj_ptr: &[u32],
        adj_edge: &[u32],
        adj_nbr: &[u32],
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        use_ovr: bool,
    ) {
        self.stack_buf.clear();
        self.stack_buf.push(root_r);
        while let Some(r) = self.stack_buf.pop() {
            let def_node = self.regions[r as usize].defect_node;
            if def_node != NONE {
                self.notify_plus_neighbors_of_node(
                    def_node as usize, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w,
                    ovr_gen, cur_ovr_gen, use_ovr,
                );
            }
            let sa_len = self.regions[r as usize].shell_area.len();
            for i in 0..sa_len {
                let w = self.regions[r as usize].shell_area[i] as usize;
                if self.node_gen[w] == g && self.node_owner[w] == r {
                    self.notify_plus_neighbors_of_node(
                        w, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w, ovr_gen,
                        cur_ovr_gen, use_ovr,
                    );
                }
            }
            let ch_len = self.regions[r as usize].blossom_children.len();
            for i in 0..ch_len {
                let ch = self.regions[r as usize].blossom_children[i].region;
                self.stack_buf.push(ch);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn notify_plus_neighbors_of_node(
        &mut self,
        w: usize,
        t: i64,
        b_idx: usize,
        g: u32,
        adj_ptr: &[u32],
        adj_edge: &[u32],
        adj_nbr: &[u32],
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        use_ovr: bool,
    ) {
        let (top_w, y_w) = self.top_region_and_y(w, t);
        let s = adj_ptr[w] as usize;
        let e = adj_ptr[w + 1] as usize;
        for idx in s..e {
            let nbr = adj_nbr[idx] as usize;
            if nbr == b_idx || self.node_gen[nbr] != g {
                continue;
            }
            let (top_u, y_u) = self.top_region_and_y(nbr, t);
            if top_u == top_w || self.regions[top_u as usize].grow_rate != 1 {
                continue;
            }
            let ei = adj_edge[idx] as usize;
            let w_int = Self::edge_w_int(ei, prior_w, ovr_w, ovr_gen, cur_ovr_gen, use_ovr);
            let dt = w_int - y_u - y_w;
            if dt >= 0 {
                self.push_event(
                    t + dt,
                    EventKind::HitNode {
                        src: nbr as u32,
                        dst: w as u32,
                        edge_idx: ei as u32,
                    },
                );
            }
        }
    }

    /// Shatter an entire alternating tree rooted at `root`: every node in the tree becomes
    /// `Matched` (or `BoundaryMatched` if already set by caller) with `grow_rate = 0`.
    /// Returns the list of shattered top-level regions so callers can notify `+1` neighbors.
    fn shatter_tree(&mut self, root: u32, t: i64) -> Vec<u32> {
        let mut shattered = Vec::new();
        self.stack_buf.clear();
        self.stack_buf.push(root);
        while let Some(r) = self.stack_buf.pop() {
            shattered.push(r);
            let reg = &mut self.regions[r as usize];
            if reg.alt_state != AltState::BoundaryMatched {
                reg.alt_state = AltState::Matched;
            }
            reg.set_grow_rate(0, t);
            reg.tree_root = r;
            reg.tree_parent = NONE;
            reg.tree_parent_edge = CompressedEdge::empty();
            let ch_len = reg.tree_children.len();
            for i in 0..ch_len {
                self.stack_buf.push(reg.tree_children[i]);
            }
            reg.tree_children.clear();
        }
        self.active_trees -= 1;
        shattered
    }

    /// Remove `child` from `parent.tree_children`.
    fn remove_tree_child(&mut self, parent: u32, child: u32) {
        if parent == NONE {
            return;
        }
        let ch = &mut self.regions[parent as usize].tree_children;
        if let Some(pos) = ch.iter().position(|&x| x == child) {
            ch.swap_remove(pos);
        }
    }

    /// Compute the LCA of two `Outer` regions `ru` and `rv` in the same alternating tree,
    /// returning `(lca, path_u_from_lca_to_ru, path_v_from_lca_to_rv)`.
    fn find_lca(&mut self, ru: u32, rv: u32) -> u32 {
        let vg = self.next_visit();
        self.path_u.clear();
        self.path_v.clear();

        let mut cu = ru;
        while cu != NONE {
            self.visit_gen[cu as usize] = vg;
            self.path_u.push(cu);
            cu = self.regions[cu as usize].tree_parent;
        }
        let mut cv = rv;
        while cv != NONE {
            self.path_v.push(cv);
            if self.visit_gen[cv as usize] == vg {
                let lca = cv;
                while let Some(&top) = self.path_u.last() {
                    if top == lca {
                        break;
                    }
                    self.path_u.pop();
                }
                return lca;
            }
            cv = self.regions[cv as usize].tree_parent;
        }
        unreachable!("same-tree regions must share an LCA");
    }

    /// Contract the odd cycle created by `+` region `ru` hitting `+` region `rv` in the
    /// same alternating tree across pre-captured `edge_uv`.
    #[allow(clippy::too_many_arguments)]
    fn contract_blossom(
        &mut self,
        ru: u32,
        rv: u32,
        edge_uv: CompressedEdge,
        t: i64,
        b_idx: usize,
        g: u32,
        adj_ptr: &[u32],
        adj_edge: &[u32],
        adj_nbr: &[u32],
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        use_ovr: bool,
    ) {
        let lca = self.find_lca(ru, rv);
        self.path_u.reverse();
        let lca_v = self.path_v.pop();
        debug_assert_eq!(lca_v, Some(lca));

        let mut children: Vec<BlossomChild> =
            Vec::with_capacity(self.path_u.len() + self.path_v.len());

        // Forward half: lca -> ... -> ru
        for i in 0..self.path_u.len() {
            let cur = self.path_u[i];
            let next_edge = if i + 1 < self.path_u.len() {
                let nxt = self.path_u[i + 1];
                let e_raw = self.regions[nxt as usize].tree_parent_edge;
                let (lu, lv) = self.endpoints_for_regions(e_raw, cur, nxt);
                CompressedEdge {
                    reg_u: lu,
                    reg_v: lv,
                    obs_mask: e_raw.obs_mask,
                    path_start: e_raw.path_start,
                    path_len: e_raw.path_len,
                }
            } else {
                let (lu, lv) = self.endpoints_for_regions(edge_uv, ru, rv);
                CompressedEdge {
                    reg_u: lu,
                    reg_v: lv,
                    obs_mask: edge_uv.obs_mask,
                    path_start: edge_uv.path_start,
                    path_len: edge_uv.path_len,
                }
            };
            children.push(BlossomChild {
                region: cur,
                next_edge,
            });
        }
        // Return half: rv -> ... -> lca
        for i in 0..self.path_v.len() {
            let cur = self.path_v[i];
            let nxt = if i + 1 < self.path_v.len() {
                self.path_v[i + 1]
            } else {
                lca
            };
            let e_raw = self.regions[cur as usize].tree_parent_edge;
            let (lu, lv) = self.endpoints_for_regions(e_raw, cur, nxt);
            children.push(BlossomChild {
                region: cur,
                next_edge: CompressedEdge {
                    reg_u: lu,
                    reg_v: lv,
                    obs_mask: e_raw.obs_mask,
                    path_start: e_raw.path_start,
                    path_len: e_raw.path_len,
                },
            });
        }
        debug_assert!(children.len() >= 3 && children.len() % 2 == 1);

        let b_id = self.regions.len() as u32;
        let lca_tree_root = self.regions[lca as usize].tree_root;
        let lca_tree_parent = self.regions[lca as usize].tree_parent;
        let lca_tree_parent_edge = self.regions[lca as usize].tree_parent_edge;
        let lca_match_partner = self.regions[lca as usize].match_partner;
        let lca_match_edge = self.regions[lca as usize].match_edge;

        // Gather external tree children of all absorbed cycle nodes (especially Inner nodes!)
        // and note which cycle nodes were previously Inner (we must re-emit their frontier!).
        let vg = self.next_visit();
        for ch in &children {
            self.visit_gen[ch.region as usize] = vg;
        }
        let mut ext_children: Vec<u32> = Vec::new();
        let mut former_inner: Vec<u32> = Vec::new();
        for ch in &children {
            let cr = ch.region;
            if self.regions[cr as usize].alt_state == AltState::Inner {
                former_inner.push(cr);
            }
            let tc_len = self.regions[cr as usize].tree_children.len();
            for i in 0..tc_len {
                let tc = self.regions[cr as usize].tree_children[i];
                if self.visit_gen[tc as usize] != vg {
                    ext_children.push(tc);
                }
            }
            self.regions[cr as usize].tree_children.clear();
        }

        // Freeze every child in the cycle and attach to the new blossom `b_id`.
        for ch in &children {
            let cr = &mut self.regions[ch.region as usize];
            cr.set_grow_rate(0, t);
            cr.blossom_parent = b_id;
            cr.tree_parent = NONE;
            cr.tree_root = NONE;
        }

        // Create the blossom region with radius 0 at time `t` and grow_rate = +1.
        self.regions.push(Region {
            blossom_parent: NONE,
            radius_at_zero: -t,
            grow_rate: 1,
            shell_area: Vec::new(),
            defect_node: NONE,
            blossom_children: children,
            alt_state: AltState::Outer,
            tree_root: if lca_tree_root == lca { b_id } else { lca_tree_root },
            tree_parent: lca_tree_parent,
            tree_parent_edge: lca_tree_parent_edge,
            match_partner: lca_match_partner,
            match_edge: lca_match_edge,
            tree_children: ext_children.clone(),
        });

        // Update external references pointing to `lca` or absorbed cycle children.
        if lca_tree_parent != NONE {
            self.remove_tree_child(lca_tree_parent, lca);
            self.regions[lca_tree_parent as usize]
                .tree_children
                .push(b_id);
        }
        if lca_match_partner != NONE {
            self.regions[lca_match_partner as usize].match_partner = b_id;
        }
        for &tc in &ext_children {
            self.regions[tc as usize].tree_parent = b_id;
        }
        // If `lca` was the tree root, update `tree_root` on all nodes still in this tree.
        if lca_tree_root == lca {
            self.stack_buf.clear();
            self.stack_buf.push(b_id);
            while let Some(r) = self.stack_buf.pop() {
                self.regions[r as usize].tree_root = b_id;
                let len = self.regions[r as usize].tree_children.len();
                for i in 0..len {
                    self.stack_buf.push(self.regions[r as usize].tree_children[i]);
                }
            }
        }

        // Re-emit frontier edges for formerly Inner cycle members (now growing at +1 inside `b_id`).
        for cr in former_inner {
            self.emit_region_frontier(
                cr, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w, ovr_gen, cur_ovr_gen,
                use_ovr,
            );
        }
    }

    /// Expand an `Inner` (`-`) blossom `b_id` whose `radius(t) == 0` and `shell_area` is empty.
    #[allow(clippy::too_many_arguments)]
    fn expand_blossom(
        &mut self,
        b_id: u32,
        t: i64,
        b_idx: usize,
        g: u32,
        adj_ptr: &[u32],
        adj_edge: &[u32],
        adj_nbr: &[u32],
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        use_ovr: bool,
    ) {
        let tree_root = self.regions[b_id as usize].tree_root;
        let tree_parent = self.regions[b_id as usize].tree_parent;
        let tree_parent_edge = self.regions[b_id as usize].tree_parent_edge;
        let match_partner = self.regions[b_id as usize].match_partner;
        let match_edge = self.regions[b_id as usize].match_edge;
        let children = std::mem::take(&mut self.regions[b_id as usize].blossom_children);
        self.regions[b_id as usize].tree_children.clear();
        self.regions[b_id as usize].set_grow_rate(0, t);
        let k = children.len();
        debug_assert!(k >= 3 && k % 2 == 1);

        // Locate which child contains `tree_parent_edge` (entry) and `match_edge` (exit)
        // BEFORE detaching children from `b_id`.
        let (p_in_b, _) = self.endpoints_for_regions(tree_parent_edge, b_id, tree_parent);
        let (m_in_b, _) = self.endpoints_for_regions(match_edge, b_id, match_partner);

        // Detach all children from `b_id`.
        for ch in &children {
            self.regions[ch.region as usize].blossom_parent = NONE;
        }
        let entry_child = self.sub_region_containing_reg(p_in_b, NONE);
        let exit_child = self.sub_region_containing_reg(m_in_b, NONE);
        let entry_idx = children.iter().position(|c| c.region == entry_child).unwrap();
        let exit_idx = children.iter().position(|c| c.region == exit_child).unwrap();

        // Choose direction `step` (+1 or -1 mod k) from `exit_idx` to `entry_idx` that yields an EVEN number of edges!
        let fwd_dist = (entry_idx + k - exit_idx) % k;
        let step_fwd = fwd_dist % 2 == 0;
        let n_path = if step_fwd { fwd_dist + 1 } else { k - fwd_dist + 1 };
        debug_assert!(n_path % 2 == 1);

        // Collect even-edge path: path[0] = exit_idx (Inner), ..., path[n_path - 1] = entry_idx (Inner).
        let mut path_idx: Vec<usize> = Vec::with_capacity(n_path);
        let mut idx = exit_idx;
        for s in 0..n_path {
            path_idx.push(idx);
            if s + 1 < n_path {
                idx = if step_fwd { (idx + 1) % k } else { (idx + k - 1) % k };
            }
        }
        let edge_between = |a: usize, b: usize| -> CompressedEdge {
            if (a + 1) % k == b {
                children[a].next_edge
            } else {
                debug_assert_eq!((b + 1) % k, a);
                children[b].next_edge
            }
        };

        // Wire path nodes into the alternating tree (from entry down to exit).
        self.remove_tree_child(tree_parent, b_id);
        let mut newly_outer: Vec<u32> = Vec::new();
        let mut newly_inner: Vec<u32> = Vec::new();

        for pos in (0..n_path).rev() {
            let cur_i = path_idx[pos];
            let cur = children[cur_i].region;
            let is_inner = pos % 2 == 0;
            let par = if pos + 1 < n_path {
                children[path_idx[pos + 1]].region
            } else {
                tree_parent
            };
            let par_edge = if pos + 1 < n_path {
                edge_between(cur_i, path_idx[pos + 1])
            } else {
                tree_parent_edge
            };
            let (mat, mat_edge) = if pos == 0 {
                (match_partner, match_edge)
            } else if is_inner {
                let m_i = path_idx[pos - 1];
                (children[m_i].region, edge_between(cur_i, m_i))
            } else {
                // Outer node's match partner is its parent (`path_idx[pos + 1]`).
                (par, par_edge)
            };

            let reg = &mut self.regions[cur as usize];
            reg.tree_root = tree_root;
            reg.tree_parent = par;
            reg.tree_parent_edge = par_edge;
            reg.match_partner = mat;
            reg.match_edge = mat_edge;
            reg.tree_children.clear();
            if is_inner {
                reg.alt_state = AltState::Inner;
                reg.set_grow_rate(-1, t);
                newly_inner.push(cur);
            } else {
                reg.alt_state = AltState::Outer;
                reg.set_grow_rate(1, t);
                newly_outer.push(cur);
            }
            self.regions[par as usize].tree_children.push(cur);
        }

        // Update `match_partner`'s back-pointer to `exit_child` (`path_idx[0]`) AND attach it!
        self.regions[match_partner as usize].match_partner = exit_child;
        self.regions[match_partner as usize].tree_parent = exit_child;
        self.regions[exit_child as usize]
            .tree_children
            .push(match_partner);

        // Pair all remaining cycle vertices consecutively along the opposite arc as `Matched` (`grow_rate = 0`).
        let off_step = if step_fwd { k - 1 } else { 1 };
        let n_off = k - n_path;
        debug_assert!(n_off % 2 == 0);
        let mut cursor = (exit_idx + off_step) % k;
        for _ in 0..(n_off / 2) {
            let i1 = cursor;
            let i2 = (cursor + off_step) % k;
            let r1 = children[i1].region;
            let r2 = children[i2].region;
            let e = edge_between(i1, i2);
            for (a, b) in [(r1, r2), (r2, r1)] {
                let reg = &mut self.regions[a as usize];
                reg.alt_state = AltState::Matched;
                reg.set_grow_rate(0, t);
                reg.tree_root = a;
                reg.tree_parent = NONE;
                reg.tree_parent_edge = CompressedEdge::empty();
                reg.match_partner = b;
                reg.match_edge = e;
                reg.tree_children.clear();
            }
            cursor = (i2 + off_step) % k;
        }

        // Schedule shrink/expand events for newly Inner children and emit frontiers for newly Outer children.
        for r in newly_inner {
            self.schedule_inner_event(r, t);
        }
        for r in newly_outer {
            self.emit_region_frontier(
                r, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w, ovr_gen, cur_ovr_gen,
                use_ovr,
            );
        }
    }

    /// Recursively extract observable XOR mask and optional CSR edges inside blossom `r`.
    /// Because every `CompressedEdge` already stores the full atomic-defect-to-atomic-defect
    /// observable mask (and optional `path_arena` slice), atomic regions terminate in O(1)!
    fn extract_region(
        &self,
        r: u32,
        entry_atom: u32,
        obs_acc: &mut u64,
        out_edges: Option<&mut Vec<usize>>,
    ) {
        let mut out_edges = out_edges;
        let reg = &self.regions[r as usize];
        if reg.defect_node != NONE {
            return;
        }
        let children = &reg.blossom_children;
        let k = children.len();
        debug_assert!(k >= 3 && k % 2 == 1);
        let entry_child = self.sub_region_containing_reg(entry_atom, r);
        let entry_idx = children.iter().position(|c| c.region == entry_child).unwrap();
        self.extract_region(entry_child, entry_atom, obs_acc, out_edges.as_deref_mut());

        let mut step = 1usize;
        while step < k {
            let i1 = (entry_idx + step) % k;
            let i2 = (entry_idx + step + 1) % k;
            let e = children[i1].next_edge;
            *obs_acc ^= e.obs_mask;
            if let Some(ref mut list) = out_edges {
                let ps = e.path_start as usize;
                let pe = ps + (e.path_len as usize);
                for &ei in &self.path_arena[ps..pe] {
                    list.push(ei as usize);
                }
            }
            self.extract_region(children[i1].region, e.reg_u, obs_acc, out_edges.as_deref_mut());
            self.extract_region(children[i2].region, e.reg_v, obs_acc, out_edges.as_deref_mut());
            step += 2;
        }
    }

    /// Solve exact MWPM on fired `defects`, returning only the XORed observable bitmask.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_obs(
        &mut self,
        num_nodes: usize,
        defects: &[usize],
        adj_ptr: &[u32],
        adj_edge: &[u32],
        adj_nbr: &[u32],
        edge_obs_masks: &[u64],
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        base_obs: u64,
    ) -> u64 {
        self.solve_internal(
            num_nodes,
            defects,
            adj_ptr,
            adj_edge,
            adj_nbr,
            edge_obs_masks,
            prior_w,
            ovr_w,
            ovr_gen,
            cur_ovr_gen,
            base_obs,
            None,
        )
    }

    /// Solve exact MWPM on fired `defects`, returning the XORed observable bitmask AND
    /// pushing every matched CSR edge index into `out_edges`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_obs_and_edges(
        &mut self,
        num_nodes: usize,
        defects: &[usize],
        adj_ptr: &[u32],
        adj_edge: &[u32],
        adj_nbr: &[u32],
        edge_obs_masks: &[u64],
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        base_obs: u64,
        out_edges: &mut Vec<usize>,
    ) -> u64 {
        out_edges.clear();
        self.solve_internal(
            num_nodes,
            defects,
            adj_ptr,
            adj_edge,
            adj_nbr,
            edge_obs_masks,
            prior_w,
            ovr_w,
            ovr_gen,
            cur_ovr_gen,
            base_obs,
            Some(out_edges),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_internal(
        &mut self,
        num_nodes: usize,
        defects: &[usize],
        adj_ptr: &[u32],
        adj_edge: &[u32],
        adj_nbr: &[u32],
        edge_obs_masks: &[u64],
        prior_w: &[f32],
        ovr_w: &[f32],
        ovr_gen: &[u32],
        cur_ovr_gen: u32,
        base_obs: u64,
        mut out_edges: Option<&mut Vec<usize>>,
    ) -> u64 {
        self.last_dual_weight_int = 0;
        let m = defects.len();
        if m == 0 {
            return base_obs;
        }
        self.ensure_nodes(num_nodes);
        let b_idx = num_nodes;
        let g = self.next_gen();
        let use_ovr = cur_ovr_gen != 0 && ovr_w.len() == prior_w.len();

        self.regions.clear();
        self.heap.clear();
        self.path_arena.clear();
        self.seq = 0;
        self.active_trees = m;
        let collect_edges = out_edges.is_some();

        // Initialize one atomic Outer (+1) region per defect at t = 0.
        for (i, &d) in defects.iter().enumerate() {
            let rid = i as u32;
            self.node_gen[d] = g;
            self.node_owner[d] = rid;
            self.node_origin[d] = rid;
            self.node_obs[d] = 0;
            self.node_reached_at[d] = 0;
            self.node_parent[d] = NONE;
            self.node_parent_edge[d] = NONE;
            self.regions.push(Region {
                blossom_parent: NONE,
                radius_at_zero: 0,
                grow_rate: 1,
                shell_area: Vec::new(),
                defect_node: d as u32,
                blossom_children: Vec::new(),
                alt_state: AltState::Outer,
                tree_root: rid,
                tree_parent: NONE,
                tree_parent_edge: CompressedEdge::empty(),
                match_partner: NONE,
                match_edge: CompressedEdge::empty(),
                tree_children: Vec::new(),
            });
        }
        // Emit initial frontier events for all defect nodes.
        for (i, &d) in defects.iter().enumerate() {
            self.emit_node_edges(
                d, i as u32, 0, 0, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w, ovr_gen,
                cur_ovr_gen, use_ovr,
            );
        }

        // Main discrete-event Sparse Blossom loop.
        let mut last_t = 0i64;
        while self.active_trees > 0 {
            let Some(ev) = self.heap.pop() else {
                break;
            };
            let t = ev.time;
            last_t = t;

            match ev.kind {
                EventKind::RegionShrink {
                    region,
                    node,
                    reached_at,
                } => {
                    let reg = &self.regions[region as usize];
                    if reg.blossom_parent != NONE
                        || reg.grow_rate != -1
                        || reg.shell_area.last() != Some(&node)
                        || self.node_gen[node as usize] != g
                        || self.node_owner[node as usize] != region
                        || reg.radius(t) != reached_at
                    {
                        continue;
                    }
                    // Evict outermost node from shrinking `-` region.
                    self.regions[region as usize].shell_area.pop();
                    self.node_gen[node as usize] = 0;
                    self.node_owner[node as usize] = NONE;
                    self.node_origin[node as usize] = NONE;
                    self.node_obs[node as usize] = 0;
                    self.node_parent[node as usize] = NONE;
                    self.node_parent_edge[node as usize] = NONE;

                    // Schedule next shrink or expand event for this region.
                    self.schedule_inner_event(region, t);

                    // Notify all top-level `+` neighbor nodes adjacent to the newly vacated node.
                    let w = node as usize;
                    let s = adj_ptr[w] as usize;
                    let e = adj_ptr[w + 1] as usize;
                    for idx in s..e {
                        let nbr = adj_nbr[idx] as usize;
                        if nbr == b_idx || self.node_gen[nbr] != g {
                            continue;
                        }
                        let (top_u, y_u) = self.top_region_and_y(nbr, t);
                        if self.regions[top_u as usize].grow_rate == 1 {
                            let ei = adj_edge[idx] as usize;
                            let w_int = Self::edge_w_int(
                                ei, prior_w, ovr_w, ovr_gen, cur_ovr_gen, use_ovr,
                            );
                            let dt = w_int - y_u;
                            if dt >= 0 {
                                self.push_event(
                                    t + dt,
                                    EventKind::HitNode {
                                        src: nbr as u32,
                                        dst: node,
                                        edge_idx: ei as u32,
                                    },
                                );
                            }
                        }
                    }
                }
                EventKind::BlossomExpand { region } => {
                    let reg = &self.regions[region as usize];
                    if reg.blossom_parent != NONE
                        || reg.grow_rate != -1
                        || !reg.is_blossom()
                        || !reg.shell_area.is_empty()
                        || reg.radius(t) != 0
                    {
                        continue;
                    }
                    self.expand_blossom(
                        region, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w, ovr_gen,
                        cur_ovr_gen, use_ovr,
                    );
                }
                EventKind::HitNode { src, dst, edge_idx } => {
                    let u = src as usize;
                    if self.node_gen[u] != g {
                        continue;
                    }
                    let (top_u, y_u) = self.top_region_and_y(u, t);
                    if self.regions[top_u as usize].blossom_parent != NONE
                        || self.regions[top_u as usize].grow_rate != 1
                    {
                        continue;
                    }
                    let w_int = Self::edge_w_int(
                        edge_idx as usize,
                        prior_w,
                        ovr_w,
                        ovr_gen,
                        cur_ovr_gen,
                        use_ovr,
                    );
                    let v = dst as usize;

                    // Case 1: `+` hits virtual boundary!
                    if v == b_idx {
                        if w_int - y_u != 0 {
                            continue;
                        }
                        let root = self.regions[top_u as usize].tree_root;
                        let bnd_edge =
                            self.make_collision_edge(u, None, edge_idx, edge_obs_masks, collect_edges);
                        self.flip_tree_to_root(top_u, NONE, bnd_edge);
                        self.regions[top_u as usize].alt_state = AltState::BoundaryMatched;
                        let shattered = self.shatter_tree(root, t);
                        for sr in shattered {
                            self.notify_plus_neighbors_of_stopped_region(
                                sr, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w,
                                ovr_gen, cur_ovr_gen, use_ovr,
                            );
                        }
                        continue;
                    }

                    // Case 2: `+` floods an unclaimed graph node!
                    if self.node_gen[v] != g {
                        if w_int - y_u != 0 {
                            continue;
                        }
                        let owner_r = top_u;
                        let cur_r = self.regions[owner_r as usize].radius(t);
                        self.node_gen[v] = g;
                        self.node_owner[v] = owner_r;
                        self.node_origin[v] = self.node_origin[u];
                        self.node_obs[v] = self.node_obs[u] ^ edge_obs_masks[edge_idx as usize];
                        self.node_reached_at[v] = cur_r;
                        self.node_parent[v] = src;
                        self.node_parent_edge[v] = edge_idx;
                        self.regions[owner_r as usize].shell_area.push(dst);
                        self.emit_node_edges(
                            v, owner_r, 0, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w,
                            ovr_gen, cur_ovr_gen, use_ovr,
                        );
                        continue;
                    }

                    // Case 3: `+` collides with another claimed region!
                    let (top_v, y_v) = self.top_region_and_y(v, t);
                    if top_v == top_u {
                        continue;
                    }
                    let rv_rate = self.regions[top_v as usize].grow_rate;
                    if rv_rate == -1 || (w_int - y_u - y_v) != 0 {
                        continue;
                    }

                    let edge_uv =
                        self.make_collision_edge(u, Some(v), edge_idx, edge_obs_masks, collect_edges);
                    if rv_rate == 0 {
                        // Case 3a: `+` hits `0` (Matched or BoundaryMatched).
                        let v_state = self.regions[top_v as usize].alt_state;
                        if v_state == AltState::BoundaryMatched {
                            // Augment `top_u`'s tree directly to `top_v` (exact 0 duality gap
                            // in the 2m boundary-twin reduction: twins pair at cost 0).
                            let root = self.regions[top_u as usize].tree_root;
                            self.flip_tree_to_root(top_u, top_v, edge_uv);
                            self.regions[top_u as usize].alt_state = AltState::Matched;
                            self.regions[top_v as usize].alt_state = AltState::Matched;
                            self.regions[top_v as usize].match_partner = top_u;
                            self.regions[top_v as usize].match_edge = edge_uv;
                            let shattered = self.shatter_tree(root, t);
                            for sr in shattered {
                                self.notify_plus_neighbors_of_stopped_region(
                                    sr, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w,
                                    ovr_gen, cur_ovr_gen, use_ovr,
                                );
                            }
                        } else {
                            // `top_v` is matched to `mate`: grow alternating tree `top_u -> top_v (-) -> mate (+)`.
                            let mate = self.regions[top_v as usize].match_partner;
                            let tree_root = self.regions[top_u as usize].tree_root;
                            debug_assert_ne!(mate, NONE);

                            self.regions[top_u as usize].tree_children.push(top_v);

                            let rv = &mut self.regions[top_v as usize];
                            rv.alt_state = AltState::Inner;
                            rv.tree_root = tree_root;
                            rv.tree_parent = top_u;
                            rv.tree_parent_edge = edge_uv;
                            rv.tree_children.clear();
                            rv.tree_children.push(mate);
                            rv.set_grow_rate(-1, t);

                            let rm = &mut self.regions[mate as usize];
                            rm.alt_state = AltState::Outer;
                            rm.tree_root = tree_root;
                            rm.tree_parent = top_v;
                            rm.tree_parent_edge = rm.match_edge;
                            rm.tree_children.clear();
                            rm.set_grow_rate(1, t);

                            self.schedule_inner_event(top_v, t);
                            self.emit_region_frontier(
                                mate, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w,
                                ovr_gen, cur_ovr_gen, use_ovr,
                            );
                        }
                    } else {
                        // Case 3b: `+` hits `+`!
                        let root_u = self.regions[top_u as usize].tree_root;
                        let root_v = self.regions[top_v as usize].tree_root;
                        if root_u != root_v {
                            // Different trees: augment & shatter both trees!
                            self.flip_tree_to_root(top_u, top_v, edge_uv);
                            self.flip_tree_to_root(top_v, top_u, edge_uv);
                            let sh_u = self.shatter_tree(root_u, t);
                            let sh_v = self.shatter_tree(root_v, t);
                            for sr in sh_u.into_iter().chain(sh_v) {
                                self.notify_plus_neighbors_of_stopped_region(
                                    sr, t, b_idx, g, adj_ptr, adj_edge, adj_nbr, prior_w, ovr_w,
                                    ovr_gen, cur_ovr_gen, use_ovr,
                                );
                            }
                        } else {
                            // Same tree: contract odd cycle into a blossom!
                            self.contract_blossom(
                                top_u, top_v, edge_uv, t, b_idx, g, adj_ptr, adj_edge, adj_nbr,
                                prior_w, ovr_w, ovr_gen, cur_ovr_gen, use_ovr,
                            );
                        }
                    }
                }
            }
        }

        // Record total dual weight (sum of shell radii across all atomic & blossom regions).
        let mut dual_sum = 0i64;
        for reg in &self.regions {
            dual_sum += reg.radius(last_t);
        }
        self.last_dual_weight_int = dual_sum;

        // Extract exact observable bitmask & optional CSR edge list from top-level matchings.
        let mut total_obs = base_obs;
        for rid in 0..(self.regions.len() as u32) {
            let reg = &self.regions[rid as usize];
            if reg.blossom_parent != NONE {
                continue;
            }
            match reg.alt_state {
                AltState::BoundaryMatched => {
                    let e = reg.match_edge;
                    if e.reg_u != NONE {
                        total_obs ^= e.obs_mask;
                        if let Some(ref mut list) = out_edges {
                            let ps = e.path_start as usize;
                            let pe = ps + (e.path_len as usize);
                            for &ei in &self.path_arena[ps..pe] {
                                list.push(ei as usize);
                            }
                        }
                        self.extract_region(rid, e.reg_u, &mut total_obs, out_edges.as_deref_mut());
                    }
                }
                AltState::Matched => {
                    let partner = reg.match_partner;
                    if partner != NONE && rid < partner {
                        let e = reg.match_edge;
                        let (ra, rb) = self.endpoints_for_regions(e, rid, partner);
                        total_obs ^= e.obs_mask;
                        if let Some(ref mut list) = out_edges {
                            let ps = e.path_start as usize;
                            let pe = ps + (e.path_len as usize);
                            for &ei in &self.path_arena[ps..pe] {
                                list.push(ei as usize);
                            }
                        }
                        self.extract_region(rid, ra, &mut total_obs, out_edges.as_deref_mut());
                        self.extract_region(partner, rb, &mut total_obs, out_edges.as_deref_mut());
                    }
                }
                _ => {}
            }
        }
        total_obs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantum::blossom_mwpm::solve_surface_code_mwpm;
    use crate::quantum::hypergraph_decoder::CircuitBeliefMatchingDecoder;
    use crate::quantum::stim_dem::{
        generate_rotated_surface_code_stim, try_compile_dem_from_stim_str,
    };

    /// Build CSR adjacency directly from an undirected weighted edge list `(u, v, w, obs)`.
    fn build_csr(
        num_nodes: usize,
        edges: &[(usize, usize, f32, u64)],
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<f32>, Vec<u64>) {
        let mut adj = vec![Vec::new(); num_nodes];
        let mut pw = Vec::with_capacity(edges.len());
        let mut obs = Vec::with_capacity(edges.len());
        for (ei, &(u, v, w, ob)) in edges.iter().enumerate() {
            pw.push(w);
            obs.push(ob);
            adj[u].push((ei as u32, v as u32));
            if v != num_nodes {
                adj[v].push((ei as u32, u as u32));
            }
        }
        let mut ptr = Vec::with_capacity(num_nodes + 1);
        let mut ae = Vec::new();
        let mut an = Vec::new();
        ptr.push(0);
        for u in 0..num_nodes {
            for &(ei, nb) in &adj[u] {
                ae.push(ei);
                an.push(nb);
            }
            ptr.push(ae.len() as u32);
        }
        (ptr, ae, an, pw, obs)
    }

    #[test]
    fn sparse_blossom_negative_atomic_dual_three_defect_line() {
        // 0 -(1)- 1 -(1)- 2, all connected to boundary (3) with weight 10.
        // Optimal matching: pair (0,1) [1] + 2->bnd [10] = 11 (or (1,2)+0->bnd = 11).
        // When solving, region 1 enters Inner and shrinks to negative dual radius!
        let edges = vec![
            (0, 1, 1.0, 1),
            (1, 2, 1.0, 2),
            (0, 3, 10.0, 4),
            (1, 3, 10.0, 8),
            (2, 3, 10.0, 16),
        ];
        let (ptr, ae, an, pw, obs) = build_csr(3, &edges);
        let mut ws = SparseBlossomWorkspace::new(3);
        let mut matched_edges = Vec::new();
        let mask = ws.solve_obs_and_edges(
            3,
            &[0, 1, 2],
            &ptr,
            &ae,
            &an,
            &obs,
            &pw,
            &[],
            &[],
            0,
            0,
            &mut matched_edges,
        );
        let cost: f32 = matched_edges.iter().map(|&e| pw[e]).sum();
        assert!((cost - 11.0).abs() < 1e-3, "expected cost 11.0, got {cost} (edges={matched_edges:?})");
        assert!(mask == (1 | 16) || mask == (2 | 4), "unexpected mask {mask}");
    }

    #[test]
    fn sparse_blossom_odd_cycle_blossom_contraction_and_expansion() {
        // Triangle 0-1-2 (weights 2, 2, 2) with 3-4-5 triangle attached via 0-3 (weight 1)
        // and boundary weight 20 on all nodes.
        let edges = vec![
            (0, 1, 2.0, 1),
            (1, 2, 2.0, 2),
            (2, 0, 2.0, 4),
            (0, 3, 1.0, 8),
            (3, 4, 2.0, 16),
            (4, 5, 2.0, 32),
            (5, 3, 2.0, 64),
            (0, 6, 20.0, 128),
            (1, 6, 20.0, 256),
            (2, 6, 20.0, 512),
            (3, 6, 20.0, 1024),
            (4, 6, 20.0, 2048),
            (5, 6, 20.0, 4096),
        ];
        let (ptr, ae, an, pw, obs) = build_csr(6, &edges);
        let mut ws = SparseBlossomWorkspace::new(6);
        let mut matched_edges = Vec::new();
        let _mask = ws.solve_obs_and_edges(
            6,
            &[0, 1, 2, 3, 4, 5],
            &ptr,
            &ae,
            &an,
            &obs,
            &pw,
            &[],
            &[],
            0,
            0,
            &mut matched_edges,
        );
        // Optimal matching: (0,3) [1] + (1,2) [2] + (4,5) [2] = 5.0
        let cost: f32 = matched_edges.iter().map(|&e| pw[e]).sum();
        assert!((cost - 5.0).abs() < 1e-3, "expected cost 5.0, got {cost} (edges={matched_edges:?})");
    }

    #[test]
    fn sparse_blossom_matches_dense_blossom_on_200_random_graphs() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            0.5 + 10.0 * (((z >> 40) as f32) / ((1u32 << 24) as f32))
        };

        for trial in 0..200 {
            let m = 2 + (trial % 13);
            let mut pair = vec![vec![0.0f32; m]; m];
            let mut bnd = vec![0.0f32; m];
            let mut edges = Vec::new();
            for i in 0..m {
                let bw = 1.0 + 4.0 * (next_f() / 10.5);
                bnd[i] = (quantize_even_weight(bw) as f32) / (2.0 * WEIGHT_HALF_SCALE);
                edges.push((i, m, bnd[i], 1u64 << (i % 60)));
                for j in (i + 1)..m {
                    let w = next_f();
                    let wq = (quantize_even_weight(w) as f32) / (2.0 * WEIGHT_HALF_SCALE);
                    pair[i][j] = wq;
                    pair[j][i] = wq;
                    edges.push((i, j, wq, 1u64 << ((i * 7 + j) % 60)));
                }
            }
            let (ptr, ae, an, pw, obs) = build_csr(m, &edges);
            let defects: Vec<usize> = (0..m).collect();
            let mut ws = SparseBlossomWorkspace::new(m);
            let mut matched = Vec::new();
            let _sm = ws.solve_obs_and_edges(
                m, &defects, &ptr, &ae, &an, &obs, &pw, &[], &[], 0, 0, &mut matched,
            );
            let s_cost: f32 = matched.iter().map(|&e| pw[e]).sum();

            let dense_p = solve_surface_code_mwpm(&pair, &bnd);
            let mut d_cost = 0.0f32;
            for i in 0..m {
                match dense_p[i] {
                    None => d_cost += bnd[i],
                    Some(j) if i < j => d_cost += pair[i][j],
                    _ => {}
                }
            }
            assert!(
                (s_cost - d_cost).abs() < 1e-2,
                "trial {trial} (m={m}): sparse_blossom={s_cost:.4} != dense={d_cost:.4} | bnd={bnd:?} pair={pair:?} matched={matched:?}"
            );
        }
    }

    #[test]
    fn sparse_blossom_matches_dense_blossom_on_surface_codes_d3_to_d15() {
        let mut seed = 0x5A5A_7777_ABCD_0001u64;
        let mut next_u = || -> u64 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        for &d in &[3usize, 5, 7, 9, 11, 13, 15] {
            for &p in &[0.003f64, 0.005f64] {
                let stim = generate_rotated_surface_code_stim(d, d, p);
                let dem = try_compile_dem_from_stim_str(&stim, None).unwrap();
                let dec = CircuitBeliefMatchingDecoder::from_dem(&dem, 10, 0.65);
                let n_shots = if d <= 9 { 40 } else { 20 };
                let (syns, _) = dem.sample_synthetic_shots(&[], n_shots, 0x2000 + d as u64);
                let mut sb_ws = SparseBlossomWorkspace::new(dec.num_prim);
                let mut dense_ws = dec.make_mwpm_workspace();

                for (s, syn) in syns.iter().enumerate() {
                    if !syn.iter().any(|&b| b) {
                        continue;
                    }
                    let base_flip =
                        dec.project_post_llr_f32(syn, &dec.he_prior_llr_f32, &mut dense_ws);
                    for w in &mut dense_ws.edge_w {
                        let jitter =
                            0.8 + 0.4 * (((next_u() >> 40) as f32) / ((1u32 << 24) as f32));
                        let q = (quantize_even_weight((*w * jitter).max(1e-3)) as f32)
                            / (2.0 * WEIGHT_HALF_SCALE);
                        *w = q;
                    }
                    let defects = dense_ws.defects.clone();
                    if defects.is_empty() {
                        continue;
                    }
                    let np = dec.num_prim;
                    let m = defects.len();
                    // Dense exact reference
                    let mut pair_d = vec![vec![1e9f32; m]; m];
                    let mut pair_obs = vec![vec![0u64; m]; m];
                    let mut bnd_d = vec![1e9f32; m];
                    let mut bnd_obs = vec![0u64; m];
                    #[derive(Copy, Clone, PartialEq)]
                    struct Item {
                        c: f32,
                        n: usize,
                    }
                    impl Eq for Item {}
                    impl Ord for Item {
                        fn cmp(&self, o: &Self) -> Ordering {
                            o.c.total_cmp(&self.c)
                        }
                    }
                    impl PartialOrd for Item {
                        fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                            Some(self.cmp(o))
                        }
                    }
                    let mut dist = vec![1e9f32; np + 1];
                    let mut obs_a = vec![0u64; np + 1];
                    let mut heap = BinaryHeap::new();
                    for i in 0..m {
                        dist.fill(1e9f32);
                        obs_a.fill(0);
                        dist[defects[i]] = 0.0;
                        heap.clear();
                        heap.push(Item {
                            c: 0.0,
                            n: defects[i],
                        });
                        while let Some(Item { c, n }) = heap.pop() {
                            if c > dist[n] || n == np {
                                continue;
                            }
                            let st = dec.prim_adj_ptr[n] as usize;
                            let en = dec.prim_adj_ptr[n + 1] as usize;
                            for idx in st..en {
                                let ei = dec.prim_adj_edge[idx] as usize;
                                let nxt = dec.prim_adj_nbr[idx] as usize;
                                let nc = c + dense_ws.edge_w[ei];
                                if nc < dist[nxt] {
                                    dist[nxt] = nc;
                                    obs_a[nxt] = obs_a[n] ^ dec.prim_edge_obs_masks[ei];
                                    heap.push(Item { c: nc, n: nxt });
                                }
                            }
                        }
                        bnd_d[i] = dist[np];
                        bnd_obs[i] = obs_a[np];
                        pair_d[i][i] = 0.0;
                        for j in (i + 1)..m {
                            pair_d[i][j] = dist[defects[j]];
                            pair_d[j][i] = dist[defects[j]];
                            pair_obs[i][j] = obs_a[defects[j]];
                            pair_obs[j][i] = obs_a[defects[j]];
                        }
                    }
                    let dense_p = solve_surface_code_mwpm(&pair_d, &bnd_d);
                    let mut dense_obs = base_flip as u64;
                    let mut dense_cost = 0.0f32;
                    for i in 0..m {
                        match dense_p[i] {
                            None => {
                                dense_obs ^= bnd_obs[i];
                                dense_cost += bnd_d[i];
                            }
                            Some(j) if i < j => {
                                dense_obs ^= pair_obs[i][j];
                                dense_cost += pair_d[i][j];
                            }
                            _ => {}
                        }
                    }

                    let mut matched_e = Vec::new();
                    let sb_obs = sb_ws.solve_obs_and_edges(
                        np,
                        &defects,
                        &dec.prim_adj_ptr,
                        &dec.prim_adj_edge,
                        &dec.prim_adj_nbr,
                        &dec.prim_edge_obs_masks,
                        &dense_ws.edge_w,
                        &[],
                        &[],
                        0,
                        base_flip as u64,
                        &mut matched_e,
                    );
                    let sb_cost: f32 = matched_e.iter().map(|&e| dense_ws.edge_w[e]).sum();
                    assert!(
                        (sb_cost - dense_cost).abs() < 1e-2,
                        "d={d} p={p} shot={s} (m={m}): sb_cost={sb_cost:.4} != dense_cost={dense_cost:.4}"
                    );
                    assert_eq!(
                        sb_obs, dense_obs,
                        "d={d} p={p} shot={s} (m={m}): sb_obs={sb_obs} != dense_obs={dense_obs}"
                    );
                }
            }
        }
    }
}
