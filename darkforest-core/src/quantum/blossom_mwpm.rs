//! **Exact Zero-Dependency Pure-Rust Edmonds' Weighted Blossom MWPM Solver**.
//!
//! Solves **Exact Minimum-Weight Perfect Matching** on arbitrary general (non-bipartite)
//! graphs with `N` vertices (even `N`), and provides `solve_surface_code_mwpm` /
//! `solve_surface_code_mwpm_ws` for arbitrary-distance (`d = 3, 5, 7, 9, ...`) 3D
//! space-time surface code decoding via the exact `2m`-vertex boundary-twin reduction.
//!
//! Uses flat reusable buffers in `BlossomWorkspace` so steady-state calls perform
//! zero heap allocations for any component size `<=` previous peak.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, Default)]
struct BEdge {
    u: usize,
    v: usize,
    w: i64,
}

/// Reusable flat scratch workspace for Edmonds' Weighted Blossom solver.
/// Eliminates per-call `Vec<Vec<...>>` heap allocation churn.
#[derive(Clone, Debug, Default)]
pub struct BlossomWorkspace {
    cap: usize,
    g: Vec<BEdge>,
    lab: Vec<i64>,
    mat: Vec<usize>,
    slack: Vec<usize>,
    st: Vec<usize>,
    pa: Vec<usize>,
    flower_from: Vec<usize>,
    s_state: Vec<i32>,
    vis: Vec<usize>,
    flower: Vec<Vec<usize>>,
    q: VecDeque<usize>,
    child_buf: Vec<usize>,
    w_flat: Vec<i64>,
    mate_buf: Vec<Option<usize>>,
    vis_timer: usize,
}

impl BlossomWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_cap(&mut self, max_n: usize) {
        if max_n > self.cap {
            let new_cap = max_n.next_power_of_two().max(64);
            let sq = new_cap * new_cap;
            self.g.resize(sq, BEdge::default());
            self.flower_from.resize(sq, 0);
            self.lab.resize(new_cap, 0);
            self.mat.resize(new_cap, 0);
            self.slack.resize(new_cap, 0);
            self.st.resize(new_cap, 0);
            self.pa.resize(new_cap, 0);
            self.s_state.resize(new_cap, 0);
            self.vis.resize(new_cap, 0);
            self.flower.resize_with(new_cap, Vec::new);
            self.cap = new_cap;
        }
    }

    /// Solve maximum-weight general-graph matching on `n` vertices (0-indexed) using a
    /// flat row-major `n * n` weight slice `w_in[u * n + v]`.
    pub fn max_weight_matching_flat(&mut self, n: usize, w_in: &[i64], out_mate: &mut Vec<Option<usize>>) {
        out_mate.clear();
        if n == 0 {
            return;
        }
        let max_n = 2 * n + 2;
        self.ensure_cap(max_n);
        let stride = self.cap;

        let mut max_w = 0i64;
        for i in 1..=n {
            let row_off = i * stride;
            let in_off = (i - 1) * n;
            for j in 1..=n {
                let w = if i == j { 0 } else { w_in[in_off + (j - 1)] };
                self.g[row_off + j] = BEdge { u: i, v: j, w };
                if w > max_w {
                    max_w = w;
                }
            }
        }

        let mut n_x = n;
        for u in 1..=n {
            self.lab[u] = max_w;
            self.mat[u] = 0;
            self.slack[u] = 0;
            self.st[u] = u;
            self.pa[u] = 0;
            self.s_state[u] = -1;
            self.flower[u].clear();
            let row_off = u * stride;
            self.flower_from[row_off + 1..=row_off + n].fill(0);
            self.flower_from[row_off + u] = u;
        }
        for u in (n + 1)..max_n {
            self.mat[u] = 0;
            self.st[u] = 0;
            self.pa[u] = 0;
            self.slack[u] = 0;
            self.s_state[u] = -1;
            self.flower[u].clear();
        }
        self.q.clear();

        #[inline(always)]
        fn e_delta(e: BEdge, lab: &[i64]) -> i64 {
            lab[e.u] + lab[e.v] - e.w * 2
        }

        #[inline(always)]
        fn update_slack(u: usize, x: usize, stride: usize, slack: &mut [usize], lab: &[i64], g: &[BEdge]) {
            let sx = slack[x];
            if sx == 0 || e_delta(g[u * stride + x], lab) < e_delta(g[sx * stride + x], lab) {
                slack[x] = u;
            }
        }

        fn set_slack(
            x: usize,
            n: usize,
            stride: usize,
            st: &[usize],
            s_state: &[i32],
            slack: &mut [usize],
            lab: &[i64],
            g: &[BEdge],
        ) {
            slack[x] = 0;
            for u in 1..=n {
                if g[u * stride + x].w > 0 && st[u] != x && s_state[st[u]] == 0 {
                    update_slack(u, x, stride, slack, lab, g);
                }
            }
        }

        fn q_push(x: usize, n: usize, flower: &[Vec<usize>], q: &mut VecDeque<usize>) {
            if x <= n {
                q.push_back(x);
            } else {
                for &ch in &flower[x] {
                    q_push(ch, n, flower, q);
                }
            }
        }

        fn set_st(x: usize, b: usize, n: usize, st: &mut [usize], flower: &[Vec<usize>]) {
            st[x] = b;
            if x > n {
                let len = flower[x].len();
                for i in 0..len {
                    let ch = flower[x][i];
                    set_st(ch, b, n, st, flower);
                }
            }
        }

        fn get_pr(b: usize, xr: usize, flower: &mut [Vec<usize>]) -> usize {
            let pr = flower[b].iter().position(|&v| v == xr).unwrap();
            if pr % 2 == 1 {
                flower[b][1..].reverse();
                flower[b].len() - pr
            } else {
                pr
            }
        }

        fn set_match(
            u: usize,
            v: usize,
            n: usize,
            stride: usize,
            mat: &mut [usize],
            flower: &mut [Vec<usize>],
            flower_from: &[usize],
            g: &[BEdge],
        ) {
            let e = g[u * stride + v];
            mat[u] = e.v;
            if u > n {
                let xr = flower_from[u * stride + e.u];
                let pr = get_pr(u, xr, flower);
                for i in 0..pr {
                    let a = flower[u][i];
                    let b = flower[u][i ^ 1];
                    set_match(a, b, n, stride, mat, flower, flower_from, g);
                }
                set_match(xr, v, n, stride, mat, flower, flower_from, g);
                flower[u].rotate_left(pr);
            }
        }

        fn augment(
            mut u: usize,
            mut v: usize,
            n: usize,
            stride: usize,
            mat: &mut [usize],
            pa: &[usize],
            st: &[usize],
            flower: &mut [Vec<usize>],
            flower_from: &[usize],
            g: &[BEdge],
        ) {
            loop {
                let xnv = st[mat[u]];
                set_match(u, v, n, stride, mat, flower, flower_from, g);
                if xnv == 0 {
                    return;
                }
                let p = st[pa[xnv]];
                set_match(xnv, p, n, stride, mat, flower, flower_from, g);
                u = p;
                v = xnv;
            }
        }

        fn get_lca(
            mut u: usize,
            mut v: usize,
            st: &[usize],
            mat: &[usize],
            pa: &[usize],
            vis: &mut [usize],
            vis_timer: &mut usize,
        ) -> usize {
            *vis_timer += 1;
            let t = *vis_timer;
            while u != 0 || v != 0 {
                if u != 0 {
                    if vis[u] == t {
                        return u;
                    }
                    vis[u] = t;
                    u = st[mat[u]];
                    if u != 0 {
                        u = st[pa[u]];
                    }
                }
                std::mem::swap(&mut u, &mut v);
            }
            0
        }

        #[allow(clippy::too_many_arguments)]
        fn add_blossom(
            u: usize,
            lca: usize,
            v: usize,
            n: usize,
            stride: usize,
            n_x: &mut usize,
            lab: &mut [i64],
            s_state: &mut [i32],
            mat: &mut [usize],
            pa: &mut [usize],
            st: &mut [usize],
            slack: &mut [usize],
            flower: &mut [Vec<usize>],
            flower_from: &mut [usize],
            g: &mut [BEdge],
            q: &mut VecDeque<usize>,
        ) {
            let mut b = n + 1;
            while b <= *n_x && st[b] != 0 {
                b += 1;
            }
            if b > *n_x {
                *n_x += 1;
            }
            lab[b] = 0;
            s_state[b] = 0;
            mat[b] = mat[lca];
            flower[b].clear();
            flower[b].push(lca);

            let mut x = u;
            while x != lca {
                let y = st[mat[x]];
                flower[b].push(x);
                flower[b].push(y);
                q_push(y, n, flower, q);
                x = st[pa[y]];
            }
            flower[b][1..].reverse();
            let mut x = v;
            while x != lca {
                let y = st[mat[x]];
                flower[b].push(x);
                flower[b].push(y);
                q_push(y, n, flower, q);
                x = st[pa[y]];
            }

            set_st(b, b, n, st, flower);
            let b_row = b * stride;
            for x in 1..=*n_x {
                g[b_row + x].w = 0;
                g[x * stride + b].w = 0;
            }
            flower_from[b_row + 1..=b_row + n].fill(0);

            let flen = flower[b].len();
            for i in 0..flen {
                let xs = flower[b][i];
                let xs_row = xs * stride;
                for x in 1..=*n_x {
                    if g[b_row + x].w == 0 || e_delta(g[xs_row + x], lab) < e_delta(g[b_row + x], lab)
                    {
                        g[b_row + x] = g[xs_row + x];
                        g[x * stride + b] = g[x * stride + xs];
                    }
                }
                for x in 1..=n {
                    if flower_from[xs_row + x] != 0 {
                        flower_from[b_row + x] = xs;
                    }
                }
            }
            set_slack(b, n, stride, st, s_state, slack, lab, g);
        }

        #[allow(clippy::too_many_arguments)]
        fn expand_blossom(
            b: usize,
            n: usize,
            stride: usize,
            lab: &[i64],
            s_state: &mut [i32],
            pa: &mut [usize],
            st: &mut [usize],
            slack: &mut [usize],
            flower: &mut [Vec<usize>],
            flower_from: &[usize],
            g: &[BEdge],
            q: &mut VecDeque<usize>,
            child_buf: &mut Vec<usize>,
        ) {
            child_buf.clear();
            child_buf.extend_from_slice(&flower[b]);
            for &ch in child_buf.iter() {
                set_st(ch, ch, n, st, flower);
            }
            let xr = flower_from[b * stride + g[b * stride + pa[b]].u];
            let pr = get_pr(b, xr, flower);
            let mut i = 0;
            while i < pr {
                let xs = flower[b][i];
                let xns = flower[b][i + 1];
                pa[xs] = g[xns * stride + xs].u;
                s_state[xs] = 1;
                s_state[xns] = 0;
                slack[xs] = 0;
                set_slack(xns, n, stride, st, s_state, slack, lab, g);
                q_push(xns, n, flower, q);
                i += 2;
            }
            s_state[xr] = 1;
            pa[xr] = pa[b];
            for i in (pr + 1)..flower[b].len() {
                let xs = flower[b][i];
                s_state[xs] = -1;
                set_slack(xs, n, stride, st, s_state, slack, lab, g);
            }
            st[b] = 0;
        }

        #[allow(clippy::too_many_arguments)]
        fn on_found_edge(
            e: BEdge,
            n: usize,
            stride: usize,
            n_x: &mut usize,
            lab: &mut [i64],
            s_state: &mut [i32],
            mat: &mut [usize],
            pa: &mut [usize],
            st: &mut [usize],
            slack: &mut [usize],
            vis: &mut [usize],
            vis_timer: &mut usize,
            flower: &mut [Vec<usize>],
            flower_from: &mut [usize],
            g: &mut [BEdge],
            q: &mut VecDeque<usize>,
        ) -> bool {
            let u = st[e.u];
            let v = st[e.v];
            if s_state[v] == -1 {
                pa[v] = e.u;
                s_state[v] = 1;
                let nu = st[mat[v]];
                slack[v] = 0;
                slack[nu] = 0;
                s_state[nu] = 0;
                q_push(nu, n, flower, q);
            } else if s_state[v] == 0 {
                let lca = get_lca(u, v, st, mat, pa, vis, vis_timer);
                if lca == 0 {
                    augment(u, v, n, stride, mat, pa, st, flower, flower_from, g);
                    augment(v, u, n, stride, mat, pa, st, flower, flower_from, g);
                    return true;
                } else {
                    add_blossom(
                        u, lca, v, n, stride, n_x, lab, s_state, mat, pa, st, slack, flower,
                        flower_from, g, q,
                    );
                }
            }
            false
        }

        // Main augmenting loop
        loop {
            for i in 1..=n_x {
                self.s_state[i] = -1;
                self.slack[i] = 0;
            }
            self.q.clear();
            for x in 1..=n_x {
                if self.st[x] == x && self.mat[x] == 0 {
                    self.pa[x] = 0;
                    self.s_state[x] = 0;
                    q_push(x, n, &self.flower, &mut self.q);
                }
            }
            if self.q.is_empty() {
                break;
            }

            let mut augmented = false;
            'search: loop {
                while let Some(u) = self.q.pop_front() {
                    if self.s_state[self.st[u]] == 1 {
                        continue;
                    }
                    let u_row = u * stride;
                    for v in 1..=n {
                        let e = self.g[u_row + v];
                        if e.w > 0 && self.st[u] != self.st[v] {
                            if e_delta(e, &self.lab) == 0 {
                                if on_found_edge(
                                    e,
                                    n,
                                    stride,
                                    &mut n_x,
                                    &mut self.lab,
                                    &mut self.s_state,
                                    &mut self.mat,
                                    &mut self.pa,
                                    &mut self.st,
                                    &mut self.slack,
                                    &mut self.vis,
                                    &mut self.vis_timer,
                                    &mut self.flower,
                                    &mut self.flower_from,
                                    &mut self.g,
                                    &mut self.q,
                                ) {
                                    augmented = true;
                                    break 'search;
                                }
                            } else {
                                update_slack(
                                    u,
                                    self.st[v],
                                    stride,
                                    &mut self.slack,
                                    &self.lab,
                                    &self.g,
                                );
                            }
                        }
                    }
                }

                let mut d = i64::MAX;
                for b in (n + 1)..=n_x {
                    if self.st[b] == b && self.s_state[b] == 1 {
                        d = d.min(self.lab[b] / 2);
                    }
                }
                for x in 1..=n_x {
                    if self.st[x] == x && self.slack[x] != 0 {
                        let e = self.g[self.slack[x] * stride + x];
                        if self.s_state[x] == -1 {
                            d = d.min(e_delta(e, &self.lab));
                        } else if self.s_state[x] == 0 {
                            d = d.min(e_delta(e, &self.lab) / 2);
                        }
                    }
                }
                for u in 1..=n {
                    if self.s_state[self.st[u]] == 0 {
                        if self.lab[u] <= d {
                            break 'search;
                        }
                        self.lab[u] -= d;
                    } else if self.s_state[self.st[u]] == 1 {
                        self.lab[u] += d;
                    }
                }
                for b in (n + 1)..=n_x {
                    if self.st[b] == b {
                        if self.s_state[self.st[b]] == 0 {
                            self.lab[b] += d * 2;
                        } else if self.s_state[self.st[b]] == 1 {
                            self.lab[b] -= d * 2;
                        }
                    }
                }
                self.q.clear();
                for x in 1..=n_x {
                    let sx = self.slack[x];
                    if self.st[x] == x && sx != 0 && self.st[sx] != x {
                        let e = self.g[sx * stride + x];
                        if e_delta(e, &self.lab) == 0
                            && on_found_edge(
                                e,
                                n,
                                stride,
                                &mut n_x,
                                &mut self.lab,
                                &mut self.s_state,
                                &mut self.mat,
                                &mut self.pa,
                                &mut self.st,
                                &mut self.slack,
                                &mut self.vis,
                                &mut self.vis_timer,
                                &mut self.flower,
                                &mut self.flower_from,
                                &mut self.g,
                                &mut self.q,
                            )
                        {
                            augmented = true;
                            break 'search;
                        }
                    }
                }
                for b in (n + 1)..=n_x {
                    if self.st[b] == b && self.s_state[b] == 1 && self.lab[b] == 0 {
                        expand_blossom(
                            b,
                            n,
                            stride,
                            &self.lab,
                            &mut self.s_state,
                            &mut self.pa,
                            &mut self.st,
                            &mut self.slack,
                            &mut self.flower,
                            &self.flower_from,
                            &self.g,
                            &mut self.q,
                            &mut self.child_buf,
                        );
                    }
                }
            }

            if !augmented {
                break;
            }
        }

        out_mate.reserve(n);
        for u in 1..=n {
            let m = self.mat[u];
            out_mate.push(if m != 0 { Some(m - 1) } else { None });
        }
    }

    /// Zero-allocation exact surface-code MWPM using a caller-owned `BlossomWorkspace`.
    pub fn solve_surface_code_2d(
        &mut self,
        pair_dist: &[Vec<f32>],
        bnd_dist: &[f32],
        out_partner: &mut Vec<Option<usize>>,
    ) {
        let m = bnd_dist.len();
        out_partner.clear();
        if m == 0 {
            return;
        }
        if m == 1 {
            out_partner.push(None);
            return;
        }
        if m == 2 {
            if pair_dist[0][1] <= bnd_dist[0] + bnd_dist[1] {
                out_partner.push(Some(1));
                out_partner.push(Some(0));
            } else {
                out_partner.push(None);
                out_partner.push(None);
            }
            return;
        }
        let scale = 1000.0f64;
        let mut max_cost = 1i64;
        for i in 0..m {
            max_cost = max_cost.max((bnd_dist[i] as f64 * scale).round() as i64);
            let row = &pair_dist[i];
            for j in (i + 1)..m {
                max_cost = max_cost.max((row[j] as f64 * scale).round() as i64);
            }
        }
        let big = max_cost * ((m as i64) * 4 + 20) + 1000;
        let n = 2 * m;
        self.w_flat.clear();
        self.w_flat.resize(n * n, 0);
        for i in 0..m {
            let row = &pair_dist[i];
            for j in (i + 1)..m {
                let c = (row[j] as f64 * scale).round() as i64;
                let val = (big - c).max(1);
                self.w_flat[i * n + j] = val;
                self.w_flat[j * n + i] = val;
            }
            let cb = (bnd_dist[i] as f64 * scale).round() as i64;
            let val_b = (big - cb).max(1);
            self.w_flat[i * n + (m + i)] = val_b;
            self.w_flat[(m + i) * n + i] = val_b;
        }
        for i in 0..m {
            for j in (i + 1)..m {
                self.w_flat[(m + i) * n + (m + j)] = big;
                self.w_flat[(m + j) * n + (m + i)] = big;
            }
        }
        let mut mate_buf = std::mem::take(&mut self.mate_buf);
        let w_flat = std::mem::take(&mut self.w_flat);
        self.max_weight_matching_flat(n, &w_flat, &mut mate_buf);
        self.w_flat = w_flat;
        debug_assert!(
            mate_buf.iter().all(|x| x.is_some()),
            "Blossom failed to find a complete perfect matching for n={n}"
        );
        out_partner.reserve(m);
        for i in 0..m {
            match mate_buf[i] {
                Some(j) if j < m => out_partner.push(Some(j)),
                _ => out_partner.push(None),
            }
        }
        self.mate_buf = mate_buf;
    }

    /// Zero-allocation exact surface-code MWPM using the `2m`-vertex boundary-twin reduction.
    pub fn solve_surface_code_flat(
        &mut self,
        m: usize,
        pair_dist: &[f32],
        bnd_dist: &[f32],
        out_partner: &mut Vec<Option<usize>>,
    ) {
        out_partner.clear();
        if m == 0 {
            return;
        }
        if m == 1 {
            out_partner.push(None);
            return;
        }
        if m == 2 {
            if pair_dist[1] <= bnd_dist[0] + bnd_dist[1] {
                out_partner.push(Some(1));
                out_partner.push(Some(0));
            } else {
                out_partner.push(None);
                out_partner.push(None);
            }
            return;
        }

        let scale = 1000.0f64;
        let mut max_cost = 1i64;
        for i in 0..m {
            max_cost = max_cost.max((bnd_dist[i] as f64 * scale).round() as i64);
            let row = i * m;
            for j in (i + 1)..m {
                max_cost = max_cost.max((pair_dist[row + j] as f64 * scale).round() as i64);
            }
        }
        let big = max_cost * ((m as i64) * 4 + 20) + 1000;
        let n = 2 * m;
        self.w_flat.clear();
        self.w_flat.resize(n * n, 0);

        for i in 0..m {
            let pro = i * m;
            for j in (i + 1)..m {
                let c = (pair_dist[pro + j] as f64 * scale).round() as i64;
                let val = (big - c).max(1);
                self.w_flat[i * n + j] = val;
                self.w_flat[j * n + i] = val;
            }
            let cb = (bnd_dist[i] as f64 * scale).round() as i64;
            let val_b = (big - cb).max(1);
            self.w_flat[i * n + (m + i)] = val_b;
            self.w_flat[(m + i) * n + i] = val_b;
        }
        for i in 0..m {
            for j in (i + 1)..m {
                self.w_flat[(m + i) * n + (m + j)] = big;
                self.w_flat[(m + j) * n + (m + i)] = big;
            }
        }

        let mut mate_buf = std::mem::take(&mut self.mate_buf);
        let w_flat = std::mem::take(&mut self.w_flat);
        self.max_weight_matching_flat(n, &w_flat, &mut mate_buf);
        self.w_flat = w_flat;
        debug_assert!(
            mate_buf.iter().all(|x| x.is_some()),
            "Blossom failed to find a complete perfect matching for n={n}"
        );
        out_partner.reserve(m);
        for i in 0..m {
            match mate_buf[i] {
                Some(j) if j < m => out_partner.push(Some(j)),
                _ => out_partner.push(None),
            }
        }
        self.mate_buf = mate_buf;
    }
}

/// Classic 1-indexed `O(N^3)` Primal-Dual Maximum-Weight General-Graph Matching
/// (Edmonds' Weighted Blossom algorithm).
///
/// Input: `n` vertices (0-indexed), symmetric non-negative integer weights `w_in[u][v]`.
/// Returns `mate[0..n]` (`mate[u] = Some(v)` if matched).
pub fn max_weight_matching_general(n: usize, w_in: &[Vec<i64>]) -> Vec<Option<usize>> {
    if n == 0 {
        return Vec::new();
    }
    let mut flat = Vec::with_capacity(n * n);
    for row in w_in.iter().take(n) {
        flat.extend_from_slice(&row[..n]);
    }
    let mut ws = BlossomWorkspace::new();
    let mut mate = Vec::new();
    ws.max_weight_matching_flat(n, &flat, &mut mate);
    mate
}

/// **Exact Surface-Code Minimum-Weight Perfect Matching** for `m` fired defects
/// with pairwise shortest-path distances `pair_dist[i][j]` and boundary distances `bnd_dist[i]`.
pub fn solve_surface_code_mwpm(pair_dist: &[Vec<f32>], bnd_dist: &[f32]) -> Vec<Option<usize>> {
    let mut ws = BlossomWorkspace::new();
    let mut out = Vec::new();
    solve_surface_code_mwpm_ws(pair_dist, bnd_dist, &mut ws, &mut out);
    out
}

/// Zero-allocation exact surface-code MWPM using a caller-owned `BlossomWorkspace`.
pub fn solve_surface_code_mwpm_ws(
    pair_dist: &[Vec<f32>],
    bnd_dist: &[f32],
    ws: &mut BlossomWorkspace,
    out_partner: &mut Vec<Option<usize>>,
) {
    ws.solve_surface_code_2d(pair_dist, bnd_dist, out_partner);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blossom_mwpm_matches_exact_bitmask_dp_on_non_bipartite_surface_code_instances() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            1.0 + 15.0 * (((z >> 40) as f32) / ((1u32 << 24) as f32))
        };

        let m = 10usize;
        let mut ws = BlossomWorkspace::new();
        let mut partner = Vec::new();
        for _ in 0..10 {
            let mut pair = vec![vec![0.0f32; m]; m];
            let mut bnd = vec![0.0f32; m];
            for i in 0..m {
                bnd[i] = next_f();
                for j in (i + 1)..m {
                    let d = next_f();
                    pair[i][j] = d;
                    pair[j][i] = d;
                }
            }

            let states = 1usize << m;
            let mut dp = vec![f32::INFINITY; states];
            dp[0] = 0.0;
            for mask in 1..states {
                let first = mask.trailing_zeros() as usize;
                let rest = mask ^ (1 << first);
                dp[mask] = dp[mask].min(bnd[first] + dp[rest]);
                let mut sub = rest;
                while sub != 0 {
                    let second = sub.trailing_zeros() as usize;
                    sub &= sub - 1;
                    dp[mask] = dp[mask].min(pair[first][second] + dp[rest ^ (1 << second)]);
                }
            }
            let exact_w = dp[states - 1];

            solve_surface_code_mwpm_ws(&pair, &bnd, &mut ws, &mut partner);
            let mut blossom_w = 0.0f32;
            for i in 0..m {
                match partner[i] {
                    None => blossom_w += bnd[i],
                    Some(j) if i < j => {
                        assert_eq!(partner[j], Some(i));
                        blossom_w += pair[i][j];
                    }
                    Some(j) => assert_eq!(partner[j], Some(i)),
                }
            }
            assert!(
                (blossom_w - exact_w).abs() < 1e-2,
                "Blossom MWPM mismatch: blossom={blossom_w:.4}, exact={exact_w:.4}"
            );
        }
    }
}
