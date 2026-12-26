//! **Exact Zero-Dependency Pure-Rust Edmonds' Weighted Blossom MWPM Solver**.
//!
//! Solves **Exact Minimum-Weight Perfect Matching** on arbitrary general (non-bipartite)
//! graphs with `N` vertices (even `N`), and provides `solve_surface_code_mwpm` for
//! arbitrary-distance (`d = 3, 5, 7, 9, ...`) 3D space-time surface code decoding via
//! the exact `2m`-vertex boundary-twin reduction.
//!
//! Uses the classic `O(N^3)` primal-dual Edmonds Weighted Blossom algorithm (matching
//! Blossom V / PyMatching global optimality with zero external dependencies).

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, Default)]
struct BEdge {
    u: usize,
    v: usize,
    w: i64,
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
    let max_n = 2 * n + 2;
    let mut g = vec![vec![BEdge::default(); max_n]; max_n];
    let mut max_w = 0i64;
    for i in 1..=n {
        for j in 1..=n {
            g[i][j] = BEdge {
                u: i,
                v: j,
                w: if i == j { 0 } else { w_in[i - 1][j - 1] },
            };
            if i != j && w_in[i - 1][j - 1] > max_w {
                max_w = w_in[i - 1][j - 1];
            }
        }
    }

    let mut n_x = n;
    let mut lab = vec![0i64; max_n];
    for u in 1..=n {
        lab[u] = max_w;
    }

    let mut mat = vec![0usize; max_n];
    let mut slack = vec![0usize; max_n];
    let mut st = vec![0usize; max_n];
    let mut pa = vec![0usize; max_n];
    let mut flower_from = vec![vec![0usize; max_n]; max_n];
    let mut s_state = vec![0i32; max_n];
    let mut vis = vec![0usize; max_n];
    let mut flower: Vec<Vec<usize>> = vec![Vec::new(); max_n];
    let mut q: VecDeque<usize> = VecDeque::new();
    let mut vis_timer = 0usize;

    for u in 1..=n {
        st[u] = u;
        flower_from[u][u] = u;
    }

    #[inline]
    fn e_delta(e: BEdge, lab: &[i64]) -> i64 {
        lab[e.u] + lab[e.v] - e.w * 2
    }

    fn update_slack(u: usize, x: usize, slack: &mut [usize], lab: &[i64], g: &[Vec<BEdge>]) {
        if slack[x] == 0 || e_delta(g[u][x], lab) < e_delta(g[slack[x]][x], lab) {
            slack[x] = u;
        }
    }

    fn set_slack(
        x: usize,
        n: usize,
        st: &[usize],
        s_state: &[i32],
        slack: &mut [usize],
        lab: &[i64],
        g: &[Vec<BEdge>],
    ) {
        slack[x] = 0;
        for u in 1..=n {
            if g[u][x].w > 0 && st[u] != x && s_state[st[u]] == 0 {
                update_slack(u, x, slack, lab, g);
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
            let children = flower[x].clone();
            for ch in children {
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
        mat: &mut [usize],
        flower: &mut [Vec<usize>],
        flower_from: &[Vec<usize>],
        g: &[Vec<BEdge>],
    ) {
        mat[u] = g[u][v].v;
        if u > n {
            let e = g[u][v];
            let xr = flower_from[u][e.u];
            let pr = get_pr(u, xr, flower);
            for i in 0..pr {
                let a = flower[u][i];
                let b = flower[u][i ^ 1];
                set_match(a, b, n, mat, flower, flower_from, g);
            }
            set_match(xr, v, n, mat, flower, flower_from, g);
            flower[u].rotate_left(pr);
        }
    }

    fn augment(
        mut u: usize,
        mut v: usize,
        n: usize,
        mat: &mut [usize],
        pa: &[usize],
        st: &[usize],
        flower: &mut [Vec<usize>],
        flower_from: &[Vec<usize>],
        g: &[Vec<BEdge>],
    ) {
        loop {
            let xnv = st[mat[u]];
            set_match(u, v, n, mat, flower, flower_from, g);
            if xnv == 0 {
                return;
            }
            set_match(xnv, st[pa[xnv]], n, mat, flower, flower_from, g);
            u = st[pa[xnv]];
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
        n_x: &mut usize,
        lab: &mut [i64],
        s_state: &mut [i32],
        mat: &mut [usize],
        pa: &mut [usize],
        st: &mut [usize],
        slack: &mut [usize],
        flower: &mut [Vec<usize>],
        flower_from: &mut [Vec<usize>],
        g: &mut [Vec<BEdge>],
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
        for x in 1..=*n_x {
            g[b][x].w = 0;
            g[x][b].w = 0;
        }
        for x in 1..=n {
            flower_from[b][x] = 0;
        }
        let flen = flower[b].len();
        for i in 0..flen {
            let xs = flower[b][i];
            for x in 1..=*n_x {
                if g[b][x].w == 0 || e_delta(g[xs][x], lab) < e_delta(g[b][x], lab) {
                    g[b][x] = g[xs][x];
                    g[x][b] = g[x][xs];
                }
            }
            for x in 1..=n {
                if flower_from[xs][x] != 0 {
                    flower_from[b][x] = xs;
                }
            }
        }
        set_slack(b, n, st, s_state, slack, lab, g);
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_blossom(
        b: usize,
        n: usize,
        lab: &[i64],
        s_state: &mut [i32],
        pa: &mut [usize],
        st: &mut [usize],
        slack: &mut [usize],
        flower: &mut [Vec<usize>],
        flower_from: &[Vec<usize>],
        g: &[Vec<BEdge>],
        q: &mut VecDeque<usize>,
    ) {
        let children = flower[b].clone();
        for &ch in &children {
            set_st(ch, ch, n, st, flower);
        }
        let xr = flower_from[b][g[b][pa[b]].u];
        let pr = get_pr(b, xr, flower);
        let mut i = 0;
        while i < pr {
            let xs = flower[b][i];
            let xns = flower[b][i + 1];
            pa[xs] = g[xns][xs].u;
            s_state[xs] = 1;
            s_state[xns] = 0;
            slack[xs] = 0;
            set_slack(xns, n, st, s_state, slack, lab, g);
            q_push(xns, n, flower, q);
            i += 2;
        }
        s_state[xr] = 1;
        pa[xr] = pa[b];
        for i in (pr + 1)..flower[b].len() {
            let xs = flower[b][i];
            s_state[xs] = -1;
            set_slack(xs, n, st, s_state, slack, lab, g);
        }
        st[b] = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn on_found_edge(
        e: BEdge,
        n: usize,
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
        flower_from: &mut [Vec<usize>],
        g: &mut [Vec<BEdge>],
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
                augment(u, v, n, mat, pa, st, flower, flower_from, g);
                augment(v, u, n, mat, pa, st, flower, flower_from, g);
                return true;
            } else {
                add_blossom(
                    u, lca, v, n, n_x, lab, s_state, mat, pa, st, slack, flower, flower_from, g, q,
                );
            }
        }
        false
    }

    // Main augmenting loop
    loop {
        for i in 1..=n_x {
            s_state[i] = -1;
            slack[i] = 0;
        }
        q.clear();
        for x in 1..=n_x {
            if st[x] == x && mat[x] == 0 {
                pa[x] = 0;
                s_state[x] = 0;
                q_push(x, n, &flower, &mut q);
            }
        }
        if q.is_empty() {
            break;
        }

        let mut augmented = false;
        'search: loop {
            while let Some(u) = q.pop_front() {
                if s_state[st[u]] == 1 {
                    continue;
                }
                for v in 1..=n {
                    if g[u][v].w > 0 && st[u] != st[v] {
                        if e_delta(g[u][v], &lab) == 0 {
                            if on_found_edge(
                                g[u][v],
                                n,
                                &mut n_x,
                                &mut lab,
                                &mut s_state,
                                &mut mat,
                                &mut pa,
                                &mut st,
                                &mut slack,
                                &mut vis,
                                &mut vis_timer,
                                &mut flower,
                                &mut flower_from,
                                &mut g,
                                &mut q,
                            ) {
                                augmented = true;
                                break 'search;
                            }
                        } else {
                            update_slack(u, st[v], &mut slack, &lab, &g);
                        }
                    }
                }
            }

            let mut d = i64::MAX;
            for b in (n + 1)..=n_x {
                if st[b] == b && s_state[b] == 1 {
                    d = d.min(lab[b] / 2);
                }
            }
            for x in 1..=n_x {
                if st[x] == x && slack[x] != 0 {
                    if s_state[x] == -1 {
                        d = d.min(e_delta(g[slack[x]][x], &lab));
                    } else if s_state[x] == 0 {
                        d = d.min(e_delta(g[slack[x]][x], &lab) / 2);
                    }
                }
            }
            for u in 1..=n {
                if s_state[st[u]] == 0 {
                    if lab[u] <= d {
                        break 'search;
                    }
                    lab[u] -= d;
                } else if s_state[st[u]] == 1 {
                    lab[u] += d;
                }
            }
            for b in (n + 1)..=n_x {
                if st[b] == b {
                    if s_state[st[b]] == 0 {
                        lab[b] += d * 2;
                    } else if s_state[st[b]] == 1 {
                        lab[b] -= d * 2;
                    }
                }
            }
            q.clear();
            for x in 1..=n_x {
                if st[x] == x && slack[x] != 0 && st[slack[x]] != x && e_delta(g[slack[x]][x], &lab) == 0
                {
                    if on_found_edge(
                        g[slack[x]][x],
                        n,
                        &mut n_x,
                        &mut lab,
                        &mut s_state,
                        &mut mat,
                        &mut pa,
                        &mut st,
                        &mut slack,
                        &mut vis,
                        &mut vis_timer,
                        &mut flower,
                        &mut flower_from,
                        &mut g,
                        &mut q,
                    ) {
                        augmented = true;
                        break 'search;
                    }
                }
            }
            for b in (n + 1)..=n_x {
                if st[b] == b && s_state[b] == 1 && lab[b] == 0 {
                    expand_blossom(
                        b,
                        n,
                        &lab,
                        &mut s_state,
                        &mut pa,
                        &mut st,
                        &mut slack,
                        &mut flower,
                        &flower_from,
                        &g,
                        &mut q,
                    );
                }
            }
        }

        if !augmented {
            break;
        }
    }

    (1..=n)
        .map(|u| if mat[u] != 0 { Some(mat[u] - 1) } else { None })
        .collect()
}

/// **Exact Surface-Code Minimum-Weight Perfect Matching** for `m` fired defects
/// with pairwise shortest-path distances `pair_dist[i][j]` and boundary distances `bnd_dist[i]`.
///
/// Uses the exact `2m`-vertex boundary-twin reduction + Edmonds' Weighted Blossom algorithm
/// to guarantee the **100% globally optimal MWPM** for any code distance `d = 3, 5, 7, 9, ...`.
///
/// Returns `partner[0..m]` where `partner[i] = Some(j)` if defect `i` matched defect `j`,
/// or `None` if defect `i` matched the virtual boundary.
pub fn solve_surface_code_mwpm(pair_dist: &[Vec<f32>], bnd_dist: &[f32]) -> Vec<Option<usize>> {
    let m = bnd_dist.len();
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![None];
    }

    // Scale floating-point distances to positive integer costs and invert to max-weight matching:
    // w_max = M_BIG - cost_int so maximum-weight perfect matching == minimum-weight perfect matching!
    let scale = 1000.0f64;
    let mut max_cost = 1i64;
    for i in 0..m {
        max_cost = max_cost.max((bnd_dist[i] as f64 * scale).round() as i64);
        for j in (i + 1)..m {
            max_cost = max_cost.max((pair_dist[i][j] as f64 * scale).round() as i64);
        }
    }
    let big = max_cost * ((m as i64) * 4 + 20) + 1000;

    let n = 2 * m;
    let mut w = vec![vec![0i64; n]; n];

    // Defect-defect edges (i, j)
    for i in 0..m {
        for j in (i + 1)..m {
            let c = (pair_dist[i][j] as f64 * scale).round() as i64;
            let val = (big - c).max(1);
            w[i][j] = val;
            w[j][i] = val;
        }
        // Defect-to-own-boundary-twin edge (i, m + i)
        let cb = (bnd_dist[i] as f64 * scale).round() as i64;
        let val_b = (big - cb).max(1);
        w[i][m + i] = val_b;
        w[m + i][i] = val_b;
    }

    // Boundary-twin to boundary-twin edges (m + i, m + j) have cost 0 -> weight = big!
    for i in 0..m {
        for j in (i + 1)..m {
            w[m + i][m + j] = big;
            w[m + j][m + i] = big;
        }
    }

    let mate = max_weight_matching_general(n, &w);
    debug_assert!(
        mate.iter().all(|x| x.is_some()),
        "Blossom failed to find a complete perfect matching for n={n}"
    );
    let mut out = vec![None; m];
    for i in 0..m {
        if let Some(j) = mate[i] {
            if j < m {
                out[i] = Some(j);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blossom_mwpm_matches_exact_bitmask_dp_on_non_bipartite_surface_code_instances() {
        // Test 10 random 10-defect general-graph instances against exhaustive 2^10 exact DP!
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

            // Exhaustive exact 2^m DP minimum weight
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

            let partner = solve_surface_code_mwpm(&pair, &bnd);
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
