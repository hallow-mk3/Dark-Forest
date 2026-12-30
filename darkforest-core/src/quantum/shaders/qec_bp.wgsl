// Portable WGSL compute shader for batched damped fractional Sum-Product BP
// on circuit-level Joint X+Z Quantum Error Correction hypergraphs.
// Runs on Vulkan, DirectX 12, and Metal (AMD, Intel, Apple Silicon, NVIDIA).
//
// Dispatch: (batch_size, 1, 1) — 1 workgroup per QEC shot, 64 threads per workgroup.

struct Params {
    num_checks: u32,
    num_vars: u32,
    total_incidences: u32,
    bp_iters: u32,
    gamma: f32,
    msg_scale: f32,
    prim_msg_weight: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> check_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> check_vars: array<u32>;
@group(0) @binding(3) var<storage, read> var_ptr: array<u32>;
@group(0) @binding(4) var<storage, read> var_checks: array<u32>;
@group(0) @binding(5) var<storage, read> var_c2v_slots: array<u32>;
@group(0) @binding(6) var<storage, read> prior_llr: array<f32>;
@group(0) @binding(7) var<storage, read> det_is_prim: array<u32>;
@group(0) @binding(8) var<storage, read> syndromes: array<u32>;
@group(0) @binding(9) var<storage, read_write> c2v_all: array<f32>;
@group(0) @binding(10) var<storage, read_write> post_all: array<f32>;
@group(0) @binding(11) var<storage, read_write> avg_all: array<f32>;
@group(0) @binding(12) var<storage, read_write> out_llrs: array<f32>;

fn fast_tanh(x: f32) -> f32 {
    if (x >= 4.97) { return 0.99990; }
    if (x <= -4.97) { return -0.99990; }
    let x2 = x * x;
    let a = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let b = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    return a / b;
}

fn fast_atanh(x: f32) -> f32 {
    let xc = clamp(x, -0.99999, 0.99999);
    return 0.5 * log((1.0 + xc) / (1.0 - xc));
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let shot = wg_id.x;
    let tid = local_id.x;
    let bdim = 64u;

    let nc = params.num_checks;
    let nv = params.num_vars;
    let ti = params.total_incidences;
    let syn_off = shot * nc;
    let c2v_off = shot * ti;
    let var_off = shot * nv;

    for (var i = tid; i < ti; i = i + bdim) {
        c2v_all[c2v_off + i] = 0.0;
    }
    for (var v = tid; v < nv; v = v + bdim) {
        post_all[var_off + v] = prior_llr[v];
        avg_all[var_off + v] = 0.0;
    }
    workgroupBarrier();

    let one_m_gamma = 1.0 - params.gamma;
    let avg_start = params.bp_iters / 2u;
    var avg_cnt: u32 = 0u;

    for (var iter = 0u; iter < params.bp_iters; iter = iter + 1u) {
        for (var c = tid; c < nc; c = c + bdim) {
            let s = check_ptr[c];
            let e = check_ptr[c + 1u];
            if (e > s) {
                var syn_sign = 1.0;
                if (syndromes[syn_off + c] != 0u) {
                    syn_sign = -1.0;
                }
                var prod_all = syn_sign;
                var zero_cnt: u32 = 0u;
                var zero_idx: u32 = s;

                for (var idx = s; idx < e; idx = idx + 1u) {
                    let v = check_vars[idx];
                    let v2c = clamp(post_all[var_off + v] - c2v_all[c2v_off + idx], -10.0, 10.0);
                    let th = fast_tanh(0.5 * v2c);
                    if (abs(th) < 1e-6) {
                        zero_cnt = zero_cnt + 1u;
                        zero_idx = idx;
                    } else {
                        prod_all = prod_all * th;
                    }
                }

                for (var idx = s; idx < e; idx = idx + 1u) {
                    var prod_ex = 0.0;
                    if (zero_cnt >= 2u) {
                        prod_ex = 0.0;
                    } else if (zero_cnt == 1u) {
                        if (idx == zero_idx) { prod_ex = prod_all; } else { prod_ex = 0.0; }
                    } else {
                        let v = check_vars[idx];
                        let v2c = clamp(post_all[var_off + v] - c2v_all[c2v_off + idx], -10.0, 10.0);
                        let th = fast_tanh(0.5 * v2c);
                        prod_ex = prod_all / th;
                    }
                    let new_msg = clamp(params.msg_scale * 2.0 * fast_atanh(prod_ex), -16.0, 16.0);
                    let old_msg = c2v_all[c2v_off + idx];
                    c2v_all[c2v_off + idx] = one_m_gamma * old_msg + params.gamma * new_msg;
                }
            }
        }
        workgroupBarrier();

        for (var v = tid; v < nv; v = v + bdim) {
            let vs = var_ptr[v];
            let ve = var_ptr[v + 1u];
            var acc = prior_llr[v];
            for (var vi = vs; vi < ve; vi = vi + 1u) {
                acc = acc + c2v_all[c2v_off + var_c2v_slots[vi]];
            }
            post_all[var_off + v] = acc;
            if (iter >= avg_start) {
                avg_all[var_off + v] = avg_all[var_off + v] + acc;
            }
        }
        if (iter >= avg_start) {
            avg_cnt = avg_cnt + 1u;
        }
        workgroupBarrier();
    }

    var inv_avg = 1.0;
    if (avg_cnt > 0u) {
        inv_avg = 1.0 / f32(avg_cnt);
    }
    let scale_p = 1.0 - params.prim_msg_weight;
    for (var v = tid; v < nv; v = v + bdim) {
        var val = post_all[var_off + v];
        if (avg_cnt > 0u) {
            val = avg_all[var_off + v] * inv_avg;
        }
        if (abs(scale_p) > 1e-5) {
            let vs = var_ptr[v];
            let ve = var_ptr[v + 1u];
            var p_msg = 0.0;
            for (var vi = vs; vi < ve; vi = vi + 1u) {
                let c = var_checks[vi];
                if (det_is_prim[c] != 0u) {
                    p_msg = p_msg + c2v_all[c2v_off + var_c2v_slots[vi]];
                }
            }
            val = val - scale_p * p_msg;
        }
        out_llrs[var_off + v] = val;
    }
}
