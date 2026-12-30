// Portable WGSL Signed Householder-Gated DeltaNet Forward & Exact Adjoint Backward Shaders.
// Mirrors darkforest-core/src/engine/gated_delta.rs & darkforest-cuda/kernels/gated_delta_scan.cu.
// Uses workgroup memory only for 1D vectors (~3 KB) and storage buffers for M / dM / M_hist
// so it runs portably across all WebGPU / Vulkan / DX12 / Metal hardware (16 KB min SMEM).

struct DeltaParams {
    bh: u32,
    seq_len: u32,
    d: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: DeltaParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> alphas: array<f32>;
@group(0) @binding(5) var<storage, read> betas: array<f32>;
@group(0) @binding(6) var<storage, read> dout: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(8) var<storage, read_write> m_hist: array<f32>;
@group(0) @binding(9) var<storage, read_write> m_state: array<f32>;
@group(0) @binding(10) var<storage, read_write> dm_state: array<f32>;
@group(0) @binding(11) var<storage, read_write> dq: array<f32>;
@group(0) @binding(12) var<storage, read_write> dk: array<f32>;
@group(0) @binding(13) var<storage, read_write> dv: array<f32>;
@group(0) @binding(14) var<storage, read_write> dalphas: array<f32>;
@group(0) @binding(15) var<storage, read_write> dbetas: array<f32>;

const GD_EPS: f32 = 1e-5;

var<workgroup> s_q: array<f32, 64>;
var<workgroup> s_k: array<f32, 64>;
var<workgroup> s_v: array<f32, 64>;
var<workgroup> s_do: array<f32, 64>;
var<workgroup> s_e: array<f32, 64>;
var<workgroup> s_pred: array<f32, 64>;
var<workgroup> s_ge: array<f32, 64>;
var<workgroup> s_de: array<f32, 64>;
var<workgroup> s_dvhat: array<f32, 64>;
var<workgroup> s_t1: array<f32, 64>;
var<workgroup> s_t2: array<f32, 64>;

@compute @workgroup_size(64)
fn fwd_main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg_id.x;
    let j = lid.x;
    let d = params.d;
    let seq_len = params.seq_len;
    let dd = d * d;
    let bh_td = h * seq_len * d;
    let bh_t = h * seq_len;
    let m_base = h * dd;
    let mh_base = h * seq_len * dd;

    if (j < d) {
        for (var i = 0u; i < d; i = i + 1u) {
            m_state[m_base + i * d + j] = 0.0;
        }
    }
    workgroupBarrier();

    for (var t = 0u; t < seq_len; t = t + 1u) {
        if (j < d) {
            let slot_base = mh_base + t * dd;
            for (var i = 0u; i < d; i = i + 1u) {
                m_hist[slot_base + i * d + j] = m_state[m_base + i * d + j];
            }
            let off = bh_td + t * d + j;
            let qj = q[off];
            let kj = k[off];
            s_v[j] = v[off];
            s_t1[j] = qj * qj;
            s_t2[j] = kj * kj;
        }
        workgroupBarrier();

        if (j == 0u) {
            var sq: f32 = GD_EPS;
            var sk: f32 = GD_EPS;
            for (var i = 0u; i < d; i = i + 1u) {
                sq = sq + s_t1[i];
                sk = sk + s_t2[i];
            }
            s_t1[0] = inverseSqrt(sq);
            s_t2[0] = inverseSqrt(sk);
        }
        workgroupBarrier();

        if (j < d) {
            let off = bh_td + t * d + j;
            s_q[j] = q[off] * s_t1[0];
            s_k[j] = k[off] * s_t2[0];
        }
        workgroupBarrier();

        if (j < d) {
            let off = bh_td + t * d + j;
            let alpha = alphas[bh_t + t];
            let beta = betas[bh_t + t];
            var out_j: f32 = 0.0;
            var pred_j: f32 = 0.0;
            for (var i = 0u; i < d; i = i + 1u) {
                let mij = m_state[m_base + i * d + j];
                out_j = out_j + s_q[i] * mij;
                pred_j = pred_j + s_k[i] * mij;
            }
            out_buf[off] = out_j;
            let err_j = s_v[j] - alpha * pred_j;
            let b_err = beta * err_j;
            for (var i = 0u; i < d; i = i + 1u) {
                let midx = m_base + i * d + j;
                m_state[midx] = alpha * m_state[midx] + s_k[i] * b_err;
            }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(64)
fn bwd_main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg_id.x;
    let j = lid.x;
    let d = params.d;
    let seq_len = params.seq_len;
    let dd = d * d;
    let bh_td = h * seq_len * d;
    let bh_t = h * seq_len;
    let dm_base = h * dd;
    let mh_base = h * seq_len * dd;

    if (j < d) {
        for (var i = 0u; i < d; i = i + 1u) {
            dm_state[dm_base + i * d + j] = 0.0;
        }
    }
    workgroupBarrier();

    for (var rt = 0u; rt < seq_len; rt = rt + 1u) {
        let t = seq_len - 1u - rt;
        let off_base = bh_td + t * d;
        let mp_base = mh_base + t * dd;
        let alpha = alphas[bh_t + t];
        let beta = betas[bh_t + t];

        if (j < d) {
            let off = off_base + j;
            let qj = q[off];
            let kj = k[off];
            s_v[j] = v[off];
            s_do[j] = dout[off];
            s_t1[j] = qj * qj;
            s_t2[j] = kj * kj;
        }
        workgroupBarrier();

        if (j == 0u) {
            var sq: f32 = GD_EPS;
            var sk: f32 = GD_EPS;
            for (var i = 0u; i < d; i = i + 1u) {
                sq = sq + s_t1[i];
                sk = sk + s_t2[i];
            }
            s_t1[0] = inverseSqrt(sq);
            s_t2[0] = inverseSqrt(sk);
        }
        workgroupBarrier();

        if (j < d) {
            let off = off_base + j;
            s_q[j] = q[off] * s_t1[0];
            s_k[j] = k[off] * s_t2[0];
        }
        workgroupBarrier();

        // Column j reductions: ge[j], pred[j], and partial m_dot[j]
        if (j < d) {
            var ge_j: f32 = 0.0;
            var pred_j: f32 = 0.0;
            var mdot_j: f32 = 0.0;
            for (var i = 0u; i < d; i = i + 1u) {
                let mp_ij = m_hist[mp_base + i * d + j];
                let dm_ij = dm_state[dm_base + i * d + j];
                ge_j = ge_j + s_k[i] * dm_ij;
                pred_j = pred_j + s_k[i] * mp_ij;
                mdot_j = mdot_j + dm_ij * mp_ij;
            }
            let e_j = s_v[j] - alpha * pred_j;
            let de_j = beta * ge_j;
            s_ge[j] = ge_j;
            s_pred[j] = pred_j;
            s_e[j] = e_j;
            s_de[j] = de_j;
            s_dvhat[j] = -alpha * de_j;
            dv[off_base + j] = de_j;
            // Store per-column contributions for thread 0 reduction into dalphas/dbetas
            s_t1[j] = mdot_j;
            s_t2[j] = ge_j * e_j;
        }
        workgroupBarrier();

        if (j == 0u) {
            var m_dot: f32 = 0.0;
            var db_sum: f32 = 0.0;
            var da_sub: f32 = 0.0;
            for (var c = 0u; c < d; c = c + 1u) {
                m_dot = m_dot + s_t1[c];
                db_sum = db_sum + s_t2[c];
                da_sub = da_sub + s_de[c] * s_pred[c];
            }
            dbetas[bh_t + t] = db_sum;
            dalphas[bh_t + t] = m_dot - da_sub;
        }
        workgroupBarrier();

        // Compute dq_tilde[i], dk_tilde[i] (thread j computes row i = j)
        var inv_q_local: f32 = 0.0;
        var inv_k_local: f32 = 0.0;
        if (j < d) {
            var sq_l: f32 = GD_EPS;
            var sk_l: f32 = GD_EPS;
            for (var c = 0u; c < d; c = c + 1u) {
                let qc = q[off_base + c];
                let kc = k[off_base + c];
                sq_l = sq_l + qc * qc;
                sk_l = sk_l + kc * kc;
            }
            inv_q_local = inverseSqrt(sq_l);
            inv_k_local = inverseSqrt(sk_l);

            var dq_i: f32 = 0.0;
            var dk_i: f32 = 0.0;
            for (var c = 0u; c < d; c = c + 1u) {
                let mp_ic = m_hist[mp_base + j * d + c];
                let dm_ic = dm_state[dm_base + j * d + c];
                dq_i = dq_i + mp_ic * s_do[c];
                dk_i = dk_i + beta * dm_ic * s_e[c] + mp_ic * s_dvhat[c];
            }
            s_t1[j] = dq_i;
            s_t2[j] = dk_i;
        }
        workgroupBarrier();

        if (j < d) {
            var dot_q: f32 = 0.0;
            var dot_k: f32 = 0.0;
            for (var c = 0u; c < d; c = c + 1u) {
                dot_q = dot_q + s_t1[c] * s_q[c];
                dot_k = dot_k + s_t2[c] * s_k[c];
            }
            dq[off_base + j] = inv_q_local * (s_t1[j] - dot_q * s_q[j]);
            dk[off_base + j] = inv_k_local * (s_t2[j] - dot_k * s_k[j]);

            // Update dM column j
            for (var i = 0u; i < d; i = i + 1u) {
                let midx = dm_base + i * d + j;
                dm_state[midx] = alpha * dm_state[midx] + s_q[i] * s_do[j] + s_k[i] * s_dvhat[j];
            }
        }
        workgroupBarrier();
    }
}
