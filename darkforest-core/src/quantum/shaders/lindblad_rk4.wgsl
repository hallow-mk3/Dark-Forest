// Portable f32 WGSL Open-Quantum-System Lindblad RK4 & Heisenberg Adjoint Shaders.
// Mirrors darkforest-cuda/kernels/quantum_adjoint.cu on Vulkan / DX12 / Metal.
// Split (re, im) layout: each batch item b in [0, batch) occupies d*d floats.

struct LindbladParams {
    batch: u32,
    d: u32,
    total: u32,
    a_batched: u32,
    b_batched: u32,
    op_a: u32,
    op_b: u32,
    _pad: u32,
    alpha: f32,
    _p1: f32,
    _p2: f32,
    _p3: f32,
};

@group(0) @binding(0) var<uniform> params: LindbladParams;
@group(0) @binding(1) var<storage, read> a_re: array<f32>;
@group(0) @binding(2) var<storage, read> a_im: array<f32>;
@group(0) @binding(3) var<storage, read> b_re: array<f32>;
@group(0) @binding(4) var<storage, read> b_im: array<f32>;
@group(0) @binding(5) var<storage, read> c_re_in: array<f32>;
@group(0) @binding(6) var<storage, read> c_im_in: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_re: array<f32>;
@group(0) @binding(8) var<storage, read_write> out_im: array<f32>;

@compute @workgroup_size(64)
fn batched_cgemm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total) {
        return;
    }
    let d = params.d;
    let dd = d * d;
    let b = idx / dd;
    let rem = idx - b * dd;
    let r = rem / d;
    let c = rem - r * d;

    var a_base = 0u;
    if (params.a_batched != 0u) {
        a_base = b * dd;
    }
    var b_base = 0u;
    if (params.b_batched != 0u) {
        b_base = b * dd;
    }

    var sum_r: f32 = 0.0;
    var sum_i: f32 = 0.0;
    for (var k = 0u; k < d; k = k + 1u) {
        var ar: f32;
        var ai: f32;
        if (params.op_a == 0u) {
            let ai_idx = a_base + r * d + k;
            ar = a_re[ai_idx];
            ai = a_im[ai_idx];
        } else {
            let ai_idx = a_base + k * d + r;
            ar = a_re[ai_idx];
            ai = -a_im[ai_idx];
        }
        var br: f32;
        var bi: f32;
        if (params.op_b == 0u) {
            let bi_idx = b_base + k * d + c;
            br = b_re[bi_idx];
            bi = b_im[bi_idx];
        } else {
            let bi_idx = b_base + c * d + k;
            br = b_re[bi_idx];
            bi = -b_im[bi_idx];
        }
        sum_r = sum_r + (ar * br - ai * bi);
        sum_i = sum_i + (ar * bi + ai * br);
    }
    out_re[idx] = sum_r;
    out_im[idx] = sum_i;
}

// out += (sign * i) * (hx - xh)  where sign = params.alpha (-1 fwd, +1 adjoint)
@compute @workgroup_size(64)
fn commutator_acc(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total) {
        return;
    }
    let dr = a_re[idx] - b_re[idx];
    let di = a_im[idx] - b_im[idx];
    let s = params.alpha;
    out_re[idx] = out_re[idx] - s * di;
    out_im[idx] = out_im[idx] + s * dr;
}

// out += gamma * (jump - 0.5 * (ldlx + xldl))  where gamma = params.alpha
// a = ldlx, b = xldl, c_in = jump
@compute @workgroup_size(64)
fn dissipator_acc(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total) {
        return;
    }
    let gamma = params.alpha;
    out_re[idx] = out_re[idx] + gamma * (c_re_in[idx] - 0.5 * (a_re[idx] + b_re[idx]));
    out_im[idx] = out_im[idx] + gamma * (c_im_in[idx] - 0.5 * (a_im[idx] + b_im[idx]));
}

// out = a + alpha * b
@compute @workgroup_size(64)
fn axpy_complex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total) {
        return;
    }
    let al = params.alpha;
    out_re[idx] = a_re[idx] + al * b_re[idx];
    out_im[idx] = a_im[idx] + al * b_im[idx];
}

// Separate bind-group-compatible weighted accumulation helper: out += alpha * b
@compute @workgroup_size(64)
fn acc_scaled_complex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total) {
        return;
    }
    let al = params.alpha;
    out_re[idx] = out_re[idx] + al * b_re[idx];
    out_im[idx] = out_im[idx] + al * b_im[idx];
}
