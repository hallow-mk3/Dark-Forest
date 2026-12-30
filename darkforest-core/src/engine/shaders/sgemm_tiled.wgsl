// Portable 16x16 shared-memory tiled row-major SGEMM compute shader:
//   C[M, N] = A[M, K] @ B[K, N]
// Handles arbitrary unaligned dimensions cleanly (Vulkan / DX12 / Metal).

struct SgemmParams {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: SgemmParams;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.y * 16u + lid.y;
    let col = wg_id.x * 16u + lid.x;

    var acc: f32 = 0.0;
    let num_tiles = (params.k + 15u) / 16u;

    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * 16u + lid.x;
        let b_row = t * 16u + lid.y;

        if (row < params.m && a_col < params.k) {
            tile_a[lid.y * 16u + lid.x] = a[row * params.k + a_col];
        } else {
            tile_a[lid.y * 16u + lid.x] = 0.0;
        }
        if (b_row < params.k && col < params.n) {
            tile_b[lid.y * 16u + lid.x] = b[b_row * params.n + col];
        } else {
            tile_b[lid.y * 16u + lid.x] = 0.0;
        }
        workgroupBarrier();

        for (var i = 0u; i < 16u; i = i + 1u) {
            acc = acc + tile_a[lid.y * 16u + i] * tile_b[i * 16u + lid.x];
        }
        workgroupBarrier();
    }

    if (row < params.m && col < params.n) {
        c[row * params.n + col] = acc;
    }
}
