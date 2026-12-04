// Elementwise preprocessing — ports of tomocupy proc_functions.{darkflat_correction, minus_log}
// and tomopy prep/normalize::minus_log. Two entry points share this module.

// --- minus_log: in-place -ln(max(x, 1e-6)), non-finite -> 0 -----------------
// Matches the CpuBackend definition; GPU `log` differs from libm by a few ULP,
// so callers compare with a tolerance, not bit-for-bit.
@group(0) @binding(0) var<storage, read_write> ml_data : array<f32>;

@compute @workgroup_size(WG)
fn minus_log(@builtin(global_invocation_id) gid : vec3<u32>,
             @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.y * nwg.x * WG + gid.x;
    if (i >= arrayLength(&ml_data)) { return; }
    let out = -log(max(ml_data[i], 1e-6));
    // abs(out) < f32::MAX is false for both NaN and ±inf (any NaN compare is
    // false), so this is the WGSL equivalent of Rust `is_finite`.
    ml_data[i] = select(0.0, out, abs(out) < 3.4028235e38);
}

// --- darkflat: (data - dark2d) / (denom + weight[p]*slope), per projection ---
// `dark2d`/`denom` are the frame-averaged dark and (flat-dark) planes and
// `slope` the (flat after - flat) plane, all computed host-side; `weight` is
// one value per projection (slope and weight are zero for a flat that does not
// drift). The denominator is guarded to 1 where it is below 1e-6. `data` is in
// projection layout so element i = proj*plane_size + (row*cols+col).
struct DfParams {
    n_elems    : u32,
    plane_size : u32,
    _pad0      : u32,
    _pad1      : u32,
};

@group(0) @binding(0) var<storage, read_write> df_data  : array<f32>;
@group(0) @binding(1) var<storage, read>       df_dark  : array<f32>;
@group(0) @binding(2) var<storage, read>       df_denom : array<f32>;
@group(0) @binding(3) var<uniform>             df_params : DfParams;
@group(0) @binding(4) var<storage, read>       df_slope  : array<f32>;
@group(0) @binding(5) var<storage, read>       df_weight : array<f32>;

@compute @workgroup_size(WG)
fn darkflat(@builtin(global_invocation_id) gid : vec3<u32>,
            @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.y * nwg.x * WG + gid.x;
    if (i >= df_params.n_elems) { return; }
    let rc = i % df_params.plane_size;
    let d = df_denom[rc] + df_weight[i / df_params.plane_size] * df_slope[rc];
    df_data[i] = (df_data[i] - df_dark[rc]) / select(d, 1.0, abs(d) < 1e-6);
}

// --- SIRT device-resident iteration kernels (IterativeReconstruct) -----------
// Distinct entries reuse @group(0) bindings; wgpu builds a pipeline per entry so
// the overlapping binding numbers with minus_log/darkflat are independent (same
// pattern as fourierrec.wgsl). Ports of iterative.cu {iter_recip_thresh,
// iter_residual, iter_update} with the fixed 1e-6 reciprocal threshold.

// out = 1/x when |x| > 1e-6 else 0 — reciprocal ray-length / sensitivity weights.
@group(0) @binding(0) var<storage, read>       ir_in  : array<f32>;
@group(0) @binding(1) var<storage, read_write> ir_out : array<f32>;
@compute @workgroup_size(WG)
fn iter_recip(@builtin(global_invocation_id) gid : vec3<u32>,
              @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.y * nwg.x * WG + gid.x;
    if (i >= arrayLength(&ir_in)) { return; }
    let x = ir_in[i];
    ir_out[i] = select(0.0, 1.0 / x, abs(x) > 1e-6);
}

// ax = (b - ax) * rw — the R-weighted residual, in place on ax.
@group(0) @binding(0) var<storage, read_write> rs_ax : array<f32>;
@group(0) @binding(1) var<storage, read>       rs_b  : array<f32>;
@group(0) @binding(2) var<storage, read>       rs_rw : array<f32>;
@compute @workgroup_size(WG)
fn iter_residual(@builtin(global_invocation_id) gid : vec3<u32>,
                 @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.y * nwg.x * WG + gid.x;
    if (i >= arrayLength(&rs_ax)) { return; }
    rs_ax[i] = (rs_b[i] - rs_ax[i]) * rs_rw[i];
}

// vol += cw * corr — the C-weighted back-projected correction.
@group(0) @binding(0) var<storage, read_write> up_vol  : array<f32>;
@group(0) @binding(1) var<storage, read>       up_cw   : array<f32>;
@group(0) @binding(2) var<storage, read>       up_corr : array<f32>;
@compute @workgroup_size(WG)
fn iter_update(@builtin(global_invocation_id) gid : vec3<u32>,
               @builtin(num_workgroups) nwg : vec3<u32>) {
    let i = gid.y * nwg.x * WG + gid.x;
    if (i >= arrayLength(&up_vol)) { return; }
    up_vol[i] = up_vol[i] + up_cw[i] * up_corr[i];
}
