// Kernels of `LaminoBandFocus` (src/cuda/mod.rs): a stack's frames moved on
// the device, the focus of a laminography band back-projected from them, and
// that focus's derivative over every frame's shift and the centre.
//
// The move is `PreppedStack::moved` at roll 0 (`prep::alignment::shift_frames`
// of exp(−p), then −log): the fraction of a pixel a phase ramp on the spectrum
// of the frames the host made periodic, the whole pixels a gather. The
// derivative is exact for the reconstruction the band comes from:
// `framedot3_ker` reads the filtered frames at the same taps with the same
// weights as `backprojection_ker`.

#include <cuda_runtime.h>
#include <cufft.h>
#include <cufftXt.h>
#include <math.h>
#include <stddef.h>

#include "cufft_drain.cuh"
#include "projgeom.cuh"

// prep::alignment::shift_phase's factor at frequency k of a period n for the
// fraction f, and its derivative over f.
static __device__ __forceinline__ void shift_phase(int k, int n, float f, float *p, float *dp)
{
    const float pi = 3.14159265358979323846f;
    if (2 * k == n)
    {
        float sn, cs;
        sincosf(pi * f, &sn, &cs);
        p[0] = cs;
        p[1] = 0.0f;
        dp[0] = -pi * sn;
        dp[1] = 0.0f;
        return;
    }
    float kf = (float)(2 * k > n ? k - n : k);
    float sn, cs;
    sincosf(2.0f * pi * kf * f / (float)n, &sn, &cs);
    float rate = 2.0f * pi * kf / (float)n;
    p[0] = cs;
    p[1] = sn;
    dp[0] = -rate * sn;
    dp[1] = rate * cs;
}

// out [alen][h][w/2+1] = spec · the phase of each frame's fractional shift over
// h·w; `by` 1 for that phase's derivative over dx, 2 over dy.
static __global__ void phase_ker(float2 *out, const float2 *spec, const float *dy, const float *dx,
                                 int h, int w, int by)
{
    int kx = blockDim.x * blockIdx.x + threadIdx.x;
    int ky = blockDim.y * blockIdx.y + threadIdx.y;
    int t = blockIdx.z;
    int wf = w / 2 + 1;
    if (kx >= wf || ky >= h)
        return;
    float fy = dy[t] - rintf(dy[t]), fx = dx[t] - rintf(dx[t]);
    float px[2], dpx[2], py[2], dpy[2];
    shift_phase(kx, w, fx, px, dpx);
    shift_phase(ky, h, fy, py, dpy);
    const float *a = by == 1 ? dpx : px, *b = by == 2 ? dpy : py;
    float scale = 1.0f / ((float)h * (float)w);
    float re = (a[0] * b[0] - a[1] * b[1]) * scale, im = (a[0] * b[1] + a[1] * b[0]) * scale;
    size_t o = ((size_t)t * h + ky) * wf + kx;
    float2 v = spec[o];
    out[o].x = v.x * re - v.y * im;
    out[o].y = v.x * im + v.y * re;
}

// m [rows][alen][n]: −log of the frames `s` [alen][h][w] holds shifted by the
// fraction of (dy, dx), read at their whole pixels, as the sinogram chunk the
// filter and back-projection read. With `ds` (s's derivative over a shift),
// instead m's derivative over that shift (0 where minus_log clamps).
static __global__ void gather_ker(float *m, const float *s, const float *ds, const float *dy,
                                  const float *dx, int alen, int rows, int n, int h, int w)
{
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    int i = blockDim.y * blockIdx.y + threadIdx.y;
    int t = blockIdx.z;
    if (j >= n || i >= rows)
        return;
    int r = min(max(i + (int)rintf(dy[t]), 0), rows - 1);
    int c = min(max(j + (int)rintf(dx[t]), 0), n - 1);
    size_t at = ((size_t)t * h + r) * w + c;
    float v = s[at];
    // minus_log
    float out = -logf(fmaxf(v, 1e-6f));
    bool ok = isfinite(out);
    size_t o = ((size_t)i * alen + t) * n + j;
    if (ds == nullptr)
        m[o] = ok ? out : 0.0f;
    else
        m[o] = ok && v > 1e-6f ? -ds[at] / v : 0.0f;
}

// The spectra of `alen` frames of one period h × w, there and back.
struct bf_mover
{
    cufftHandle fwd, inv;
    bool fwd_ok = false, inv_ok = false, valid = false;
    int alen, h, w;

    bf_mover(int alen, int h, int w) : alen(alen), h(h), w(w)
    {
        drain_before_planning();
        if (cufftCreate(&fwd) != CUFFT_SUCCESS)
            return;
        fwd_ok = true;
        if (cufftCreate(&inv) != CUFFT_SUCCESS)
            return;
        inv_ok = true;
        long long dims[2] = {h, w};
        long long real[2] = {h, w}, half[2] = {h, w / 2 + 1};
        size_t work = 0;
        if (cufftXtMakePlanMany(fwd, 2, dims, real, 1, (long long)h * w, CUDA_R_32F, half, 1,
                                (long long)h * (w / 2 + 1), CUDA_C_32F, alen, &work,
                                CUDA_C_32F) != CUFFT_SUCCESS)
            return;
        if (cufftXtMakePlanMany(inv, 2, dims, half, 1, (long long)h * (w / 2 + 1), CUDA_C_32F, real, 1,
                                (long long)h * w, CUDA_R_32F, alen, &work, CUDA_C_32F) != CUFFT_SUCCESS)
            return;
        valid = true;
    }

    ~bf_mover()
    {
        drain_before_planning();
        if (fwd_ok)
            cufftDestroy(fwd);
        if (inv_ok)
            cufftDestroy(inv);
    }
};

// Sum `s` over the block into one atomicAdd on `out`.
static __device__ __forceinline__ void block_add(double *out, double s)
{
    __shared__ double red[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0)
        red[warp] = s;
    __syncthreads();
    if (warp == 0)
    {
        s = lane < (int)(blockDim.x >> 5) ? red[lane] : 0.0;
        for (int o = 16; o > 0; o >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0)
            atomicAdd(out, s);
    }
}

// prof[2z], prof[2z + 1] += slice_focus's sums for slice z of `v` [nb][n][n],
// Σ (gx² + gy²) and Σ √(gx² + gy²), over the pixels `mask` [n][n] keeps.
static __global__ void focus_ker(double *prof, const float *v, const unsigned char *mask, int n)
{
    int p = blockDim.x * blockIdx.x + threadIdx.x;
    int z = blockIdx.y;
    double s2 = 0.0;
    if (p < n * n && mask[p])
    {
        const float *img = v + (size_t)z * n * n;
        double gx = (double)(img[p + 1] - img[p - 1]);
        double gy = (double)(img[p + n] - img[p - n]);
        s2 = gx * gx + gy * gy;
    }
    block_add(prof + 2 * z, s2);
    __syncthreads(); // block_add's shared partials are read before they are reused
    block_add(prof + 2 * z + 1, sqrt(s2));
}

// Kept pixel q's gradient (gx, gy) and its weight 2·c2 + c1/|∇(q)| in the
// score's derivative, c2 and c1 the score's derivatives by the slice's
// Σ|∇|² and Σ|∇|: the score moves by weight · (gx·dgx + gy·dgy) at q.
static __device__ __forceinline__ float focus_w(const float *img, int q, int n, float c2, float c1,
                                                float *gx, float *gy)
{
    *gx = img[q + 1] - img[q - 1];
    *gy = img[q + n] - img[q - n];
    float m = sqrtf(*gx * *gx + *gy * *gy);
    return m > 0.0f ? 2.0f * c2 + c1 / m : 0.0f;
}

// r = d(score)/d v for a score of slice z's sums whose derivatives by them
// are coef[2z] (by Σ|∇|²) and coef[2z + 1] (by Σ|∇|). Each kept pixel's gx
// reaches its x neighbours with opposite signs, its gy its y neighbours. The
// mask keeps no border pixel, so a kept neighbour's own neighbours are in the
// slice.
static __global__ void focus_grad_ker(float *r, const float *v, const unsigned char *mask,
                                      const float *coef, int n)
{
    int p = blockDim.x * blockIdx.x + threadIdx.x;
    int z = blockIdx.y;
    if (p >= n * n)
        return;
    int y = p / n, x = p - y * n;
    const float *img = v + (size_t)z * n * n;
    float c2 = coef[2 * z], c1 = coef[2 * z + 1];
    float g = 0.0f, gx, gy;
    if (x > 0 && mask[p - 1])
        g += focus_w(img, p - 1, n, c2, c1, &gx, &gy) * gx;
    if (x < n - 1 && mask[p + 1])
        g -= focus_w(img, p + 1, n, c2, c1, &gx, &gy) * gx;
    if (y > 0 && mask[p - n])
        g += focus_w(img, p - n, n, c2, c1, &gx, &gy) * gy;
    if (y < n - 1 && mask[p + n])
        g -= focus_w(img, p + n, n, c2, c1, &gx, &gy) * gy;
    r[(size_t)z * n * n + p] = g;
}

// out[t][k] += Σ_voxels r · (h_k at angle t, read as backprojection_ker reads
// its sinogram), for h_0..2 = hx, hy, hc, each [nz][nproj][n] like the
// back-projected chunk. FD_ANG angles per block share one read of r.
#define FD_ANG 8
static __global__ void framedot3_ker(double *out, const float *r, const float *hx,
                                     const float *hy, const float *hc, const float *theta,
                                     float phi, float axis, int sz, int ncz, int n, int nz,
                                     int rh, int nproj)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int t0 = FD_ANG * blockIdx.z;
    int tid = threadIdx.x + blockDim.x * threadIdx.y;
    __shared__ float sc[FD_ANG], ss[FD_ANG];
    __shared__ double red[3 * FD_ANG][32];
    if (tid < FD_ANG && t0 + tid < nproj)
        theta_cs(theta[t0 + tid], &sc[tid], &ss[tid]);
    __syncthreads();

    float acc[3 * FD_ANG];
#pragma unroll
    for (int k = 0; k < 3 * FD_ANG; k++)
        acc[k] = 0.0f;
    if (tx < n && ty < n)
    {
        const int h = n / 2, zb = sz - rh / 2; // zz of slice tz is zb + tz
        const float cphi = __cosf(phi), sphi = __sinf(phi);
        const size_t nn = (size_t)n * nproj;
        for (int tz = 0; tz < ncz; tz++)
        {
            float val = r[tx + ty * n + (size_t)tz * n * n];
            if (val == 0.0f)
                continue;
#pragma unroll
            for (int a = 0; a < FD_ANG; a++)
            {
                if (t0 + a >= nproj)
                    continue;
                // backprojection_ker's taps, read through its lam_bilerp.
                const float c = sc[a], s = ss[a];
                const Tap cu = proj_tap(proj_u(c, s, tx, ty, h, axis), n);
                const Tap rv = proj_tap(lam_v(lam_vxy(c, s, cphi, tx, ty, h), sphi, zb + tz, nz), nz);
                if (tap_any(cu) & tap_any(rv))
                {
                    const ptrdiff_t o = (ptrdiff_t)rv.i * (ptrdiff_t)nn + (ptrdiff_t)(t0 + a) * n + cu.i;
                    acc[3 * a] += val * lam_bilerp(hx + o, nn, cu, rv);
                    acc[3 * a + 1] += val * lam_bilerp(hy + o, nn, cu, rv);
                    acc[3 * a + 2] += val * lam_bilerp(hc + o, nn, cu, rv);
                }
            }
        }
    }

    int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int k = 0; k < 3 * FD_ANG; k++)
    {
        double x = acc[k];
        for (int o = 16; o > 0; o >>= 1)
            x += __shfl_down_sync(0xffffffffu, x, o);
        if (lane == 0)
            red[k][warp] = x;
    }
    __syncthreads();
    int nwarps = (blockDim.x * blockDim.y) / 32;
    if (tid < 3 * FD_ANG && t0 + tid / 3 < nproj)
    {
        double s = 0.0;
        for (int w = 0; w < nwarps; w++)
            s += red[tid][w];
        atomicAdd(&out[3 * (size_t)t0 + tid], s);
    }
}

// A mover of `alen` frames of one period h × w; null when cuFFT has no room.
extern "C" void *tomoxide_bf_mover_new(int alen, int h, int w)
{
    bf_mover *mv = new bf_mover(alen, h, w);
    if (!mv->valid)
    {
        delete mv;
        return nullptr;
    }
    return mv;
}

extern "C" void tomoxide_bf_mover_free(void *mover) { delete (bf_mover *)mover; }

// m [rows][alen][n]: the mover's `alen` frames in `frames` ([alen][h][w],
// periodic exp(−p)) moved by their (dy, dx) and −log taken; with dmx/dmy
// non-null, also m's derivative over dx and over dy. `spec` and `work` are
// [alen][h][w/2+1] complex scratch, `s` and `ds` [alen][h][w] real scratch.
// Returns 0 once queued, −2 if cuFFT refused a transform, else
// cudaGetLastError().
extern "C" int tomoxide_bf_move(void *mover, void *m, void *dmx, void *dmy, const void *frames,
                                const float *dy, const float *dx, int rows, int n, void *spec,
                                void *work, void *s, void *ds, void *stream)
{
    bf_mover *mv = (bf_mover *)mover;
    cudaStream_t st = (cudaStream_t)stream;
    int alen = mv->alen, h = mv->h, w = mv->w;
    if (cufftSetStream(mv->fwd, st) != CUFFT_SUCCESS ||
        cufftSetStream(mv->inv, st) != CUFFT_SUCCESS)
        return -2;
    if (cufftXtExec(mv->fwd, (void *)frames, spec, CUFFT_FORWARD) != CUFFT_SUCCESS)
        return -2;
    dim3 block(32, 8, 1);
    dim3 fgrid((unsigned)((w / 2 + 1 + 31) / 32), (unsigned)((h + 7) / 8), (unsigned)alen);
    dim3 grid((unsigned)((n + 31) / 32), (unsigned)((rows + 7) / 8), (unsigned)alen);
    float *outs[3] = {(float *)m, (float *)dmx, (float *)dmy};
    for (int by = 0; by < 3; by++)
    {
        if (outs[by] == nullptr)
            continue;
        // The inverse transform overwrites its input.
        phase_ker<<<fgrid, block, 0, st>>>((float2 *)work, (const float2 *)spec, dy, dx, h, w, by);
        float *real = by == 0 ? (float *)s : (float *)ds;
        if (cufftXtExec(mv->inv, work, real, CUFFT_INVERSE) != CUFFT_SUCCESS)
            return -2;
        gather_ker<<<grid, block, 0, st>>>(outs[by], (const float *)s,
                                            by == 0 ? nullptr : (const float *)ds, dy, dx, alen,
                                            rows, n, h, w);
    }
    return (int)cudaGetLastError();
}

// `prof` [nb][2] (pre-zeroed doubles) += focus_ker's sums. Returns cudaGetLastError().
extern "C" int tomoxide_bf_focus(void *prof, const void *v, const void *mask, int nb, int n,
                                 void *stream)
{
    int block = 256;
    dim3 grid((unsigned)((n * n + block - 1) / block), (unsigned)nb, 1);
    focus_ker<<<grid, block, 0, (cudaStream_t)stream>>>((double *)prof, (const float *)v,
                                                         (const unsigned char *)mask, n);
    return (int)cudaGetLastError();
}

// `r` [nb][n][n] = focus_grad_ker's, `coef` [nb][2] floats on the device.
// Returns cudaGetLastError().
extern "C" int tomoxide_bf_focus_grad(void *r, const void *v, const void *mask, const void *coef,
                                      int nb, int n, void *stream)
{
    int block = 256;
    dim3 grid((unsigned)((n * n + block - 1) / block), (unsigned)nb, 1);
    focus_grad_ker<<<grid, block, 0, (cudaStream_t)stream>>>(
        (float *)r, (const float *)v, (const unsigned char *)mask, (const float *)coef, n);
    return (int)cudaGetLastError();
}

// `out` [nproj][3] (pre-zeroed doubles) += framedot3_ker's sums; the geometry
// arguments are tomoxide_linerec_backproject's. Returns cudaGetLastError().
extern "C" int tomoxide_bf_framedot3(void *out, const void *r, const void *hx, const void *hy,
                                     const void *hc, const float *theta, float phi, float axis,
                                     int sz, int ncz, int nz, int n, int rh, int nproj,
                                     void *stream)
{
    dim3 block(32, 8, 1); // whole warps: the shuffles take every lane
    dim3 grid((unsigned)((n + 31) / 32), (unsigned)((n + 7) / 8),
              (unsigned)((nproj + FD_ANG - 1) / FD_ANG));
    framedot3_ker<<<grid, block, 0, (cudaStream_t)stream>>>(
        (double *)out, (const float *)r, (const float *)hx, (const float *)hy, (const float *)hc,
        theta, phi, axis, sz, ncz, n, nz, rh, nproj);
    return (int)cudaGetLastError();
}
