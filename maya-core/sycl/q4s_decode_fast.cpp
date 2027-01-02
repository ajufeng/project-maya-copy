// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// sycl/q4s_decode_fast.cpp - SYCL launchers for the portable T = 1..8 fast decode kernels:
//   - fast RMSNorm, fused HC combine + RMSNorm, coalesced Q4_K HC up-mix (gpu/q4k_hcfast.h)
//   - fused GDN conv+prep + float4 scan + gated RMSNorm out (gpu/q4k_gdn_fast.h)
//   - GQA split-K fast decode attention + fast MoE router (gpu/q4k_attn_fast.h)
//   - fused routed-expert gate+up+SwiGLU + zero-quant Q4_K routed experts (gpu/q4k_moefast.h)

#include "q4s_decode_fast.h"
#include "q4s_dec_helpers.h"

#include "../gpu/q4k_gemvf.h"

#include <cstring>
#include <memory>

void q4s_moe_up(sycl::queue & q, const q4a_moe & a);
void q4s_moe_down(sycl::queue & q, const q4a_moe & a);

// Satisfy the unused CUDA/HIP launcher declarations at the bottom of the portable gpu/q4k_*fast.h headers
// without modifying shared gpu/ headers.
using q4g_stream_t = void *;
inline bool q4g_moevf_supported(uint32_t type, uint64_t row_bytes) {
    return q4s_moevf_supported(type, row_bytes);
}

#include "../gpu/q4k_attn_fast.h"
#include "../gpu/q4k_gdn_fast.h"
#include "../gpu/q4k_hcfast.h"
#include "../gpu/q4k_moefast.h"

template <int NT> class q4s_k_norm_fast;
template <int NT> class q4s_k_hc_combine_norm;
template <int NT, int TC> class q4s_k_hc_up_mix_q4k;
template <int NT> class q4s_k_gdn_conv_prep_t1;
template <int NT> class q4s_k_gdn_scan_t1;
template <int NT> class q4s_k_gdn_out_t1;
template <int NT> class q4s_k_gdn_scan_out_t1;
class q4s_k_gdn_scan_out_t1_1tok;
template <int NT> class q4s_k_gdn_conv_prep_pf;
template <int NT> class q4s_k_gdn_out_pf;
template <int NT, int GRP_C, uint32_t KT_C> class q4s_k_attn_fast;
template <int NT> class q4s_k_attn_fast_merge;
template <int NT> class q4s_k_router_fast;
template <int NT, uint32_t TYPE, int P> class q4s_k_moevf_gu_swiglu;
template <int G32> class q4s_k_moef_q4k_up;
template <int G32> class q4s_k_moef_q4k_down;
#if Q4_SYCL_SG == 16
template <int TC> class q4s_k_hc_up_mix_q4k_sg16;
class q4s_k_hc_up_mix_q4k_sg16_r4;
template <int TC> class q4s_k_hc_up_mix_q6k_sg16;
class q4s_k_hc_up_mix_q6k_sg16_r4;
template <uint32_t TYPE, bool SLAB> class q4s_k_moef_iq_up;
template <uint32_t GTYPE, uint32_t UTYPE, bool SLAB> class q4s_k_moef_iq4_up;
template <uint32_t TYPE, bool SLAB> class q4s_k_moef_iq_down;
template <bool SLAB> class q4s_k_moef_q4k_up_sg16;
template <bool SLAB> class q4s_k_moef_q4k_down_sg16;
#endif

namespace {

#if Q4_SYCL_SG == 16
constexpr int q4s_dfast_sg16_nt  = 128;
constexpr int q4s_dfast_sg16_nt4 = 64;

template <class T, int N> using q4s_df_vec = T __attribute__((ext_vector_type(N)));

template <class T>
inline T q4s_df_fetch(const void * p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t q4s_df_pair16(const uint8_t * p, bool a2) {
    if (a2) {
#if defined(__cpp_lib_assume_aligned)
        p = std::assume_aligned<2>(p);
#endif
        return (uint32_t) q4s_df_fetch<uint16_t>(p) | ((uint32_t) q4s_df_fetch<uint16_t>(p + 2) << 16);
    }
    return q4d_le32(p);
}

inline uint32_t q4s_df_codes6(uint32_t low, uint32_t high, int ls, int hs) {
    const uint32_t z = ((low >> ls) & 0x0f0f0f0fu) | (((high >> hs) & 0x03030303u) << 4);
    return (z + 0x60606060u) ^ 0x80808080u;
}

inline void q4s_df_k4_sc_pair(uint32_t sw0, uint32_t sw1, uint32_t sw2, int j64, int & sc0, int & mn0, int & sc1,
                              int & mn1) {
    if (j64 == 0) {
        sc0 = (int) (sw0 & 63u);
        mn0 = (int) (sw1 & 63u);
        sc1 = (int) ((sw0 >> 8) & 63u);
        mn1 = (int) ((sw1 >> 8) & 63u);
    } else if (j64 == 1) {
        sc0 = (int) ((sw0 >> 16) & 63u);
        mn0 = (int) ((sw1 >> 16) & 63u);
        sc1 = (int) ((sw0 >> 24) & 63u);
        mn1 = (int) ((sw1 >> 24) & 63u);
    } else if (j64 == 2) {
        sc0 = (int) ((sw2 & 15u) | ((sw0 >> 2) & 0x30u));
        mn0 = (int) (((sw2 >> 4) & 15u) | ((sw1 >> 2) & 0x30u));
        sc1 = (int) (((sw2 >> 8) & 15u) | ((sw0 >> 10) & 0x30u));
        mn1 = (int) (((sw2 >> 12) & 15u) | ((sw1 >> 10) & 0x30u));
    } else {
        sc0 = (int) (((sw2 >> 16) & 15u) | ((sw0 >> 18) & 0x30u));
        mn0 = (int) (((sw2 >> 20) & 15u) | ((sw1 >> 18) & 0x30u));
        sc1 = (int) (((sw2 >> 24) & 15u) | ((sw0 >> 26) & 0x30u));
        mn1 = (int) (((sw2 >> 28) & 15u) | ((sw1 >> 26) & 0x30u));
    }
}

// T == 1 fast path: preload lo (16 floats/lane) ONCE and reuse across all hc streams x 2 channels (zero-shuffle).
inline void q4s_hc_up_mix_q4k_sg16_r4_body(const q4_item & it, const uint8_t * w_data, const float * lo,
                                           const float * xn, float * mixed, int n_embd, int hc, float w_scale) {
    constexpr int R   = 2;
    const int     tid = it.tid();
    const int     sgi = tid >> 4;
    const int     l16 = tid & 15;
    const int     i0  = (it.bx() * (q4s_dfast_sg16_nt4 / 16) + sgi) * R;
    if (i0 >= n_embd) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            a16  = ((uintptr_t) w_data & 15u) == 0u;
    const bool            a4   = ((uintptr_t) w_data & 3u) == 0u;
    const bool            a8   = ((uintptr_t) w_data & 7u) == 0u;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    const float *         xptr = lo + 64 * j64 + o;
    const auto            xlo  = q4s_df_fetch<q4s_df_vec<float, 8>>(xptr);
    const auto            xhi  = q4s_df_fetch<q4s_df_vec<float, 8>>(xptr + 32);
    const float           sl   = ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xlo[4] + xlo[5]) + (xlo[6] + xlo[7]));
    const float           sh   = ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])) + ((xhi[4] + xhi[5]) + (xhi[6] + xhi[7]));

    float sum[R] = {};
    if (a16 && i0 + 1 < n_embd) {
        Q4_UNROLL_N(1)
        for (int s = 0; s < hc; ++s) {
            sycl::uint4 h[R];
            sycl::uint2 qv[R];
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const uint8_t * b = w_data + (uint64_t) (s * n_embd + i0 + j) * 144u;
                h[j]              = *reinterpret_cast<const sycl::uint4 *>(b);
                qv[j]             = *reinterpret_cast<const sycl::uint2 *>(b + 16 + 8 * l16);
            }
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const float d   = q4_f16_to_f32((uint16_t) (h[j].x() & 0xffffu));
                const float dmn = q4_f16_to_f32((uint16_t) (h[j].x() >> 16));
                int         sc0, mn0, sc1, mn1;
                q4s_df_k4_sc_pair(h[j].y(), h[j].z(), h[j].w(), j64, sc0, mn0, sc1, mn1);
                const auto ql = sycl::bit_cast<q4s_df_vec<uint8_t, 8>>(
                    q4s_df_vec<uint32_t, 2>{qv[j].x() & 0x0f0f0f0fu, qv[j].y() & 0x0f0f0f0fu});
                const auto qh = sycl::bit_cast<q4s_df_vec<uint8_t, 8>>(
                    q4s_df_vec<uint32_t, 2>{(qv[j].x() >> 4) & 0x0f0f0f0fu, (qv[j].y() >> 4) & 0x0f0f0f0fu});
                float slo = (float) ql[0] * xlo[0];
                Q4_UNROLL
                for (int k = 1; k < 8; ++k) slo = q4_fma((float) ql[k], xlo[k], slo);
                float shi = (float) qh[0] * xhi[0];
                Q4_UNROLL
                for (int k = 1; k < 8; ++k) shi = q4_fma((float) qh[k], xhi[k], shi);
                float v = (d * (float) sc0) * slo;
                v       = q4_fma(-(dmn * (float) mn0), sl, v);
                v       = q4_fma(d * (float) sc1, shi, v);
                v       = q4_fma(-(dmn * (float) mn1), sh, v);
                const float g = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (l16 == 0) {
                    sum[j] = sum[j] + xn[(int64_t) s * n_embd + i0 + j] * q4x_sigmoid(g * w_scale);
                }
            }
        }
    } else {
        Q4_UNROLL_N(1)
        for (int s = 0; s < hc; ++s) {
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const int ch = i0 + j;
                if (ch >= n_embd) {
                    continue;
                }
                const uint8_t * b   = w_data + (uint64_t) (s * n_embd + ch) * 144u;
                const uint32_t  hdr = l16 < 4 ? (a4 ? q4q_ld32(b + 4 * l16) : q4d_le32(b + 4 * l16)) : 0u;
                const uint32_t  dm  = sycl::select_from_group(sg, hdr, 0);
                const uint32_t  sw0 = sycl::select_from_group(sg, hdr, 1);
                const uint32_t  sw1 = sycl::select_from_group(sg, hdr, 2);
                const uint32_t  sw2 = sycl::select_from_group(sg, hdr, 3);
                const float     d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
                const float     dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
                int             sc0, mn0, sc1, mn1;
                q4s_df_k4_sc_pair(sw0, sw1, sw2, j64, sc0, mn0, sc1, mn1);
                uint32_t q4a, q4b;
                q4s_dec::ld_u32x2(b + 16 + 8 * l16, a8, q4a, q4b);
                const auto ql = sycl::bit_cast<q4s_df_vec<uint8_t, 8>>(
                    q4s_df_vec<uint32_t, 2>{q4a & 0x0f0f0f0fu, q4b & 0x0f0f0f0fu});
                const auto qh = sycl::bit_cast<q4s_df_vec<uint8_t, 8>>(
                    q4s_df_vec<uint32_t, 2>{(q4a >> 4) & 0x0f0f0f0fu, (q4b >> 4) & 0x0f0f0f0fu});
                float slo = (float) ql[0] * xlo[0];
                Q4_UNROLL
                for (int k = 1; k < 8; ++k) slo = q4_fma((float) ql[k], xlo[k], slo);
                float shi = (float) qh[0] * xhi[0];
                Q4_UNROLL
                for (int k = 1; k < 8; ++k) shi = q4_fma((float) qh[k], xhi[k], shi);
                float v = (d * (float) sc0) * slo;
                v       = q4_fma(-(dmn * (float) mn0), sl, v);
                v       = q4_fma(d * (float) sc1, shi, v);
                v       = q4_fma(-(dmn * (float) mn1), sh, v);
                const float g = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (l16 == 0) {
                    sum[j] = sum[j] + xn[(int64_t) s * n_embd + ch] * q4x_sigmoid(g * w_scale);
                }
            }
        }
    }
    if (l16 == 0) {
        const float inv_hc = 1.0f / (float) hc;
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            if (i0 + j < n_embd) {
                mixed[i0 + j] = sum[j] * inv_hc;
            }
        }
    }
}

template <int TC>
inline void q4s_hc_up_mix_q4k_sg16_body(const q4_item & it, const q4a_hc_mix & a) {
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int i   = it.bx() * 8 + sgi;
    if (i >= a.n_embd) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            a16  = ((uintptr_t) a.w_up.data & 15u) == 0u;
    const bool            a4   = ((uintptr_t) a.w_up.data & 3u) == 0u;
    const bool            a8   = ((uintptr_t) a.w_up.data & 7u) == 0u;
    const bool            xa16 = ((uintptr_t) a.lo & 15u) == 0u && ((a.ldl & 3) == 0);
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    const int             xoff = 64 * j64 + o;

    float sum[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        sum[t] = 0.0f;
    }
    for (int s = 0; s < a.hc; ++s) {
        const uint8_t * b = a.w_up.data + (uint64_t) (s * a.n_embd + i) * 144u;
        uint32_t        dm, sw0, sw1, sw2;
        if (a16) {
            const sycl::uint4 hv = *reinterpret_cast<const sycl::uint4 *>(b);
            dm                   = hv.x();
            sw0                  = hv.y();
            sw1                  = hv.z();
            sw2                  = hv.w();
        } else {
            const uint32_t hdr = l16 < 4 ? (a4 ? q4q_ld32(b + 4 * l16) : q4d_le32(b + 4 * l16)) : 0u;
            dm                 = sycl::select_from_group(sg, hdr, 0);
            sw0                = sycl::select_from_group(sg, hdr, 1);
            sw1                = sycl::select_from_group(sg, hdr, 2);
            sw2                = sycl::select_from_group(sg, hdr, 3);
        }
        const float     d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
        const float     dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
        int             sc0, mn0, sc1, mn1;
        q4s_df_k4_sc_pair(sw0, sw1, sw2, j64, sc0, mn0, sc1, mn1);
        const float dl0 = d * (float) sc0;
        const float ml0 = -(dmn * (float) mn0);
        const float dl1 = d * (float) sc1;
        const float ml1 = -(dmn * (float) mn1);

        uint32_t q4a, q4b;
        q4s_dec::ld_u32x2(b + 16 + 8 * l16, a8, q4a, q4b);
        const auto ql = sycl::bit_cast<q4s_df_vec<uint8_t, 8>>(
            q4s_df_vec<uint32_t, 2>{q4a & 0x0f0f0f0fu, q4b & 0x0f0f0f0fu});
        const auto qh = sycl::bit_cast<q4s_df_vec<uint8_t, 8>>(
            q4s_df_vec<uint32_t, 2>{(q4a >> 4) & 0x0f0f0f0fu, (q4b >> 4) & 0x0f0f0f0fu});

        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = 0.0f;
            if (TC == 1 || t < a.T) {
                const float * xlo = a.lo + (int64_t) t * a.ldl + xoff;
                float         l0, l1, l2, l3, l4, l5, l6, l7;
                float         h0, h1, h2, h3, h4, h5, h6, h7;
                q4h_ld4(xlo, xa16, l0, l1, l2, l3);
                q4h_ld4(xlo + 4, xa16, l4, l5, l6, l7);
                q4h_ld4(xlo + 32, xa16, h0, h1, h2, h3);
                q4h_ld4(xlo + 36, xa16, h4, h5, h6, h7);
                float slo = (float) ql[0] * l0;
                slo       = q4_fma((float) ql[1], l1, slo);
                slo       = q4_fma((float) ql[2], l2, slo);
                slo       = q4_fma((float) ql[3], l3, slo);
                slo       = q4_fma((float) ql[4], l4, slo);
                slo       = q4_fma((float) ql[5], l5, slo);
                slo       = q4_fma((float) ql[6], l6, slo);
                slo       = q4_fma((float) ql[7], l7, slo);
                float shi = (float) qh[0] * h0;
                shi       = q4_fma((float) qh[1], h1, shi);
                shi       = q4_fma((float) qh[2], h2, shi);
                shi       = q4_fma((float) qh[3], h3, shi);
                shi       = q4_fma((float) qh[4], h4, shi);
                shi       = q4_fma((float) qh[5], h5, shi);
                shi       = q4_fma((float) qh[6], h6, shi);
                shi       = q4_fma((float) qh[7], h7, shi);
                const float sl = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
                const float sh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
                v              = dl0 * slo;
                v              = q4_fma(ml0, sl, v);
                v              = q4_fma(dl1, shi, v);
                v              = q4_fma(ml1, sh, v);
            }
            const float g = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (l16 == 0 && (TC == 1 || t < a.T)) {
                const float gate = g * a.w_up.scale;
                sum[t]           = sum[t] + a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + i] * q4x_sigmoid(gate);
            }
        }
    }
    if (l16 == 0) {
        const float inv_hc = 1.0f / (float) a.hc;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                a.mixed[(int64_t) t * a.ldm + i] = sum[t] * inv_hc;
            }
        }
    }
}

// Q6_K HC up-mix T == 1 fast path: preload lo (16 floats/lane) ONCE across hc streams x 2 channels (pair2 dir32).
inline void q4s_hc_up_mix_q6k_sg16_r4_body(const q4_item & it, const uint8_t * w_data, const float * lo_ptr,
                                           const float * xn, float * mixed, int n_embd, int hc, float w_scale) {
    constexpr int R   = 2;
    const int     tid = it.tid();
    const int     sgi = tid >> 4;
    const int     l16 = tid & 15;
    const int     i0  = (it.bx() * (q4s_dfast_sg16_nt4 / 16) + sgi) * R;
    if (i0 >= n_embd) {
        return;
    }
    const sycl::sub_group sg        = it.ndi.get_sub_group();
    const bool            a2        = ((uintptr_t) w_data & 1u) == 0u;
    const bool            use_pair2 = ((uintptr_t) w_data & 3u) == 0u && (n_embd & 1) == 0 && (i0 + 1 < n_embd);
    const int             lo        = (l16 / 8) * 64 + (l16 % 4) * 16;
    const int             hi        = 128 + (l16 / 8) * 32 + (l16 % 2) * 16;
    const int             ls        = ((l16 / 4) % 2) * 4;
    const int             hs        = ((l16 / 2) % 4) * 2;
    const auto            xv        = q4s_df_fetch<q4s_df_vec<float, 16>>(lo_ptr + l16 * 16);

    float sum[R] = {};
    if (use_pair2) {
        const int lo4 = lo >> 2;
        const int hi4 = hi >> 2;
        Q4_UNROLL_N(1)
        for (int s = 0; s < hc; ++s) {
            const uint8_t *  bp  = w_data + (uint64_t) (s * n_embd + i0) * 210u;
            const uint32_t * b32 = reinterpret_cast<const uint32_t *>(bp);
            {
                const float ds = q4_f16_to_f32((uint16_t) (b32[52] & 0xffffu)) * (float) (int8_t) bp[192 + l16];
                const q4s_df_vec<uint32_t, 4> packed = {
                    q4s_df_codes6(b32[lo4], b32[hi4], ls, hs),
                    q4s_df_codes6(b32[lo4 + 1], b32[hi4 + 1], ls, hs),
                    q4s_df_codes6(b32[lo4 + 2], b32[hi4 + 2], ls, hs),
                    q4s_df_codes6(b32[lo4 + 3], b32[hi4 + 3], ls, hs)};
                const auto wv = sycl::bit_cast<q4s_df_vec<int8_t, 16>>(packed);
                float      v  = (float) wv[0] * xv[0];
                Q4_UNROLL
                for (int k = 1; k < 16; ++k) v = q4_fma((float) wv[k], xv[k], v);
                const float g = sycl::reduce_over_group(sg, ds * v, sycl::plus<float>());
                if (l16 == 0) {
                    sum[0] = sum[0] + xn[(int64_t) s * n_embd + i0] * q4x_sigmoid(g * w_scale);
                }
            }
            {
                const uint32_t * q32 = b32 + 52;
                const uint32_t   l0  = q32[lo4], l1 = q32[lo4 + 1], l2 = q32[lo4 + 2], l3 = q32[lo4 + 3], l4 = q32[lo4 + 4];
                const uint32_t   h0  = q32[hi4], h1 = q32[hi4 + 1], h2 = q32[hi4 + 2], h3 = q32[hi4 + 3], h4 = q32[hi4 + 4];
                const float      ds  = q4_f16_to_f32((uint16_t) (b32[104] >> 16)) * (float) (int8_t) bp[402 + l16];
                const q4s_df_vec<uint32_t, 4> packed = {
                    q4s_df_codes6((l0 >> 16) | (l1 << 16), (h0 >> 16) | (h1 << 16), ls, hs),
                    q4s_df_codes6((l1 >> 16) | (l2 << 16), (h1 >> 16) | (h2 << 16), ls, hs),
                    q4s_df_codes6((l2 >> 16) | (l3 << 16), (h2 >> 16) | (h3 << 16), ls, hs),
                    q4s_df_codes6((l3 >> 16) | (l4 << 16), (h3 >> 16) | (h4 << 16), ls, hs)};
                const auto wv = sycl::bit_cast<q4s_df_vec<int8_t, 16>>(packed);
                float      v  = (float) wv[0] * xv[0];
                Q4_UNROLL
                for (int k = 1; k < 16; ++k) v = q4_fma((float) wv[k], xv[k], v);
                const float g = sycl::reduce_over_group(sg, ds * v, sycl::plus<float>());
                if (l16 == 0) {
                    sum[1] = sum[1] + xn[(int64_t) s * n_embd + i0 + 1] * q4x_sigmoid(g * w_scale);
                }
            }
        }
    } else {
        Q4_UNROLL_N(1)
        for (int s = 0; s < hc; ++s) {
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const int ch = i0 + j;
                if (ch >= n_embd) {
                    continue;
                }
                const uint8_t * b  = w_data + (uint64_t) (s * n_embd + ch) * 210u;
                const float     ds = q4_f16_to_f32(q4s_df_fetch<uint16_t>(b + 208)) * (float) (int8_t) b[192 + l16];
                q4s_df_vec<uint32_t, 4> packed;
                Q4_UNROLL
                for (int t = 0; t < 4; ++t) {
                    packed[t] = q4s_df_codes6(q4s_df_pair16(b + lo + 4 * t, a2), q4s_df_pair16(b + hi + 4 * t, a2), ls, hs);
                }
                const auto wv = sycl::bit_cast<q4s_df_vec<int8_t, 16>>(packed);
                float      v  = (float) wv[0] * xv[0];
                Q4_UNROLL
                for (int k = 1; k < 16; ++k) v = q4_fma((float) wv[k], xv[k], v);
                const float g = sycl::reduce_over_group(sg, ds * v, sycl::plus<float>());
                if (l16 == 0) {
                    sum[j] = sum[j] + xn[(int64_t) s * n_embd + ch] * q4x_sigmoid(g * w_scale);
                }
            }
        }
    }
    if (l16 == 0) {
        const float inv_hc = 1.0f / (float) hc;
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            if (i0 + j < n_embd) {
                mixed[i0 + j] = sum[j] * inv_hc;
            }
        }
    }
}

template <int TC>
inline void q4s_hc_up_mix_q6k_sg16_body(const q4_item & it, const q4a_hc_mix & a) {
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int i   = it.bx() * 8 + sgi;
    if (i >= a.n_embd) {
        return;
    }
    const sycl::sub_group sg = it.ndi.get_sub_group();
    const bool            a2 = ((uintptr_t) a.w_up.data & 1u) == 0u;
    const int             lo = (l16 / 8) * 64 + (l16 % 4) * 16;
    const int             hi = 128 + (l16 / 8) * 32 + (l16 % 2) * 16;
    const int             ls = ((l16 / 4) % 2) * 4;
    const int             hs = ((l16 / 2) % 4) * 2;

    float sum[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        sum[t] = 0.0f;
    }
    for (int s = 0; s < a.hc; ++s) {
        const uint8_t * b  = a.w_up.data + (uint64_t) (s * a.n_embd + i) * 210u;
        const float     ds = q4_f16_to_f32(q4s_df_fetch<uint16_t>(b + 208)) * (float) (int8_t) b[192 + l16];
        q4s_df_vec<uint32_t, 4> packed;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            packed[k] = q4s_df_codes6(q4s_df_pair16(b + lo + 4 * k, a2), q4s_df_pair16(b + hi + 4 * k, a2), ls, hs);
        }
        const auto wv = sycl::bit_cast<q4s_df_vec<int8_t, 16>>(packed);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = 0.0f;
            if (TC == 1 || t < a.T) {
                const auto xv = q4s_df_fetch<q4s_df_vec<float, 16>>(a.lo + (int64_t) t * a.ldl + l16 * 16);
                float      dot = (float) wv[0] * xv[0];
                Q4_UNROLL
                for (int k = 1; k < 16; ++k) dot = q4_fma((float) wv[k], xv[k], dot);
                v = ds * dot;
            }
            const float g = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (l16 == 0 && (TC == 1 || t < a.T)) {
                sum[t] = sum[t] + a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + i] * q4x_sigmoid(g * a.w_up.scale);
            }
        }
    }
    if (l16 == 0) {
        const float inv_hc = 1.0f / (float) a.hc;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                a.mixed[(int64_t) t * a.ldm + i] = sum[t] * inv_hc;
            }
        }
    }
}

void launch_hc_up_mix_q4k_sg16_r4(sycl::queue & q, const q4a_hc_mix & a, size_t gx) {
    q4s_check_kernel_once<q4s_k_hc_up_mix_q4k_sg16_r4>(q, q4s_dfast_sg16_nt4, "q4s_hc_up_mix_q4k_sg16_r4");
    const uint8_t * w_data  = a.w_up.data;
    const float *   lo      = a.lo;
    const float *   xn      = a.xn;
    float *         mixed   = a.mixed;
    const int       n_embd  = a.n_embd;
    const int       hc      = a.hc;
    const float     w_scale = a.w_up.scale;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_hc_up_mix_q4k_sg16_r4>(
            q4s_range(gx, 1, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                q4s_hc_up_mix_q4k_sg16_r4_body(q4_item(ndi), w_data, lo, xn, mixed, n_embd, hc, w_scale);
            });
    });
}

template <int TC> void launch_hc_up_mix_q4k_sg16(sycl::queue & q, const q4a_hc_mix & a, size_t gx) {
    q4s_check_kernel_once<q4s_k_hc_up_mix_q4k_sg16<TC>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q4k_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_hc_up_mix_q4k_sg16<TC>>(
            q4s_range(gx, 1, 1, q4s_dfast_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt) {
                q4s_hc_up_mix_q4k_sg16_body<TC>(q4_item(ndi), a);
            });
    });
}

void launch_hc_up_mix_q6k_sg16_r4(sycl::queue & q, const q4a_hc_mix & a, size_t gx) {
    q4s_check_kernel_once<q4s_k_hc_up_mix_q6k_sg16_r4>(q, q4s_dfast_sg16_nt4, "q4s_hc_up_mix_q6k_sg16_r4");
    const uint8_t * w_data  = a.w_up.data;
    const float *   lo      = a.lo;
    const float *   xn      = a.xn;
    float *         mixed   = a.mixed;
    const int       n_embd  = a.n_embd;
    const int       hc      = a.hc;
    const float     w_scale = a.w_up.scale;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_hc_up_mix_q6k_sg16_r4>(
            q4s_range(gx, 1, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                q4s_hc_up_mix_q6k_sg16_r4_body(q4_item(ndi), w_data, lo, xn, mixed, n_embd, hc, w_scale);
            });
    });
}

template <int TC> void launch_hc_up_mix_q6k_sg16(sycl::queue & q, const q4a_hc_mix & a, size_t gx) {
    q4s_check_kernel_once<q4s_k_hc_up_mix_q6k_sg16<TC>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q6k_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_hc_up_mix_q6k_sg16<TC>>(
            q4s_range(gx, 1, 1, q4s_dfast_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt) {
                q4s_hc_up_mix_q6k_sg16_body<TC>(q4_item(ndi), a);
            });
    });
}

// SWAR ternary dot without lut[3] register indexing: each 2-bit code c in {0,1,2} maps to int8_t(c - 1) in {-1,0,+1}
// via ((c + 0x7f) ^ 0x80), then sum((w_i + delta) * x_i) = sum(w_i * x_i) + delta * sum(x_i).
inline float q4s_iq1_dot8_swar(uint32_t grid, float delta, float sum_x, const q4s_df_vec<float, 8> & x) {
    const uint32_t lo_i8 = ((grid & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u;
    const uint32_t hi_i8 = (((grid >> 4) & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u;
    const auto     w     = sycl::bit_cast<q4s_df_vec<int8_t, 8>>(q4s_df_vec<uint32_t, 2>{lo_i8, hi_i8});
    float          s     = (float) w[0] * x[0];
    Q4_UNROLL
    for (int i = 1; i < 8; ++i) s = q4_fma((float) w[i], x[i], s);
    return q4_fma(delta, sum_x, s);
}

inline float q4s_iq2_dot8_fast(uint64_t grid, uint32_t signs, const q4s_df_vec<float, 8> & x) {
    float s = q4s_dec::iq_signed_byte(grid, signs, 0) * x[0];
    s       = q4_fma(q4s_dec::iq_signed_byte(grid, signs, 1), x[1], s);
    s       = q4_fma(q4s_dec::iq_signed_byte(grid, signs, 2), x[2], s);
    s       = q4_fma(q4s_dec::iq_signed_byte(grid, signs, 3), x[3], s);
    s       = q4_fma(q4s_dec::iq_signed_byte(grid, signs, 4), x[4], s);
    s       = q4_fma(q4s_dec::iq_signed_byte(grid, signs, 5), x[5], s);
    s       = q4_fma(q4s_dec::iq_signed_byte(grid, signs, 6), x[6], s);
    s       = q4_fma(q4s_dec::iq_signed_byte(grid, signs, 7), x[7], s);
    return s;
}

template <uint32_t TYPE>
inline float q4s_iq_dot16_sg(const uint8_t * row, int sb, int ib, int l0, const q4s_df_vec<float, 8> & xa,
                             const q4s_df_vec<float, 8> & xb, float sx_a, float sx_b) {
    (void) sx_a;
    (void) sx_b;
    if constexpr (TYPE == q4::T_IQ1_S) {
        const uint8_t * b     = row + (uint64_t) sb * 50u;
        const float     d     = q4_f16_to_f32(q4s_df_fetch<uint16_t>(b));
        const uint32_t  h     = q4s_df_fetch<uint16_t>(b + 34 + 2 * ib);
        const float     dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u);
        const float     delta = (h & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        const uint32_t  q01   = q4s_df_fetch<uint16_t>(b + 2 + 4 * ib + l0);
        const uint32_t  g0    = mq::packed.ternaryPairs[(q01 & 0xffu) | (((h >> (3 * l0)) & 7u) << 8)];
        const uint32_t  g1    = mq::packed.ternaryPairs[(q01 >> 8) | (((h >> (3 * (l0 + 1))) & 7u) << 8)];
        return dl * (q4s_iq1_dot8_swar(g0, delta, sx_a, xa) + q4s_iq1_dot8_swar(g1, delta, sx_b, xb));
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const uint8_t * b      = row + (uint64_t) sb * 56u;
        const uint32_t  s0     = q4s_df_fetch<uint16_t>(b + 48);
        const uint32_t  s1     = q4s_df_fetch<uint16_t>(b + 50);
        const uint32_t  s2     = q4s_df_fetch<uint16_t>(b + 52);
        const uint32_t  s3     = q4s_df_fetch<uint16_t>(b + 54);
        const uint32_t  dh     = (s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u);
        const float     d      = q4_f16_to_f32((uint16_t) dh);
        const uint32_t  sw     = q4s_df_fetch<uint16_t>(b + 48 + 2 * (ib >> 1));
        const int       rr     = l0 >> 1;
        const int       sh     = 6 * (ib & 1) + 3 * rr;
        const float     dl     = d * (float) (int) (2u * ((sw >> sh) & 7u) + 1u);
        const uint32_t  hq     = b[32 + 2 * ib + rr];
        const float     delta0 = (hq & 0x08u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        const float     delta1 = (hq & 0x80u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        const uint32_t  g0     = mq::packed.ternaryPairs[(uint32_t) b[4 * ib + l0] | ((hq << 8) & 0x700u)];
        const uint32_t  g1     = mq::packed.ternaryPairs[(uint32_t) b[4 * ib + l0 + 1] | ((hq << 4) & 0x700u)];
        return dl * (q4s_iq1_dot8_swar(g0, delta0, sx_a, xa) + q4s_iq1_dot8_swar(g1, delta1, sx_b, xb));
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const uint8_t * b   = row + (uint64_t) sb * 66u;
        const float     d   = q4_f16_to_f32(q4s_df_fetch<uint16_t>(b));
        const uint8_t * g   = b + 2 + 8 * ib;
        const uint32_t  aux = q4d_le32(g + 4);
        const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        const uint64_t  gr0 = mq::grids.twoRows256[g[l0]];
        const uint32_t  sg0 = mq::signs.evenMask[(aux >> (7 * l0)) & 127u];
        const uint64_t  gr1 = mq::grids.twoRows256[g[l0 + 1]];
        const uint32_t  sg1 = mq::signs.evenMask[(aux >> (7 * (l0 + 1))) & 127u];
        return db * (q4s_iq2_dot8_fast(gr0, sg0, xa) + q4s_iq2_dot8_fast(gr1, sg1, xb));
    } else {
        const uint8_t * b   = row + (uint64_t) sb * 74u;
        const float     d   = q4_f16_to_f32(q4s_df_fetch<uint16_t>(b));
        const int       rr  = l0 >> 1;
        const uint32_t  sc  = ((uint32_t) b[66 + ib] >> (4 * rr)) & 15u;
        const float     db  = d * (0.5f + (float) sc) * 0.25f;
        const uint32_t  q0  = q4s_df_fetch<uint16_t>(b + 2 + 2 * (4 * ib + l0));
        const uint32_t  q1  = q4s_df_fetch<uint16_t>(b + 2 + 2 * (4 * ib + l0 + 1));
        const uint64_t  gr0 = mq::grids.twoRows512[q0 & 511u];
        const uint32_t  sg0 = mq::signs.evenMask[q0 >> 9];
        const uint64_t  gr1 = mq::grids.twoRows512[q1 & 511u];
        const uint32_t  sg1 = mq::signs.evenMask[q1 >> 9];
        return db * (q4s_iq2_dot8_fast(gr0, sg0, xa) + q4s_iq2_dot8_fast(gr1, sg1, xb));
    }
}

template <uint32_t TYPE>
inline void q4s_moef_iq_up_core(const q4_item & it, const uint8_t * bg, const uint8_t * bu, const float * x,
                                float * act_row, uint64_t g_rb, uint64_t u_rb, int n_ff, int n_embd) {
    constexpr int R   = 4;
    const int     tid = it.tid();
    const int     sgi = tid >> 4;
    const int     l16 = tid & 15;
    const int     r0  = (it.bx() * (q4s_dfast_sg16_nt4 / 16) + sgi) * R;
    if (r0 >= n_ff) {
        return;
    }
    const sycl::sub_group sg    = it.ndi.get_sub_group();
    const int             nb    = n_embd / 256;
    const int             ib    = l16 >> 1;
    const int             l0    = (l16 & 1) * 2;
    float                 ag[R] = {};
    float                 au[R] = {};
    if constexpr (TYPE == q4::T_IQ2_XXS) {
        const bool pair2 = (((uintptr_t) bg | (uintptr_t) bu) & 3u) == 0u && (nb & 1) == 0 &&
                           g_rb == (uint64_t) nb * 66u && u_rb == (uint64_t) nb * 66u && (r0 + R <= n_ff);
        if (pair2) {
            const int        np   = nb >> 1;
            const size_t     rdw  = (size_t) np * 33u;
            const uint32_t * bg32 = reinterpret_cast<const uint32_t *>(bg) + (size_t) r0 * rdw;
            const uint32_t * bu32 = reinterpret_cast<const uint32_t *>(bu) + (size_t) r0 * rdw;
            Q4_UNROLL_N(1)
            for (int kp = 0; kp < np; ++kp) {
                {
                    const float * xp = x + (kp * 2) * 256 + l16 * 16;
                    const auto    xa = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                    const auto    xb = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 8);
                    auto one0 = [&](const uint32_t * r32) {
                        const float    d   = q4_f16_to_f32((uint16_t) (r32[0] & 0xffffu));
                        const uint32_t w0  = r32[2 * ib];
                        const uint32_t w1  = r32[2 * ib + 1];
                        const uint32_t w2  = r32[2 * ib + 2];
                        const uint32_t q4  = (w0 >> 16) | (w1 << 16);
                        const uint32_t aux = (w1 >> 16) | (w2 << 16);
                        const float    db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
                        const uint64_t gr0 = mq::grids.twoRows256[(q4 >> (8 * l0)) & 0xffu];
                        const uint64_t gr1 = mq::grids.twoRows256[(q4 >> (8 * (l0 + 1))) & 0xffu];
                        const uint32_t sg0 = mq::signs.evenMask[(aux >> (7 * l0)) & 127u];
                        const uint32_t sg1 = mq::signs.evenMask[(aux >> (7 * (l0 + 1))) & 127u];
                        return db * (q4s_iq2_dot8_fast(gr0, sg0, xa) + q4s_iq2_dot8_fast(gr1, sg1, xb));
                    };
                    Q4_UNROLL
                    for (int j = 0; j < R; ++j) {
                        ag[j] = ag[j] + one0(bg32 + (size_t) j * rdw + (size_t) kp * 33u);
                        au[j] = au[j] + one0(bu32 + (size_t) j * rdw + (size_t) kp * 33u);
                    }
                }
                {
                    const float * xp = x + (kp * 2 + 1) * 256 + l16 * 16;
                    const auto    xa = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                    const auto    xb = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 8);
                    auto one1 = [&](const uint32_t * r32) {
                        const float    d   = q4_f16_to_f32((uint16_t) (r32[16] >> 16));
                        const uint32_t q4  = r32[17 + 2 * ib];
                        const uint32_t aux = r32[18 + 2 * ib];
                        const float    db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
                        const uint64_t gr0 = mq::grids.twoRows256[(q4 >> (8 * l0)) & 0xffu];
                        const uint64_t gr1 = mq::grids.twoRows256[(q4 >> (8 * (l0 + 1))) & 0xffu];
                        const uint32_t sg0 = mq::signs.evenMask[(aux >> (7 * l0)) & 127u];
                        const uint32_t sg1 = mq::signs.evenMask[(aux >> (7 * (l0 + 1))) & 127u];
                        return db * (q4s_iq2_dot8_fast(gr0, sg0, xa) + q4s_iq2_dot8_fast(gr1, sg1, xb));
                    };
                    Q4_UNROLL
                    for (int j = 0; j < R; ++j) {
                        ag[j] = ag[j] + one1(bg32 + (size_t) j * rdw + (size_t) kp * 33u);
                        au[j] = au[j] + one1(bu32 + (size_t) j * rdw + (size_t) kp * 33u);
                    }
                }
            }
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const float vg = sycl::reduce_over_group(sg, ag[j], sycl::plus<float>());
                const float vu = sycl::reduce_over_group(sg, au[j], sycl::plus<float>());
                if (l16 == 0) {
                    act_row[r0 + j] = q4x_silu(vg) * vu;
                }
            }
            return;
        }
    }
    Q4_UNROLL_N(1)
    for (int sb = 0; sb < nb; ++sb) {
        const float * xp   = x + sb * 256 + l16 * 16;
        const auto    xa   = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
        const auto    xb   = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 8);
        const float   sx_a = ((xa[0] + xa[1]) + (xa[2] + xa[3])) + ((xa[4] + xa[5]) + (xa[6] + xa[7]));
        const float   sx_b = ((xb[0] + xb[1]) + (xb[2] + xb[3])) + ((xb[4] + xb[5]) + (xb[6] + xb[7]));
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            const int rr = r0 + j;
            if (rr >= n_ff) {
                continue;
            }
            ag[j] = ag[j] + q4s_iq_dot16_sg<TYPE>(bg + (uint64_t) rr * g_rb, sb, ib, l0, xa, xb, sx_a, sx_b);
            au[j] = au[j] + q4s_iq_dot16_sg<TYPE>(bu + (uint64_t) rr * u_rb, sb, ib, l0, xa, xb, sx_a, sx_b);
        }
    }
    Q4_UNROLL
    for (int j = 0; j < R; ++j) {
        if (r0 + j >= n_ff) {
            continue;
        }
        const float vg = sycl::reduce_over_group(sg, ag[j], sycl::plus<float>());
        const float vu = sycl::reduce_over_group(sg, au[j], sycl::plus<float>());
        if (l16 == 0) {
            act_row[r0 + j] = q4x_silu(vg) * vu;
        }
    }
}

inline float q4s_iq4_xs_dot16_sg(int l16, const uint8_t * b, bool a8, int ib, const float * cl,
                                 const q4s_df_vec<float, 8> & xlo, const q4s_df_vec<float, 8> & xhi) {
    uint32_t d_shi, scl;
    if (a8) {
        const sycl::uint2 hv = *reinterpret_cast<const sycl::uint2 *>(b);
        d_shi                = hv.x();
        scl                  = hv.y();
    } else {
        d_shi = q4d_le32(b);
        scl   = q4d_le32(b + 4);
    }
    const float    d   = q4_f16_to_f32((uint16_t) (d_shi & 0xffffu));
    const uint32_t shi = d_shi >> 16;
    const uint32_t ls  = ((scl >> (4 * ib)) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
    const float    dl  = d * (float) ((int) ls - 32);
    uint32_t       q0, q1;
    q4s_dec::ld_u32x2(b + 8 + 8 * l16, a8, q0, q1);
    float s = cl[q0 & 15u] * xlo[0];
    s       = q4_fma(cl[(q0 >> 8) & 15u], xlo[1], s);
    s       = q4_fma(cl[(q0 >> 16) & 15u], xlo[2], s);
    s       = q4_fma(cl[(q0 >> 24) & 15u], xlo[3], s);
    s       = q4_fma(cl[q1 & 15u], xlo[4], s);
    s       = q4_fma(cl[(q1 >> 8) & 15u], xlo[5], s);
    s       = q4_fma(cl[(q1 >> 16) & 15u], xlo[6], s);
    s       = q4_fma(cl[(q1 >> 24) & 15u], xlo[7], s);
    s       = q4_fma(cl[(q0 >> 4) & 15u], xhi[0], s);
    s       = q4_fma(cl[(q0 >> 12) & 15u], xhi[1], s);
    s       = q4_fma(cl[(q0 >> 20) & 15u], xhi[2], s);
    s       = q4_fma(cl[q0 >> 28], xhi[3], s);
    s       = q4_fma(cl[(q1 >> 4) & 15u], xhi[4], s);
    s       = q4_fma(cl[(q1 >> 12) & 15u], xhi[5], s);
    s       = q4_fma(cl[(q1 >> 20) & 15u], xhi[6], s);
    s       = q4_fma(cl[q1 >> 28], xhi[7], s);
    return dl * s;
}

inline float q4s_iq4_nl_dot8_vals(uint32_t q4, const float * cl, const q4s_df_vec<float, 4> & xlo,
                                  const q4s_df_vec<float, 4> & xhi) {
    float s = cl[q4 & 15u] * xlo[0];
    s       = q4_fma(cl[(q4 >> 8) & 15u], xlo[1], s);
    s       = q4_fma(cl[(q4 >> 16) & 15u], xlo[2], s);
    s       = q4_fma(cl[(q4 >> 24) & 15u], xlo[3], s);
    s       = q4_fma(cl[(q4 >> 4) & 15u], xhi[0], s);
    s       = q4_fma(cl[(q4 >> 12) & 15u], xhi[1], s);
    s       = q4_fma(cl[(q4 >> 20) & 15u], xhi[2], s);
    s       = q4_fma(cl[q4 >> 28], xhi[3], s);
    return s;
}

template <uint32_t TYPE>
inline void q4s_moef_iq4_4rows_acc(const sycl::sub_group & sg, int l16, const uint8_t * base, uint64_t rb, int r0,
                                   int n_ff, int n_embd, const float * x, const float * cl, float (&acc)[4]) {
    constexpr int R = 4;
    if constexpr (TYPE == q4::T_IQ4_XS) {
        const int  nb = n_embd >> 8;
        const int  ib = l16 >> 1;
        const int  hf = l16 & 1;
        const bool a8 = (((uintptr_t) base | (uintptr_t) rb) & 7u) == 0u;
        Q4_UNROLL_N(1)
        for (int sb = 0; sb < nb; ++sb) {
            const float * xp  = x + sb * 256 + ib * 32 + hf * 8;
            const auto    xlo = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
            const auto    xhi = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 16);
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                if (r0 + j >= n_ff) continue;
                const uint8_t * b = base + (uint64_t) (r0 + j) * rb + (uint64_t) sb * 136u;
                acc[j]            = acc[j] + q4s_iq4_xs_dot16_sg(l16, b, a8, ib, cl, xlo, xhi);
            }
        }
    } else {
        const int  nb = n_embd >> 5;
        const int  n4 = nb >> 2;
        const bool a4 = (((uintptr_t) base | (uintptr_t) rb) & 3u) == 0u;
        if (a4) {
            const int b = l16 >> 2;
            const int k = l16 & 3;
            Q4_UNROLL_N(1)
            for (int qi = 0; qi < n4; ++qi) {
                const float * xp  = x + (qi * 4 + b) * 32 + k * 4;
                const auto    xlo = q4s_df_fetch<q4s_df_vec<float, 4>>(xp);
                const auto    xhi = q4s_df_fetch<q4s_df_vec<float, 4>>(xp + 16);
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    if (r0 + j >= n_ff) continue;
                    const uint32_t * row32 = reinterpret_cast<const uint32_t *>(base + (uint64_t) (r0 + j) * rb);
                    float            d;
                    uint32_t         q4;
                    q4s_dec::iq4_nl_unpack4(sg, l16, b, row32 + (uint64_t) qi * 18u, d, q4);
                    acc[j] = q4_fma(d, q4s_iq4_nl_dot8_vals(q4, cl, xlo, xhi), acc[j]);
                }
            }
        } else {
            Q4_UNROLL_N(1)
            for (int bi = 0; bi < nb; ++bi) {
                const float xl = x[bi * 32 + l16];
                const float xh = x[bi * 32 + 16 + l16];
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    if (r0 + j >= n_ff) continue;
                    const uint8_t * b  = base + (uint64_t) (r0 + j) * rb + (uint64_t) bi * 18u;
                    const uint32_t  dh = (l16 == 0) ? q4d_le16(b) : 0u;
                    const float     d  = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
                    const uint32_t  qb = b[2 + l16];
                    acc[j]             = q4_fma(d, q4_fma(cl[qb >> 4], xh, cl[qb & 15u] * xl), acc[j]);
                }
            }
        }
    }
}

template <uint32_t GTYPE, uint32_t UTYPE>
inline void q4s_moef_iq4_up_core(const q4_item & it, unsigned char * lds, const uint8_t * bg, const uint8_t * bu,
                                 const float * x, float * act_row, uint64_t g_rb, uint64_t u_rb, int n_ff,
                                 int n_embd) {
    constexpr int R   = 4;
    float *       cl  = reinterpret_cast<float *>(lds);
    const int     tid = it.tid();
    if (tid < 16) {
        cl[tid] = (float) mq::grids.curveLevels[tid];
    }
    q4_sync(it);

    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int r0  = (it.bx() * (q4s_dfast_sg16_nt4 / 16) + sgi) * R;
    if (r0 >= n_ff) {
        return;
    }
    const sycl::sub_group sg    = it.ndi.get_sub_group();
    float                 ag[R] = {};
    float                 au[R] = {};
    if constexpr (GTYPE == q4::T_IQ4_XS && UTYPE == q4::T_IQ4_XS) {
        const int  nb  = n_embd >> 8;
        const int  ib  = l16 >> 1;
        const int  hf  = l16 & 1;
        const bool ag8 = (((uintptr_t) bg | (uintptr_t) g_rb) & 7u) == 0u;
        const bool au8 = (((uintptr_t) bu | (uintptr_t) u_rb) & 7u) == 0u;
        if (ag8 && au8 && r0 + R <= n_ff) {
            Q4_UNROLL_N(1)
            for (int sb = 0; sb < nb; ++sb) {
                const float * xp  = x + sb * 256 + ib * 32 + hf * 8;
                const auto    xlo = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                const auto    xhi = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 16);
                sycl::uint2   hg[R], qg[R], hu[R], qu[R];
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    const uint8_t * pg = bg + (uint64_t) (r0 + j) * g_rb + (uint64_t) sb * 136u;
                    const uint8_t * pu = bu + (uint64_t) (r0 + j) * u_rb + (uint64_t) sb * 136u;
                    hg[j]              = *reinterpret_cast<const sycl::uint2 *>(pg);
                    qg[j]              = *reinterpret_cast<const sycl::uint2 *>(pg + 8 + 8 * l16);
                    hu[j]              = *reinterpret_cast<const sycl::uint2 *>(pu);
                    qu[j]              = *reinterpret_cast<const sycl::uint2 *>(pu + 8 + 8 * l16);
                }
                auto dot4 = [&](const sycl::uint2 & hh, const sycl::uint2 & qv) {
                    const float    d   = q4_f16_to_f32((uint16_t) (hh.x() & 0xffffu));
                    const uint32_t shi = hh.x() >> 16;
                    const uint32_t ls  = ((hh.y() >> (4 * ib)) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
                    const float    dl  = d * (float) ((int) ls - 32);
                    const uint32_t q0  = qv.x();
                    const uint32_t q1  = qv.y();
                    float          s   = cl[q0 & 15u] * xlo[0];
                    s                  = q4_fma(cl[(q0 >> 8) & 15u], xlo[1], s);
                    s                  = q4_fma(cl[(q0 >> 16) & 15u], xlo[2], s);
                    s                  = q4_fma(cl[(q0 >> 24) & 15u], xlo[3], s);
                    s                  = q4_fma(cl[q1 & 15u], xlo[4], s);
                    s                  = q4_fma(cl[(q1 >> 8) & 15u], xlo[5], s);
                    s                  = q4_fma(cl[(q1 >> 16) & 15u], xlo[6], s);
                    s                  = q4_fma(cl[(q1 >> 24) & 15u], xlo[7], s);
                    s                  = q4_fma(cl[(q0 >> 4) & 15u], xhi[0], s);
                    s                  = q4_fma(cl[(q0 >> 12) & 15u], xhi[1], s);
                    s                  = q4_fma(cl[(q0 >> 20) & 15u], xhi[2], s);
                    s                  = q4_fma(cl[q0 >> 28], xhi[3], s);
                    s                  = q4_fma(cl[(q1 >> 4) & 15u], xhi[4], s);
                    s                  = q4_fma(cl[(q1 >> 12) & 15u], xhi[5], s);
                    s                  = q4_fma(cl[(q1 >> 20) & 15u], xhi[6], s);
                    s                  = q4_fma(cl[q1 >> 28], xhi[7], s);
                    return dl * s;
                };
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    ag[j] = ag[j] + dot4(hg[j], qg[j]);
                    au[j] = au[j] + dot4(hu[j], qu[j]);
                }
            }
        } else {
            Q4_UNROLL_N(1)
            for (int sb = 0; sb < nb; ++sb) {
                const float * xp  = x + sb * 256 + ib * 32 + hf * 8;
                const auto    xlo = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                const auto    xhi = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 16);
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    if (r0 + j >= n_ff) continue;
                    const uint8_t * pg = bg + (uint64_t) (r0 + j) * g_rb + (uint64_t) sb * 136u;
                    const uint8_t * pu = bu + (uint64_t) (r0 + j) * u_rb + (uint64_t) sb * 136u;
                    ag[j]              = ag[j] + q4s_iq4_xs_dot16_sg(l16, pg, ag8, ib, cl, xlo, xhi);
                    au[j]              = au[j] + q4s_iq4_xs_dot16_sg(l16, pu, au8, ib, cl, xlo, xhi);
                }
            }
        }
    } else if constexpr (GTYPE == q4::T_IQ4_NL && UTYPE == q4::T_IQ4_NL) {
        const int  nb  = n_embd >> 5;
        const int  n4  = nb >> 2;
        const bool ag4 = (((uintptr_t) bg | (uintptr_t) g_rb) & 3u) == 0u;
        const bool au4 = (((uintptr_t) bu | (uintptr_t) u_rb) & 3u) == 0u;
        if (ag4 && au4) {
            const int b = l16 >> 2;
            const int k = l16 & 3;
            Q4_UNROLL_N(1)
            for (int qi = 0; qi < n4; ++qi) {
                const float * xp  = x + (qi * 4 + b) * 32 + k * 4;
                const auto    xlo = q4s_df_fetch<q4s_df_vec<float, 4>>(xp);
                const auto    xhi = q4s_df_fetch<q4s_df_vec<float, 4>>(xp + 16);
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    if (r0 + j >= n_ff) continue;
                    const uint32_t * rg32 = reinterpret_cast<const uint32_t *>(bg + (uint64_t) (r0 + j) * g_rb);
                    const uint32_t * ru32 = reinterpret_cast<const uint32_t *>(bu + (uint64_t) (r0 + j) * u_rb);
                    float            dg, du;
                    uint32_t         q4g, q4u;
                    q4s_dec::iq4_nl_unpack4(sg, l16, b, rg32 + (uint64_t) qi * 18u, dg, q4g);
                    q4s_dec::iq4_nl_unpack4(sg, l16, b, ru32 + (uint64_t) qi * 18u, du, q4u);
                    ag[j] = q4_fma(dg, q4s_iq4_nl_dot8_vals(q4g, cl, xlo, xhi), ag[j]);
                    au[j] = q4_fma(du, q4s_iq4_nl_dot8_vals(q4u, cl, xlo, xhi), au[j]);
                }
            }
        } else {
            q4s_moef_iq4_4rows_acc<GTYPE>(sg, l16, bg, g_rb, r0, n_ff, n_embd, x, cl, ag);
            q4s_moef_iq4_4rows_acc<UTYPE>(sg, l16, bu, u_rb, r0, n_ff, n_embd, x, cl, au);
        }
    } else {
        q4s_moef_iq4_4rows_acc<GTYPE>(sg, l16, bg, g_rb, r0, n_ff, n_embd, x, cl, ag);
        q4s_moef_iq4_4rows_acc<UTYPE>(sg, l16, bu, u_rb, r0, n_ff, n_embd, x, cl, au);
    }
    Q4_UNROLL
    for (int j = 0; j < R; ++j) {
        if (r0 + j >= n_ff) continue;
        const float vg = sycl::reduce_over_group(sg, ag[j], sycl::plus<float>());
        const float vu = sycl::reduce_over_group(sg, au[j], sycl::plus<float>());
        if (l16 == 0) {
            act_row[r0 + j] = q4x_silu(vg) * vu;
        }
    }
}

template <uint32_t TYPE, bool SLAB>
inline void q4s_moef_iq_down_core(const q4_item & it, const uint8_t * d_data, const uint8_t * const * d_exps,
                                  const float * act, float * out, const float * sh, const float * lane_buf,
                                  const int32_t * sel, const float * wts, uint64_t d_stride, uint64_t d_rb, int T,
                                  int k_il, int k0, int n_ff, int n_embd, int lda, int ldo, int ldh, int ldlane,
                                  int lsel, int lwt) {
    constexpr int R = 2;
    const int     t = it.by();
    if (t >= T) {
        return;
    }
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int r0  = (it.bx() * (q4s_dfast_sg16_nt4 / 16) + sgi) * R;
    if (r0 >= n_embd) {
        return;
    }
    const sycl::sub_group sg     = it.ndi.get_sub_group();
    const int             nb     = n_ff / 256;
    const int             ib     = l16 >> 1;
    const int             l0     = (l16 & 1) * 2;
    float                 tot[R] = {};
    for (int ju = 0; ju < k_il; ++ju) {
        const int       e  = sel[(int64_t) t * lsel + ju];
        const float     wt = wts[(int64_t) t * lwt + ju];
        const uint8_t * bd = nullptr;
        if (e >= 0) {
            if constexpr (SLAB) {
                bd = d_data + (uint64_t) e * d_stride;
            } else {
                bd = d_exps ? d_exps[e] : (d_data ? (d_data + (uint64_t) e * d_stride) : nullptr);
            }
        }
        if (bd == nullptr) {
            if (l16 == 0 && lane_buf != nullptr) {
                const float * lr = lane_buf + (int64_t) (t * k0 + ju) * ldlane;
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    if (r0 + j < n_embd) {
                        tot[j] = q4_fma(wt, lr[r0 + j], tot[j]);
                    }
                }
            }
            continue;
        }
        const float * x      = act + (int64_t) (t * k0 + ju) * lda;
        float         acc[R] = {};
        if constexpr (TYPE == q4::T_IQ2_XXS) {
            const bool pair2 = ((uintptr_t) bd & 3u) == 0u && (nb & 1) == 0 && d_rb == (uint64_t) nb * 66u &&
                               (r0 + R <= n_embd);
            if (pair2) {
                const int        np   = nb >> 1;
                const size_t     rdw  = (size_t) np * 33u;
                const uint32_t * bd32 = reinterpret_cast<const uint32_t *>(bd) + (size_t) r0 * rdw;
                Q4_UNROLL_N(1)
                for (int kp = 0; kp < np; ++kp) {
                    {
                        const float * xp = x + (kp * 2) * 256 + l16 * 16;
                        const auto    xa = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                        const auto    xb = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 8);
                        Q4_UNROLL
                        for (int j = 0; j < R; ++j) {
                            const uint32_t * r32 = bd32 + (size_t) j * rdw + (size_t) kp * 33u;
                            const float      d   = q4_f16_to_f32((uint16_t) (r32[0] & 0xffffu));
                            const uint32_t   w0  = r32[2 * ib];
                            const uint32_t   w1  = r32[2 * ib + 1];
                            const uint32_t   w2  = r32[2 * ib + 2];
                            const uint32_t   q4  = (w0 >> 16) | (w1 << 16);
                            const uint32_t   aux = (w1 >> 16) | (w2 << 16);
                            const float      db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
                            const uint64_t   gr0 = mq::grids.twoRows256[(q4 >> (8 * l0)) & 0xffu];
                            const uint64_t   gr1 = mq::grids.twoRows256[(q4 >> (8 * (l0 + 1))) & 0xffu];
                            const uint32_t   sg0 = mq::signs.evenMask[(aux >> (7 * l0)) & 127u];
                            const uint32_t   sg1 = mq::signs.evenMask[(aux >> (7 * (l0 + 1))) & 127u];
                            acc[j] = q4_fma(db, q4s_iq2_dot8_fast(gr0, sg0, xa) + q4s_iq2_dot8_fast(gr1, sg1, xb), acc[j]);
                        }
                    }
                    {
                        const float * xp = x + (kp * 2 + 1) * 256 + l16 * 16;
                        const auto    xa = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                        const auto    xb = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 8);
                        Q4_UNROLL
                        for (int j = 0; j < R; ++j) {
                            const uint32_t * r32 = bd32 + (size_t) j * rdw + (size_t) kp * 33u;
                            const float      d   = q4_f16_to_f32((uint16_t) (r32[16] >> 16));
                            const uint32_t   q4  = r32[17 + 2 * ib];
                            const uint32_t   aux = r32[18 + 2 * ib];
                            const float      db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
                            const uint64_t   gr0 = mq::grids.twoRows256[(q4 >> (8 * l0)) & 0xffu];
                            const uint64_t   gr1 = mq::grids.twoRows256[(q4 >> (8 * (l0 + 1))) & 0xffu];
                            const uint32_t   sg0 = mq::signs.evenMask[(aux >> (7 * l0)) & 127u];
                            const uint32_t   sg1 = mq::signs.evenMask[(aux >> (7 * (l0 + 1))) & 127u];
                            acc[j] = q4_fma(db, q4s_iq2_dot8_fast(gr0, sg0, xa) + q4s_iq2_dot8_fast(gr1, sg1, xb), acc[j]);
                        }
                    }
                }
            } else {
                Q4_UNROLL_N(1)
                for (int sb = 0; sb < nb; ++sb) {
                    const float * xp = x + sb * 256 + l16 * 16;
                    const auto    xa = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                    const auto    xb = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 8);
                    Q4_UNROLL
                    for (int j = 0; j < R; ++j) {
                        if (r0 + j >= n_embd) continue;
                        const uint8_t * row = bd + (uint64_t) (r0 + j) * d_rb;
                        acc[j]              = acc[j] + q4s_iq_dot16_sg<TYPE>(row, sb, ib, l0, xa, xb, 0.0f, 0.0f);
                    }
                }
            }
        } else {
            Q4_UNROLL_N(1)
            for (int sb = 0; sb < nb; ++sb) {
                const float * xp   = x + sb * 256 + l16 * 16;
                const auto    xa   = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                const auto    xb   = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 8);
                const float   sx_a = ((xa[0] + xa[1]) + (xa[2] + xa[3])) + ((xa[4] + xa[5]) + (xa[6] + xa[7]));
                const float   sx_b = ((xb[0] + xb[1]) + (xb[2] + xb[3])) + ((xb[4] + xb[5]) + (xb[6] + xb[7]));
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    if (r0 + j >= n_embd) continue;
                    const uint8_t * row = bd + (uint64_t) (r0 + j) * d_rb;
                    acc[j]              = acc[j] + q4s_iq_dot16_sg<TYPE>(row, sb, ib, l0, xa, xb, sx_a, sx_b);
                }
            }
        }
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            if (r0 + j >= n_embd) continue;
            const float s = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
            if (l16 == 0) {
                tot[j] = q4_fma(wt, s, tot[j]);
            }
        }
    }
    if (l16 == 0) {
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            const int rr = r0 + j;
            if (rr >= n_embd) continue;
            float v = tot[j];
            if (sh != nullptr) {
                v = v + sh[(int64_t) t * ldh + rr];
            }
            out[(int64_t) t * ldo + rr] = v;
        }
    }
}

inline void q4s_moef_q4k_row_dot_u4(int j64, const sycl::uint4 & hv, const sycl::uint2 & qv,
                                    const q4s_df_vec<float, 8> & xlo, const q4s_df_vec<float, 8> & xhi,
                                    float sl, float sh, float & acc) {
    const float d   = q4_f16_to_f32((uint16_t) (hv.x() & 0xffffu));
    const float dmn = q4_f16_to_f32((uint16_t) (hv.x() >> 16));
    int         sc0, mn0, sc1, mn1;
    q4s_df_k4_sc_pair(hv.y(), hv.z(), hv.w(), j64, sc0, mn0, sc1, mn1);
    const auto ql = sycl::bit_cast<q4s_df_vec<uint8_t, 8>>(
        q4s_df_vec<uint32_t, 2>{qv.x() & 0x0f0f0f0fu, qv.y() & 0x0f0f0f0fu});
    const auto qh = sycl::bit_cast<q4s_df_vec<uint8_t, 8>>(
        q4s_df_vec<uint32_t, 2>{(qv.x() >> 4) & 0x0f0f0f0fu, (qv.y() >> 4) & 0x0f0f0f0fu});
    float slo = (float) ql[0] * xlo[0];
    Q4_UNROLL
    for (int i = 1; i < 8; ++i) slo = q4_fma((float) ql[i], xlo[i], slo);
    float shi = (float) qh[0] * xhi[0];
    Q4_UNROLL
    for (int i = 1; i < 8; ++i) shi = q4_fma((float) qh[i], xhi[i], shi);
    acc = q4_fma(d * (float) sc0, slo, acc);
    acc = q4_fma(-(dmn * (float) mn0), sl, acc);
    acc = q4_fma(d * (float) sc1, shi, acc);
    acc = q4_fma(-(dmn * (float) mn1), sh, acc);
}

inline void q4s_moef_q4k_row_dot_sg16(const sycl::sub_group & sg, int l16, int j64, const uint8_t * b, bool a4,
                                      bool a8, const q4s_df_vec<float, 8> & xlo, const q4s_df_vec<float, 8> & xhi,
                                      float sl, float sh, float & acc) {
    if (((uintptr_t) b & 15u) == 0u) {
        q4s_moef_q4k_row_dot_u4(j64, *reinterpret_cast<const sycl::uint4 *>(b),
                                *reinterpret_cast<const sycl::uint2 *>(b + 16 + 8 * l16), xlo, xhi, sl, sh, acc);
        return;
    }
    const uint32_t hdr = l16 < 4 ? (a4 ? q4q_ld32(b + 4 * l16) : q4d_le32(b + 4 * l16)) : 0u;
    const uint32_t dm  = sycl::select_from_group(sg, hdr, 0);
    const uint32_t sw0 = sycl::select_from_group(sg, hdr, 1);
    const uint32_t sw1 = sycl::select_from_group(sg, hdr, 2);
    const uint32_t sw2 = sycl::select_from_group(sg, hdr, 3);
    uint32_t       q4a, q4b;
    q4s_dec::ld_u32x2(b + 16 + 8 * l16, a8, q4a, q4b);
    q4s_moef_q4k_row_dot_u4(j64, sycl::uint4(dm, sw0, sw1, sw2), sycl::uint2(q4a, q4b), xlo, xhi, sl, sh, acc);
}

inline void q4s_moef_q4k_up_core(const q4_item & it, const uint8_t * bg, const uint8_t * bu, const float * x,
                                 float * act_row, uint64_t g_rb, uint64_t u_rb, int uoff, int n_ff, int n_embd) {
    constexpr int R   = 4;
    const int     tid = it.tid();
    const int     sgi = tid >> 4;
    const int     l16 = tid & 15;
    const int     r0  = (it.bx() * (q4s_dfast_sg16_nt4 / 16) + sgi) * R;
    if (r0 >= n_ff) {
        return;
    }
    const sycl::sub_group sg    = it.ndi.get_sub_group();
    const int             nb    = n_embd / 256;
    const int             j64   = l16 >> 2;
    const int             o     = (l16 & 3) * 8;
    const bool            ag16  = (((uintptr_t) bg | (uintptr_t) g_rb) & 15u) == 0u;
    const bool            au16  = (((uintptr_t) bu | (uintptr_t) u_rb) & 15u) == 0u;
    const bool            ag4   = (((uintptr_t) bg | (uintptr_t) g_rb) & 3u) == 0u;
    const bool            ag8   = (((uintptr_t) bg | (uintptr_t) g_rb) & 7u) == 0u;
    const bool            au4   = (((uintptr_t) bu | (uintptr_t) u_rb) & 3u) == 0u;
    const bool            au8   = (((uintptr_t) bu | (uintptr_t) u_rb) & 7u) == 0u;
    float                 ag[R] = {};
    float                 au[R] = {};
    if (ag16 && au16 && r0 + R <= n_ff) {
        Q4_UNROLL_N(1)
        for (int bi = 0; bi < nb; ++bi) {
            const float * xp  = x + bi * 256 + 64 * j64 + o;
            const auto    xlo = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
            const auto    xhi = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 32);
            const float   sl  = ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xlo[4] + xlo[5]) + (xlo[6] + xlo[7]));
            const float   sh  = ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])) + ((xhi[4] + xhi[5]) + (xhi[6] + xhi[7]));
            sycl::uint4   hg[R], hu[R];
            sycl::uint2   qg[R], qu[R];
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const uint8_t * pg = bg + (uint64_t) (r0 + j) * g_rb + (uint64_t) bi * 144u;
                const uint8_t * pu = bu + (uint64_t) (uoff + r0 + j) * u_rb + (uint64_t) bi * 144u;
                hg[j]              = *reinterpret_cast<const sycl::uint4 *>(pg);
                qg[j]              = *reinterpret_cast<const sycl::uint2 *>(pg + 16 + 8 * l16);
                hu[j]              = *reinterpret_cast<const sycl::uint4 *>(pu);
                qu[j]              = *reinterpret_cast<const sycl::uint2 *>(pu + 16 + 8 * l16);
            }
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                q4s_moef_q4k_row_dot_u4(j64, hg[j], qg[j], xlo, xhi, sl, sh, ag[j]);
                q4s_moef_q4k_row_dot_u4(j64, hu[j], qu[j], xlo, xhi, sl, sh, au[j]);
            }
        }
    } else {
        Q4_UNROLL_N(1)
        for (int bi = 0; bi < nb; ++bi) {
            const float * xp  = x + bi * 256 + 64 * j64 + o;
            const auto    xlo = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
            const auto    xhi = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 32);
            const float   sl  = ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xlo[4] + xlo[5]) + (xlo[6] + xlo[7]));
            const float   sh  = ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])) + ((xhi[4] + xhi[5]) + (xhi[6] + xhi[7]));
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const int rr = r0 + j;
                if (rr >= n_ff) continue;
                q4s_moef_q4k_row_dot_sg16(sg, l16, j64, bg + (uint64_t) rr * g_rb + (uint64_t) bi * 144u, ag4, ag8, xlo,
                                          xhi, sl, sh, ag[j]);
                q4s_moef_q4k_row_dot_sg16(sg, l16, j64, bu + (uint64_t) (uoff + rr) * u_rb + (uint64_t) bi * 144u, au4,
                                          au8, xlo, xhi, sl, sh, au[j]);
            }
        }
    }
    Q4_UNROLL
    for (int j = 0; j < R; ++j) {
        if (r0 + j >= n_ff) continue;
        const float vg = sycl::reduce_over_group(sg, ag[j], sycl::plus<float>());
        const float vu = sycl::reduce_over_group(sg, au[j], sycl::plus<float>());
        if (l16 == 0) {
            act_row[r0 + j] = q4x_silu(vg) * vu;
        }
    }
}

template <bool SLAB>
inline void q4s_moef_q4k_down_core(const q4_item & it, const uint8_t * d_data, const uint8_t * const * d_exps,
                                   const float * act, float * out, const float * sh, const float * lane_buf,
                                   const int32_t * sel, const float * wts, uint64_t d_stride, uint64_t d_rb, int T,
                                   int k_il, int k0, int n_ff, int n_embd, int lda, int ldo, int ldh, int ldlane,
                                   int lsel, int lwt) {
    constexpr int R = 2;
    const int     t = it.by();
    if (t >= T) {
        return;
    }
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int r0  = (it.bx() * (q4s_dfast_sg16_nt4 / 16) + sgi) * R;
    if (r0 >= n_embd) {
        return;
    }
    const sycl::sub_group sg     = it.ndi.get_sub_group();
    const int             nb     = n_ff / 256;
    const int             j64    = l16 >> 2;
    const int             o      = (l16 & 3) * 8;
    float                 tot[R] = {};
    for (int ju = 0; ju < k_il; ++ju) {
        const int       e  = sel[(int64_t) t * lsel + ju];
        const float     wt = wts[(int64_t) t * lwt + ju];
        const uint8_t * bd = nullptr;
        if (e >= 0) {
            if constexpr (SLAB) {
                bd = d_data + (uint64_t) e * d_stride;
            } else {
                bd = d_exps ? d_exps[e] : (d_data ? (d_data + (uint64_t) e * d_stride) : nullptr);
            }
        }
        if (bd == nullptr) {
            if (l16 == 0 && lane_buf != nullptr) {
                const float * lr = lane_buf + (int64_t) (t * k0 + ju) * ldlane;
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    if (r0 + j < n_embd) {
                        tot[j] = q4_fma(wt, lr[r0 + j], tot[j]);
                    }
                }
            }
            continue;
        }
        const bool    a16    = (((uintptr_t) bd | (uintptr_t) d_rb) & 15u) == 0u;
        const bool    a4     = (((uintptr_t) bd | (uintptr_t) d_rb) & 3u) == 0u;
        const bool    a8     = (((uintptr_t) bd | (uintptr_t) d_rb) & 7u) == 0u;
        const float * x      = act + (int64_t) (t * k0 + ju) * lda;
        float         acc[R] = {};
        if (a16 && r0 + R <= n_embd) {
            Q4_UNROLL_N(1)
            for (int bi = 0; bi < nb; ++bi) {
                const float * xp  = x + bi * 256 + 64 * j64 + o;
                const auto    xlo = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                const auto    xhi = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 32);
                const float   sl  = ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xlo[4] + xlo[5]) + (xlo[6] + xlo[7]));
                const float   sh  = ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])) + ((xhi[4] + xhi[5]) + (xhi[6] + xhi[7]));
                sycl::uint4   h[R];
                sycl::uint2   qv[R];
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    const uint8_t * b = bd + (uint64_t) (r0 + j) * d_rb + (uint64_t) bi * 144u;
                    h[j]              = *reinterpret_cast<const sycl::uint4 *>(b);
                    qv[j]             = *reinterpret_cast<const sycl::uint2 *>(b + 16 + 8 * l16);
                }
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    q4s_moef_q4k_row_dot_u4(j64, h[j], qv[j], xlo, xhi, sl, sh, acc[j]);
                }
            }
        } else {
            Q4_UNROLL_N(1)
            for (int bi = 0; bi < nb; ++bi) {
                const float * xp  = x + bi * 256 + 64 * j64 + o;
                const auto    xlo = q4s_df_fetch<q4s_df_vec<float, 8>>(xp);
                const auto    xhi = q4s_df_fetch<q4s_df_vec<float, 8>>(xp + 32);
                const float   sl  = ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xlo[4] + xlo[5]) + (xlo[6] + xlo[7]));
                const float   sh  = ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])) + ((xhi[4] + xhi[5]) + (xhi[6] + xhi[7]));
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    const int rr = r0 + j;
                    if (rr >= n_embd) continue;
                    q4s_moef_q4k_row_dot_sg16(sg, l16, j64, bd + (uint64_t) rr * d_rb + (uint64_t) bi * 144u, a4, a8,
                                              xlo, xhi, sl, sh, acc[j]);
                }
            }
        }
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            if (r0 + j >= n_embd) continue;
            const float s = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
            if (l16 == 0) {
                tot[j] = q4_fma(wt, s, tot[j]);
            }
        }
    }
    if (l16 == 0) {
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            const int rr = r0 + j;
            if (rr >= n_embd) continue;
            float v = tot[j];
            if (sh != nullptr) {
                v = v + sh[(int64_t) t * ldh + rr];
            }
            out[(int64_t) t * ldo + rr] = v;
        }
    }
}

// Streaming T_cap == 1 fused GDN scan + gated RMSNorm (NT = 256, 16 SGs per WG, 8 rows streamed per SG).
// Keeps only 8 float state registers live at a time (4x smaller GRF footprint than q4k_gdn_scan_out_t1<512>)
// with bit-identical FP32 FMA and reduction order.
inline void q4s_gdn_scan_out_t1_1tok_body(const q4_item & it, unsigned char * lds, const q4_step * step_ptr,
                                          uint8_t * st_base, const float * x_ptr, const float * g_ptr,
                                          const float * beta_ptr, const float * z_ptr, const float * norm_w_ptr,
                                          float * y_ptr, uint64_t slot_bytes, uint64_t ssm_off, int Hk, int kd,
                                          float eps) {
    const q4_step & st_rec = *step_ptr;
    if (st_rec.T <= 0) {
        return;
    }
    const int tid = it.tid();
    const int g   = tid >> 4;
    const int l   = tid & 15;
    const int h   = it.bx();
    const int kh  = h % Hk;

    float * ks  = reinterpret_cast<float *>(lds);
    float * qs  = ks + 128;
    float * os  = qs + 128;
    float * red = os + 128;

    const float * xt = x_ptr;
    if (tid < 128) {
        ks[tid] = xt[kd + kh * 128 + tid];
    } else {
        qs[tid - 128] = xt[kh * 128 + (tid - 128)];
    }
    q4_sync(it);

    const float eg         = q4g_fast_expf(g_ptr[h]);
    const float bt         = beta_ptr[h];
    const float inv_sqrt_s = 1.0f / q4_sqrtf(128.0f);
    const int   e0         = 4 * l;
    const int   e1         = 64 + 4 * l;

    float k0, k1, k2, k3, k4, k5, k6, k7;
    q4h_ld4(ks + e0, true, k0, k1, k2, k3);
    q4h_ld4(ks + e1, true, k4, k5, k6, k7);
    float q0, q1, q2, q3, q4, q5, q6, q7;
    q4h_ld4(qs + e0, true, q0, q1, q2, q3);
    q4h_ld4(qs + e1, true, q4, q5, q6, q7);

    float * Mbase = reinterpret_cast<float *>(st_base + (uint64_t) st_rec.slot * slot_bytes + ssm_off) +
                    (size_t) (h << 7) * 128u;
    Q4_UNROLL_N(1)
    for (int r = 0; r < 8; ++r) {
        const int  j    = g + 16 * r;
        float *    Mr   = Mbase + (size_t) j * 128u;
        const bool ma16 = ((uintptr_t) Mr & 15u) == 0u;
        float      m0, m1, m2, m3, m4, m5, m6, m7;
        q4h_ld4(Mr + e0, ma16, m0, m1, m2, m3);
        q4h_ld4(Mr + e1, ma16, m4, m5, m6, m7);

        m0 = m0 * eg; m1 = m1 * eg; m2 = m2 * eg; m3 = m3 * eg;
        m4 = m4 * eg; m5 = m5 * eg; m6 = m6 * eg; m7 = m7 * eg;

        float dacc = q4x_fma(m0, k0, 0.0f);
        dacc       = q4x_fma(m1, k1, dacc);
        dacc       = q4x_fma(m2, k2, dacc);
        dacc       = q4x_fma(m3, k3, dacc);
        dacc       = q4x_fma(m4, k4, dacc);
        dacc       = q4x_fma(m5, k5, dacc);
        dacc       = q4x_fma(m6, k6, dacc);
        dacc       = q4x_fma(m7, k7, dacc);
        const float d     = q4_sum16(it, dacc);
        const float vj    = xt[2 * kd + h * 128 + j];
        const float delta = (vj - d) * bt;

        m0 = m0 + k0 * delta; m1 = m1 + k1 * delta; m2 = m2 + k2 * delta; m3 = m3 + k3 * delta;
        m4 = m4 + k4 * delta; m5 = m5 + k5 * delta; m6 = m6 + k6 * delta; m7 = m7 + k7 * delta;

        q4h_st4(Mr + e0, ma16, m0, m1, m2, m3);
        q4h_st4(Mr + e1, ma16, m4, m5, m6, m7);

        float oacc = q4x_fma(m0, q0, 0.0f);
        oacc       = q4x_fma(m1, q1, oacc);
        oacc       = q4x_fma(m2, q2, oacc);
        oacc       = q4x_fma(m3, q3, oacc);
        oacc       = q4x_fma(m4, q4, oacc);
        oacc       = q4x_fma(m5, q5, oacc);
        oacc       = q4x_fma(m6, q6, oacc);
        oacc       = q4x_fma(m7, q7, oacc);
        const float ov = q4_sum16(it, oacc);
        if (l == 0) {
            os[j] = ov * inv_sqrt_s;
        }
    }
    q4_sync(it);

    const float xv  = tid < 128 ? os[tid] : 0.0f;
    const float s16 = q4_sum16(it, xv * xv);
    if (tid < 128 && l == 0) {
        red[g] = s16;
    }
    q4_sync(it);
    if (tid < 128) {
        float ss = red[0];
        Q4_UNROLL
        for (int k = 1; k < 8; ++k) {
            ss = ss + red[k];
        }
        const float scale = 1.0f / q4_sqrtf(ss / 128.0f + eps);
        const float zv    = z_ptr[(size_t) h * 128u + (size_t) tid];
        y_ptr[(size_t) h * 128u + (size_t) tid] = ((xv * scale) * norm_w_ptr[tid]) * q4g_fast_sigmoid(zv);
    }
}

template <uint32_t TYPE> void launch_moef_iq_up_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    const bool      slab     = a.gate.experts == nullptr && a.up.experts == nullptr && a.down.experts == nullptr &&
                               a.gate.data != nullptr && a.up.data != nullptr;
    const float *   cur      = a.cur;
    float *         act      = a.act;
    const int32_t * sel      = a.sel;
    const uint64_t  g_stride = a.gate.expert_stride;
    const uint64_t  u_stride = a.up.expert_stride;
    const uint64_t  g_rb     = a.gate.row_bytes;
    const uint64_t  u_rb     = a.up.row_bytes;
    const int       T = a.T, k_il = a.k_il, k0 = a.k0, n_ff = a.n_ff, n_embd = a.n_embd;
    const int       ldx = a.ldx, lda = a.lda, lsel = a.lsel;
    if (slab) {
        q4s_check_kernel_once<q4s_k_moef_iq_up<TYPE, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up<slab>");
        const uint8_t * g_data = a.gate.data;
        const uint8_t * u_data = a.up.data;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_moef_iq_up<TYPE, true>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    const q4_item it(ndi);
                    const int     t  = it.by() / k_il;
                    const int     ju = it.by() - t * k_il;
                    if (t >= T || ju >= k_il) return;
                    const int e = sel[(int64_t) t * lsel + ju];
                    if (e < 0) return;
                    const uint8_t * bg = g_data + (uint64_t) e * g_stride;
                    const uint8_t * bu = u_data + (uint64_t) e * u_stride;
                    q4s_moef_iq_up_core<TYPE>(it, bg, bu, cur + (int64_t) t * ldx, act + (int64_t) (t * k0 + ju) * lda,
                                              g_rb, u_rb, n_ff, n_embd);
                });
        });
    } else {
        q4s_check_kernel_once<q4s_k_moef_iq_up<TYPE, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up");
        const uint8_t *         g_data = a.gate.data;
        const uint8_t *         u_data = a.up.data;
        const uint8_t * const * g_exps = a.gate.experts;
        const uint8_t * const * u_exps = a.up.experts;
        const uint8_t * const * d_exps = a.down.experts;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_moef_iq_up<TYPE, false>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    const q4_item it(ndi);
                    const int     t  = it.by() / k_il;
                    const int     ju = it.by() - t * k_il;
                    if (t >= T || ju >= k_il) return;
                    const int e = sel[(int64_t) t * lsel + ju];
                    if (e < 0 || (d_exps != nullptr && d_exps[e] == nullptr)) return;
                    const uint8_t * bg = g_exps ? g_exps[e] : (g_data ? (g_data + (uint64_t) e * g_stride) : nullptr);
                    const uint8_t * bu = u_exps ? u_exps[e] : (u_data ? (u_data + (uint64_t) e * u_stride) : nullptr);
                    if (bg == nullptr || bu == nullptr) return;
                    q4s_moef_iq_up_core<TYPE>(it, bg, bu, cur + (int64_t) t * ldx, act + (int64_t) (t * k0 + ju) * lda,
                                              g_rb, u_rb, n_ff, n_embd);
                });
        });
    }
}

template <uint32_t GTYPE, uint32_t UTYPE>
void launch_moef_iq4_up_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    const bool      slab     = a.gate.experts == nullptr && a.up.experts == nullptr && a.down.experts == nullptr &&
                               a.gate.data != nullptr && a.up.data != nullptr;
    const float *   cur      = a.cur;
    float *         act      = a.act;
    const int32_t * sel      = a.sel;
    const uint64_t  g_stride = a.gate.expert_stride;
    const uint64_t  u_stride = a.up.expert_stride;
    const uint64_t  g_rb     = a.gate.row_bytes;
    const uint64_t  u_rb     = a.up.row_bytes;
    const int       T = a.T, k_il = a.k_il, k0 = a.k0, n_ff = a.n_ff, n_embd = a.n_embd;
    const int       ldx = a.ldx, lda = a.lda, lsel = a.lsel;
    if (slab) {
        q4s_check_kernel_once<q4s_k_moef_iq4_up<GTYPE, UTYPE, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up<slab>");
        const uint8_t * g_data = a.gate.data;
        const uint8_t * u_data = a.up.data;
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
            h.parallel_for<q4s_k_moef_iq4_up<GTYPE, UTYPE, true>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    const q4_item it(ndi);
                    const int     t  = it.by() / k_il;
                    const int     ju = it.by() - t * k_il;
                    if (t >= T || ju >= k_il) return;
                    const int e = sel[(int64_t) t * lsel + ju];
                    if (e < 0) return;
                    const uint8_t * bg = g_data + (uint64_t) e * g_stride;
                    const uint8_t * bu = u_data + (uint64_t) e * u_stride;
                    q4s_moef_iq4_up_core<GTYPE, UTYPE>(it, q4s_lds_ptr(lds), bg, bu, cur + (int64_t) t * ldx,
                                                       act + (int64_t) (t * k0 + ju) * lda, g_rb, u_rb, n_ff, n_embd);
                });
        });
    } else {
        q4s_check_kernel_once<q4s_k_moef_iq4_up<GTYPE, UTYPE, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up");
        const uint8_t *         g_data = a.gate.data;
        const uint8_t *         u_data = a.up.data;
        const uint8_t * const * g_exps = a.gate.experts;
        const uint8_t * const * u_exps = a.up.experts;
        const uint8_t * const * d_exps = a.down.experts;
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
            h.parallel_for<q4s_k_moef_iq4_up<GTYPE, UTYPE, false>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    const q4_item it(ndi);
                    const int     t  = it.by() / k_il;
                    const int     ju = it.by() - t * k_il;
                    if (t >= T || ju >= k_il) return;
                    const int e = sel[(int64_t) t * lsel + ju];
                    if (e < 0 || (d_exps != nullptr && d_exps[e] == nullptr)) return;
                    const uint8_t * bg = g_exps ? g_exps[e] : (g_data ? (g_data + (uint64_t) e * g_stride) : nullptr);
                    const uint8_t * bu = u_exps ? u_exps[e] : (u_data ? (u_data + (uint64_t) e * u_stride) : nullptr);
                    if (bg == nullptr || bu == nullptr) return;
                    q4s_moef_iq4_up_core<GTYPE, UTYPE>(it, q4s_lds_ptr(lds), bg, bu, cur + (int64_t) t * ldx,
                                                       act + (int64_t) (t * k0 + ju) * lda, g_rb, u_rb, n_ff, n_embd);
                });
        });
    }
}

template <uint32_t TYPE> void launch_moef_iq_down_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    const bool      slab     = a.down.experts == nullptr && a.down.data != nullptr;
    const float *   act      = a.act;
    float *         out      = a.out;
    const float *   sh       = a.sh;
    const float *   lane_buf = a.lane;
    const int32_t * sel      = a.sel;
    const float *   wts      = a.wts;
    const uint64_t  d_stride = a.down.expert_stride;
    const uint64_t  d_rb     = a.down.row_bytes;
    const int       T = a.T, k_il = a.k_il, k0 = a.k0, n_ff = a.n_ff, n_embd = a.n_embd;
    const int       lda = a.lda, ldo = a.ldo, ldh = a.ldh, ldlane = a.ldlane, lsel = a.lsel, lwt = a.lwt;
    if (slab) {
        q4s_check_kernel_once<q4s_k_moef_iq_down<TYPE, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down<slab>");
        const uint8_t * d_data = a.down.data;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_moef_iq_down<TYPE, true>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    q4s_moef_iq_down_core<TYPE, true>(q4_item(ndi), d_data, nullptr, act, out, sh, lane_buf, sel, wts,
                                                      d_stride, d_rb, T, k_il, k0, n_ff, n_embd, lda, ldo, ldh, ldlane,
                                                      lsel, lwt);
                });
        });
    } else {
        q4s_check_kernel_once<q4s_k_moef_iq_down<TYPE, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down");
        const uint8_t *         d_data = a.down.data;
        const uint8_t * const * d_exps = a.down.experts;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_moef_iq_down<TYPE, false>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    q4s_moef_iq_down_core<TYPE, false>(q4_item(ndi), d_data, d_exps, act, out, sh, lane_buf, sel, wts,
                                                       d_stride, d_rb, T, k_il, k0, n_ff, n_embd, lda, ldo, ldh, ldlane,
                                                       lsel, lwt);
                });
        });
    }
}

void launch_moef_q4k_up_sg16(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    const bool      merged   = q4a_moe_merged(a);
    const q4_wdesc & gw      = merged ? a.gate_up : a.gate;
    const q4_wdesc & uw      = merged ? a.gate_up : a.up;
    const bool      slab     = gw.experts == nullptr && uw.experts == nullptr && a.down.experts == nullptr &&
                               gw.data != nullptr && uw.data != nullptr;
    const float *   cur      = a.cur;
    float *         act      = a.act;
    const int32_t * sel      = a.sel;
    const uint64_t  g_stride = gw.expert_stride;
    const uint64_t  u_stride = uw.expert_stride;
    const uint64_t  g_rb     = gw.row_bytes;
    const uint64_t  u_rb     = uw.row_bytes;
    const int       uoff     = merged ? a.n_ff : 0;
    const int       T = a.T, k_il = a.k_il, k0 = a.k0, n_ff = a.n_ff, n_embd = a.n_embd;
    const int       ldx = a.ldx, lda = a.lda, lsel = a.lsel;
    if (slab) {
        q4s_check_kernel_once<q4s_k_moef_q4k_up_sg16<true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_q4k_up_sg16<slab>");
        const uint8_t * g_data = gw.data;
        const uint8_t * u_data = uw.data;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_moef_q4k_up_sg16<true>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    const q4_item it(ndi);
                    const int     t  = it.by() / k_il;
                    const int     ju = it.by() - t * k_il;
                    if (t >= T || ju >= k_il) return;
                    const int e = sel[(int64_t) t * lsel + ju];
                    if (e < 0) return;
                    const uint8_t * bg = g_data + (uint64_t) e * g_stride;
                    const uint8_t * bu = u_data + (uint64_t) e * u_stride;
                    q4s_moef_q4k_up_core(it, bg, bu, cur + (int64_t) t * ldx, act + (int64_t) (t * k0 + ju) * lda, g_rb,
                                         u_rb, uoff, n_ff, n_embd);
                });
        });
    } else {
        q4s_check_kernel_once<q4s_k_moef_q4k_up_sg16<false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_q4k_up_sg16");
        const uint8_t *         g_data = gw.data;
        const uint8_t *         u_data = uw.data;
        const uint8_t * const * g_exps = gw.experts;
        const uint8_t * const * u_exps = uw.experts;
        const uint8_t * const * d_exps = a.down.experts;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_moef_q4k_up_sg16<false>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    const q4_item it(ndi);
                    const int     t  = it.by() / k_il;
                    const int     ju = it.by() - t * k_il;
                    if (t >= T || ju >= k_il) return;
                    const int e = sel[(int64_t) t * lsel + ju];
                    if (e < 0 || (d_exps != nullptr && d_exps[e] == nullptr)) return;
                    const uint8_t * bg = g_exps ? g_exps[e] : (g_data ? (g_data + (uint64_t) e * g_stride) : nullptr);
                    const uint8_t * bu = u_exps ? u_exps[e] : (u_data ? (u_data + (uint64_t) e * u_stride) : nullptr);
                    if (bg == nullptr || bu == nullptr) return;
                    q4s_moef_q4k_up_core(it, bg, bu, cur + (int64_t) t * ldx, act + (int64_t) (t * k0 + ju) * lda, g_rb,
                                         u_rb, uoff, n_ff, n_embd);
                });
        });
    }
}

void launch_moef_q4k_down_sg16(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    const bool      slab     = a.down.experts == nullptr && a.down.data != nullptr;
    const float *   act      = a.act;
    float *         out      = a.out;
    const float *   sh       = a.sh;
    const float *   lane_buf = a.lane;
    const int32_t * sel      = a.sel;
    const float *   wts      = a.wts;
    const uint64_t  d_stride = a.down.expert_stride;
    const uint64_t  d_rb     = a.down.row_bytes;
    const int       T = a.T, k_il = a.k_il, k0 = a.k0, n_ff = a.n_ff, n_embd = a.n_embd;
    const int       lda = a.lda, ldo = a.ldo, ldh = a.ldh, ldlane = a.ldlane, lsel = a.lsel, lwt = a.lwt;
    if (slab) {
        q4s_check_kernel_once<q4s_k_moef_q4k_down_sg16<true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_q4k_down_sg16<slab>");
        const uint8_t * d_data = a.down.data;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_moef_q4k_down_sg16<true>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    q4s_moef_q4k_down_core<true>(q4_item(ndi), d_data, nullptr, act, out, sh, lane_buf, sel, wts,
                                                 d_stride, d_rb, T, k_il, k0, n_ff, n_embd, lda, ldo, ldh, ldlane, lsel,
                                                 lwt);
                });
        });
    } else {
        q4s_check_kernel_once<q4s_k_moef_q4k_down_sg16<false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_q4k_down_sg16");
        const uint8_t *         d_data = a.down.data;
        const uint8_t * const * d_exps = a.down.experts;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_moef_q4k_down_sg16<false>>(
                q4s_range(gx, gy, 1, q4s_dfast_sg16_nt4), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt4) {
                    q4s_moef_q4k_down_core<false>(q4_item(ndi), d_data, d_exps, act, out, sh, lane_buf, sel, wts,
                                                  d_stride, d_rb, T, k_il, k0, n_ff, n_embd, lda, ldo, ldh, ldlane,
                                                  lsel, lwt);
                });
        });
    }
}
#endif

#if Q4_SYCL_SG != 16
template <int TC> void launch_hc_up_mix_q4k(sycl::queue & q, const q4a_hc_mix & a, size_t gx, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, TC>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, TC>>(
            q4s_range(gx, 1, 1, q4k_hcfast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_hcfast_nt) {
                q4k_hc_up_mix_q4k<q4k_hcfast_nt, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}
#endif

template <int GRP_C, uint32_t KT_C>
void launch_attn_fast_t(sycl::queue & q, const q4a_attn & a, size_t slots, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_attn_fast<q4k_attn_fast_nt, GRP_C, KT_C>>(q, q4k_attn_fast_nt, "q4k_attn_fast");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_attn_fast<q4k_attn_fast_nt, GRP_C, KT_C>>(
            q4s_range(slots, (size_t) a.kv.nkv, (size_t) a.seq.T_cap, q4k_attn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_attn_fast_nt) {
                q4k_attn_fast<q4k_attn_fast_nt, GRP_C, KT_C>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <uint32_t TYPE, int P>
void launch_moef_gu_t(sycl::queue & q, const q4a_moevf & g, const q4_wdesc & up, size_t gx, size_t gy,
                      size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, TYPE, P>>(q, Q4_GEMV_NT, "q4k_moevf_gu_swiglu");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, TYPE, P>>(
            q4s_range(gx, gy, 1, Q4_GEMV_NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                q4k_moevf_gu_swiglu<Q4_GEMV_NT, TYPE, P>(q4_item(ndi), q4s_lds_ptr(lds), g, up);
            });
    });
}

#if Q4_SYCL_SG != 16
template <int G32> void launch_moef_q4k_up_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    q4s_check_kernel_once<q4s_k_moef_q4k_up<G32>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(32u * sizeof(float)), h);
        h.parallel_for<q4s_k_moef_q4k_up<G32>>(q4s_range(gx, gy, 1, Q4_GEMV_NT),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                                                   q4k_moef_q4k_up<G32>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                               });
    });
}

template <int G32> void launch_moef_q4k_down_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    q4s_check_kernel_once<q4s_k_moef_q4k_down<G32>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_moef_q4k_down<G32>>(q4s_range(gx, gy, 1, Q4_GEMV_NT),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                                                     q4k_moef_q4k_down<G32>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                 });
    });
}
#endif

}  // namespace

bool q4s_norm_fast_supported(const q4a_norm & a) {
    return a.rows > 0 && a.n >= 256 && (a.n % 4) == 0 && a.rope == nullptr && a.z == nullptr && a.post == 1.0f &&
           a.x != nullptr && a.y != nullptr;
}

void q4s_norm_fast(sycl::queue & q, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    q4s_check_kernel_once<q4s_k_norm_fast<q4k_hcfast_nt>>(q, q4k_hcfast_nt, "q4k_norm_fast");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_norm_fast<q4k_hcfast_nt>>(q4s_range((size_t) a.rows, 1, 1, q4k_hcfast_nt),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_hcfast_nt) {
                                                           q4k_norm_fast<q4k_hcfast_nt>(q4_item(ndi), q4s_lds_ptr(lds),
                                                                                        a);
                                                       });
    });
}

bool q4s_hc_combine_norm_supported(const q4a_hc_combine & c, const q4a_norm & n) {
    return c.T >= 1 && c.hc >= 1 && c.hc <= 64 && c.n_embd >= 4 && c.n_embd <= 2048 && (c.n_embd % 4) == 0 &&
           n.n == c.n_embd && n.rows == c.T * c.hc && c.ldr == c.hc * c.n_embd && n.x == c.res && n.ldx == c.n_embd &&
           n.rope == nullptr && n.z == nullptr && n.post == 1.0f && c.res != nullptr && c.blk != nullptr &&
           c.inject != nullptr && n.y != nullptr;
}

void q4s_hc_combine_norm(sycl::queue & q, const q4a_hc_combine & c, const q4a_norm & n, bool allow_one_wg) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    q4s_check_kernel_once<q4s_k_hc_combine_norm<q4k_hcfast_nt>>(q, q4k_hcfast_nt, "q4k_hc_combine_norm");
    const bool   one_wg = (allow_one_wg && c.hc == 4 && c.T > 8);
    const size_t gx     = (size_t) (one_wg ? c.T : n.rows);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_hc_combine_norm<q4k_hcfast_nt>>(
            q4s_range(gx, 1, 1, q4k_hcfast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_hcfast_nt) {
                q4k_hc_combine_norm<q4k_hcfast_nt>(q4_item(ndi), q4s_lds_ptr(lds), c, n, nullptr, 0, one_wg);
            });
    });
}

bool q4s_hc_up_mix_q4k_supported(const q4a_hc_mix & a) { return q4g_hc_up_mix_q4k_supported(a); }

void q4s_hc_up_mix_q4k(sycl::queue & q, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    const int tc = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
#if Q4_SYCL_SG == 16
    if (tc == 1) {
        launch_hc_up_mix_q4k_sg16_r4(q, a, (size_t) ((a.n_embd + 7) / 8));
        return;
    }
    const size_t gx = (size_t) ((a.n_embd + 7) / 8);
    switch (tc) {
        case 2: launch_hc_up_mix_q4k_sg16<2>(q, a, gx); break;
        case 4: launch_hc_up_mix_q4k_sg16<4>(q, a, gx); break;
        default: launch_hc_up_mix_q4k_sg16<8>(q, a, gx); break;
    }
#else
    const size_t gx  = (size_t) ((a.n_embd + 7) / 8);
    const size_t lds = (size_t) (tc * 256 + 16 * tc * a.hc) * sizeof(float);
    switch (tc) {
        case 1: launch_hc_up_mix_q4k<1>(q, a, gx, lds); break;
        case 2: launch_hc_up_mix_q4k<2>(q, a, gx, lds); break;
        case 4: launch_hc_up_mix_q4k<4>(q, a, gx, lds); break;
        default: launch_hc_up_mix_q4k<8>(q, a, gx, lds); break;
    }
#endif
}

bool q4s_hc_up_mix_q6k_supported(const q4a_hc_mix & a) {
#if Q4_SYCL_SG == 16
    return a.w_up.type == q4::T_Q6_K && a.T >= 1 && a.T <= 8 && a.w_up.n_in == 256 && a.hc >= 1 && a.hc <= 8 &&
           a.n_embd > 0 && a.w_up.data != nullptr && a.xn != nullptr && a.lo != nullptr && a.mixed != nullptr &&
           a.w_up.row_bytes == 210u;
#else
    (void) a;
    return false;
#endif
}

void q4s_hc_up_mix_q6k(sycl::queue & q, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
#if Q4_SYCL_SG == 16
    const int tc = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    if (tc == 1) {
        launch_hc_up_mix_q6k_sg16_r4(q, a, (size_t) ((a.n_embd + 7) / 8));
        return;
    }
    const size_t gx = (size_t) ((a.n_embd + 7) / 8);
    switch (tc) {
        case 2: launch_hc_up_mix_q6k_sg16<2>(q, a, gx); break;
        case 4: launch_hc_up_mix_q6k_sg16<4>(q, a, gx); break;
        default: launch_hc_up_mix_q6k_sg16<8>(q, a, gx); break;
    }
#else
    (void) q;
    throw q4::error("q4s_hc_up_mix_q6k: requires Q4_SYCL_SG == 16");
#endif
}

bool q4s_gdn_fast_supported(const q4a_gdn & a) { return q4g_gdn_fast_supported(a); }

static void q4s_gdn_conv_prep_t1_launch(sycl::queue & q, const q4a_gdn & a) {
    q4s_check_kernel_once<q4s_k_gdn_conv_prep_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_conv_prep_t1");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_conv_prep_t1<q4k_gdn_fast_nt>>(
            q4s_range((size_t) (q4a_gdn_cd(a) / q4k_gdn_fast_nt), 1, 1, q4k_gdn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_conv_prep_t1<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

void q4s_gdn_step_t1(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "scan");
    q4a_check_gdn(a, "out");
    q4s_gdn_conv_prep_t1_launch(q, a);
    q4s_check_kernel_once<q4s_k_gdn_scan_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_scan_t1");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_scan_t1<q4k_gdn_fast_nt>>(
            q4s_range((size_t) (a.Hv * 8), 1, 1, q4k_gdn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_scan_t1<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
    q4s_check_kernel_once<q4s_k_gdn_out_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_out_t1");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_out_t1<q4k_gdn_fast_nt>>(
            q4s_range((size_t) (a.Hv / 2), (size_t) a.seq.T_cap, 1, q4k_gdn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_out_t1<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

void q4s_gdn_step_t1_v2(sycl::queue & q, const q4a_gdn & a, int n_cu) {
    if (n_cu > 2 * a.Hv) {
        q4s_gdn_step_t1(q, a);
        return;
    }
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "scan");
    q4a_check_gdn(a, "out");
    q4s_gdn_conv_prep_t1_launch(q, a);
#if Q4_SYCL_SG == 16
    if (a.seq.T_cap == 1 && a.st.win == nullptr) {
        q4s_check_kernel_once<q4s_k_gdn_scan_out_t1_1tok>(q, 256u, "q4s_gdn_scan_out_t1_1tok");
        const q4_step * step_ptr   = a.seq.step;
        uint8_t *       st_base    = a.st.base;
        const float *   x_ptr      = a.x;
        const float *   g_ptr      = a.g;
        const float *   beta_ptr   = a.beta;
        const float *   z_ptr      = a.z;
        const float *   norm_w_ptr = a.norm_w;
        float *         y_ptr      = a.y;
        const uint64_t  slot_bytes = a.st.slot_bytes;
        const uint64_t  ssm_off    = a.ssm_off;
        const int       Hk         = a.Hk;
        const int       kd         = q4a_gdn_kd(a);
        const float     eps        = a.eps;
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc lds(q4s_lds_size((128u + 128u + 128u + 8u) * sizeof(float)), h);
            h.parallel_for<q4s_k_gdn_scan_out_t1_1tok>(
                q4s_range((size_t) a.Hv, 1, 1, 256u), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(256) {
                    q4s_gdn_scan_out_t1_1tok_body(q4_item(ndi), q4s_lds_ptr(lds), step_ptr, st_base, x_ptr, g_ptr,
                                                  beta_ptr, z_ptr, norm_w_ptr, y_ptr, slot_bytes, ssm_off, Hk, kd, eps);
                });
        });
        return;
    }
#endif
    q4s_check_kernel_once<q4s_k_gdn_scan_out_t1<512>>(q, 512u, "q4k_gdn_scan_out_t1<512>");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size((128u + 128u + 128u + 8u) * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_scan_out_t1<512>>(
            q4s_range((size_t) a.Hv, 1, 1, 512u), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(512) {
                q4k_gdn_scan_out_t1<512>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

bool q4s_gdn_conv_prep_pf_supported(const q4a_gdn & a) { return q4g_gdn_conv_prep_pf_supported(a); }

void q4s_gdn_conv_prep_pf(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "prep");
    q4s_check_kernel_once<q4s_k_gdn_conv_prep_pf<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_conv_prep_pf");
    const size_t n_heads = (size_t) (2 * a.Hk + a.Hv);
    const size_t gx      = (n_heads + 7u) / 8u;
    const size_t gy      = (size_t) ((a.seq.T_cap + q4k_gdn_pf_conv_tt - 1) / q4k_gdn_pf_conv_tt);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_conv_prep_pf<q4k_gdn_fast_nt>>(
            q4s_range(gx, gy, 1, q4k_gdn_fast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_conv_prep_pf<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

bool q4s_gdn_out_pf_supported(const q4a_gdn & a) { return q4g_gdn_out_pf_supported(a); }

void q4s_gdn_out_pf(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "out");
    q4s_check_kernel_once<q4s_k_gdn_out_pf<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_out_pf");
    const size_t gx = (size_t) ((a.Hv + 7) / 8);
    const size_t gy = (size_t) ((a.seq.T_cap + q4k_gdn_pf_out_tt - 1) / q4k_gdn_pf_out_tt);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_out_pf<q4k_gdn_fast_nt>>(
            q4s_range(gx, gy, 1, q4k_gdn_fast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_out_pf<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

bool q4s_attn_fast_supported(const q4a_attn & a) { return q4g_attn_fast_supported(a); }

void q4s_attn_fast(sycl::queue & q, const q4a_attn & a0) {
    (void) q4k_attn_args_check(a0, a0.seq.T_cap);
    q4a_attn      a     = a0;
    a.t0                = 0;
    const int32_t slots = a.fast_slots > 0 ? a.fast_slots : q4a_attn_slots;
    if (slots < 1 || slots > q4k_attn_fast_nt) {
        throw q4::error("q4s_attn_fast: fast_slots out of range (1..256)");
    }
    a.fast_slots        = slots;
    const int    grp    = a.nh / a.kv.nkv;
    const size_t lds    = (size_t) q4k_attn_fast_lds(grp);
    if (grp == 8 && a.kv.kv_type == q4a_kv_q8_0) {
        launch_attn_fast_t<8, q4a_kv_q8_0>(q, a, (size_t) slots, lds);
    } else if (grp == 8 && a.kv.kv_type == q4a_kv_f16) {
        launch_attn_fast_t<8, q4a_kv_f16>(q, a, (size_t) slots, lds);
    } else if (grp == 8 && a.kv.kv_type == q4a_kv_f32) {
        launch_attn_fast_t<8, q4a_kv_f32>(q, a, (size_t) slots, lds);
    } else {
        launch_attn_fast_t<0, 0xffffffffu>(q, a, (size_t) slots, lds);
    }
    q4s_check_kernel_once<q4s_k_attn_fast_merge<q4k_attn_fast_nt>>(q, q4k_attn_fast_nt, "q4k_attn_fast_merge");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds_m(q4s_lds_size((size_t) (slots * 4)), h);
        h.parallel_for<q4s_k_attn_fast_merge<q4k_attn_fast_nt>>(
            q4s_range((size_t) a.nh, (size_t) a.seq.T_cap, 1, q4k_attn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_attn_fast_nt) {
                q4k_attn_fast_merge<q4k_attn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds_m), a);
            });
    });
}

bool q4s_router_fast_supported(const q4a_router & a) { return q4g_router_fast_supported(a); }

void q4s_router_fast(sycl::queue & q, const q4a_router & a) {
    q4a_check_router(a);
    q4s_check_kernel_once<q4s_k_router_fast<q4k_attn_fast_nt>>(q, q4k_attn_fast_nt, "q4k_router_fast");
    const size_t lds = (256u + 16u + 16u + 16u) * sizeof(float);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_router_fast<q4k_attn_fast_nt>>(q4s_range((size_t) a.T, 1, 1, q4k_attn_fast_nt),
                                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_attn_fast_nt) {
                                                                q4k_router_fast<q4k_attn_fast_nt>(q4_item(ndi),
                                                                                                  q4s_lds_ptr(l), a);
                                                            });
    });
}

bool q4s_moef_gu_supported(uint32_t type, uint64_t row_bytes) { return q4g_moef_gu_supported(type, row_bytes); }

void q4s_moef_gu_swiglu(sycl::queue & q, const q4a_moevf & g, const q4_wdesc & up, int prec) {
    q4f_moe_check(g, prec, "moevf_rows");
    const size_t gx  = (size_t) ((g.mm.w.n_out + 15) / 16);
    const size_t gy  = (size_t) (g.mm.T * g.k_il);
    const size_t lds = (size_t) q4f_moe_lds(g.mm.w.row_bytes);
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                   case q4::T_##T:                                                      if (prec == 2) {                                                     launch_moef_gu_t<q4::T_##T, 2>(q, g, up, gx, gy, lds);         } else {                                                             launch_moef_gu_t<q4::T_##T, 1>(q, g, up, gx, gy, lds);         }                                                                break;
        Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4s_moef_gu_swiglu: unsupported type");
    }
}

bool q4s_moef_q4k_up_supported(const q4a_moe & a) { return q4g_moef_q4k_up_supported(a); }

void q4s_moef_q4k_up(sycl::queue & q, const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    const size_t gx = (size_t) ((a.n_ff + 15) / 16);
    const size_t gy = (size_t) (a.T * a.k_il);
    launch_moef_q4k_up_sg16(q, a, gx, gy);
#else
    const int    nb  = a.n_embd / 256;
    const int    g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int    rpb = 8 / g32;
    const size_t gx  = (size_t) ((a.n_ff + rpb - 1) / rpb);
    const size_t gy  = (size_t) (a.T * a.k_il);
    if (g32 == 1) {
        launch_moef_q4k_up_t<1>(q, a, gx, gy);
    } else if (g32 == 2) {
        launch_moef_q4k_up_t<2>(q, a, gx, gy);
    } else {
        launch_moef_q4k_up_t<4>(q, a, gx, gy);
    }
#endif
}

bool q4s_moef_q4k_down_supported(const q4a_moe & a) { return q4g_moef_q4k_down_supported(a); }

void q4s_moef_q4k_down(sycl::queue & q, const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    const size_t gx = (size_t) ((a.n_embd + 7) / 8);
    const size_t gy = (size_t) a.T;
    launch_moef_q4k_down_sg16(q, a, gx, gy);
#else
    const int    nb  = a.n_ff / 256;
    const int    g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int    rpb = 8 / g32;
    const size_t gx  = (size_t) ((a.n_embd + rpb - 1) / rpb);
    const size_t gy  = (size_t) a.T;
    if (g32 == 1) {
        launch_moef_q4k_down_t<1>(q, a, gx, gy);
    } else if (g32 == 2) {
        launch_moef_q4k_down_t<2>(q, a, gx, gy);
    } else {
        launch_moef_q4k_down_t<4>(q, a, gx, gy);
    }
#endif
}

bool q4s_moef_iq_up_supported(const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    if (a.T < 1 || a.T > 16 || q4a_moe_merged(a) || a.n_ff <= 0 || a.n_embd <= 0 || (a.n_embd % 256) != 0 ||
        a.k_il <= 0 || a.act == nullptr || a.cur == nullptr || a.sel == nullptr || a.gate.type != a.up.type) {
        return false;
    }
    const uint32_t ty = a.gate.type;
    return ty == q4::T_IQ1_S || ty == q4::T_IQ1_M || ty == q4::T_IQ2_XXS || ty == q4::T_IQ2_XS;
#else
    (void) a;
    return false;
#endif
}

void q4s_moef_iq_up(sycl::queue & q, const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    const size_t gx = (size_t) ((a.n_ff + 15) / 16);
    const size_t gy = (size_t) (a.T * a.k_il);
    switch (a.gate.type) {
        case q4::T_IQ1_S: launch_moef_iq_up_t<q4::T_IQ1_S>(q, a, gx, gy); break;
        case q4::T_IQ1_M: launch_moef_iq_up_t<q4::T_IQ1_M>(q, a, gx, gy); break;
        case q4::T_IQ2_XXS: launch_moef_iq_up_t<q4::T_IQ2_XXS>(q, a, gx, gy); break;
        case q4::T_IQ2_XS: launch_moef_iq_up_t<q4::T_IQ2_XS>(q, a, gx, gy); break;
        default: throw q4::error("q4s_moef_iq_up: unsupported type");
    }
#else
    (void) q;
    (void) a;
    throw q4::error("q4s_moef_iq_up: requires Q4_SYCL_SG == 16");
#endif
}

bool q4s_moef_iq4_up_supported(const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    if (a.T < 1 || a.T > 16 || q4a_moe_merged(a) || a.n_ff <= 0 || a.n_embd <= 0 || (a.n_embd % 256) != 0 ||
        a.k_il <= 0 || a.act == nullptr || a.cur == nullptr || a.sel == nullptr) {
        return false;
    }
    auto is_iq4 = [](uint32_t ty) { return ty == q4::T_IQ4_XS || ty == q4::T_IQ4_NL; };
    return is_iq4(a.gate.type) && is_iq4(a.up.type);
#else
    (void) a;
    return false;
#endif
}

void q4s_moef_iq4_up(sycl::queue & q, const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    if (!q4s_slm_fits(q, 16u * sizeof(float))) {
        q4s_moe_up(q, a);
        return;
    }
    const size_t gx = (size_t) ((a.n_ff + 15) / 16);
    const size_t gy = (size_t) (a.T * a.k_il);
    if (a.gate.type == q4::T_IQ4_XS && a.up.type == q4::T_IQ4_XS) {
        launch_moef_iq4_up_t<q4::T_IQ4_XS, q4::T_IQ4_XS>(q, a, gx, gy);
    } else if (a.gate.type == q4::T_IQ4_NL && a.up.type == q4::T_IQ4_NL) {
        launch_moef_iq4_up_t<q4::T_IQ4_NL, q4::T_IQ4_NL>(q, a, gx, gy);
    } else if (a.gate.type == q4::T_IQ4_XS && a.up.type == q4::T_IQ4_NL) {
        launch_moef_iq4_up_t<q4::T_IQ4_XS, q4::T_IQ4_NL>(q, a, gx, gy);
    } else if (a.gate.type == q4::T_IQ4_NL && a.up.type == q4::T_IQ4_XS) {
        launch_moef_iq4_up_t<q4::T_IQ4_NL, q4::T_IQ4_XS>(q, a, gx, gy);
    } else {
        throw q4::error("q4s_moef_iq4_up: unsupported type");
    }
#else
    (void) q;
    (void) a;
    throw q4::error("q4s_moef_iq4_up: requires Q4_SYCL_SG == 16");
#endif
}

bool q4s_moef_iq_down_supported(const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    if (a.T < 1 || a.T > 16 || a.n_ff <= 0 || (a.n_ff % 256) != 0 || a.n_embd <= 0 || a.k_il <= 0 ||
        a.act == nullptr || a.out == nullptr || a.sel == nullptr || a.wts == nullptr) {
        return false;
    }
    const uint32_t ty = a.down.type;
    return ty == q4::T_IQ1_S || ty == q4::T_IQ1_M || ty == q4::T_IQ2_XXS || ty == q4::T_IQ2_XS;
#else
    (void) a;
    return false;
#endif
}

void q4s_moef_iq_down(sycl::queue & q, const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    const size_t gx = (size_t) ((a.n_embd + 7) / 8);
    const size_t gy = (size_t) a.T;
    switch (a.down.type) {
        case q4::T_IQ1_S: launch_moef_iq_down_t<q4::T_IQ1_S>(q, a, gx, gy); break;
        case q4::T_IQ1_M: launch_moef_iq_down_t<q4::T_IQ1_M>(q, a, gx, gy); break;
        case q4::T_IQ2_XXS: launch_moef_iq_down_t<q4::T_IQ2_XXS>(q, a, gx, gy); break;
        case q4::T_IQ2_XS: launch_moef_iq_down_t<q4::T_IQ2_XS>(q, a, gx, gy); break;
        default: throw q4::error("q4s_moef_iq_down: unsupported type");
    }
#else
    (void) q;
    (void) a;
    throw q4::error("q4s_moef_iq_down: requires Q4_SYCL_SG == 16");
#endif
}

void q4s_decode_fast_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_norm_fast<q4k_hcfast_nt>>(q, q4k_hcfast_nt, "q4k_norm_fast<256>");
    q4s_check_kernel<q4s_k_hc_combine_norm<q4k_hcfast_nt>>(q, q4k_hcfast_nt, "q4k_hc_combine_norm<256>");
#if Q4_SYCL_SG == 16
    q4s_check_kernel<q4s_k_hc_up_mix_q4k_sg16_r4>(q, q4s_dfast_sg16_nt4, "q4s_hc_up_mix_q4k_sg16_r4");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k_sg16<2>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q4k_sg16<2>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k_sg16<4>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q4k_sg16<4>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k_sg16<8>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q4k_sg16<8>");
    q4s_check_kernel<q4s_k_hc_up_mix_q6k_sg16_r4>(q, q4s_dfast_sg16_nt4, "q4s_hc_up_mix_q6k_sg16_r4");
    q4s_check_kernel<q4s_k_hc_up_mix_q6k_sg16<2>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q6k_sg16<2>");
    q4s_check_kernel<q4s_k_hc_up_mix_q6k_sg16<4>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q6k_sg16<4>");
    q4s_check_kernel<q4s_k_hc_up_mix_q6k_sg16<8>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q6k_sg16<8>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ1_S, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up<IQ1_S,slab>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ1_S, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up<IQ1_S>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ1_M, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up<IQ1_M,slab>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ1_M, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up<IQ1_M>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ2_XXS, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up<IQ2_XXS,slab>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ2_XXS, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up<IQ2_XXS>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ2_XS, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up<IQ2_XS,slab>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ2_XS, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_up<IQ2_XS>");
    q4s_check_kernel<q4s_k_moef_iq4_up<q4::T_IQ4_XS, q4::T_IQ4_XS, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up<IQ4_XS,IQ4_XS,slab>");
    q4s_check_kernel<q4s_k_moef_iq4_up<q4::T_IQ4_XS, q4::T_IQ4_XS, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up<IQ4_XS,IQ4_XS>");
    q4s_check_kernel<q4s_k_moef_iq4_up<q4::T_IQ4_NL, q4::T_IQ4_NL, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up<IQ4_NL,IQ4_NL,slab>");
    q4s_check_kernel<q4s_k_moef_iq4_up<q4::T_IQ4_NL, q4::T_IQ4_NL, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up<IQ4_NL,IQ4_NL>");
    q4s_check_kernel<q4s_k_moef_iq4_up<q4::T_IQ4_XS, q4::T_IQ4_NL, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up<IQ4_XS,IQ4_NL,slab>");
    q4s_check_kernel<q4s_k_moef_iq4_up<q4::T_IQ4_XS, q4::T_IQ4_NL, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up<IQ4_XS,IQ4_NL>");
    q4s_check_kernel<q4s_k_moef_iq4_up<q4::T_IQ4_NL, q4::T_IQ4_XS, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up<IQ4_NL,IQ4_XS,slab>");
    q4s_check_kernel<q4s_k_moef_iq4_up<q4::T_IQ4_NL, q4::T_IQ4_XS, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq4_up<IQ4_NL,IQ4_XS>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ1_S, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down<IQ1_S,slab>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ1_S, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down<IQ1_S>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ1_M, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down<IQ1_M,slab>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ1_M, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down<IQ1_M>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ2_XXS, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down<IQ2_XXS,slab>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ2_XXS, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down<IQ2_XXS>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ2_XS, true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down<IQ2_XS,slab>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ2_XS, false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_iq_down<IQ2_XS>");
    q4s_check_kernel<q4s_k_moef_q4k_up_sg16<true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_q4k_up_sg16<slab>");
    q4s_check_kernel<q4s_k_moef_q4k_up_sg16<false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_q4k_up_sg16");
    q4s_check_kernel<q4s_k_moef_q4k_down_sg16<true>>(q, q4s_dfast_sg16_nt4, "q4s_moef_q4k_down_sg16<slab>");
    q4s_check_kernel<q4s_k_moef_q4k_down_sg16<false>>(q, q4s_dfast_sg16_nt4, "q4s_moef_q4k_down_sg16");
#else
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 1>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 1>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 2>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 2>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 4>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 4>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 8>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 8>");
#endif
    q4s_check_kernel<q4s_k_gdn_conv_prep_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_conv_prep_t1<256>");
    q4s_check_kernel<q4s_k_gdn_scan_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_scan_t1<256>");
    q4s_check_kernel<q4s_k_gdn_out_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_out_t1<256>");
    q4s_check_kernel<q4s_k_gdn_scan_out_t1<512>>(q, 512, "q4k_gdn_scan_out_t1<512>");
#if Q4_SYCL_SG == 16
    q4s_check_kernel<q4s_k_gdn_scan_out_t1_1tok>(q, 256, "q4s_gdn_scan_out_t1_1tok");
#endif
    q4s_check_kernel<q4s_k_gdn_conv_prep_pf<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_conv_prep_pf<256>");
    q4s_check_kernel<q4s_k_gdn_out_pf<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_out_pf<256>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 0, 0xffffffffu>>(q, q4k_attn_fast_nt, "q4k_attn_fast<256>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 8, q4a_kv_q8_0>>(q, q4k_attn_fast_nt,
                                                                        "q4k_attn_fast<256, 8, q8_0>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 8, q4a_kv_f16>>(q, q4k_attn_fast_nt,
                                                                       "q4k_attn_fast<256, 8, f16>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 8, q4a_kv_f32>>(q, q4k_attn_fast_nt,
                                                                       "q4k_attn_fast<256, 8, f32>");
    q4s_check_kernel<q4s_k_attn_fast_merge<q4k_attn_fast_nt>>(q, q4k_attn_fast_nt, "q4k_attn_fast_merge<256>");
    q4s_check_kernel<q4s_k_router_fast<q4k_attn_fast_nt>>(q, q4k_attn_fast_nt, "q4k_router_fast<256>");
#define Q4_CASE(T)                                                                                                      q4s_check_kernel<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, q4::T_##T, 1>>(q, Q4_GEMV_NT,                                                                                                      "q4k_moevf_gu_swiglu<256, " #T ", 1>");           q4s_check_kernel<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, q4::T_##T, 2>>(q, Q4_GEMV_NT,                                                                                                      "q4k_moevf_gu_swiglu<256, " #T ", 2>");
    Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
#if Q4_SYCL_SG != 16
    q4s_check_kernel<q4s_k_moef_q4k_up<1>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up<1>");
    q4s_check_kernel<q4s_k_moef_q4k_up<2>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up<2>");
    q4s_check_kernel<q4s_k_moef_q4k_up<4>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up<4>");
    q4s_check_kernel<q4s_k_moef_q4k_down<1>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down<1>");
    q4s_check_kernel<q4s_k_moef_q4k_down<2>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down<2>");
    q4s_check_kernel<q4s_k_moef_q4k_down<4>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down<4>");
#endif
}
