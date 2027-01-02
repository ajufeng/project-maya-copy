// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// sycl/q4s_dec_mm.cpp - SYCL launchers for coalesced T = 1..8 exact FP32 dense decode GEMVs and fused
// shared-expert gate+up+SwiGLU (gpu/q4k_dec_mm.h).

#include "q4s_dec_mm.h"
#include "q4s_dec_helpers.h"
#include "q4s_xmx_info.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>

using q4g_stream_t = void *;

#include "../gpu/q4k_dec_mm.h"

template <int G32, int TC> class q4s_k_dec_f32;
template <int G32, int TC> class q4s_k_dec_f32_multi;
template <int G32, int TC> class q4s_k_dec_bf16;
template <int G32, int TC> class q4s_k_dec_bf16_multi;
template <int G32, int TC> class q4s_k_dec_q4k;
template <int G32, int TC> class q4s_k_dec_q4k_multi;
template <int G32, int TC> class q4s_k_dec_q5k;
template <int G32, int TC> class q4s_k_dec_q5k_multi;
template <int G32, int TC> class q4s_k_dec_q8_0;
template <int G32, int TC> class q4s_k_shexp_gu_swiglu_q5k;
#if Q4_SYCL_SG == 16
template <int RPB, int TC> class q4s_k_dec_bf16_sg16;
template <int RPB, int TC> class q4s_k_dec_bf16_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q4k_sg16;
template <int R> class q4s_k_dec_q4k_four_rows;
template <int R> class q4s_k_dec_q4k_four_rows_multi;
template <int RPB, int TC> class q4s_k_dec_q4k_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q5k_sg16;
template <int R> class q4s_k_dec_q5k_four_rows;
template <int R> class q4s_k_dec_q5k_four_rows_multi;
template <int RPB, int TC> class q4s_k_dec_q5k_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q6k_sg16;
template <int R> class q4s_k_dec_q6k_four_rows;
template <int R> class q4s_k_dec_q6k_four_rows_multi;
template <int RPB, int TC> class q4s_k_dec_q6k_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q8_0_row_sg16;
template <int R> class q4s_k_dec_q8_0_four_rows;
template <int R> class q4s_k_dec_q8_0_four_rows_multi;
template <int RPB, int TC> class q4s_k_dec_q8_0_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_mxfp4_sg16;
template <int RPB, int TC> class q4s_k_dec_mxfp4_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_nvfp4_sg16;
template <int RPB, int TC> class q4s_k_dec_nvfp4_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q4_0_sg16;
template <int RPB, int TC> class q4s_k_dec_q4_0_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_iq2_xxs_sg16;
template <int RPB, int TC> class q4s_k_dec_iq2_xxs_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_iq2_s_sg16;
template <int RPB, int TC> class q4s_k_dec_iq2_s_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_iq3_xxs_sg16;
template <int RPB, int TC> class q4s_k_dec_iq3_xxs_multi_sg16;
template <int TC> class q4s_k_dec_q8_0_sg16;
class q4s_k_dec_q8_0_sg16_t1_fast;
class q4s_k_dec_f32_t1_fast;
template <int RPB, int TC> class q4s_k_shexp_gu_swiglu_q5k_sg16;
class q4s_k_shexp_gu_swiglu_q5k_sk2;
template <int RPB, int TC> class q4s_k_shexp_gu_swiglu_q8_0_sg16;
class q4s_k_shexp_gu_swiglu_q8_0_sk2;
#endif

namespace {

#if Q4_SYCL_SG == 16
// Choose rows per work-group (8 -> NT=128, 4 -> NT=64, 2 -> NT=32) from effective unit count (Xe-cores).
// q4s_ctx normalizes Intel GPUs to Xe-cores (20 on Arc B580, 32 on Arc A770), matching the uniform >80-unit
// threshold across CUDA/HIP/SYCL so GPUs <= 80 units stay on rpb = 8 (unchanged on Arc B580).
// On larger Intel GPUs (n_cu > 80 when scaling is enabled), step rpb down to 4 or 2 when grid < n_cu so
// smaller projections saturate all units without changing arithmetic or reduction order.
inline int q4s_sg16_rpb(int rows, int n_cu) {
    if (n_cu <= 80) {
        return 8;
    }
    if ((rows + 7) / 8 >= n_cu) {
        return 8;
    }
    if ((rows + 3) / 4 >= n_cu) {
        return 4;
    }
    return 2;
}

inline void q4s_k4_sc_pair(uint32_t sw0, uint32_t sw1, uint32_t sw2, int j64, int & sc0, int & mn0, int & sc1,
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

inline void q4s_ld_q8_2(const uint8_t * p, bool aligned8, uint32_t & a, uint32_t & b) {
    if (aligned8) {
        const sycl::uint2 qv = *reinterpret_cast<const sycl::uint2 *>(p);
        a                    = qv.x();
        b                    = qv.y();
    } else {
        a = q4d_le32(p);
        b = q4d_le32(p + 4);
    }
}

template <int RPB, int TC>
inline void q4s_dec_q4k_sg16_body(const q4_item & it, const q4a_mm & a, int bx0, int r_mul = 1) {
    const int             tid  = it.tid();
    const int             sgi  = tid >> 4;
    const int             l16  = tid & 15;
    const uint8_t *       base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    if constexpr (TC == 1) {
        if (r_mul == 2) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 2;
            if (r0 >= a.w.n_out) return;
            const int       r1   = r0 + 1;
            const bool      has1 = r1 < a.w.n_out;
            const uint8_t * row0 = base + (uint64_t) r0 * a.w.row_bytes;
            const uint8_t * row1 = has1 ? (base + (uint64_t) r1 * a.w.row_bytes) : row0;
            const bool      a4   = (((uintptr_t) row0 | (uintptr_t) row1) & 3u) == 0u;
            const bool      a8   = (((uintptr_t) row0 | (uintptr_t) row1) & 7u) == 0u;
            float           acc0 = 0.0f;
            float           acc1 = 0.0f;
            for (int bi = 0; bi < nb; ++bi) {
                const uint8_t * b0   = row0 + (uint64_t) bi * 144u;
                const uint8_t * b1   = row1 + (uint64_t) bi * 144u;
                const uint32_t  hdr0 = l16 < 4 ? (a4 ? q4q_ld32(b0 + 4 * l16) : q4d_le32(b0 + 4 * l16)) : 0u;
                const uint32_t  hdr1 = l16 < 4 ? (a4 ? q4q_ld32(b1 + 4 * l16) : q4d_le32(b1 + 4 * l16)) : 0u;
                uint32_t        q4a0, q4b0, q4a1, q4b1;
                q4s_ld_q8_2(b0 + 16 + 8 * l16, a8, q4a0, q4b0);
                q4s_ld_q8_2(b1 + 16 + 8 * l16, a8, q4a1, q4b1);

                const int     xoff = bi * 256 + 64 * j64 + o;
                const float * xlo  = a.x + xoff;
                float         l0, l1, l2, l3, l4, l5, l6, l7;
                float         h0, h1, h2, h3, h4, h5, h6, h7;
                q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
                q4d_ld4_x(xlo + 4, xa16, l4, l5, l6, l7);
                q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
                q4d_ld4_x(xlo + 36, xa16, h4, h5, h6, h7);
                const float sl = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
                const float sh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));

                auto dot_row = [&](uint32_t hdr, uint32_t q4a, uint32_t q4b, float & acc) {
                    const uint32_t dm  = sycl::select_from_group(sg, hdr, 0);
                    const uint32_t sw0 = sycl::select_from_group(sg, hdr, 1);
                    const uint32_t sw1 = sycl::select_from_group(sg, hdr, 2);
                    const uint32_t sw2 = sycl::select_from_group(sg, hdr, 3);
                    const float    d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
                    const float    dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
                    int            sc0, mn0, sc1, mn1;
                    q4s_k4_sc_pair(sw0, sw1, sw2, j64, sc0, mn0, sc1, mn1);
                    float slo = (float) (q4a & 15u) * l0;
                    slo       = q4_fma((float) ((q4a >> 8) & 15u), l1, slo);
                    slo       = q4_fma((float) ((q4a >> 16) & 15u), l2, slo);
                    slo       = q4_fma((float) ((q4a >> 24) & 15u), l3, slo);
                    slo       = q4_fma((float) (q4b & 15u), l4, slo);
                    slo       = q4_fma((float) ((q4b >> 8) & 15u), l5, slo);
                    slo       = q4_fma((float) ((q4b >> 16) & 15u), l6, slo);
                    slo       = q4_fma((float) ((q4b >> 24) & 15u), l7, slo);
                    float shi = (float) ((q4a >> 4) & 15u) * h0;
                    shi       = q4_fma((float) ((q4a >> 12) & 15u), h1, shi);
                    shi       = q4_fma((float) ((q4a >> 20) & 15u), h2, shi);
                    shi       = q4_fma((float) ((q4a >> 28) & 15u), h3, shi);
                    shi       = q4_fma((float) ((q4b >> 4) & 15u), h4, shi);
                    shi       = q4_fma((float) ((q4b >> 12) & 15u), h5, shi);
                    shi       = q4_fma((float) ((q4b >> 20) & 15u), h6, shi);
                    shi       = q4_fma((float) ((q4b >> 28) & 15u), h7, shi);
                    acc       = q4_fma(d * (float) sc0, slo, acc);
                    acc       = q4_fma(-(dmn * (float) mn0), sl, acc);
                    acc       = q4_fma(d * (float) sc1, shi, acc);
                    acc       = q4_fma(-(dmn * (float) mn1), sh, acc);
                };
                dot_row(hdr0, q4a0, q4b0, acc0);
                dot_row(hdr1, q4a1, q4b1, acc1);
            }
            const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (l16 == 0) {
                q4k_mm_store<q4::T_Q4_K>(a, r0, 0, s0);
                if (has1) q4k_mm_store<q4::T_Q4_K>(a, r1, 0, s1);
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t *       row  = base + (uint64_t) r * a.w.row_bytes;
    const bool            a16  = ((uintptr_t) row & 15u) == 0u;
    const bool            a4   = ((uintptr_t) row & 3u) == 0u;
    const bool            a8   = ((uintptr_t) row & 7u) == 0u;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b = row + (uint64_t) bi * 144u;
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
        q4s_k4_sc_pair(sw0, sw1, sw2, j64, sc0, mn0, sc1, mn1);
        const float dl0 = d * (float) sc0;
        const float ml0 = -(dmn * (float) mn0);
        const float dl1 = d * (float) sc1;
        const float ml1 = -(dmn * (float) mn1);

        uint32_t q4a, q4b;
        q4s_ld_q8_2(b + 16 + 8 * l16, a8, q4a, q4b);
        const float qa0 = (float) (q4a & 15u);
        const float qa1 = (float) ((q4a >> 8) & 15u);
        const float qa2 = (float) ((q4a >> 16) & 15u);
        const float qa3 = (float) ((q4a >> 24) & 15u);
        const float qb0 = (float) (q4b & 15u);
        const float qb1 = (float) ((q4b >> 8) & 15u);
        const float qb2 = (float) ((q4b >> 16) & 15u);
        const float qb3 = (float) ((q4b >> 24) & 15u);
        const float pa0 = (float) ((q4a >> 4) & 15u);
        const float pa1 = (float) ((q4a >> 12) & 15u);
        const float pa2 = (float) ((q4a >> 20) & 15u);
        const float pa3 = (float) ((q4a >> 28) & 15u);
        const float pb0 = (float) ((q4b >> 4) & 15u);
        const float pb1 = (float) ((q4b >> 12) & 15u);
        const float pb2 = (float) ((q4b >> 20) & 15u);
        const float pb3 = (float) ((q4b >> 28) & 15u);

        const int xoff = bi * 256 + 64 * j64 + o;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct  = t < a.T ? t : 0;
            const float * xlo = a.x + (int64_t) ct * a.ldx + xoff;
            float         l0, l1, l2, l3, l4, l5, l6, l7;
            float         h0, h1, h2, h3, h4, h5, h6, h7;
            q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
            q4d_ld4_x(xlo + 4, xa16, l4, l5, l6, l7);
            q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
            q4d_ld4_x(xlo + 36, xa16, h4, h5, h6, h7);
            float slo = qa0 * l0;
            slo       = q4_fma(qa1, l1, slo);
            slo       = q4_fma(qa2, l2, slo);
            slo       = q4_fma(qa3, l3, slo);
            slo       = q4_fma(qb0, l4, slo);
            slo       = q4_fma(qb1, l5, slo);
            slo       = q4_fma(qb2, l6, slo);
            slo       = q4_fma(qb3, l7, slo);
            float shi = pa0 * h0;
            shi       = q4_fma(pa1, h1, shi);
            shi       = q4_fma(pa2, h2, shi);
            shi       = q4_fma(pa3, h3, shi);
            shi       = q4_fma(pb0, h4, shi);
            shi       = q4_fma(pb1, h5, shi);
            shi       = q4_fma(pb2, h6, shi);
            shi       = q4_fma(pb3, h7, shi);
            const float sl = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
            const float sh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
            acc[t]         = q4_fma(dl0, slo, acc[t]);
            acc[t]         = q4_fma(ml0, sl, acc[t]);
            acc[t]         = q4_fma(dl1, shi, acc[t]);
            acc[t]         = q4_fma(ml1, sh, acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q4_K>(a, r, t, s);
        }
    }
}

struct q4s_q5k_blk16 {
    float ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7;
    float qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7;
    float dl0, ml0, dl1, ml1;
};

inline q4s_q5k_blk16 q4s_q5k_decode16(const sycl::sub_group & sg, const uint8_t * b, bool a4, bool a8, int l16,
                                      int s0i, int s1i) {
    uint32_t dm, sw0, sw1, sw2, qha, qhb;
    if (((uintptr_t) b & 15u) == 0u) {
        const sycl::uint4 hv  = *reinterpret_cast<const sycl::uint4 *>(b);
        const sycl::uint2 qhv = *reinterpret_cast<const sycl::uint2 *>(b + 16 + 8 * (l16 & 3));
        dm                    = hv.x();
        sw0                   = hv.y();
        sw1                   = hv.z();
        sw2                   = hv.w();
        qha                   = qhv.x();
        qhb                   = qhv.y();
    } else {
        const uint32_t hdr  = l16 < 4 ? (a4 ? q4q_ld32(b + 4 * l16) : q4d_le32(b + 4 * l16)) : 0u;
        dm                  = sycl::select_from_group(sg, hdr, 0);
        sw0                 = sycl::select_from_group(sg, hdr, 1);
        sw1                 = sycl::select_from_group(sg, hdr, 2);
        sw2                 = sycl::select_from_group(sg, hdr, 3);
        const uint32_t qh_w = l16 < 8 ? (a4 ? q4q_ld32(b + 16 + 4 * l16) : q4d_le32(b + 16 + 4 * l16)) : 0u;
        const int      qi   = (l16 & 3) * 2;
        qha                 = sycl::select_from_group(sg, qh_w, qi);
        qhb                 = sycl::select_from_group(sg, qh_w, qi + 1);
    }
    uint32_t q4a, q4b;
    q4s_ld_q8_2(b + 48 + 8 * l16, a8, q4a, q4b);

    const float d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
    const float dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
    int         sc0, mn0, sc1, mn1;
    q4s_k4_sc_pair(sw0, sw1, sw2, s0i >> 1, sc0, mn0, sc1, mn1);

    q4s_q5k_blk16 w;
    using v2u = uint32_t __attribute__((ext_vector_type(2)));
    using v8u = uint8_t __attribute__((ext_vector_type(8)));
    const v2u lo_p = {(q4a & 0x0f0f0f0fu) | (((qha >> s0i) & 0x01010101u) << 4),
                      (q4b & 0x0f0f0f0fu) | (((qhb >> s0i) & 0x01010101u) << 4)};
    const v2u hi_p = {((q4a >> 4) & 0x0f0f0f0fu) | (((qha >> s1i) & 0x01010101u) << 4),
                      ((q4b >> 4) & 0x0f0f0f0fu) | (((qhb >> s1i) & 0x01010101u) << 4)};
    const v8u ql   = sycl::bit_cast<v8u>(lo_p);
    const v8u qh   = sycl::bit_cast<v8u>(hi_p);
    w.ql0          = (float) ql[0];
    w.ql1          = (float) ql[1];
    w.ql2          = (float) ql[2];
    w.ql3          = (float) ql[3];
    w.ql4          = (float) ql[4];
    w.ql5          = (float) ql[5];
    w.ql6          = (float) ql[6];
    w.ql7          = (float) ql[7];
    w.qh0          = (float) qh[0];
    w.qh1          = (float) qh[1];
    w.qh2          = (float) qh[2];
    w.qh3          = (float) qh[3];
    w.qh4          = (float) qh[4];
    w.qh5          = (float) qh[5];
    w.qh6          = (float) qh[6];
    w.qh7          = (float) qh[7];
    w.dl0 = d * (float) sc0;
    w.ml0 = -(dmn * (float) mn0);
    w.dl1 = d * (float) sc1;
    w.ml1 = -(dmn * (float) mn1);
    return w;
}

inline float q4s_q5k_dot16(const q4s_q5k_blk16 & w, float l0, float l1, float l2, float l3, float l4, float l5,
                           float l6, float l7, float sl, float h0, float h1, float h2, float h3, float h4, float h5,
                           float h6, float h7, float sh) {
    float slo = w.ql0 * l0;
    slo       = q4_fma(w.ql1, l1, slo);
    slo       = q4_fma(w.ql2, l2, slo);
    slo       = q4_fma(w.ql3, l3, slo);
    slo       = q4_fma(w.ql4, l4, slo);
    slo       = q4_fma(w.ql5, l5, slo);
    slo       = q4_fma(w.ql6, l6, slo);
    slo       = q4_fma(w.ql7, l7, slo);
    float shi = w.qh0 * h0;
    shi       = q4_fma(w.qh1, h1, shi);
    shi       = q4_fma(w.qh2, h2, shi);
    shi       = q4_fma(w.qh3, h3, shi);
    shi       = q4_fma(w.qh4, h4, shi);
    shi       = q4_fma(w.qh5, h5, shi);
    shi       = q4_fma(w.qh6, h6, shi);
    shi       = q4_fma(w.qh7, h7, shi);
    float res = w.dl0 * slo;
    res       = q4_fma(w.ml0, sl, res);
    res       = q4_fma(w.dl1, shi, res);
    res       = q4_fma(w.ml1, sh, res);
    return res;
}

template <int RPB, int TC>
inline void q4s_dec_q5k_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r    = (it.bx() - bx0) * RPB + sgi;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       row  = base + (uint64_t) r * a.w.row_bytes;
    const bool            a4   = ((uintptr_t) row & 3u) == 0u;
    const bool            a8   = ((uintptr_t) row & 7u) == 0u;
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    const int             s0i  = 2 * j64;
    const int             s1i  = s0i + 1;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const q4s_q5k_blk16 w    = q4s_q5k_decode16(sg, row + (uint64_t) bi * 176u, a4, a8, l16, s0i, s1i);
        const int           xoff = bi * 256 + 64 * j64 + o;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct  = t < a.T ? t : 0;
            const float * xlo = a.x + (int64_t) ct * a.ldx + xoff;
            float         l0, l1, l2, l3, l4, l5, l6, l7;
            float         h0, h1, h2, h3, h4, h5, h6, h7;
            q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
            q4d_ld4_x(xlo + 4, xa16, l4, l5, l6, l7);
            q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
            q4d_ld4_x(xlo + 36, xa16, h4, h5, h6, h7);
            const float sl = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
            const float sh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
            acc[t]         = acc[t] + q4s_q5k_dot16(w, l0, l1, l2, l3, l4, l5, l6, l7, sl, h0, h1, h2, h3, h4, h5, h6,
                                                    h7, sh);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q5_K>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_shexp_gu_swiglu_q5k_sg16_body(const q4_item & it, const q4a_mm & gate, const q4a_mm & up, float * y) {
    const int       tid = it.tid();
    const int       sgi = tid >> 4;
    const int       l16 = tid & 15;
    const int       r   = it.bx() * RPB + sgi;
    const uint8_t * bg  = q4d_expert(gate.w, 0);
    const uint8_t * bu  = q4d_expert(up.w, 0);
    if (bg == nullptr || bu == nullptr || r >= gate.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       rg   = bg + (uint64_t) r * gate.w.row_bytes;
    const uint8_t *       ru   = bu + (uint64_t) r * up.w.row_bytes;
    const bool            ag4  = ((uintptr_t) rg & 3u) == 0u;
    const bool            ag8  = ((uintptr_t) rg & 7u) == 0u;
    const bool            au4  = ((uintptr_t) ru & 3u) == 0u;
    const bool            au8  = ((uintptr_t) ru & 7u) == 0u;
    const bool            xa16 = ((uintptr_t) gate.x & 15u) == 0u && ((gate.ldx & 3) == 0);
    const int             nb   = gate.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    const int             s0i  = 2 * j64;
    const int             s1i  = s0i + 1;

    float ag[TC];
    float au[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }
    Q4_UNROLL_N(1)
    for (int bi = 0; bi < nb; ++bi) {
        const q4s_q5k_blk16 wg   = q4s_q5k_decode16(sg, rg + (uint64_t) bi * 176u, ag4, ag8, l16, s0i, s1i);
        const q4s_q5k_blk16 wu   = q4s_q5k_decode16(sg, ru + (uint64_t) bi * 176u, au4, au8, l16, s0i, s1i);
        const int           xoff = bi * 256 + 64 * j64 + o;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct  = t < gate.T ? t : 0;
            const float * xlo = gate.x + (int64_t) ct * gate.ldx + xoff;
            float         l0, l1, l2, l3, l4, l5, l6, l7;
            float         h0, h1, h2, h3, h4, h5, h6, h7;
            q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
            q4d_ld4_x(xlo + 4, xa16, l4, l5, l6, l7);
            q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
            q4d_ld4_x(xlo + 36, xa16, h4, h5, h6, h7);
            const float sl = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
            const float sh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
            ag[t]          = ag[t] + q4s_q5k_dot16(wg, l0, l1, l2, l3, l4, l5, l6, l7, sl, h0, h1, h2, h3, h4, h5, h6,
                                                   h7, sh);
            au[t]          = au[t] + q4s_q5k_dot16(wu, l0, l1, l2, l3, l4, l5, l6, l7, sl, h0, h1, h2, h3, h4, h5, h6,
                                                   h7, sh);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float vg = sycl::reduce_over_group(sg, ag[t], sycl::plus<float>());
        const float vu = sycl::reduce_over_group(sg, au[t], sycl::plus<float>());
        if (l16 == 0 && t < gate.T) {
            y[(int64_t) t * gate.w.n_out + r] = q4x_silu(vg) * vu;
        }
    }
}

template <int TC>
inline void q4s_dec_q8_0_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    constexpr int   P    = (TC == 1) ? 4 : 16;
    const int       r    = it.bx();
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      live = base != nullptr && r < a.w.n_out;
    const int       tid  = it.tid();
    const int       p_id = tid >> 4;
    const int       l16  = tid & 15;
    const int       np   = a.w.n_in / 64;
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);

    const sycl::sub_group sg = it.ndi.get_sub_group();
    float                 acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const int       nb  = a.w.n_in >> 5;
        if (((uintptr_t) row & 3u) == 0u && (nb & 3) == 0) {
            const uint32_t * row32 = reinterpret_cast<const uint32_t *>(row);
            const int        b     = l16 >> 2;
            const int        k     = l16 & 3;
            const int        d_dw  = (b == 0) ? 0 : ((b == 1) ? 8 : ((b == 2) ? 17 : 25));
            const int        q_dw  = (b == 0) ? (2 * k) : ((b == 1) ? (9 + 2 * k) : ((b == 2) ? (17 + 2 * k) : (26 + 2 * k)));
            const bool       odd   = (b & 1) != 0;
            const int        n4    = nb >> 2;
            using v2u              = uint32_t __attribute__((ext_vector_type(2)));
            using v8i              = int8_t __attribute__((ext_vector_type(8)));
            Q4_UNROLL_N(1)
            for (int qi = p_id; qi < n4; qi += P) {
                const uint32_t * p  = row32 + (uint64_t) qi * 34u;
                const uint32_t   dw = p[d_dw];
                const float      d  = q4_f16_to_f32((uint16_t) (odd ? (dw >> 16) : (dw & 0xffffu)));
                uint32_t         qlo, qhi;
                if (odd) {
                    qlo = p[q_dw];
                    qhi = p[q_dw + 1];
                } else {
                    const uint32_t w0 = p[q_dw], w1 = p[q_dw + 1], w2 = p[q_dw + 2];
                    qlo = (w0 >> 16) | (w1 << 16);
                    qhi = (w1 >> 16) | (w2 << 16);
                }
                const v8i wv = sycl::bit_cast<v8i>(v2u{qlo, qhi});
                const int xo = (qi * 4 + b) * 32 + k * 8;
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const int     ct = t < a.T ? t : 0;
                    const float * xp = a.x + (int64_t) ct * a.ldx + xo;
                    float         x0, x1, x2, x3, x4, x5, x6, x7;
                    q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                    q4d_ld4_x(xp + 4, xa16, x4, x5, x6, x7);
                    float s0 = (float) wv[0] * x0;
                    s0       = q4_fma((float) wv[1], x1, s0);
                    s0       = q4_fma((float) wv[2], x2, s0);
                    s0       = q4_fma((float) wv[3], x3, s0);
                    float s1 = (float) wv[4] * x4;
                    s1       = q4_fma((float) wv[5], x5, s1);
                    s1       = q4_fma((float) wv[6], x6, s1);
                    s1       = q4_fma((float) wv[7], x7, s1);
                    acc[t]   = q4_fma(d, s0 + s1, acc[t]);
                }
            }
        } else {
            const uint32_t * row32 = reinterpret_cast<const uint32_t *>(row);
            for (int pi = p_id; pi < np; pi += P) {
                const uint32_t * p      = row32 + (uint64_t) pi * 17u;
                const uint32_t   w0     = p[l16];
                uint32_t         w_next = sycl::shift_group_left(sg, w0, 1);
                const uint32_t   w16    = l16 == 15 ? p[16] : 0u;
                if (l16 == 15) {
                    w_next = w16;
                }
                const uint32_t h0 = sycl::select_from_group(sg, w0, 0);
                const uint32_t h1 = sycl::select_from_group(sg, w0, 8);
                const float    d  = l16 < 8 ? q4_f16_to_f32((uint16_t) (h0 & 0xffffu))
                                            : q4_f16_to_f32((uint16_t) (h1 >> 16));
                const uint32_t q4 = l16 < 8 ? ((w0 >> 16) | (w_next << 16)) : w_next;
                const float    v0 = (float) (int) (int8_t) (q4 & 0xffu);
                const float    v1 = (float) (int) (int8_t) ((q4 >> 8) & 0xffu);
                const float    v2 = (float) (int) (int8_t) ((q4 >> 16) & 0xffu);
                const float    v3 = (float) (int) (int8_t) ((q4 >> 24) & 0xffu);
                const int      xo = pi * 64 + 4 * l16;
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const int     ct = t < a.T ? t : 0;
                    const float * xp = a.x + (int64_t) ct * a.ldx + xo;
                    float         x0, x1, x2, x3;
                    q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                    float s = v0 * x0;
                    s       = q4_fma(v1, x1, s);
                    s       = q4_fma(v2, x2, s);
                    s       = q4_fma(v3, x3, s);
                    acc[t]  = q4_fma(d, s, acc[t]);
                }
            }
        }
    }
    float * red = reinterpret_cast<float *>(lds);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s16 = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0) {
            red[t * P + p_id] = s16;
        }
    }
    q4_sync(it);
    if (live && tid == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (t < a.T) {
                float v = red[t * P];
                Q4_UNROLL
                for (int k = 1; k < P; ++k) {
                    v = v + red[t * P + k];
                }
                q4k_mm_store<q4::T_Q8_0>(a, r, t, v);
            }
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_bf16_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r    = (it.bx() - bx0) * RPB + sgi;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       row  = base + (uint64_t) r * a.w.row_bytes;
    const bool            wa16 = ((uintptr_t) row & 15u) == 0u;
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             n    = a.w.n_in;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    int base_i = 0;
    for (; base_i + 128 <= n; base_i += 128) {
        const int       off = base_i + l16 * 8;
        const uint8_t * wp  = row + (uint64_t) off * 2u;
        uint32_t        u0, u1, u2, u3;
        if (wa16) {
            const q4f_w4 u = q4f_ld16(wp);
            u0             = u.v[0];
            u1             = u.v[1];
            u2             = u.v[2];
            u3             = u.v[3];
        } else {
            u0 = q4d_le32(wp);
            u1 = q4d_le32(wp + 4);
            u2 = q4d_le32(wp + 8);
            u3 = q4d_le32(wp + 12);
        }
        const float w0 = q4_as_f32((u0 & 0xffffu) << 16);
        const float w1 = q4_as_f32(u0 & 0xffff0000u);
        const float w2 = q4_as_f32((u1 & 0xffffu) << 16);
        const float w3 = q4_as_f32(u1 & 0xffff0000u);
        const float w4 = q4_as_f32((u2 & 0xffffu) << 16);
        const float w5 = q4_as_f32(u2 & 0xffff0000u);
        const float w6 = q4_as_f32((u3 & 0xffffu) << 16);
        const float w7 = q4_as_f32(u3 & 0xffff0000u);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct = t < a.T ? t : 0;
            const float * xp = a.x + (int64_t) ct * a.ldx + off;
            float         x0, x1, x2, x3, x4, x5, x6, x7;
            q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
            q4d_ld4_x(xp + 4, xa16, x4, x5, x6, x7);
            float s = w0 * x0;
            s       = q4_fma(w1, x1, s);
            s       = q4_fma(w2, x2, s);
            s       = q4_fma(w3, x3, s);
            s       = q4_fma(w4, x4, s);
            s       = q4_fma(w5, x5, s);
            s       = q4_fma(w6, x6, s);
            s       = q4_fma(w7, x7, s);
            acc[t]  = acc[t] + s;
        }
    }
    for (int j = base_i + l16; j < n; j += 16) {
        const float wv = q4_as_f32(q4d_le16(row + (uint64_t) j * 2u) << 16);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int ct = t < a.T ? t : 0;
            acc[t]       = q4_fma(wv, a.x[(int64_t) ct * a.ldx + j], acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_BF16>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_shexp_gu_swiglu_q8_0_sg16_body(const q4_item & it, const q4a_mm & gate, const q4a_mm & up, float * y) {
    const int       tid = it.tid();
    const int       sgi = tid >> 4;
    const int       l16 = tid & 15;
    const int       r   = it.bx() * RPB + sgi;
    const uint8_t * bg  = q4d_expert(gate.w, 0);
    const uint8_t * bu  = q4d_expert(up.w, 0);
    if (bg == nullptr || bu == nullptr || r >= gate.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       rg   = bg + (uint64_t) r * gate.w.row_bytes;
    const uint8_t *       ru   = bu + (uint64_t) r * up.w.row_bytes;
    const bool            xa16 = ((uintptr_t) gate.x & 15u) == 0u && ((gate.ldx & 3) == 0);
    if constexpr (TC == 1) {
        float ag = 0.0f;
        float au = 0.0f;
        q4s_dec::q8_0_2row_dot_sg16(sg, l16, rg, ru, gate.w.n_in, xa16, gate.x, ag, au);
        const float vg = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
        const float vu = sycl::reduce_over_group(sg, au, sycl::plus<float>());
        if (l16 == 0) {
            y[r] = q4x_silu(vg) * vu;
        }
        return;
    }
    float ag[TC];
    float au[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }
    auto xfn = [&](int t) { return gate.x + (int64_t) (t < gate.T ? t : 0) * gate.ldx; };
    q4s_dec::q8_0_row_dot_sg16<TC>(sg, l16, rg, gate.w.n_in, xa16, xfn, ag);
    q4s_dec::q8_0_row_dot_sg16<TC>(sg, l16, ru, up.w.n_in, xa16, xfn, au);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float vg = sycl::reduce_over_group(sg, ag[t], sycl::plus<float>());
        const float vu = sycl::reduce_over_group(sg, au[t], sycl::plus<float>());
        if (l16 == 0 && t < gate.T) {
            y[(int64_t) t * gate.w.n_out + r] = q4x_silu(vg) * vu;
        }
    }
}

inline void q4s_mm_store_t1(float * y, float * y2, const float * col_scale, int epi, float alpha, int n_lo, int r,
                            float v) {
    if (epi == q4_epi_scale) {
        v = v * alpha;
    } else if (epi == q4_epi_col) {
        v = v * col_scale[0];
    } else if (epi == q4_epi_scale_silu_lo) {
        v = v * alpha;
        if (r < n_lo) {
            v = q4x_silu(v);
        } else if (y2 != nullptr) {
            y2[r - n_lo] = v;
            return;
        }
    }
    y[r] = v;
}

namespace q6_four_rows {

inline bool enabled() {
    static const bool on = [] {
        const char * v = std::getenv("MAYA_SYCL_Q6_K_4ROWS");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

template <class T, int N> using Vec = T __attribute__((ext_vector_type(N)));
template <class T>
inline T fetch(const void * p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// A Q6_K block spans 210 bytes, so even a naturally aligned GGUF alternates
// between 0 and 2 mod 4. Use 16-bit accesses and combine the two halves.
inline uint32_t pair16(const uint8_t * p) {
#if defined(__cpp_lib_assume_aligned)
    p = std::assume_aligned<2>(p);  // checked by fits(), all offsets are even
#endif
    return uint32_t(fetch<uint16_t>(p)) | (uint32_t(fetch<uint16_t>(p + 2)) << 16);
}

inline uint32_t codes6(uint32_t low, uint32_t high, int ls, int hs) {
    const uint32_t z = ((low >> ls) & 0x0f0f0f0fu) | (((high >> hs) & 0x03030303u) << 4);
    // Subtract 32 independently in each byte, without a cross-byte borrow.
    return (z + 0x60606060u) ^ 0x80808080u;
}

template <int R>
inline void q6_rows(const q4_item & it, const uint8_t * w_data, const float * x_ptr, float * y_ptr, float * y2_ptr,
                    const float * col_scale, int n_in, int n_out, int epi, float alpha, int n_lo, int bx0 = 0) {
    const size_t first = (size_t(it.bx() - bx0) * (it.nt() / 16) + it.tid() / 16) * R;
    if (first >= size_t(n_out)) return;
    const int  lane      = it.tid() & 15;
    const int  lo        = (lane / 8) * 64 + (lane % 4) * 16;
    const int  hi        = 128 + (lane / 8) * 32 + (lane % 2) * 16;
    const int  ls        = ((lane / 4) % 2) * 4;
    const int  hs        = ((lane / 2) % 4) * 2;
    const int  nb        = n_in / 256;
    const bool use_pair2 = ((uintptr_t) w_data & 3u) == 0u && (nb & 1) == 0;
    float      acc[R]    = {};
    // Reuse x across rows. Within a row keep q4s_dec_q6k_sg16_body's
    // 16-value FP32 chain, then the ordered block FMAs and subgroup sum.
    if (use_pair2) {
        // Two consecutive Q6_K blocks span 420 bytes = 105 dwords (4-byte aligned).
        const int        lo4    = lo >> 2;
        const int        hi4    = hi >> 2;
        const int        np     = nb >> 1;
        const size_t     rdw    = size_t(np) * 105u;
        const uint32_t * base32 = reinterpret_cast<const uint32_t *>(w_data) + first * rdw;
        Q4_UNROLL_N(1)
        for (int kp = 0; kp < np; ++kp) {
            const auto x0 = fetch<Vec<float, 16>>(x_ptr + (kp * 2) * 256 + lane * 16);
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const uint32_t * b32 = base32 + size_t(j) * rdw + size_t(kp) * 105u;
                const uint8_t *  bp  = reinterpret_cast<const uint8_t *>(b32);
                const uint32_t   l0  = b32[lo4];
                const uint32_t   l1  = b32[lo4 + 1];
                const uint32_t   l2  = b32[lo4 + 2];
                const uint32_t   l3  = b32[lo4 + 3];
                const uint32_t   h0  = b32[hi4];
                const uint32_t   h1  = b32[hi4 + 1];
                const uint32_t   h2  = b32[hi4 + 2];
                const uint32_t   h3  = b32[hi4 + 3];
                const float      ds  = q4_f16_to_f32((uint16_t) (b32[52] & 0xffffu)) * float(int8_t(bp[192 + lane]));
                const Vec<uint32_t, 4> packed = {
                    codes6(l0, h0, ls, hs), codes6(l1, h1, ls, hs),
                    codes6(l2, h2, ls, hs), codes6(l3, h3, ls, hs)};
                const auto w = sycl::bit_cast<Vec<int8_t, 16>>(packed);
                float      v = float(w[0]) * x0[0];
                Q4_UNROLL
                for (int i = 1; i < 16; ++i) v = q4_fma(float(w[i]), x0[i], v);
                acc[j] = q4_fma(ds, v, acc[j]);
            }
            const auto x1 = fetch<Vec<float, 16>>(x_ptr + (kp * 2 + 1) * 256 + lane * 16);
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const uint32_t * b32 = base32 + size_t(j) * rdw + size_t(kp) * 105u;
                const uint32_t * q32 = b32 + 52;
                const uint8_t *  bp  = reinterpret_cast<const uint8_t *>(b32);
                const uint32_t   l0  = q32[lo4];
                const uint32_t   l1  = q32[lo4 + 1];
                const uint32_t   l2  = q32[lo4 + 2];
                const uint32_t   l3  = q32[lo4 + 3];
                const uint32_t   l4  = q32[lo4 + 4];
                const uint32_t   h0  = q32[hi4];
                const uint32_t   h1  = q32[hi4 + 1];
                const uint32_t   h2  = q32[hi4 + 2];
                const uint32_t   h3  = q32[hi4 + 3];
                const uint32_t   h4  = q32[hi4 + 4];
                const float      ds  = q4_f16_to_f32((uint16_t) (b32[104] >> 16)) * float(int8_t(bp[402 + lane]));
                const Vec<uint32_t, 4> packed = {
                    codes6((l0 >> 16) | (l1 << 16), (h0 >> 16) | (h1 << 16), ls, hs),
                    codes6((l1 >> 16) | (l2 << 16), (h1 >> 16) | (h2 << 16), ls, hs),
                    codes6((l2 >> 16) | (l3 << 16), (h2 >> 16) | (h3 << 16), ls, hs),
                    codes6((l3 >> 16) | (l4 << 16), (h3 >> 16) | (h4 << 16), ls, hs)};
                const auto w = sycl::bit_cast<Vec<int8_t, 16>>(packed);
                float      v = float(w[0]) * x1[0];
                Q4_UNROLL
                for (int i = 1; i < 16; ++i) v = q4_fma(float(w[i]), x1[i], v);
                acc[j] = q4_fma(ds, v, acc[j]);
            }
        }
    } else {
        Q4_UNROLL_N(1)
        for (int k = 0; k < nb; ++k) {
            const auto x = fetch<Vec<float, 16>>(x_ptr + k * 256 + lane * 16);
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const uint8_t * b  = w_data + ((first + j) * nb + k) * 210;
                const float     ds = q4_f16_to_f32(fetch<uint16_t>(b + 208)) * float(int8_t(b[192 + lane]));
                Vec<uint32_t, 4> packed;
                Q4_UNROLL
                for (int t = 0; t < 4; ++t) {
                    packed[t] = codes6(pair16(b + lo + 4 * t), pair16(b + hi + 4 * t), ls, hs);
                }
                const auto w = sycl::bit_cast<Vec<int8_t, 16>>(packed);
                float      v = float(w[0]) * x[0];
                Q4_UNROLL
                for (int i = 1; i < 16; ++i) v = q4_fma(float(w[i]), x[i], v);
                acc[j] = q4_fma(ds, v, acc[j]);
            }
        }
    }
    Q4_UNROLL
    for (int j = 0; j < R; ++j) {
        const float v = sycl::reduce_over_group(it.ndi.get_sub_group(), acc[j], sycl::plus<float>());
        if (!lane) q4s_mm_store_t1(y_ptr, y2_ptr, col_scale, epi, alpha, n_lo, int(first) + j, v);
    }
}

inline bool fits(const q4a_mm & a) {
    return a.T == 1 && a.w.type == q4::T_Q6_K && a.w.data && !a.w.experts && a.x && a.y &&
           !a.w.expert_stride && !(uintptr_t(a.w.data) & 1u) && !a.cols && !a.tiles && a.w.n_in > 0 &&
           !(a.w.n_in % 256) && a.w.n_out > 0 && !(a.w.n_out % 2) &&
           a.w.row_bytes == size_t(a.w.n_in / 256) * 210;
}

template <int R>
inline void launch_r(sycl::queue & q, const q4a_mm & a) {
    q4s_check_kernel_once<q4s_k_dec_q6k_four_rows<R>>(q, 64, "q4s_dec_q6k_four_rows");
    constexpr size_t rpw       = size_t(4 * R);
    const uint8_t *  w_data    = a.w.data;
    const float *    x_ptr     = a.x;
    float *          y_ptr     = a.y;
    float *          y2_ptr    = a.y2;
    const float *    col_scale = a.col_scale;
    const int        n_in      = a.w.n_in;
    const int        n_out     = a.w.n_out;
    const int        epi       = a.epi;
    const float      alpha     = a.alpha;
    const int        n_lo      = a.n_lo;
    q.parallel_for<q4s_k_dec_q6k_four_rows<R>>(q4s_range((size_t(n_out) + rpw - 1u) / rpw, 1, 1, 64),
        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
            q6_rows<R>(q4_item(ndi), w_data, x_ptr, y_ptr, y2_ptr, col_scale, n_in, n_out, epi, alpha, n_lo, 0);
        });
}

inline void launch(sycl::queue & q, const q4a_mm & a) {
    if (a.w.n_out >= 4096 && !(a.w.n_out % 4)) {
        launch_r<4>(q, a);
    } else {
        launch_r<2>(q, a);
    }
}

template <int R>
inline void launch_multi_r(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                           size_t grid) {
    q4s_check_kernel_once<q4s_k_dec_q6k_four_rows_multi<R>>(q, 64, "q4s_dec_q6k_four_rows_multi");
    const uint8_t * aw = a.w.data, * bw = b.w.data, * cw = c.w.data;
    const float *   xp = a.x;
    float *         ay = a.y, * by = b.y, * cy = c.y;
    float *         ay2 = a.y2, * by2 = b.y2, * cy2 = c.y2;
    const float *   acs = a.col_scale, * bcs = b.col_scale, * ccs = c.col_scale;
    const int       n_in = a.w.n_in, an = a.w.n_out, bn = b.w.n_out, cn = c.w.n_out;
    const int       ae = a.epi, be = b.epi, ce = c.epi;
    const float     aa = a.alpha, ba = b.alpha, ca = c.alpha;
    const int       alo = a.n_lo, blo = b.n_lo, clo = c.n_lo;
    q.parallel_for<q4s_k_dec_q6k_four_rows_multi<R>>(q4s_range(grid, 1, 1, 64),
        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
            const q4_item it(ndi);
            const int     bx = it.bx();
            if (bx < s0) {
                q6_rows<R>(it, aw, xp, ay, ay2, acs, n_in, an, ae, aa, alo, 0);
            } else if (bx < s0 + s1) {
                q6_rows<R>(it, bw, xp, by, by2, bcs, n_in, bn, be, ba, blo, s0);
            } else {
                q6_rows<R>(it, cw, xp, cy, cy2, ccs, n_in, cn, ce, ca, clo, s0 + s1);
            }
        });
}

}  // namespace q6_four_rows

namespace q4k_four_rows {

template <int R>
inline void q4_rows(const q4_item & it, const uint8_t * w_data, const float * x_ptr, float * y_ptr, float * y2_ptr,
                    const float * col_scale, int n_in, int n_out, int epi, float alpha, int n_lo, int bx0 = 0) {
    const size_t first = (size_t(it.bx() - bx0) * (it.nt() / 16) + it.tid() / 16) * R;
    if (first >= size_t(n_out)) return;
    const sycl::sub_group sg     = it.ndi.get_sub_group();
    const int             lane   = it.tid() & 15;
    const int             j64    = lane >> 2;
    const int             o      = (lane & 3) * 8;
    const int             nb     = n_in / 256;
    float                 acc[R] = {};
    Q4_UNROLL_N(1)
    for (int bi = 0; bi < nb; ++bi) {
        const float * xp  = x_ptr + bi * 256 + 64 * j64 + o;
        const auto    xlo = q6_four_rows::fetch<q6_four_rows::Vec<float, 8>>(xp);
        const auto    xhi = q6_four_rows::fetch<q6_four_rows::Vec<float, 8>>(xp + 32);
        const float   sl  = ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xlo[4] + xlo[5]) + (xlo[6] + xlo[7]));
        const float   sh  = ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])) + ((xhi[4] + xhi[5]) + (xhi[6] + xhi[7]));
        sycl::uint4   h[R];
        sycl::uint2   qv[R];
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            const uint8_t * b = w_data + ((first + j) * nb + bi) * 144u;
            h[j]              = *reinterpret_cast<const sycl::uint4 *>(b);
            qv[j]             = *reinterpret_cast<const sycl::uint2 *>(b + 16 + 8 * lane);
        }
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            const float d   = q4_f16_to_f32((uint16_t) (h[j].x() & 0xffffu));
            const float dmn = q4_f16_to_f32((uint16_t) (h[j].x() >> 16));
            int         sc0, mn0, sc1, mn1;
            q4s_k4_sc_pair(h[j].y(), h[j].z(), h[j].w(), j64, sc0, mn0, sc1, mn1);
            const auto ql = sycl::bit_cast<q6_four_rows::Vec<uint8_t, 8>>(
                q6_four_rows::Vec<uint32_t, 2>{qv[j].x() & 0x0f0f0f0fu, qv[j].y() & 0x0f0f0f0fu});
            const auto qh = sycl::bit_cast<q6_four_rows::Vec<uint8_t, 8>>(
                q6_four_rows::Vec<uint32_t, 2>{(qv[j].x() >> 4) & 0x0f0f0f0fu, (qv[j].y() >> 4) & 0x0f0f0f0fu});
            float slo = float(ql[0]) * xlo[0];
            Q4_UNROLL
            for (int i = 1; i < 8; ++i) slo = q4_fma(float(ql[i]), xlo[i], slo);
            float shi = float(qh[0]) * xhi[0];
            Q4_UNROLL
            for (int i = 1; i < 8; ++i) shi = q4_fma(float(qh[i]), xhi[i], shi);
            acc[j] = q4_fma(d * float(sc0), slo, acc[j]);
            acc[j] = q4_fma(-(dmn * float(mn0)), sl, acc[j]);
            acc[j] = q4_fma(d * float(sc1), shi, acc[j]);
            acc[j] = q4_fma(-(dmn * float(mn1)), sh, acc[j]);
        }
    }
    Q4_UNROLL
    for (int j = 0; j < R; ++j) {
        const float v = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
        if (!lane) q4s_mm_store_t1(y_ptr, y2_ptr, col_scale, epi, alpha, n_lo, int(first) + j, v);
    }
}

inline bool fits(const q4a_mm & a) {
    return a.T == 1 && a.w.type == q4::T_Q4_K && a.w.data && !a.w.experts && a.x && a.y &&
           !a.w.expert_stride && !(uintptr_t(a.w.data) & 15u) && !a.cols && !a.tiles && a.w.n_in > 0 &&
           !(a.w.n_in % 256) && a.w.n_out > 0 && !(a.w.n_out % 2) &&
           a.w.row_bytes == size_t(a.w.n_in / 256) * 144u;
}

template <int R>
inline void launch_r(sycl::queue & q, const q4a_mm & a) {
    q4s_check_kernel_once<q4s_k_dec_q4k_four_rows<R>>(q, 64, "q4s_dec_q4k_four_rows");
    constexpr size_t rpw       = size_t(4 * R);
    const uint8_t *  w_data    = a.w.data;
    const float *    x_ptr     = a.x;
    float *          y_ptr     = a.y;
    float *          y2_ptr    = a.y2;
    const float *    col_scale = a.col_scale;
    const int        n_in      = a.w.n_in;
    const int        n_out     = a.w.n_out;
    const int        epi       = a.epi;
    const float      alpha     = a.alpha;
    const int        n_lo      = a.n_lo;
    q.parallel_for<q4s_k_dec_q4k_four_rows<R>>(q4s_range((size_t(n_out) + rpw - 1u) / rpw, 1, 1, 64),
        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
            q4_rows<R>(q4_item(ndi), w_data, x_ptr, y_ptr, y2_ptr, col_scale, n_in, n_out, epi, alpha, n_lo, 0);
        });
}

inline void launch(sycl::queue & q, const q4a_mm & a) {
    if (a.w.n_out >= 4096 && !(a.w.n_out % 4)) {
        launch_r<4>(q, a);
    } else {
        launch_r<2>(q, a);
    }
}

template <int R>
inline void launch_multi_r(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                           size_t grid) {
    q4s_check_kernel_once<q4s_k_dec_q4k_four_rows_multi<R>>(q, 64, "q4s_dec_q4k_four_rows_multi");
    const uint8_t * aw = a.w.data, * bw = b.w.data, * cw = c.w.data;
    const float *   xp = a.x;
    float *         ay = a.y, * by = b.y, * cy = c.y;
    float *         ay2 = a.y2, * by2 = b.y2, * cy2 = c.y2;
    const float *   acs = a.col_scale, * bcs = b.col_scale, * ccs = c.col_scale;
    const int       n_in = a.w.n_in, an = a.w.n_out, bn = b.w.n_out, cn = c.w.n_out;
    const int       ae = a.epi, be = b.epi, ce = c.epi;
    const float     aa = a.alpha, ba = b.alpha, ca = c.alpha;
    const int       alo = a.n_lo, blo = b.n_lo, clo = c.n_lo;
    q.parallel_for<q4s_k_dec_q4k_four_rows_multi<R>>(q4s_range(grid, 1, 1, 64),
        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
            const q4_item it(ndi);
            const int     bx = it.bx();
            if (bx < s0) {
                q4_rows<R>(it, aw, xp, ay, ay2, acs, n_in, an, ae, aa, alo, 0);
            } else if (bx < s0 + s1) {
                q4_rows<R>(it, bw, xp, by, by2, bcs, n_in, bn, be, ba, blo, s0);
            } else {
                q4_rows<R>(it, cw, xp, cy, cy2, ccs, n_in, cn, ce, ca, clo, s0 + s1);
            }
        });
}

}  // namespace q4k_four_rows

namespace q5k_four_rows {

template <int R>
inline void q5_rows(const q4_item & it, const uint8_t * w_data, const float * x_ptr, float * y_ptr, float * y2_ptr,
                    const float * col_scale, int n_in, int n_out, int epi, float alpha, int n_lo, int bx0 = 0) {
    const size_t first = (size_t(it.bx() - bx0) * (it.nt() / 16) + it.tid() / 16) * R;
    if (first >= size_t(n_out)) return;
    const sycl::sub_group sg     = it.ndi.get_sub_group();
    const int             lane   = it.tid() & 15;
    const int             j64    = lane >> 2;
    const int             o      = (lane & 3) * 8;
    const int             s0i    = 2 * j64;
    const int             s1i    = s0i + 1;
    const int             qh_off = 16 + 8 * (lane & 3);
    const int             nb     = n_in / 256;
    float                 acc[R] = {};
    Q4_UNROLL_N(1)
    for (int bi = 0; bi < nb; ++bi) {
        const float * xp  = x_ptr + bi * 256 + 64 * j64 + o;
        const auto    xlo = q6_four_rows::fetch<q6_four_rows::Vec<float, 8>>(xp);
        const auto    xhi = q6_four_rows::fetch<q6_four_rows::Vec<float, 8>>(xp + 32);
        const float   sl  = ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xlo[4] + xlo[5]) + (xlo[6] + xlo[7]));
        const float   sh  = ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])) + ((xhi[4] + xhi[5]) + (xhi[6] + xhi[7]));
        sycl::uint4   h[R];
        sycl::uint2   qhv[R];
        sycl::uint2   qv[R];
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            const uint8_t * b = w_data + ((first + j) * nb + bi) * 176u;
            h[j]              = *reinterpret_cast<const sycl::uint4 *>(b);
            qhv[j]            = *reinterpret_cast<const sycl::uint2 *>(b + qh_off);
            qv[j]             = *reinterpret_cast<const sycl::uint2 *>(b + 48 + 8 * lane);
        }
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            const float d   = q4_f16_to_f32((uint16_t) (h[j].x() & 0xffffu));
            const float dmn = q4_f16_to_f32((uint16_t) (h[j].x() >> 16));
            int         sc0, mn0, sc1, mn1;
            q4s_k4_sc_pair(h[j].y(), h[j].z(), h[j].w(), j64, sc0, mn0, sc1, mn1);
            const q6_four_rows::Vec<uint32_t, 2> lo_p = {
                (qv[j].x() & 0x0f0f0f0fu) | (((qhv[j].x() >> s0i) & 0x01010101u) << 4),
                (qv[j].y() & 0x0f0f0f0fu) | (((qhv[j].y() >> s0i) & 0x01010101u) << 4)};
            const q6_four_rows::Vec<uint32_t, 2> hi_p = {
                ((qv[j].x() >> 4) & 0x0f0f0f0fu) | (((qhv[j].x() >> s1i) & 0x01010101u) << 4),
                ((qv[j].y() >> 4) & 0x0f0f0f0fu) | (((qhv[j].y() >> s1i) & 0x01010101u) << 4)};
            const auto ql  = sycl::bit_cast<q6_four_rows::Vec<uint8_t, 8>>(lo_p);
            const auto qh  = sycl::bit_cast<q6_four_rows::Vec<uint8_t, 8>>(hi_p);
            float      slo = float(ql[0]) * xlo[0];
            Q4_UNROLL
            for (int i = 1; i < 8; ++i) slo = q4_fma(float(ql[i]), xlo[i], slo);
            float shi = float(qh[0]) * xhi[0];
            Q4_UNROLL
            for (int i = 1; i < 8; ++i) shi = q4_fma(float(qh[i]), xhi[i], shi);
            float res = (d * float(sc0)) * slo;
            res       = q4_fma(-(dmn * float(mn0)), sl, res);
            res       = q4_fma(d * float(sc1), shi, res);
            res       = q4_fma(-(dmn * float(mn1)), sh, res);
            acc[j]    = acc[j] + res;
        }
    }
    Q4_UNROLL
    for (int j = 0; j < R; ++j) {
        const float v = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
        if (!lane) q4s_mm_store_t1(y_ptr, y2_ptr, col_scale, epi, alpha, n_lo, int(first) + j, v);
    }
}

inline bool fits(const q4a_mm & a) {
    return a.T == 1 && a.w.type == q4::T_Q5_K && a.w.data && !a.w.experts && a.x && a.y &&
           !a.w.expert_stride && !(uintptr_t(a.w.data) & 15u) && !a.cols && !a.tiles && a.w.n_in > 0 &&
           !(a.w.n_in % 256) && a.w.n_out > 0 && !(a.w.n_out % 2) &&
           a.w.row_bytes == size_t(a.w.n_in / 256) * 176u;
}

template <int R>
inline void launch_r(sycl::queue & q, const q4a_mm & a) {
    q4s_check_kernel_once<q4s_k_dec_q5k_four_rows<R>>(q, 64, "q4s_dec_q5k_four_rows");
    constexpr size_t rpw       = size_t(4 * R);
    const uint8_t *  w_data    = a.w.data;
    const float *    x_ptr     = a.x;
    float *          y_ptr     = a.y;
    float *          y2_ptr    = a.y2;
    const float *    col_scale = a.col_scale;
    const int        n_in      = a.w.n_in;
    const int        n_out     = a.w.n_out;
    const int        epi       = a.epi;
    const float      alpha     = a.alpha;
    const int        n_lo      = a.n_lo;
    q.parallel_for<q4s_k_dec_q5k_four_rows<R>>(q4s_range((size_t(n_out) + rpw - 1u) / rpw, 1, 1, 64),
        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
            q5_rows<R>(q4_item(ndi), w_data, x_ptr, y_ptr, y2_ptr, col_scale, n_in, n_out, epi, alpha, n_lo, 0);
        });
}

inline void launch(sycl::queue & q, const q4a_mm & a) {
    if (a.w.n_out >= 4096 && !(a.w.n_out % 4)) {
        launch_r<4>(q, a);
    } else {
        launch_r<2>(q, a);
    }
}

template <int R>
inline void launch_multi_r(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                           size_t grid) {
    q4s_check_kernel_once<q4s_k_dec_q5k_four_rows_multi<R>>(q, 64, "q4s_dec_q5k_four_rows_multi");
    const uint8_t * aw = a.w.data, * bw = b.w.data, * cw = c.w.data;
    const float *   xp = a.x;
    float *         ay = a.y, * by = b.y, * cy = c.y;
    float *         ay2 = a.y2, * by2 = b.y2, * cy2 = c.y2;
    const float *   acs = a.col_scale, * bcs = b.col_scale, * ccs = c.col_scale;
    const int       n_in = a.w.n_in, an = a.w.n_out, bn = b.w.n_out, cn = c.w.n_out;
    const int       ae = a.epi, be = b.epi, ce = c.epi;
    const float     aa = a.alpha, ba = b.alpha, ca = c.alpha;
    const int       alo = a.n_lo, blo = b.n_lo, clo = c.n_lo;
    q.parallel_for<q4s_k_dec_q5k_four_rows_multi<R>>(q4s_range(grid, 1, 1, 64),
        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
            const q4_item it(ndi);
            const int     bx = it.bx();
            if (bx < s0) {
                q5_rows<R>(it, aw, xp, ay, ay2, acs, n_in, an, ae, aa, alo, 0);
            } else if (bx < s0 + s1) {
                q5_rows<R>(it, bw, xp, by, by2, bcs, n_in, bn, be, ba, blo, s0);
            } else {
                q5_rows<R>(it, cw, xp, cy, cy2, ccs, n_in, cn, ce, ca, clo, s0 + s1);
            }
        });
}

}  // namespace q5k_four_rows

namespace q8_0_four_rows {

template <int R>
inline void q8_rows(const q4_item & it, const uint32_t * w32, const float * x_ptr, float * y_ptr, float * y2_ptr,
                    const float * col_scale, int n_in, int n_out, int epi, float alpha, int n_lo, int bx0 = 0) {
    const size_t first = (size_t(it.bx() - bx0) * (it.nt() / 16) + it.tid() / 16) * R;
    if (first >= size_t(n_out)) return;
    const sycl::sub_group sg     = it.ndi.get_sub_group();
    const int             lane   = it.tid() & 15;
    const int             b      = lane >> 2;
    const int             k      = lane & 3;
    const int             d_dw   = (b == 0) ? 0 : ((b == 1) ? 8 : ((b == 2) ? 17 : 25));
    const int             q_dw   = (b == 0) ? (2 * k) : ((b == 1) ? (9 + 2 * k) : ((b == 2) ? (17 + 2 * k) : (26 + 2 * k)));
    const bool            odd    = (b & 1) != 0;
    const int             n4     = n_in >> 7;
    const size_t          rdw    = size_t(n4) * 34u;
    const uint32_t *      base32 = w32 + first * rdw;
    float                 acc[R] = {};
    Q4_UNROLL_N(1)
    for (int qi = 0; qi < n4; ++qi) {
        const auto xv = q6_four_rows::fetch<q6_four_rows::Vec<float, 8>>(x_ptr + (qi * 4 + b) * 32 + k * 8);
        uint32_t   dws[R], qlo[R], qhi[R];
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            const uint32_t * p = base32 + size_t(j) * rdw + size_t(qi) * 34u;
            dws[j]             = p[d_dw];
            if (odd) {
                qlo[j] = p[q_dw];
                qhi[j] = p[q_dw + 1];
            } else {
                const uint32_t w0 = p[q_dw], w1 = p[q_dw + 1], w2 = p[q_dw + 2];
                qlo[j] = (w0 >> 16) | (w1 << 16);
                qhi[j] = (w1 >> 16) | (w2 << 16);
            }
        }
        Q4_UNROLL
        for (int j = 0; j < R; ++j) {
            const float d  = q4_f16_to_f32((uint16_t) (odd ? (dws[j] >> 16) : (dws[j] & 0xffffu)));
            const auto  wv = sycl::bit_cast<q6_four_rows::Vec<int8_t, 8>>(q6_four_rows::Vec<uint32_t, 2>{qlo[j], qhi[j]});
            float       s0 = float(wv[0]) * xv[0];
            s0             = q4_fma(float(wv[1]), xv[1], s0);
            s0             = q4_fma(float(wv[2]), xv[2], s0);
            s0             = q4_fma(float(wv[3]), xv[3], s0);
            float s1       = float(wv[4]) * xv[4];
            s1             = q4_fma(float(wv[5]), xv[5], s1);
            s1             = q4_fma(float(wv[6]), xv[6], s1);
            s1             = q4_fma(float(wv[7]), xv[7], s1);
            acc[j]         = q4_fma(d, s0 + s1, acc[j]);
        }
    }
    Q4_UNROLL
    for (int j = 0; j < R; ++j) {
        const float v = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
        if (!lane) q4s_mm_store_t1(y_ptr, y2_ptr, col_scale, epi, alpha, n_lo, int(first) + j, v);
    }
}

inline bool fits(const q4a_mm & a) {
    return a.T == 1 && a.w.type == q4::T_Q8_0 && a.w.data && !a.w.experts && a.x && a.y &&
           !a.w.expert_stride && !(uintptr_t(a.w.data) & 3u) && !a.cols && !a.tiles && a.w.n_in >= 128 &&
           !(a.w.n_in % 128) && a.w.n_out > 0 && !(a.w.n_out % 2) &&
           a.w.row_bytes == size_t(a.w.n_in / 32) * 34u;
}

template <int R>
inline void launch_r(sycl::queue & q, const q4a_mm & a) {
    q4s_check_kernel_once<q4s_k_dec_q8_0_four_rows<R>>(q, 64, "q4s_dec_q8_0_four_rows");
    q4s_note_paired_mm_launch(q4::T_Q8_0);
    constexpr size_t rpw       = size_t(4 * R);
    const uint32_t * w32       = reinterpret_cast<const uint32_t *>(a.w.data);
    const float *    x_ptr     = a.x;
    float *          y_ptr     = a.y;
    float *          y2_ptr    = a.y2;
    const float *    col_scale = a.col_scale;
    const int        n_in      = a.w.n_in;
    const int        n_out     = a.w.n_out;
    const int        epi       = a.epi;
    const float      alpha     = a.alpha;
    const int        n_lo      = a.n_lo;
    q.parallel_for<q4s_k_dec_q8_0_four_rows<R>>(q4s_range((size_t(n_out) + rpw - 1u) / rpw, 1, 1, 64),
        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
            q8_rows<R>(q4_item(ndi), w32, x_ptr, y_ptr, y2_ptr, col_scale, n_in, n_out, epi, alpha, n_lo, 0);
        });
}

inline void launch(sycl::queue & q, const q4a_mm & a) {
    if (a.w.n_out >= 4096 && !(a.w.n_out % 4)) {
        launch_r<4>(q, a);
    } else {
        launch_r<2>(q, a);
    }
}

template <int R>
inline void launch_multi_r(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                           size_t grid) {
    q4s_check_kernel_once<q4s_k_dec_q8_0_four_rows_multi<R>>(q, 64, "q4s_dec_q8_0_four_rows_multi");
    q4s_note_paired_mm_launch(q4::T_Q8_0);
    const uint32_t * aw = reinterpret_cast<const uint32_t *>(a.w.data);
    const uint32_t * bw = reinterpret_cast<const uint32_t *>(b.w.data);
    const uint32_t * cw = reinterpret_cast<const uint32_t *>(c.w.data);
    const float *    xp = a.x;
    float *          ay = a.y, * by = b.y, * cy = c.y;
    float *          ay2 = a.y2, * by2 = b.y2, * cy2 = c.y2;
    const float *    acs = a.col_scale, * bcs = b.col_scale, * ccs = c.col_scale;
    const int        n_in = a.w.n_in, an = a.w.n_out, bn = b.w.n_out, cn = c.w.n_out;
    const int        ae = a.epi, be = b.epi, ce = c.epi;
    const float      aa = a.alpha, ba = b.alpha, ca = c.alpha;
    const int        alo = a.n_lo, blo = b.n_lo, clo = c.n_lo;
    q.parallel_for<q4s_k_dec_q8_0_four_rows_multi<R>>(q4s_range(grid, 1, 1, 64),
        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
            const q4_item it(ndi);
            const int     bx = it.bx();
            if (bx < s0) {
                q8_rows<R>(it, aw, xp, ay, ay2, acs, n_in, an, ae, aa, alo, 0);
            } else if (bx < s0 + s1) {
                q8_rows<R>(it, bw, xp, by, by2, bcs, n_in, bn, be, ba, blo, s0);
            } else {
                q8_rows<R>(it, cw, xp, cy, cy2, ccs, n_in, cn, ce, ca, clo, s0 + s1);
            }
        });
}

}  // namespace q8_0_four_rows

inline void q4s_shexp_gu_swiglu_q5k_sk2_body(const q4_item & it, unsigned char * lds, const uint8_t * bg,
                                             const uint8_t * bu, const float * x_ptr, float * y, int n_in, int n_out) {
    constexpr int SK  = 2;
    constexpr int RPB = 2;
    const int     tid = it.tid();
    const int     sgi = tid >> 4;
    const int     l16 = tid & 15;
    const int     lr  = sgi >> 1;
    const int     kp  = sgi & 1;
    const int     r   = it.bx() * RPB + lr;
    const bool    live = r < n_out;
    const sycl::sub_group sg = it.ndi.get_sub_group();
    float ag = 0.0f;
    float au = 0.0f;
    if (live) {
        const int       nb     = n_in / 256;
        const size_t    rbytes = size_t(nb) * 176u;
        const uint8_t * rg     = bg + size_t(r) * rbytes;
        const uint8_t * ru     = bu + size_t(r) * rbytes;
        const int       j64    = l16 >> 2;
        const int       o      = (l16 & 3) * 8;
        const int       s0i    = 2 * j64;
        const int       s1i    = s0i + 1;
        const int       qh_off = 16 + 8 * (l16 & 3);
        Q4_UNROLL_N(1)
        for (int bi = kp; bi < nb; bi += SK) {
            const float * xp  = x_ptr + bi * 256 + 64 * j64 + o;
            const auto    xlo = q6_four_rows::fetch<q6_four_rows::Vec<float, 8>>(xp);
            const auto    xhi = q6_four_rows::fetch<q6_four_rows::Vec<float, 8>>(xp + 32);
            const float   sl  = ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xlo[4] + xlo[5]) + (xlo[6] + xlo[7]));
            const float   sh  = ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])) + ((xhi[4] + xhi[5]) + (xhi[6] + xhi[7]));
            const uint8_t * pg  = rg + (uint64_t) bi * 176u;
            const uint8_t * pu  = ru + (uint64_t) bi * 176u;
            const sycl::uint4 hg  = *reinterpret_cast<const sycl::uint4 *>(pg);
            const sycl::uint2 qhg = *reinterpret_cast<const sycl::uint2 *>(pg + qh_off);
            const sycl::uint2 qvg = *reinterpret_cast<const sycl::uint2 *>(pg + 48 + 8 * l16);
            const sycl::uint4 hu  = *reinterpret_cast<const sycl::uint4 *>(pu);
            const sycl::uint2 qhu = *reinterpret_cast<const sycl::uint2 *>(pu + qh_off);
            const sycl::uint2 qvu = *reinterpret_cast<const sycl::uint2 *>(pu + 48 + 8 * l16);
            auto dot5 = [&](const sycl::uint4 & hh, const sycl::uint2 & qhv, const sycl::uint2 & qv) {
                const float d   = q4_f16_to_f32((uint16_t) (hh.x() & 0xffffu));
                const float dmn = q4_f16_to_f32((uint16_t) (hh.x() >> 16));
                int         sc0, mn0, sc1, mn1;
                q4s_k4_sc_pair(hh.y(), hh.z(), hh.w(), j64, sc0, mn0, sc1, mn1);
                const auto ql = sycl::bit_cast<q6_four_rows::Vec<uint8_t, 8>>(q6_four_rows::Vec<uint32_t, 2>{
                    (qv.x() & 0x0f0f0f0fu) | (((qhv.x() >> s0i) & 0x01010101u) << 4),
                    (qv.y() & 0x0f0f0f0fu) | (((qhv.y() >> s0i) & 0x01010101u) << 4)});
                const auto qh = sycl::bit_cast<q6_four_rows::Vec<uint8_t, 8>>(q6_four_rows::Vec<uint32_t, 2>{
                    ((qv.x() >> 4) & 0x0f0f0f0fu) | (((qhv.x() >> s1i) & 0x01010101u) << 4),
                    ((qv.y() >> 4) & 0x0f0f0f0fu) | (((qhv.y() >> s1i) & 0x01010101u) << 4)});
                float slo = float(ql[0]) * xlo[0];
                Q4_UNROLL
                for (int i = 1; i < 8; ++i) slo = q4_fma(float(ql[i]), xlo[i], slo);
                float shi = float(qh[0]) * xhi[0];
                Q4_UNROLL
                for (int i = 1; i < 8; ++i) shi = q4_fma(float(qh[i]), xhi[i], shi);
                float res = (d * float(sc0)) * slo;
                res       = q4_fma(-(dmn * float(mn0)), sl, res);
                res       = q4_fma(d * float(sc1), shi, res);
                res       = q4_fma(-(dmn * float(mn1)), sh, res);
                return res;
            };
            ag = ag + dot5(hg, qhg, qvg);
            au = au + dot5(hu, qhu, qvu);
        }
    }
    float *     sm = reinterpret_cast<float *>(lds);
    const float vg = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
    const float vu = sycl::reduce_over_group(sg, au, sycl::plus<float>());
    if (l16 == 0) {
        sm[(lr * SK + kp) * 2]     = vg;
        sm[(lr * SK + kp) * 2 + 1] = vu;
    }
    q4_sync(it);
    if (live && l16 == 0 && kp == 0) {
        const float sg0 = sm[lr * SK * 2] + sm[(lr * SK + 1) * 2];
        const float su0 = sm[lr * SK * 2 + 1] + sm[(lr * SK + 1) * 2 + 1];
        y[r]            = q4x_silu(sg0) * su0;
    }
}

inline void q4s_shexp_gu_swiglu_q8_0_sk2_body(const q4_item & it, unsigned char * lds, const uint32_t * bg32,
                                              const uint32_t * bu32, const float * x_ptr, float * y, int n_in,
                                              int n_out) {
    constexpr int SK  = 2;
    constexpr int RPB = 2;
    const int     tid = it.tid();
    const int     sgi = tid >> 4;
    const int     l16 = tid & 15;
    const int     lr  = sgi >> 1;
    const int     kp  = sgi & 1;
    const int     r   = it.bx() * RPB + lr;
    const bool    live = r < n_out;
    const sycl::sub_group sg = it.ndi.get_sub_group();
    float ag = 0.0f;
    float au = 0.0f;
    if (live) {
        const int        n4   = n_in >> 7;
        const size_t     rdw  = size_t(n4) * 34u;
        const uint32_t * rg32 = bg32 + size_t(r) * rdw;
        const uint32_t * ru32 = bu32 + size_t(r) * rdw;
        const int        b    = l16 >> 2;
        const int        k    = l16 & 3;
        const int        d_dw = (b == 0) ? 0 : ((b == 1) ? 8 : ((b == 2) ? 17 : 25));
        const int        q_dw = (b == 0) ? (2 * k) : ((b == 1) ? (9 + 2 * k) : ((b == 2) ? (17 + 2 * k) : (26 + 2 * k)));
        const bool       odd  = (b & 1) != 0;
        Q4_UNROLL_N(1)
        for (int qi = kp; qi < n4; qi += SK) {
            const auto xv = q6_four_rows::fetch<q6_four_rows::Vec<float, 8>>(x_ptr + (qi * 4 + b) * 32 + k * 8);
            auto dot8 = [&](const uint32_t * p) {
                const uint32_t dw = p[d_dw];
                const float    d  = q4_f16_to_f32((uint16_t) (odd ? (dw >> 16) : (dw & 0xffffu)));
                uint32_t       qlo, qhi;
                if (odd) {
                    qlo = p[q_dw];
                    qhi = p[q_dw + 1];
                } else {
                    const uint32_t w0 = p[q_dw], w1 = p[q_dw + 1], w2 = p[q_dw + 2];
                    qlo = (w0 >> 16) | (w1 << 16);
                    qhi = (w1 >> 16) | (w2 << 16);
                }
                const auto wv = sycl::bit_cast<q6_four_rows::Vec<int8_t, 8>>(q6_four_rows::Vec<uint32_t, 2>{qlo, qhi});
                float      s0 = float(wv[0]) * xv[0];
                s0            = q4_fma(float(wv[1]), xv[1], s0);
                s0            = q4_fma(float(wv[2]), xv[2], s0);
                s0            = q4_fma(float(wv[3]), xv[3], s0);
                float s1      = float(wv[4]) * xv[4];
                s1            = q4_fma(float(wv[5]), xv[5], s1);
                s1            = q4_fma(float(wv[6]), xv[6], s1);
                s1            = q4_fma(float(wv[7]), xv[7], s1);
                return d * (s0 + s1);
            };
            ag = ag + dot8(rg32 + (uint64_t) qi * 34u);
            au = au + dot8(ru32 + (uint64_t) qi * 34u);
        }
    }
    float *     sm = reinterpret_cast<float *>(lds);
    const float vg = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
    const float vu = sycl::reduce_over_group(sg, au, sycl::plus<float>());
    if (l16 == 0) {
        sm[(lr * SK + kp) * 2]     = vg;
        sm[(lr * SK + kp) * 2 + 1] = vu;
    }
    q4_sync(it);
    if (live && l16 == 0 && kp == 0) {
        const float sg0 = sm[lr * SK * 2] + sm[(lr * SK + 1) * 2];
        const float su0 = sm[lr * SK * 2 + 1] + sm[(lr * SK + 1) * 2 + 1];
        y[r]            = q4x_silu(sg0) * su0;
    }
}

template <int RPB, int TC>
inline void q4s_dec_q6k_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r    = (it.bx() - bx0) * RPB + sgi;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg     = it.ndi.get_sub_group();
    const uint8_t *       row    = base + (uint64_t) r * a.w.row_bytes;
    const bool            xa16   = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb     = a.w.n_in / 256;
    const int             h      = l16 >> 3;
    const int             qq     = (l16 >> 1) & 3;
    const int             l_base = (l16 & 1) * 16;
    const int             ql_off = 64 * h + ((qq & 1) << 5) + l_base;
    const int             qh_off = 128 + 32 * h + l_base;
    const int             lo_sh  = (qq >> 1) << 2;
    const int             hi_sh  = 2 * qq;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if constexpr (TC > 1) {
        if (((uintptr_t) row & 3u) == 0u && (nb & 1) == 0) {
            const int        lo4    = ql_off >> 2;
            const int        hi4    = qh_off >> 2;
            const int        np     = nb >> 1;
            const uint32_t * row32  = reinterpret_cast<const uint32_t *>(row);
            Q4_UNROLL_N(1)
            for (int kp = 0; kp < np; ++kp) {
                const uint32_t * b32 = row32 + (uint64_t) kp * 105u;
                const uint8_t *  bp  = reinterpret_cast<const uint8_t *>(b32);
                auto accum_blk = [&](float ds, const q6_four_rows::Vec<int8_t, 16> & wv, int xoff) {
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        const int     ct = t < a.T ? t : 0;
                        const float * xp = a.x + (int64_t) ct * a.ldx + xoff;
                        float         x0, x1, x2, x3;
                        q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                        float s = (float) wv[0] * x0;
                        s       = q4_fma((float) wv[1], x1, s);
                        s       = q4_fma((float) wv[2], x2, s);
                        s       = q4_fma((float) wv[3], x3, s);
                        q4d_ld4_x(xp + 4, xa16, x0, x1, x2, x3);
                        s = q4_fma((float) wv[4], x0, s);
                        s = q4_fma((float) wv[5], x1, s);
                        s = q4_fma((float) wv[6], x2, s);
                        s = q4_fma((float) wv[7], x3, s);
                        q4d_ld4_x(xp + 8, xa16, x0, x1, x2, x3);
                        s = q4_fma((float) wv[8], x0, s);
                        s = q4_fma((float) wv[9], x1, s);
                        s = q4_fma((float) wv[10], x2, s);
                        s = q4_fma((float) wv[11], x3, s);
                        q4d_ld4_x(xp + 12, xa16, x0, x1, x2, x3);
                        s      = q4_fma((float) wv[12], x0, s);
                        s      = q4_fma((float) wv[13], x1, s);
                        s      = q4_fma((float) wv[14], x2, s);
                        s      = q4_fma((float) wv[15], x3, s);
                        acc[t] = q4_fma(ds, s, acc[t]);
                    }
                };
                {
                    const float ds = q4_f16_to_f32((uint16_t) (b32[52] & 0xffffu)) * (float) (int8_t) bp[192 + l16];
                    const q6_four_rows::Vec<uint32_t, 4> packed = {
                        q6_four_rows::codes6(b32[lo4], b32[hi4], lo_sh, hi_sh),
                        q6_four_rows::codes6(b32[lo4 + 1], b32[hi4 + 1], lo_sh, hi_sh),
                        q6_four_rows::codes6(b32[lo4 + 2], b32[hi4 + 2], lo_sh, hi_sh),
                        q6_four_rows::codes6(b32[lo4 + 3], b32[hi4 + 3], lo_sh, hi_sh)};
                    accum_blk(ds, sycl::bit_cast<q6_four_rows::Vec<int8_t, 16>>(packed), (kp * 2) * 256 + l16 * 16);
                }
                {
                    const uint32_t * q32 = b32 + 52;
                    const uint32_t   l0  = q32[lo4], l1 = q32[lo4 + 1], l2 = q32[lo4 + 2], l3 = q32[lo4 + 3], l4 = q32[lo4 + 4];
                    const uint32_t   h0  = q32[hi4], h1 = q32[hi4 + 1], h2 = q32[hi4 + 2], h3 = q32[hi4 + 3], h4 = q32[hi4 + 4];
                    const float      ds  = q4_f16_to_f32((uint16_t) (b32[104] >> 16)) * (float) (int8_t) bp[402 + l16];
                    const q6_four_rows::Vec<uint32_t, 4> packed = {
                        q6_four_rows::codes6((l0 >> 16) | (l1 << 16), (h0 >> 16) | (h1 << 16), lo_sh, hi_sh),
                        q6_four_rows::codes6((l1 >> 16) | (l2 << 16), (h1 >> 16) | (h2 << 16), lo_sh, hi_sh),
                        q6_four_rows::codes6((l2 >> 16) | (l3 << 16), (h2 >> 16) | (h3 << 16), lo_sh, hi_sh),
                        q6_four_rows::codes6((l3 >> 16) | (l4 << 16), (h3 >> 16) | (h4 << 16), lo_sh, hi_sh)};
                    accum_blk(ds, sycl::bit_cast<q6_four_rows::Vec<int8_t, 16>>(packed), (kp * 2 + 1) * 256 + l16 * 16);
                }
            }
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                if (l16 == 0 && t < a.T) {
                    q4k_mm_store<q4::T_Q6_K>(a, r, t, s);
                }
            }
            return;
        }
    }
    Q4_UNROLL_N(1)
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b     = row + (uint64_t) bi * 210u;
        const uint32_t  d_u16 = (l16 == 0) ? q4d_le16(b + 208) : 0u;
        const float     d     = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, d_u16, 0));
        const float     ds    = d * (float) (int) (int8_t) b[192 + l16];
        const uint8_t * qlp   = b + ql_off;
        const uint8_t * qhp   = b + qh_off;
        q6_four_rows::Vec<uint32_t, 4> packed;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            packed[k] = q6_four_rows::codes6(q4d_le32(qlp + 4 * k), q4d_le32(qhp + 4 * k), lo_sh, hi_sh);
        }
        const auto wv   = sycl::bit_cast<q6_four_rows::Vec<int8_t, 16>>(packed);
        const int  xoff = bi * 256 + l16 * 16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct = t < a.T ? t : 0;
            const float * xp = a.x + (int64_t) ct * a.ldx + xoff;
            float         x0, x1, x2, x3;
            q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
            float s = (float) wv[0] * x0;
            s       = q4_fma((float) wv[1], x1, s);
            s       = q4_fma((float) wv[2], x2, s);
            s       = q4_fma((float) wv[3], x3, s);
            q4d_ld4_x(xp + 4, xa16, x0, x1, x2, x3);
            s = q4_fma((float) wv[4], x0, s);
            s = q4_fma((float) wv[5], x1, s);
            s = q4_fma((float) wv[6], x2, s);
            s = q4_fma((float) wv[7], x3, s);
            q4d_ld4_x(xp + 8, xa16, x0, x1, x2, x3);
            s = q4_fma((float) wv[8], x0, s);
            s = q4_fma((float) wv[9], x1, s);
            s = q4_fma((float) wv[10], x2, s);
            s = q4_fma((float) wv[11], x3, s);
            q4d_ld4_x(xp + 12, xa16, x0, x1, x2, x3);
            s      = q4_fma((float) wv[12], x0, s);
            s      = q4_fma((float) wv[13], x1, s);
            s      = q4_fma((float) wv[14], x2, s);
            s      = q4_fma((float) wv[15], x3, s);
            acc[t] = q4_fma(ds, s, acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q6_K>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_q8_0_row_sg16_body(const q4_item & it, const q4a_mm & a, int bx0, int r_mul = 1) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    if constexpr (TC == 1) {
        if (r_mul == 2) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 2;
            if (r0 >= a.w.n_out) return;
            const bool      has1 = (r0 + 1 < a.w.n_out);
            const uint8_t * row0 = base + (uint64_t) r0 * a.w.row_bytes;
            const uint8_t * row1 = has1 ? (row0 + a.w.row_bytes) : row0;
            float           acc0 = 0.0f, acc1 = 0.0f;
            q4s_dec::q8_0_2row_dot_sg16(sg, l16, row0, row1, a.w.n_in, xa16, a.x, acc0, acc1);
            const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (l16 == 0) {
                q4k_mm_store<q4::T_Q8_0>(a, r0, 0, s0);
                if (has1) q4k_mm_store<q4::T_Q8_0>(a, r0 + 1, 0, s1);
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    q4s_dec::q8_0_row_dot_sg16<TC>(
        sg, l16, row, a.w.n_in, xa16, [&](int t) { return a.x + (int64_t) (t < a.T ? t : 0) * a.ldx; }, acc);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q8_0>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_mxfp4_sg16_body(const q4_item & it, const q4a_mm & a, int bx0, int r_mul = 1) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    if constexpr (TC == 1) {
        if (r_mul == 2) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 2;
            if (r0 >= a.w.n_out) return;
            const bool      has1 = (r0 + 1 < a.w.n_out);
            const uint8_t * row0 = base + (uint64_t) r0 * a.w.row_bytes;
            const uint8_t * row1 = has1 ? (row0 + a.w.row_bytes) : row0;
            float           acc0 = 0.0f, acc1 = 0.0f;
            q4s_dec::mxfp4_2row_dot_sg16(sg, l16, row0, row1, a.w.n_in, xa16, a.x, acc0, acc1);
            const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (l16 == 0) {
                q4k_mm_store<q4::T_MXFP4>(a, r0, 0, s0);
                if (has1) q4k_mm_store<q4::T_MXFP4>(a, r0 + 1, 0, s1);
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    q4s_dec::mxfp4_row_dot_sg16<TC>(
        sg, l16, row, a.w.n_in, xa16, [&](int t) { return a.x + (int64_t) (t < a.T ? t : 0) * a.ldx; }, acc);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_MXFP4>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_q4_0_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r    = (it.bx() - bx0) * RPB + sgi;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg  = it.ndi.get_sub_group();
    const uint8_t *       row = base + (uint64_t) r * a.w.row_bytes;
    const int             nb  = a.w.n_in / 32;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b  = row + (uint64_t) bi * 18u;
        const uint32_t  dh = (l16 == 0) ? q4d_le16(b) : 0u;
        const float     d  = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
        const uint32_t  qb = b[2 + l16];
        const float     w0 = (float) ((int) (qb & 15u) - 8);
        const float     w1 = (float) ((int) (qb >> 4) - 8);
        const int       xo = bi * 32;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct = t < a.T ? t : 0;
            const float * xp = a.x + (int64_t) ct * a.ldx + xo;
            acc[t]           = q4_fma(d, q4_fma(w1, xp[16 + l16], w0 * xp[l16]), acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q4_0>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_nvfp4_sg16_body(const q4_item & it, const q4a_mm & a, int bx0, int r_mul = 1) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    if constexpr (TC == 1) {
        if (r_mul == 2) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 2;
            if (r0 >= a.w.n_out) return;
            const bool      has1 = (r0 + 1 < a.w.n_out);
            const uint8_t * row0 = base + (uint64_t) r0 * a.w.row_bytes;
            const uint8_t * row1 = has1 ? (row0 + a.w.row_bytes) : row0;
            float           acc0 = 0.0f, acc1 = 0.0f;
            q4s_dec::nvfp4_2row_dot_sg16(sg, l16, row0, row1, a.w.n_in, xa16, a.x, acc0, acc1);
            const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (l16 == 0) {
                q4k_mm_store<q4::T_NVFP4>(a, r0, 0, s0);
                if (has1) q4k_mm_store<q4::T_NVFP4>(a, r0 + 1, 0, s1);
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    q4s_dec::nvfp4_row_dot_sg16<TC>(
        sg, l16, row, a.w.n_in, xa16, [&](int t) { return a.x + (int64_t) (t < a.T ? t : 0) * a.ldx; }, acc);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float sv = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_NVFP4>(a, r, t, sv);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_iq2_xxs_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0,
                                      int r_mul = 1) {
    const int tid = it.tid();
    uint64_t * sm_iq2 = reinterpret_cast<uint64_t *>(lds);
    uint32_t * sm_sgn = reinterpret_cast<uint32_t *>(sm_iq2 + 256);
    constexpr int nt = RPB * 16;
    for (int i = tid; i < 256; i += nt) {
        sm_iq2[i] = mq::grids.twoRows256[i];
    }
    for (int i = tid; i < 128; i += nt) {
        sm_sgn[i] = mq::signs.evenMask[i];
    }
    q4_sync(it);

    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             r0   = ((it.bx() - bx0) * RPB + sgi) * r_mul;
    if constexpr (TC == 1) {
        if (r_mul >= 2) {
            for (int dr = 0; dr < r_mul; dr += 2) {
                const int ra = r0 + dr;
                if (ra >= a.w.n_out) break;
                const bool      has_b = (ra + 1 < a.w.n_out);
                const uint8_t * rowa  = base + (uint64_t) ra * a.w.row_bytes;
                const uint8_t * rowb  = has_b ? (rowa + a.w.row_bytes) : rowa;
                float           acca  = 0.0f, accb = 0.0f;
                q4s_dec::iq2_xxs_2row_dot_sg16(sg, l16, rowa, rowb, a.w.n_in, xa16, sm_iq2, sm_sgn, a.x, acca, accb);
                const float sa = sycl::reduce_over_group(sg, acca, sycl::plus<float>());
                const float sb = sycl::reduce_over_group(sg, accb, sycl::plus<float>());
                if (l16 == 0) {
                    q4k_mm_store<q4::T_IQ2_XXS>(a, ra, 0, sa);
                    if (has_b) q4k_mm_store<q4::T_IQ2_XXS>(a, ra + 1, 0, sb);
                }
            }
            return;
        }
    }
    for (int dr = 0; dr < r_mul; ++dr) {
        const int r = r0 + dr;
        if (r >= a.w.n_out) break;
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        float           acc[TC];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[t] = 0.0f;
        }
        q4s_dec::iq2_xxs_row_dot_sg16<TC>(
            sg, l16, row, a.w.n_in, xa16, sm_iq2, sm_sgn,
            [&](int t) { return a.x + (int64_t) (t < a.T ? t : 0) * a.ldx; }, acc);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (l16 == 0 && t < a.T) {
                q4k_mm_store<q4::T_IQ2_XXS>(a, r, t, s);
            }
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_iq2_s_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0,
                                    int r_mul = 1) {
    const int tid    = it.tid();
    uint64_t * sm_iq2 = reinterpret_cast<uint64_t *>(lds);
    constexpr int nt = RPB * 16;
    for (int i = tid; i < 1024; i += nt) {
        sm_iq2[i] = mq::grids.twoRows1024[i];
    }
    q4_sync(it);

    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in >> 8;
    const int             ib   = l16 >> 1;
    const int             l0   = (l16 & 1) * 2;
    const int             rr   = l0 >> 1;
    if constexpr (TC == 1) {
        if (r_mul == 4) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 4;
            if (r0 >= a.w.n_out) return;
            float           acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t * rows[4];
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const int rk = (r0 + k < a.w.n_out) ? (r0 + k) : r0;
                rows[k]      = base + (uint64_t) rk * a.w.row_bytes;
            }
            for (int bi = 0; bi < nb; ++bi) {
                const float * xp = a.x + bi * 256 + l16 * 16;
                float         x0, x1, x2, x3, x4, x5, x6, x7;
                float         y0, y1, y2, y3, y4, y5, y6, y7;
                q4s_dec::ld4_f32(xp, xa16, x0, x1, x2, x3);
                q4s_dec::ld4_f32(xp + 4, xa16, x4, x5, x6, x7);
                q4s_dec::ld4_f32(xp + 8, xa16, y0, y1, y2, y3);
                q4s_dec::ld4_f32(xp + 12, xa16, y4, y5, y6, y7);
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    const uint8_t * b   = rows[k] + (uint64_t) bi * 82u;
                    const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
                    const float     d   = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
                    const uint32_t  qh  = b[66 + ib];
                    const uint32_t  sc  = ((uint32_t) b[74 + ib] >> (4 * rr)) & 15u;
                    const float     db  = d * (0.5f + (float) sc) * 0.25f;
                    const uint32_t  q01 = q4d_le16(b + 2 + 4 * ib + l0);
                    const uint32_t  s01 = q4d_le16(b + 34 + 4 * ib + l0);
                    const uint32_t  i0  = (q01 & 0xffu) | ((qh << (8 - 2 * l0)) & 0x300u);
                    const uint32_t  i1  = (q01 >> 8) | ((qh << (8 - 2 * (l0 + 1))) & 0x300u);
                    const uint64_t  gr0 = sm_iq2[i0];
                    const uint32_t  sg0 = s01 & 0xffu;
                    const uint64_t  gr1 = sm_iq2[i1];
                    const uint32_t  sg1 = s01 >> 8;
                    const float     s   = q4s_dec::iq2_dot8_vals(gr0, sg0, x0, x1, x2, x3, x4, x5, x6, x7) +
                                          q4s_dec::iq2_dot8_vals(gr1, sg1, y0, y1, y2, y3, y4, y5, y6, y7);
                    acc[k]              = q4_fma(db, s, acc[k]);
                }
            }
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const float s = sycl::reduce_over_group(sg, acc[k], sycl::plus<float>());
                if (l16 == 0 && r0 + k < a.w.n_out) {
                    q4k_mm_store<q4::T_IQ2_S>(a, r0 + k, 0, s);
                }
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b   = row + (uint64_t) bi * 82u;
        const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
        const float     d   = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
        const uint32_t  qh  = b[66 + ib];
        const uint32_t  sc  = ((uint32_t) b[74 + ib] >> (4 * rr)) & 15u;
        const float     db  = d * (0.5f + (float) sc) * 0.25f;
        const uint32_t  q01 = q4d_le16(b + 2 + 4 * ib + l0);
        const uint32_t  s01 = q4d_le16(b + 34 + 4 * ib + l0);
        const uint32_t  i0  = (q01 & 0xffu) | ((qh << (8 - 2 * l0)) & 0x300u);
        const uint32_t  i1  = (q01 >> 8) | ((qh << (8 - 2 * (l0 + 1))) & 0x300u);
        const uint64_t  gr0 = sm_iq2[i0];
        const uint32_t  sg0 = s01 & 0xffu;
        const uint64_t  gr1 = sm_iq2[i1];
        const uint32_t  sg1 = s01 >> 8;
        const int       xo  = bi * 256 + l16 * 16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float * xp = a.x + (int64_t) (t < a.T ? t : 0) * a.ldx + xo;
            acc[t] = q4_fma(db, q4s_dec::iq2_dot8_f4(gr0, sg0, xp, xa16) + q4s_dec::iq2_dot8_f4(gr1, sg1, xp + 8, xa16), acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_IQ2_S>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_iq3_xxs_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0,
                                      int r_mul = 1) {
    const int tid     = it.tid();
    uint32_t * sm_iq3 = reinterpret_cast<uint32_t *>(lds);
    uint32_t * sm_sgn = sm_iq3 + 256;
    constexpr int nt  = RPB * 16;
    for (int i = tid; i < 256; i += nt) {
        sm_iq3[i] = mq::grids.threeRows256[i];
    }
    for (int i = tid; i < 128; i += nt) {
        sm_sgn[i] = mq::signs.evenMask[i];
    }
    q4_sync(it);

    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in >> 8;
    const int             ib   = l16 >> 1;
    const int             l0   = (l16 & 1) * 2;
    if constexpr (TC == 1) {
        if (r_mul == 4) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 4;
            if (r0 >= a.w.n_out) return;
            float           acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t * rows[4];
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const int rk = (r0 + k < a.w.n_out) ? (r0 + k) : r0;
                rows[k]      = base + (uint64_t) rk * a.w.row_bytes;
            }
            for (int bi = 0; bi < nb; ++bi) {
                const float * xp = a.x + bi * 256 + l16 * 16;
                float         x0, x1, x2, x3, x4, x5, x6, x7;
                float         y0, y1, y2, y3, y4, y5, y6, y7;
                q4s_dec::ld4_f32(xp, xa16, x0, x1, x2, x3);
                q4s_dec::ld4_f32(xp + 4, xa16, x4, x5, x6, x7);
                q4s_dec::ld4_f32(xp + 8, xa16, y0, y1, y2, y3);
                q4s_dec::ld4_f32(xp + 12, xa16, y4, y5, y6, y7);
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    const uint8_t * b   = rows[k] + (uint64_t) bi * 98u;
                    const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
                    const float     d   = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
                    const uint32_t  aux = q4d_le32(b + 66 + 4 * ib);
                    const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.5f;
                    const uint32_t  sg0 = sm_sgn[(aux >> (7 * l0)) & 127u];
                    const uint32_t  sg1 = sm_sgn[(aux >> (7 * (l0 + 1))) & 127u];
                    const uint32_t  q4  = q4d_le32(b + 2 + 8 * ib + 2 * l0);
                    const uint32_t  g0a = sm_iq3[q4 & 0xffu];
                    const uint32_t  g0b = sm_iq3[(q4 >> 8) & 0xffu];
                    const uint32_t  g1a = sm_iq3[(q4 >> 16) & 0xffu];
                    const uint32_t  g1b = sm_iq3[q4 >> 24];
                    float           s   = q4s_dec::iq_signed_byte32(g0a, sg0, 0, 0) * x0;
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 1, 1), x1, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 2, 2), x2, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 3, 3), x3, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 0, 4), x4, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 1, 5), x5, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 2, 6), x6, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 3, 7), x7, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 0, 0), y0, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 1, 1), y1, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 2, 2), y2, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 3, 3), y3, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 0, 4), y4, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 1, 5), y5, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 2, 6), y6, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 3, 7), y7, s);
                    acc[k]              = q4_fma(db, s, acc[k]);
                }
            }
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const float s = sycl::reduce_over_group(sg, acc[k], sycl::plus<float>());
                if (l16 == 0 && r0 + k < a.w.n_out) {
                    q4k_mm_store<q4::T_IQ3_XXS>(a, r0 + k, 0, s);
                }
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b   = row + (uint64_t) bi * 98u;
        const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
        const float     d   = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
        const uint32_t  aux = q4d_le32(b + 66 + 4 * ib);
        const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint32_t  sg0 = sm_sgn[(aux >> (7 * l0)) & 127u];
        const uint32_t  sg1 = sm_sgn[(aux >> (7 * (l0 + 1))) & 127u];
        const uint32_t  q4  = q4d_le32(b + 2 + 8 * ib + 2 * l0);
        const uint32_t  g0a = sm_iq3[q4 & 0xffu];
        const uint32_t  g0b = sm_iq3[(q4 >> 8) & 0xffu];
        const uint32_t  g1a = sm_iq3[(q4 >> 16) & 0xffu];
        const uint32_t  g1b = sm_iq3[q4 >> 24];
        const int       xo  = bi * 256 + l16 * 16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float * xp = a.x + (int64_t) (t < a.T ? t : 0) * a.ldx + xo;
            float         x0, x1, x2, x3, x4, x5, x6, x7;
            q4s_dec::ld4_f32(xp, xa16, x0, x1, x2, x3);
            q4s_dec::ld4_f32(xp + 4, xa16, x4, x5, x6, x7);
            float s = q4s_dec::iq_signed_byte32(g0a, sg0, 0, 0) * x0;
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 1, 1), x1, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 2, 2), x2, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 3, 3), x3, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 0, 4), x4, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 1, 5), x5, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 2, 6), x6, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 3, 7), x7, s);
            q4s_dec::ld4_f32(xp + 8, xa16, x0, x1, x2, x3);
            q4s_dec::ld4_f32(xp + 12, xa16, x4, x5, x6, x7);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 0, 0), x0, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 1, 1), x1, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 2, 2), x2, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 3, 3), x3, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 0, 4), x4, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 1, 5), x5, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 2, 6), x6, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 3, 7), x7, s);
            acc[t] = q4_fma(db, s, acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_IQ3_XXS>(a, r, t, s);
        }
    }
}

template <int RPB, int TC> void launch_dec_bf16_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_bf16_sg16<RPB, TC>>(q, nt, "q4s_dec_bf16_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_bf16_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_bf16_sg16_body<RPB, TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int RPB, int TC>
void launch_dec_bf16_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_bf16_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_bf16_multi_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_bf16_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_bf16_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_bf16_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_bf16_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q6k_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q6k_sg16<RPB, TC>>(q, nt, "q4s_dec_q6k_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q6k_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q6k_sg16_body<RPB, TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q6k_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                               size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q6k_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_q6k_multi_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q6k_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q6k_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q6k_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q6k_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q8_0_row_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt    = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q8_0_row_sg16<RPB, TC>>(q, nt, "q4s_dec_q8_0_row_sg16");
    const int     r_mul = (TC == 1 && a.w.n_out >= 1024) ? 2 : 1;
    if (r_mul > 1) q4s_note_paired_mm_launch(q4::T_Q8_0);
    const size_t  g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q8_0_row_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q8_0_row_sg16_body<RPB, TC>(q4_item(ndi), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q8_0_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q8_0_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_q8_0_multi_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q8_0_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q8_0_row_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q8_0_row_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q8_0_row_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_mxfp4_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt    = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_mxfp4_sg16<RPB, TC>>(q, nt, "q4s_dec_mxfp4_sg16");
    const int     r_mul = (TC == 1 && a.w.n_out >= 1024) ? 2 : 1;
    if (r_mul > 1) q4s_note_paired_mm_launch(q4::T_MXFP4);
    const size_t  g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_mxfp4_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_mxfp4_sg16_body<RPB, TC>(q4_item(ndi), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_mxfp4_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                 size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_mxfp4_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_mxfp4_multi_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_mxfp4_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_mxfp4_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_mxfp4_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_mxfp4_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q4_0_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q4_0_sg16<RPB, TC>>(q, nt, "q4s_dec_q4_0_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4_0_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q4_0_sg16_body<RPB, TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q4_0_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q4_0_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_q4_0_multi_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4_0_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q4_0_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q4_0_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q4_0_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_nvfp4_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt    = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_nvfp4_sg16<RPB, TC>>(q, nt, "q4s_dec_nvfp4_sg16");
    const int     r_mul = (TC == 1 && a.w.n_out >= 1024) ? 2 : 1;
    if (r_mul > 1) q4s_note_paired_mm_launch(q4::T_NVFP4);
    const size_t  g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_nvfp4_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_nvfp4_sg16_body<RPB, TC>(q4_item(ndi), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_nvfp4_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                 size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_nvfp4_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_nvfp4_multi_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_nvfp4_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_nvfp4_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_nvfp4_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_nvfp4_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_iq2_xxs_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int    nt    = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_iq2_xxs_sg16<RPB, TC>>(q, nt, "q4s_dec_iq2_xxs_sg16");
    constexpr size_t lds   = 256u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
    const int        r_mul = (TC == 1 && a.w.n_out >= 1024) ? 4 : 1;
    const size_t     g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq2_xxs_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_iq2_xxs_sg16_body<RPB, TC>(q4_item(ndi), q4s_lds_ptr(sm), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_iq2_xxs_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0,
                                   int s1, size_t grid) {
    constexpr int    nt  = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_iq2_xxs_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_iq2_xxs_multi_sg16");
    constexpr size_t lds = 256u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq2_xxs_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_iq2_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_iq2_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), b, s0);
                } else {
                    q4s_dec_iq2_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_iq2_s_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int    nt    = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_iq2_s_sg16<RPB, TC>>(q, nt, "q4s_dec_iq2_s_sg16");
    constexpr size_t lds   = 1024u * sizeof(uint64_t);
    const int        r_mul = (TC == 1 && a.w.n_out >= 1024) ? 4 : 1;
    if (r_mul > 1) q4s_note_paired_mm_launch(q4::T_IQ2_S);
    const size_t     g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq2_s_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_iq2_s_sg16_body<RPB, TC>(q4_item(ndi), q4s_lds_ptr(sm), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_iq2_s_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                 size_t grid) {
    constexpr int    nt  = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_iq2_s_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_iq2_s_multi_sg16");
    constexpr size_t lds = 1024u * sizeof(uint64_t);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq2_s_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_iq2_s_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_iq2_s_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), b, s0);
                } else {
                    q4s_dec_iq2_s_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_iq3_xxs_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int    nt    = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_iq3_xxs_sg16<RPB, TC>>(q, nt, "q4s_dec_iq3_xxs_sg16");
    constexpr size_t lds   = 256u * sizeof(uint32_t) + 128u * sizeof(uint32_t);
    const int        r_mul = (TC == 1 && a.w.n_out >= 1024) ? 4 : 1;
    const size_t     g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq3_xxs_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_iq3_xxs_sg16_body<RPB, TC>(q4_item(ndi), q4s_lds_ptr(sm), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_iq3_xxs_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0,
                                   int s1, size_t grid) {
    constexpr int    nt  = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_iq3_xxs_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_iq3_xxs_multi_sg16");
    constexpr size_t lds = 256u * sizeof(uint32_t) + 128u * sizeof(uint32_t);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq3_xxs_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_iq3_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_iq3_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), b, s0);
                } else {
                    q4s_dec_iq3_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q4k_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt    = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q4k_sg16<RPB, TC>>(q, nt, "q4s_dec_q4k_sg16");
    const int     r_mul = (TC == 1 && a.w.n_out >= 1024) ? 2 : 1;
    const size_t  g_use = (r_mul == 2) ? (size_t) ((a.w.n_out + RPB * 2 - 1) / (RPB * 2)) : grid;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4k_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q4k_sg16_body<RPB, TC>(q4_item(ndi), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q4k_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                               size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q4k_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_q4k_multi_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4k_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q4k_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q4k_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q4k_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q5k_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q5k_sg16<RPB, TC>>(q, nt, "q4s_dec_q5k_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q5k_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q5k_sg16_body<RPB, TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q5k_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                               size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_dec_q5k_multi_sg16<RPB, TC>>(q, nt, "q4s_dec_q5k_multi_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q5k_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q5k_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q5k_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q5k_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC>
void launch_shexp_q5k_sg16(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_shexp_gu_swiglu_q5k_sg16<RPB, TC>>(q, nt, "q4s_shexp_gu_swiglu_q5k_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_shexp_gu_swiglu_q5k_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_shexp_gu_swiglu_q5k_sg16_body<RPB, TC>(q4_item(ndi), gate, up, y);
            });
    });
}

template <int RPB, int TC>
void launch_shexp_q8_0_sg16(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, size_t grid) {
    constexpr int nt = RPB * 16;
    q4s_check_kernel_once<q4s_k_shexp_gu_swiglu_q8_0_sg16<RPB, TC>>(q, nt, "q4s_shexp_gu_swiglu_q8_0_sg16");
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_shexp_gu_swiglu_q8_0_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_shexp_gu_swiglu_q8_0_sg16_body<RPB, TC>(q4_item(ndi), gate, up, y);
            });
    });
}

inline void launch_shexp_q5k_sk2(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y) {
    q4s_check_kernel_once<q4s_k_shexp_gu_swiglu_q5k_sk2>(q, 64, "q4s_shexp_gu_swiglu_q5k_sk2");
    const size_t    grid  = (size_t) ((gate.w.n_out + 1) / 2);
    const uint8_t * bg    = gate.w.data;
    const uint8_t * bu    = up.w.data;
    const float *   x_ptr = gate.x;
    const int       n_in  = gate.w.n_in;
    const int       n_out = gate.w.n_out;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(8u * sizeof(float)), h);
        h.parallel_for<q4s_k_shexp_gu_swiglu_q5k_sk2>(
            q4s_range(grid, 1, 1, 64), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
                q4s_shexp_gu_swiglu_q5k_sk2_body(q4_item(ndi), q4s_lds_ptr(lds), bg, bu, x_ptr, y, n_in, n_out);
            });
    });
}

inline void launch_shexp_q8_0_sk2(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y) {
    q4s_check_kernel_once<q4s_k_shexp_gu_swiglu_q8_0_sk2>(q, 64, "q4s_shexp_gu_swiglu_q8_0_sk2");
    const size_t     grid  = (size_t) ((gate.w.n_out + 1) / 2);
    const uint32_t * bg32  = reinterpret_cast<const uint32_t *>(gate.w.data);
    const uint32_t * bu32  = reinterpret_cast<const uint32_t *>(up.w.data);
    const float *    x_ptr = gate.x;
    const int        n_in  = gate.w.n_in;
    const int        n_out = gate.w.n_out;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(8u * sizeof(float)), h);
        h.parallel_for<q4s_k_shexp_gu_swiglu_q8_0_sk2>(
            q4s_range(grid, 1, 1, 64), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
                q4s_shexp_gu_swiglu_q8_0_sk2_body(q4_item(ndi), q4s_lds_ptr(lds), bg32, bu32, x_ptr, y, n_in, n_out);
            });
    });
}

inline void launch_dec_q8_0_sg16_t1_fast(sycl::queue & q, const q4a_mm & a) {
    q4s_check_kernel_once<q4s_k_dec_q8_0_sg16_t1_fast>(q, 64, "q4s_dec_q8_0_sg16_t1_fast");
    const uint32_t * w32       = reinterpret_cast<const uint32_t *>(a.w.data);
    const float *    x_ptr     = a.x;
    float *          y_ptr     = a.y;
    float *          y2_ptr    = a.y2;
    const float *    col_scale = a.col_scale;
    const int        n4        = a.w.n_in >> 7;
    const int        n_out     = a.w.n_out;
    const int        epi       = a.epi;
    const float      alpha     = a.alpha;
    const int        n_lo      = a.n_lo;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> sm(4, h);
        h.parallel_for<q4s_k_dec_q8_0_sg16_t1_fast>(
            q4s_range((size_t) n_out, 1, 1, 64), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
                const auto sg   = ndi.get_sub_group();
                const int  tid  = (int) ndi.get_local_id(2);
                const int  pid  = tid >> 4;
                const int  lane = tid & 15;
                const int  r    = (int) ndi.get_group(2);
                const int  b    = lane >> 2;
                const int  k    = lane & 3;
                const int  d_dw = (b == 0) ? 0 : ((b == 1) ? 8 : ((b == 2) ? 17 : 25));
                const int  q_dw =
                    (b == 0) ? (2 * k) : ((b == 1) ? (9 + 2 * k) : ((b == 2) ? (17 + 2 * k) : (26 + 2 * k)));
                const bool       odd   = (b & 1) != 0;
                const uint32_t * row32 = w32 + size_t(r) * size_t(n4) * 34u;
                float            acc   = 0.0f;
                Q4_UNROLL_N(1)
                for (int qi = pid; qi < n4; qi += 4) {
                    const uint32_t * p  = row32 + size_t(qi) * 34u;
                    const uint32_t   dw = p[d_dw];
                    const float      d  = q4_f16_to_f32((uint16_t) (odd ? (dw >> 16) : (dw & 0xffffu)));
                    uint32_t         qlo, qhi;
                    if (odd) {
                        qlo = p[q_dw];
                        qhi = p[q_dw + 1];
                    } else {
                        const uint32_t w0 = p[q_dw], w1 = p[q_dw + 1], w2 = p[q_dw + 2];
                        qlo = (w0 >> 16) | (w1 << 16);
                        qhi = (w1 >> 16) | (w2 << 16);
                    }
                    const auto wv =
                        sycl::bit_cast<q6_four_rows::Vec<int8_t, 8>>(q6_four_rows::Vec<uint32_t, 2>{qlo, qhi});
                    const auto xv = q6_four_rows::fetch<q6_four_rows::Vec<float, 8>>(x_ptr + (qi * 4 + b) * 32 + k * 8);
                    float      s0 = float(wv[0]) * xv[0];
                    s0            = q4_fma(float(wv[1]), xv[1], s0);
                    s0            = q4_fma(float(wv[2]), xv[2], s0);
                    s0            = q4_fma(float(wv[3]), xv[3], s0);
                    float s1      = float(wv[4]) * xv[4];
                    s1            = q4_fma(float(wv[5]), xv[5], s1);
                    s1            = q4_fma(float(wv[6]), xv[6], s1);
                    s1            = q4_fma(float(wv[7]), xv[7], s1);
                    acc           = q4_fma(d, s0 + s1, acc);
                }
                const float s16 = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (!lane) sm[pid] = s16;
                sycl::group_barrier(ndi.get_group());
                if (tid == 0) {
                    const float v = ((sm[0] + sm[1]) + sm[2]) + sm[3];
                    q4s_mm_store_t1(y_ptr, y2_ptr, col_scale, epi, alpha, n_lo, r, v);
                }
            });
    });
}

inline void launch_dec_f32_t1_fast(sycl::queue & q, const q4a_mm & a, size_t grid) {
    q4s_check_kernel_once<q4s_k_dec_f32_t1_fast>(q, q4k_dec_nt, "q4s_dec_f32_t1_fast");
    const float * w_ptr     = reinterpret_cast<const float *>(a.w.data);
    const float * x_ptr     = a.x;
    float *       y_ptr     = a.y;
    float *       y2_ptr    = a.y2;
    const float * col_scale = a.col_scale;
    const int     n_in      = a.w.n_in;
    const int     n_out     = a.w.n_out;
    const int     epi       = a.epi;
    const float   alpha     = a.alpha;
    const int     n_lo      = a.n_lo;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> sm(16, h);
        h.parallel_for<q4s_k_dec_f32_t1_fast>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                const auto sg   = ndi.get_sub_group();
                const int  tid  = (int) ndi.get_local_id(2);
                const int  g16  = tid >> 4;
                const int  l16  = tid & 15;
                const int  w32  = tid >> 5;
                const int  lane = tid & 31;
                const int  rho  = w32 >> 2;
                const int  gi   = w32 & 3;
                const int  r    = (int) ndi.get_group(2) * 2 + rho;
                const bool live = r < n_out;
                float      acc  = 0.0f;
                if (live) {
                    const float * row = w_ptr + size_t(r) * size_t(n_in);
                    const int     n4  = n_in >> 2;
                    for (int i = gi * 32 + lane; i < n4; i += 128) {
                        const auto wv = *reinterpret_cast<const sycl::float4 *>(row + 4 * i);
                        const auto xv = *reinterpret_cast<const sycl::float4 *>(x_ptr + 4 * i);
                        acc = q4_fma(wv.x(), xv.x(),
                                     q4_fma(wv.y(), xv.y(), q4_fma(wv.z(), xv.z(), q4_fma(wv.w(), xv.w(), acc))));
                    }
                }
                const float s16 = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (!l16) sm[g16] = s16;
                sycl::group_barrier(ndi.get_group());
                if (live && gi == 0 && lane == 0) {
                    const int g0 = 8 * rho;
                    float     v  = sm[g0];
                    Q4_UNROLL
                    for (int k = 1; k < 8; ++k) v = v + sm[g0 + k];
                    q4s_mm_store_t1(y_ptr, y2_ptr, col_scale, epi, alpha, n_lo, r, v);
                }
            });
    });
}

template <int TC> void launch_dec_q8_0_sg16(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    constexpr int nt = (TC == 1) ? 64 : q4k_dec_nt;
    q4s_check_kernel_once<q4s_k_dec_q8_0_sg16<TC>>(q, nt, "q4s_dec_q8_0_sg16");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q8_0_sg16<TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q8_0_sg16_body<TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}
#endif

template <int G32, int TC> void launch_dec_f32(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_dec_f32<G32, TC>>(q, q4k_dec_nt, "q4k_dec_f32");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_f32<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_f32<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_f32_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_dec_f32_multi<G32, TC>>(q, q4k_dec_nt, "q4k_dec_f32_multi");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_f32_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_f32_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

#if Q4_SYCL_SG != 16
template <int G32, int TC> void launch_dec_bf16(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_dec_bf16<G32, TC>>(q, q4k_dec_nt, "q4k_dec_bf16");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_bf16<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                    q4k_dec_bf16<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                                });
    });
}

template <int G32, int TC>
void launch_dec_bf16_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                           size_t grid, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_dec_bf16_multi<G32, TC>>(q, q4k_dec_nt, "q4k_dec_bf16_multi");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_bf16_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_bf16_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}
#endif

#if Q4_SYCL_SG != 16
template <int G32, int TC> void launch_dec_q4k(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_dec_q4k<G32, TC>>(q, q4k_dec_nt, "q4k_dec_q4k");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q4k<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_q4k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_q4k_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_dec_q4k_multi<G32, TC>>(q, q4k_dec_nt, "q4k_dec_q4k_multi");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q4k_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_q4k_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

template <int G32, int TC> void launch_dec_q5k(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_dec_q5k<G32, TC>>(q, q4k_dec_nt, "q4k_dec_q5k");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q5k<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_q5k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_q5k_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_dec_q5k_multi<G32, TC>>(q, q4k_dec_nt, "q4k_dec_q5k_multi");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q5k_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_q5k_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}
#endif

#if Q4_SYCL_SG != 16
template <int G32, int TC> void launch_dec_q8_0(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_dec_q8_0<G32, TC>>(q, q4k_dec_nt, "q4k_dec_q8_0");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q8_0<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                    q4k_dec_q8_0<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                });
    });
}
#endif

#if Q4_SYCL_SG != 16
template <int G32, int TC>
void launch_shexp_q5k(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, size_t grid,
                      size_t lds_bytes) {
    q4s_check_kernel_once<q4s_k_shexp_gu_swiglu_q5k<G32, TC>>(q, q4k_dec_nt, "q4k_shexp_gu_swiglu_q5k");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_shexp_gu_swiglu_q5k<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_shexp_gu_swiglu_q5k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), gate, up, y);
            });
    });
}
#endif

}  // namespace

bool q4s_dec_mm_supported(const q4a_mm & a) {
#if Q4_SYCL_SG == 16
    if (a.T < 1 || a.T > 8 || a.cols != nullptr || a.tiles != nullptr || a.w.data == nullptr || a.w.n_out <= 0 ||
        a.w.n_in <= 0 || a.x == nullptr || a.y == nullptr) {
        return false;
    }
    if (a.w.type == q4::T_BF16) {
        return (a.w.n_in % 16) == 0;
    }
    if (a.w.type == q4::T_Q6_K || a.w.type == q4::T_IQ2_XXS || a.w.type == q4::T_IQ2_S || a.w.type == q4::T_IQ3_XXS) {
        return (a.w.n_in % 256) == 0;
    }
    if (a.w.type == q4::T_NVFP4) {
        return (a.w.n_in % 64) == 0;
    }
    if (a.w.type == q4::T_Q8_0 || a.w.type == q4::T_MXFP4 || a.w.type == q4::T_Q4_0) {
        return (a.w.n_in % 32) == 0;
    }
#endif
    return q4g_dec_mm_supported(a);
}

void q4s_dec_mm(sycl::queue & q, const q4a_mm & a, int n_cu) {
    q4a_check_mm(a, "gemv");
    const int    tc      = q4_gemv_tc(a.T);
    const size_t lds     = (size_t) (16 * tc) * sizeof(float);
    const int    min_f32 = n_cu > 80 ? std::max(2048, 16 * n_cu) : 2048;
    if (a.w.type == q4::T_F32) {
        const int    g32  = a.w.n_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#if Q4_SYCL_SG == 16
        if (tc == 1 && g32 == 4 && a.w.experts == nullptr && a.w.data != nullptr && a.cols == nullptr &&
            a.tiles == nullptr && ((uintptr_t) a.w.data & 15u) == 0u && ((uintptr_t) a.x & 15u) == 0u &&
            (a.w.n_in % 4) == 0 && a.w.row_bytes == size_t(a.w.n_in) * 4u) {
            launch_dec_f32_t1_fast(q, a, grid);
            return;
        }
#endif
#define Q4S_DF32(TC)                                             \
    if (g32 == 1) {                                              \
        launch_dec_f32<1, TC>(q, a, grid, lds);                  \
    } else {                                                     \
        launch_dec_f32<4, TC>(q, a, grid, lds);                  \
    }
        switch (tc) {
            case 1: Q4S_DF32(1); break;
            case 2: Q4S_DF32(2); break;
            case 4: Q4S_DF32(4); break;
            default: Q4S_DF32(8); break;
        }
#undef Q4S_DF32
    } else if (a.w.type == q4::T_BF16) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DBF16_SG16(TC)                                       \
        if (rpb == 8) {                                              \
            launch_dec_bf16_sg16<8, TC>(q, a, grid);                 \
        } else if (rpb == 4) {                                       \
            launch_dec_bf16_sg16<4, TC>(q, a, grid);                 \
        } else {                                                     \
            launch_dec_bf16_sg16<2, TC>(q, a, grid);                 \
        }
        switch (tc) {
            case 1: Q4S_DBF16_SG16(1); break;
            case 2: Q4S_DBF16_SG16(2); break;
            case 4: Q4S_DBF16_SG16(4); break;
            default: Q4S_DBF16_SG16(8); break;
        }
#    undef Q4S_DBF16_SG16
#else
        const int    g32  = a.w.n_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DBF16(TC)                                            \
        if (g32 == 1) {                                              \
            launch_dec_bf16<1, TC>(q, a, grid, lds);                 \
        } else {                                                     \
            launch_dec_bf16<4, TC>(q, a, grid, lds);                 \
        }
        switch (tc) {
            case 1: Q4S_DBF16(1); break;
            case 2: Q4S_DBF16(2); break;
            case 4: Q4S_DBF16(4); break;
            default: Q4S_DBF16(8); break;
        }
#    undef Q4S_DBF16
#endif
    } else if (a.w.type == q4::T_Q4_K) {
#if Q4_SYCL_SG == 16
        if (a.w.n_out >= 1024 && q4k_four_rows::fits(a)) {
            q4k_four_rows::launch(q, a);
            return;
        }
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ4K_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q4k_sg16<8, TC>(q, a, grid);                  \
        } else if (rpb == 4) {                                       \
            launch_dec_q4k_sg16<4, TC>(q, a, grid);                  \
        } else {                                                     \
            launch_dec_q4k_sg16<2, TC>(q, a, grid);                  \
        }
        switch (tc) {
            case 1: Q4S_DQ4K_SG16(1); break;
            case 2: Q4S_DQ4K_SG16(2); break;
            case 4: Q4S_DQ4K_SG16(4); break;
            default: Q4S_DQ4K_SG16(8); break;
        }
#    undef Q4S_DQ4K_SG16
#else
        const int    nb     = a.w.n_in / 256;
        const int    min_qk = n_cu > 80 ? std::max(4096, 16 * n_cu) : 4096;
        const int    g32    = a.w.n_out >= min_qk ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb    = 8 / g32;
        const size_t grid   = (size_t) ((a.w.n_out + rpb - 1) / rpb);
        const size_t qlds   = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#    define Q4S_DQ4K(TC)                                             \
        if (g32 == 1) {                                              \
            launch_dec_q4k<1, TC>(q, a, grid, qlds);                 \
        } else if (g32 == 2) {                                       \
            launch_dec_q4k<2, TC>(q, a, grid, qlds);                 \
        } else {                                                     \
            launch_dec_q4k<4, TC>(q, a, grid, qlds);                 \
        }
        switch (tc) {
            case 1: Q4S_DQ4K(1); break;
            case 2: Q4S_DQ4K(2); break;
            case 4: Q4S_DQ4K(4); break;
            default: Q4S_DQ4K(8); break;
        }
#    undef Q4S_DQ4K
#endif
    } else if (a.w.type == q4::T_Q5_K) {
#if Q4_SYCL_SG == 16
        if (a.w.n_out >= 1024 && q5k_four_rows::fits(a)) {
            q5k_four_rows::launch(q, a);
            return;
        }
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ5K_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q5k_sg16<8, TC>(q, a, grid);                  \
        } else if (rpb == 4) {                                       \
            launch_dec_q5k_sg16<4, TC>(q, a, grid);                  \
        } else {                                                     \
            launch_dec_q5k_sg16<2, TC>(q, a, grid);                  \
        }
        switch (tc) {
            case 1: Q4S_DQ5K_SG16(1); break;
            case 2: Q4S_DQ5K_SG16(2); break;
            case 4: Q4S_DQ5K_SG16(4); break;
            default: Q4S_DQ5K_SG16(8); break;
        }
#    undef Q4S_DQ5K_SG16
#else
        const int    nb     = a.w.n_in / 256;
        const int    min_qk = n_cu > 80 ? std::max(4096, 16 * n_cu) : 4096;
        const int    g32    = a.w.n_out >= min_qk ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb    = 8 / g32;
        const size_t grid   = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ5K(TC)                                             \
        if (g32 == 1) {                                              \
            launch_dec_q5k<1, TC>(q, a, grid, lds);                  \
        } else if (g32 == 2) {                                       \
            launch_dec_q5k<2, TC>(q, a, grid, lds);                  \
        } else {                                                     \
            launch_dec_q5k<4, TC>(q, a, grid, lds);                  \
        }
        switch (tc) {
            case 1: Q4S_DQ5K(1); break;
            case 2: Q4S_DQ5K(2); break;
            case 4: Q4S_DQ5K(4); break;
            default: Q4S_DQ5K(8); break;
        }
#    undef Q4S_DQ5K
#endif
    } else if (a.w.type == q4::T_Q6_K) {
#if Q4_SYCL_SG == 16
        if (q6_four_rows::enabled() && q6_four_rows::fits(a)) {
            q6_four_rows::launch(q, a);
            return;
        }
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ6K_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q6k_sg16<8, TC>(q, a, grid);                  \
        } else if (rpb == 4) {                                       \
            launch_dec_q6k_sg16<4, TC>(q, a, grid);                  \
        } else {                                                     \
            launch_dec_q6k_sg16<2, TC>(q, a, grid);                  \
        }
        switch (tc) {
            case 1: Q4S_DQ6K_SG16(1); break;
            case 2: Q4S_DQ6K_SG16(2); break;
            case 4: Q4S_DQ6K_SG16(4); break;
            default: Q4S_DQ6K_SG16(8); break;
        }
#    undef Q4S_DQ6K_SG16
#else
        throw q4::error("q4s_dec_mm: Q6_K requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_MXFP4) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DMXFP4_SG16(TC)                                      \
        if (rpb == 8) {                                              \
            launch_dec_mxfp4_sg16<8, TC>(q, a, grid);                \
        } else if (rpb == 4) {                                       \
            launch_dec_mxfp4_sg16<4, TC>(q, a, grid);                \
        } else {                                                     \
            launch_dec_mxfp4_sg16<2, TC>(q, a, grid);                \
        }
        switch (tc) {
            case 1: Q4S_DMXFP4_SG16(1); break;
            case 2: Q4S_DMXFP4_SG16(2); break;
            case 4: Q4S_DMXFP4_SG16(4); break;
            default: Q4S_DMXFP4_SG16(8); break;
        }
#    undef Q4S_DMXFP4_SG16
#else
        throw q4::error("q4s_dec_mm: MXFP4 requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_Q4_0) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ40_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q4_0_sg16<8, TC>(q, a, grid);                 \
        } else if (rpb == 4) {                                       \
            launch_dec_q4_0_sg16<4, TC>(q, a, grid);                 \
        } else {                                                     \
            launch_dec_q4_0_sg16<2, TC>(q, a, grid);                 \
        }
        switch (tc) {
            case 1: Q4S_DQ40_SG16(1); break;
            case 2: Q4S_DQ40_SG16(2); break;
            case 4: Q4S_DQ40_SG16(4); break;
            default: Q4S_DQ40_SG16(8); break;
        }
#    undef Q4S_DQ40_SG16
#else
        throw q4::error("q4s_dec_mm: Q4_0 requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_NVFP4) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DNVFP4_SG16(TC)                                      \
        if (rpb == 8) {                                              \
            launch_dec_nvfp4_sg16<8, TC>(q, a, grid);                \
        } else if (rpb == 4) {                                       \
            launch_dec_nvfp4_sg16<4, TC>(q, a, grid);                \
        } else {                                                     \
            launch_dec_nvfp4_sg16<2, TC>(q, a, grid);                \
        }
        switch (tc) {
            case 1: Q4S_DNVFP4_SG16(1); break;
            case 2: Q4S_DNVFP4_SG16(2); break;
            case 4: Q4S_DNVFP4_SG16(4); break;
            default: Q4S_DNVFP4_SG16(8); break;
        }
#    undef Q4S_DNVFP4_SG16
#else
        throw q4::error("q4s_dec_mm: NVFP4 requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_IQ2_S) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DIQ2S_SG16(TC)                                       \
        if (rpb == 8) {                                              \
            launch_dec_iq2_s_sg16<8, TC>(q, a, grid);                \
        } else if (rpb == 4) {                                       \
            launch_dec_iq2_s_sg16<4, TC>(q, a, grid);                \
        } else {                                                     \
            launch_dec_iq2_s_sg16<2, TC>(q, a, grid);                \
        }
        switch (tc) {
            case 1: Q4S_DIQ2S_SG16(1); break;
            case 2: Q4S_DIQ2S_SG16(2); break;
            case 4: Q4S_DIQ2S_SG16(4); break;
            default: Q4S_DIQ2S_SG16(8); break;
        }
#    undef Q4S_DIQ2S_SG16
#else
        throw q4::error("q4s_dec_mm: IQ2_S requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_IQ3_XXS) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DIQ3_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_iq3_xxs_sg16<8, TC>(q, a, grid);              \
        } else if (rpb == 4) {                                       \
            launch_dec_iq3_xxs_sg16<4, TC>(q, a, grid);              \
        } else {                                                     \
            launch_dec_iq3_xxs_sg16<2, TC>(q, a, grid);              \
        }
        switch (tc) {
            case 1: Q4S_DIQ3_SG16(1); break;
            case 2: Q4S_DIQ3_SG16(2); break;
            case 4: Q4S_DIQ3_SG16(4); break;
            default: Q4S_DIQ3_SG16(8); break;
        }
#    undef Q4S_DIQ3_SG16
#else
        throw q4::error("q4s_dec_mm: IQ3_XXS requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_IQ2_XXS) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DIQ2_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_iq2_xxs_sg16<8, TC>(q, a, grid);              \
        } else if (rpb == 4) {                                       \
            launch_dec_iq2_xxs_sg16<4, TC>(q, a, grid);              \
        } else {                                                     \
            launch_dec_iq2_xxs_sg16<2, TC>(q, a, grid);              \
        }
        switch (tc) {
            case 1: Q4S_DIQ2_SG16(1); break;
            case 2: Q4S_DIQ2_SG16(2); break;
            case 4: Q4S_DIQ2_SG16(4); break;
            default: Q4S_DIQ2_SG16(8); break;
        }
#    undef Q4S_DIQ2_SG16
#else
        throw q4::error("q4s_dec_mm: IQ2_XXS requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_Q8_0) {
#if Q4_SYCL_SG == 16
        const bool fast_q8 = a.w.n_out <= 512 && (a.w.n_in / 32) >= 32 && ((a.w.n_in / 32) & 1) == 0 &&
                             (a.w.row_bytes & 3u) == 0u && a.w.experts == nullptr && a.w.data != nullptr &&
                             ((uintptr_t) a.w.data & 3u) == 0u && q4s_slm_fits(q, lds);
        if (fast_q8) {
            if (tc == 1 && (a.w.n_in % 128) == 0 && a.cols == nullptr && a.tiles == nullptr &&
                a.w.row_bytes == size_t(a.w.n_in / 32) * 34u) {
                launch_dec_q8_0_sg16_t1_fast(q, a);
                return;
            }
            const size_t grid = (size_t) a.w.n_out;
            switch (tc) {
                case 1: launch_dec_q8_0_sg16<1>(q, a, grid, lds); break;
                case 2: launch_dec_q8_0_sg16<2>(q, a, grid, lds); break;
                case 4: launch_dec_q8_0_sg16<4>(q, a, grid, lds); break;
                default: launch_dec_q8_0_sg16<8>(q, a, grid, lds); break;
            }
            return;
        }
        if (a.w.n_out >= 1024 && q8_0_four_rows::fits(a)) {
            q8_0_four_rows::launch(q, a);
            return;
        }
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ8R_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q8_0_row_sg16<8, TC>(q, a, grid);             \
        } else if (rpb == 4) {                                       \
            launch_dec_q8_0_row_sg16<4, TC>(q, a, grid);             \
        } else {                                                     \
            launch_dec_q8_0_row_sg16<2, TC>(q, a, grid);             \
        }
        switch (tc) {
            case 1: Q4S_DQ8R_SG16(1); break;
            case 2: Q4S_DQ8R_SG16(2); break;
            case 4: Q4S_DQ8R_SG16(4); break;
            default: Q4S_DQ8R_SG16(8); break;
        }
#    undef Q4S_DQ8R_SG16
        return;
#else
        const size_t grid = (size_t) a.w.n_out;
        switch (tc) {
            case 1: launch_dec_q8_0<8, 1>(q, a, grid, lds); break;
            case 2: launch_dec_q8_0<8, 2>(q, a, grid, lds); break;
            case 4: launch_dec_q8_0<8, 4>(q, a, grid, lds); break;
            default: launch_dec_q8_0<8, 8>(q, a, grid, lds); break;
        }
#endif
    } else {
        throw q4::error("q4s_dec_mm: unsupported type");
    }
}

bool q4s_dec_mm_multi_supported(const q4a_mm * a, int n) {
#if Q4_SYCL_SG == 16
    if (a == nullptr || n < 2 || n > 3) {
        return false;
    }
    const uint32_t ty = a[0].w.type;
    if (ty == q4::T_BF16 || ty == q4::T_Q6_K || ty == q4::T_Q8_0 || ty == q4::T_MXFP4 || ty == q4::T_NVFP4 ||
        ty == q4::T_Q4_0 || ty == q4::T_IQ2_XXS || ty == q4::T_IQ2_S || ty == q4::T_IQ3_XXS) {
        for (int i = 0; i < n; ++i) {
            if (!q4s_dec_mm_supported(a[i]) || a[i].w.type != ty || a[i].T != a[0].T || a[i].w.n_in != a[0].w.n_in ||
                a[i].x != a[0].x || a[i].ldx != a[0].ldx) {
                return false;
            }
        }
        return true;
    }
#endif
    return q4g_dec_mm_multi_supported(a, n) && a[0].w.type != q4::T_Q8_0;
}

void q4s_dec_mm_multi(sycl::queue & q, const q4a_mm * a, int n, int n_cu) {
    q4a_mm b[3]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv");
        b[i]     = a[i];
        tot_out += a[i].w.n_out;
    }
    const uint32_t ty      = a[0].w.type;
    const int      tc      = q4_gemv_tc(a[0].T);
    const size_t   lds     = (size_t) (16 * tc) * sizeof(float);
    const int      min_f32 = n_cu > 80 ? std::max(2048, 16 * n_cu) : 2048;
    if (ty == q4::T_F32) {
        const int    g32  = tot_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#define Q4S_DM_F32(TC)                                                              if (g32 == 1) {                                                                     launch_dec_f32_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        } else {                                                                            launch_dec_f32_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        }
        switch (tc) {
            case 1: Q4S_DM_F32(1); break;
            case 2: Q4S_DM_F32(2); break;
            case 4: Q4S_DM_F32(4); break;
            default: Q4S_DM_F32(8); break;
        }
#undef Q4S_DM_F32
    } else if (ty == q4::T_BF16) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_BF16_SG16(TC)                                                    \
        if (rpb == 8) {                                                             \
            launch_dec_bf16_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else if (rpb == 4) {                                                      \
            launch_dec_bf16_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else {                                                                    \
            launch_dec_bf16_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        }
        switch (tc) {
            case 1: Q4S_DM_BF16_SG16(1); break;
            case 2: Q4S_DM_BF16_SG16(2); break;
            case 4: Q4S_DM_BF16_SG16(4); break;
            default: Q4S_DM_BF16_SG16(8); break;
        }
#    undef Q4S_DM_BF16_SG16
#else
        const int    g32  = tot_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_BF16(TC)                                                         \
        if (g32 == 1) {                                                             \
            launch_dec_bf16_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);   \
        } else {                                                                    \
            launch_dec_bf16_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);   \
        }
        switch (tc) {
            case 1: Q4S_DM_BF16(1); break;
            case 2: Q4S_DM_BF16(2); break;
            case 4: Q4S_DM_BF16(4); break;
            default: Q4S_DM_BF16(8); break;
        }
#    undef Q4S_DM_BF16
#endif
    } else if (ty == q4::T_Q4_K) {
#if Q4_SYCL_SG == 16
        if (tot_out >= 1024 && std::all_of(b, b + n, q4k_four_rows::fits)) {
            const bool use4 = tot_out >= 4096 && std::all_of(b, b + n, [](const q4a_mm & m) { return !(m.w.n_out % 4); });
            if (use4) {
                const int    s0   = (b[0].w.n_out + 15) / 16;
                const int    s1   = (b[1].w.n_out + 15) / 16;
                const int    s2   = n == 3 ? (b[2].w.n_out + 15) / 16 : 0;
                q4k_four_rows::launch_multi_r<4>(q, b[0], b[1], b[2], s0, s1, (size_t) (s0 + s1 + s2));
            } else {
                const int    s0   = (b[0].w.n_out + 7) / 8;
                const int    s1   = (b[1].w.n_out + 7) / 8;
                const int    s2   = n == 3 ? (b[2].w.n_out + 7) / 8 : 0;
                q4k_four_rows::launch_multi_r<2>(q, b[0], b[1], b[2], s0, s1, (size_t) (s0 + s1 + s2));
            }
            return;
        }
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q4K_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_q4k_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else if (rpb == 4) {                                                      \
            launch_dec_q4k_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else {                                                                    \
            launch_dec_q4k_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        }
        switch (tc) {
            case 1: Q4S_DM_Q4K_SG16(1); break;
            case 2: Q4S_DM_Q4K_SG16(2); break;
            case 4: Q4S_DM_Q4K_SG16(4); break;
            default: Q4S_DM_Q4K_SG16(8); break;
        }
#    undef Q4S_DM_Q4K_SG16
#else
        const int    nb     = a[0].w.n_in / 256;
        const int    min_qk = n_cu > 80 ? std::max(4096, 16 * n_cu) : 4096;
        const int    g32    = tot_out >= min_qk ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb    = 8 / g32;
        const int    s0     = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1     = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2     = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid   = (size_t) (s0 + s1 + s2);
        const size_t qlds   = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#    define Q4S_DM_Q4K(TC)                                                              \
        if (g32 == 1) {                                                                 \
            launch_dec_q4k_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       \
        } else if (g32 == 2) {                                                          \
            launch_dec_q4k_multi<2, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       \
        } else {                                                                        \
            launch_dec_q4k_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       \
        }
        switch (tc) {
            case 1: Q4S_DM_Q4K(1); break;
            case 2: Q4S_DM_Q4K(2); break;
            case 4: Q4S_DM_Q4K(4); break;
            default: Q4S_DM_Q4K(8); break;
        }
#    undef Q4S_DM_Q4K
#endif
    } else if (ty == q4::T_Q5_K) {
#if Q4_SYCL_SG == 16
        if (tot_out >= 1024 && std::all_of(b, b + n, q5k_four_rows::fits)) {
            const bool use4 = tot_out >= 4096 && std::all_of(b, b + n, [](const q4a_mm & m) { return !(m.w.n_out % 4); });
            if (use4) {
                const int s0 = (b[0].w.n_out + 15) / 16;
                const int s1 = (b[1].w.n_out + 15) / 16;
                const int s2 = n == 3 ? (b[2].w.n_out + 15) / 16 : 0;
                q5k_four_rows::launch_multi_r<4>(q, b[0], b[1], b[2], s0, s1, (size_t) (s0 + s1 + s2));
            } else {
                const int s0 = (b[0].w.n_out + 7) / 8;
                const int s1 = (b[1].w.n_out + 7) / 8;
                const int s2 = n == 3 ? (b[2].w.n_out + 7) / 8 : 0;
                q5k_four_rows::launch_multi_r<2>(q, b[0], b[1], b[2], s0, s1, (size_t) (s0 + s1 + s2));
            }
            return;
        }
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q5K_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_q5k_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else if (rpb == 4) {                                                      \
            launch_dec_q5k_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else {                                                                    \
            launch_dec_q5k_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        }
        switch (tc) {
            case 1: Q4S_DM_Q5K_SG16(1); break;
            case 2: Q4S_DM_Q5K_SG16(2); break;
            case 4: Q4S_DM_Q5K_SG16(4); break;
            default: Q4S_DM_Q5K_SG16(8); break;
        }
#    undef Q4S_DM_Q5K_SG16
#else
        const int    nb     = a[0].w.n_in / 256;
        const int    min_qk = n_cu > 80 ? std::max(4096, 16 * n_cu) : 4096;
        const int    g32    = tot_out >= min_qk ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q5K(TC)                                                              \
        if (g32 == 1) {                                                                 \
            launch_dec_q5k_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        \
        } else if (g32 == 2) {                                                          \
            launch_dec_q5k_multi<2, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        \
        } else {                                                                        \
            launch_dec_q5k_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        \
        }
        switch (tc) {
            case 1: Q4S_DM_Q5K(1); break;
            case 2: Q4S_DM_Q5K(2); break;
            case 4: Q4S_DM_Q5K(4); break;
            default: Q4S_DM_Q5K(8); break;
        }
#    undef Q4S_DM_Q5K
#endif
    } else if (ty == q4::T_Q6_K) {
#if Q4_SYCL_SG == 16
        if (q6_four_rows::enabled() && std::all_of(b, b + n, q6_four_rows::fits)) {
            const bool use4 = tot_out >= 4096 && std::all_of(b, b + n, [](const q4a_mm & m) { return !(m.w.n_out % 4); });
            if (use4) {
                const int s0 = (b[0].w.n_out + 15) / 16;
                const int s1 = (b[1].w.n_out + 15) / 16;
                const int s2 = n == 3 ? (b[2].w.n_out + 15) / 16 : 0;
                q6_four_rows::launch_multi_r<4>(q, b[0], b[1], b[2], s0, s1, (size_t) (s0 + s1 + s2));
            } else {
                const int s0 = (b[0].w.n_out + 7) / 8;
                const int s1 = (b[1].w.n_out + 7) / 8;
                const int s2 = n == 3 ? (b[2].w.n_out + 7) / 8 : 0;
                q6_four_rows::launch_multi_r<2>(q, b[0], b[1], b[2], s0, s1, (size_t) (s0 + s1 + s2));
            }
            return;
        }
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q6K_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_q6k_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else if (rpb == 4) {                                                      \
            launch_dec_q6k_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else {                                                                    \
            launch_dec_q6k_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        }
        switch (tc) {
            case 1: Q4S_DM_Q6K_SG16(1); break;
            case 2: Q4S_DM_Q6K_SG16(2); break;
            case 4: Q4S_DM_Q6K_SG16(4); break;
            default: Q4S_DM_Q6K_SG16(8); break;
        }
#    undef Q4S_DM_Q6K_SG16
#else
        throw q4::error("q4s_dec_mm_multi: Q6_K requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_Q8_0) {
#if Q4_SYCL_SG == 16
        if (tot_out >= 1024 && std::all_of(b, b + n, q8_0_four_rows::fits)) {
            const bool use4 = tot_out >= 4096 && std::all_of(b, b + n, [](const q4a_mm & m) { return !(m.w.n_out % 4); });
            if (use4) {
                const int s0 = (b[0].w.n_out + 15) / 16;
                const int s1 = (b[1].w.n_out + 15) / 16;
                const int s2 = n == 3 ? (b[2].w.n_out + 15) / 16 : 0;
                q8_0_four_rows::launch_multi_r<4>(q, b[0], b[1], b[2], s0, s1, (size_t) (s0 + s1 + s2));
            } else {
                const int s0 = (b[0].w.n_out + 7) / 8;
                const int s1 = (b[1].w.n_out + 7) / 8;
                const int s2 = n == 3 ? (b[2].w.n_out + 7) / 8 : 0;
                q8_0_four_rows::launch_multi_r<2>(q, b[0], b[1], b[2], s0, s1, (size_t) (s0 + s1 + s2));
            }
            return;
        }
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q8_SG16(TC)                                                      \
        if (rpb == 8) {                                                             \
            launch_dec_q8_0_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else if (rpb == 4) {                                                      \
            launch_dec_q8_0_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else {                                                                    \
            launch_dec_q8_0_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        }
        switch (tc) {
            case 1: Q4S_DM_Q8_SG16(1); break;
            case 2: Q4S_DM_Q8_SG16(2); break;
            case 4: Q4S_DM_Q8_SG16(4); break;
            default: Q4S_DM_Q8_SG16(8); break;
        }
#    undef Q4S_DM_Q8_SG16
#else
        throw q4::error("q4s_dec_mm_multi: Q8_0 requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_MXFP4) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_MXFP4_SG16(TC)                                                   \
        if (rpb == 8) {                                                             \
            launch_dec_mxfp4_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else if (rpb == 4) {                                                      \
            launch_dec_mxfp4_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else {                                                                    \
            launch_dec_mxfp4_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        }
        switch (tc) {
            case 1: Q4S_DM_MXFP4_SG16(1); break;
            case 2: Q4S_DM_MXFP4_SG16(2); break;
            case 4: Q4S_DM_MXFP4_SG16(4); break;
            default: Q4S_DM_MXFP4_SG16(8); break;
        }
#    undef Q4S_DM_MXFP4_SG16
#else
        throw q4::error("q4s_dec_mm_multi: MXFP4 requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_Q4_0) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q40_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_q4_0_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else if (rpb == 4) {                                                      \
            launch_dec_q4_0_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else {                                                                    \
            launch_dec_q4_0_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        }
        switch (tc) {
            case 1: Q4S_DM_Q40_SG16(1); break;
            case 2: Q4S_DM_Q40_SG16(2); break;
            case 4: Q4S_DM_Q40_SG16(4); break;
            default: Q4S_DM_Q40_SG16(8); break;
        }
#    undef Q4S_DM_Q40_SG16
#else
        throw q4::error("q4s_dec_mm_multi: Q4_0 requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_NVFP4) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_NVFP4_SG16(TC)                                                   \
        if (rpb == 8) {                                                             \
            launch_dec_nvfp4_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else if (rpb == 4) {                                                      \
            launch_dec_nvfp4_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else {                                                                    \
            launch_dec_nvfp4_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        }
        switch (tc) {
            case 1: Q4S_DM_NVFP4_SG16(1); break;
            case 2: Q4S_DM_NVFP4_SG16(2); break;
            case 4: Q4S_DM_NVFP4_SG16(4); break;
            default: Q4S_DM_NVFP4_SG16(8); break;
        }
#    undef Q4S_DM_NVFP4_SG16
#else
        throw q4::error("q4s_dec_mm_multi: NVFP4 requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_IQ2_S) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_IQ2S_SG16(TC)                                                    \
        if (rpb == 8) {                                                             \
            launch_dec_iq2_s_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else if (rpb == 4) {                                                      \
            launch_dec_iq2_s_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else {                                                                    \
            launch_dec_iq2_s_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        }
        switch (tc) {
            case 1: Q4S_DM_IQ2S_SG16(1); break;
            case 2: Q4S_DM_IQ2S_SG16(2); break;
            case 4: Q4S_DM_IQ2S_SG16(4); break;
            default: Q4S_DM_IQ2S_SG16(8); break;
        }
#    undef Q4S_DM_IQ2S_SG16
#else
        throw q4::error("q4s_dec_mm_multi: IQ2_S requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_IQ3_XXS) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_IQ3_SG16(TC)                                                      \
        if (rpb == 8) {                                                              \
            launch_dec_iq3_xxs_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid); \
        } else if (rpb == 4) {                                                       \
            launch_dec_iq3_xxs_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid); \
        } else {                                                                     \
            launch_dec_iq3_xxs_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid); \
        }
        switch (tc) {
            case 1: Q4S_DM_IQ3_SG16(1); break;
            case 2: Q4S_DM_IQ3_SG16(2); break;
            case 4: Q4S_DM_IQ3_SG16(4); break;
            default: Q4S_DM_IQ3_SG16(8); break;
        }
#    undef Q4S_DM_IQ3_SG16
#else
        throw q4::error("q4s_dec_mm_multi: IQ3_XXS requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_IQ2_XXS) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_IQ2_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_iq2_xxs_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);\
        } else if (rpb == 4) {                                                      \
            launch_dec_iq2_xxs_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);\
        } else {                                                                    \
            launch_dec_iq2_xxs_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);\
        }
        switch (tc) {
            case 1: Q4S_DM_IQ2_SG16(1); break;
            case 2: Q4S_DM_IQ2_SG16(2); break;
            case 4: Q4S_DM_IQ2_SG16(4); break;
            default: Q4S_DM_IQ2_SG16(8); break;
        }
#    undef Q4S_DM_IQ2_SG16
#else
        throw q4::error("q4s_dec_mm_multi: IQ2_XXS requires Q4_SYCL_SG == 16");
#endif
    } else {
        throw q4::error("q4s_dec_mm_multi: unsupported type");
    }
}

bool q4s_shexp_gu_swiglu_supported(const q4a_mm & gate, const q4a_mm & up, const float * y) {
#if Q4_SYCL_SG == 16
    if (y != nullptr && gate.T >= 1 && gate.T <= 8 && up.T == gate.T &&
        gate.w.type == q4::T_Q8_0 && up.w.type == q4::T_Q8_0 &&
        gate.w.n_in == up.w.n_in && gate.w.n_out == up.w.n_out && gate.w.n_out > 0 &&
        gate.x != nullptr && gate.x == up.x && gate.ldx == up.ldx &&
        gate.cols == nullptr && up.cols == nullptr &&
        (gate.w.n_in % 32) == 0 && (gate.w.n_in / 32) >= 16) {
        return true;
    }
#endif
    return q4g_shexp_gu_swiglu_supported(gate, up, y);
}

void q4s_shexp_gu_swiglu(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, int n_cu) {
    q4a_check_mm(gate, "gemv");
    q4a_check_mm(up, "gemv");
    const int tc = q4_gemv_tc(gate.T);
#if Q4_SYCL_SG == 16
    if (gate.w.type == q4::T_Q8_0) {
        if (tc == 1 && gate.w.n_out <= 1024 && gate.w.data != nullptr && up.w.data != nullptr &&
            !gate.w.experts && !up.w.experts && !gate.w.expert_stride && !up.w.expert_stride &&
            !(uintptr_t(gate.w.data) & 3u) && !(uintptr_t(up.w.data) & 3u) &&
            gate.w.n_in >= 256 && !(gate.w.n_in % 128) &&
            gate.w.row_bytes == size_t(gate.w.n_in / 32) * 34u && up.w.row_bytes == gate.w.row_bytes &&
            q4s_slm_fits(q, 8u * sizeof(float))) {
            launch_shexp_q8_0_sk2(q, gate, up, y);
            return;
        }
        const int    rpb  = (tc == 1 && gate.w.n_out <= 1024 && n_cu <= 80) ? 4 : q4s_sg16_rpb(gate.w.n_out, n_cu);
        const size_t grid = (size_t) ((gate.w.n_out + rpb - 1) / rpb);
#    define Q4S_SHEXP_Q8_SG16(TC)                                     \
        if (rpb == 8) {                                               \
            launch_shexp_q8_0_sg16<8, TC>(q, gate, up, y, grid);      \
        } else if (rpb == 4) {                                        \
            launch_shexp_q8_0_sg16<4, TC>(q, gate, up, y, grid);      \
        } else {                                                      \
            launch_shexp_q8_0_sg16<2, TC>(q, gate, up, y, grid);      \
        }
        switch (tc) {
            case 1: Q4S_SHEXP_Q8_SG16(1); break;
            case 2: Q4S_SHEXP_Q8_SG16(2); break;
            case 4: Q4S_SHEXP_Q8_SG16(4); break;
            default: Q4S_SHEXP_Q8_SG16(8); break;
        }
#    undef Q4S_SHEXP_Q8_SG16
        return;
    }
    if (tc == 1 && gate.w.n_out <= 1024 && gate.w.data != nullptr && up.w.data != nullptr &&
        !gate.w.experts && !up.w.experts && !gate.w.expert_stride && !up.w.expert_stride &&
        !(uintptr_t(gate.w.data) & 15u) && !(uintptr_t(up.w.data) & 15u) &&
        gate.w.n_in >= 512 && !(gate.w.n_in % 256) &&
        gate.w.row_bytes == size_t(gate.w.n_in / 256) * 176u && up.w.row_bytes == gate.w.row_bytes &&
        q4s_slm_fits(q, 8u * sizeof(float))) {
        launch_shexp_q5k_sk2(q, gate, up, y);
        return;
    }
    const int    rpb  = (tc == 1 && gate.w.n_out <= 1024 && n_cu <= 80) ? 4 : q4s_sg16_rpb(gate.w.n_out, n_cu);
    const size_t grid = (size_t) ((gate.w.n_out + rpb - 1) / rpb);
#    define Q4S_SHEXP_SG16(TC)                                        \
        if (rpb == 8) {                                               \
            launch_shexp_q5k_sg16<8, TC>(q, gate, up, y, grid);       \
        } else if (rpb == 4) {                                        \
            launch_shexp_q5k_sg16<4, TC>(q, gate, up, y, grid);       \
        } else {                                                      \
            launch_shexp_q5k_sg16<2, TC>(q, gate, up, y, grid);       \
        }
    switch (tc) {
        case 1: Q4S_SHEXP_SG16(1); break;
        case 2: Q4S_SHEXP_SG16(2); break;
        case 4: Q4S_SHEXP_SG16(4); break;
        default: Q4S_SHEXP_SG16(8); break;
    }
#    undef Q4S_SHEXP_SG16
#else
    (void) n_cu;
    const int    rpb  = 2;
    const size_t grid = (size_t) ((gate.w.n_out + rpb - 1) / rpb);
    const size_t lds  = (size_t) (32 * tc) * sizeof(float);
    switch (tc) {
        case 1: launch_shexp_q5k<4, 1>(q, gate, up, y, grid, lds); break;
        case 2: launch_shexp_q5k<4, 2>(q, gate, up, y, grid, lds); break;
        case 4: launch_shexp_q5k<4, 4>(q, gate, up, y, grid, lds); break;
        default: launch_shexp_q5k<4, 8>(q, gate, up, y, grid, lds); break;
    }
#endif
}

void q4s_dec_mm_check(sycl::queue & q) {
#define Q4S_DEC_CHK_TC(K, G, NAME)                                          \
    q4s_check_kernel<K<G, 1>>(q, q4k_dec_nt, NAME "<" #G ", 1>");           \
    q4s_check_kernel<K<G, 2>>(q, q4k_dec_nt, NAME "<" #G ", 2>");           \
    q4s_check_kernel<K<G, 4>>(q, q4k_dec_nt, NAME "<" #G ", 4>");           \
    q4s_check_kernel<K<G, 8>>(q, q4k_dec_nt, NAME "<" #G ", 8>");
    Q4S_DEC_CHK_TC(q4s_k_dec_f32, 1, "q4k_dec_f32")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32, 4, "q4k_dec_f32")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32_multi, 1, "q4k_dec_f32_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32_multi, 4, "q4k_dec_f32_multi")
#if Q4_SYCL_SG == 16
#    define Q4S_DEC_CHK_SG16_RPB(K, RPB, NAME)                                     \
        q4s_check_kernel<K<RPB, 1>>(q, (RPB) * 16, NAME "<" #RPB ", 1>");          \
        q4s_check_kernel<K<RPB, 2>>(q, (RPB) * 16, NAME "<" #RPB ", 2>");          \
        q4s_check_kernel<K<RPB, 4>>(q, (RPB) * 16, NAME "<" #RPB ", 4>");          \
        q4s_check_kernel<K<RPB, 8>>(q, (RPB) * 16, NAME "<" #RPB ", 8>");
#    define Q4S_DEC_CHK_SG16_ALL(K, NAME)                                          \
        Q4S_DEC_CHK_SG16_RPB(K, 8, NAME)                                           \
        Q4S_DEC_CHK_SG16_RPB(K, 4, NAME)                                           \
        Q4S_DEC_CHK_SG16_RPB(K, 2, NAME)
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_bf16_sg16, "q4s_dec_bf16_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_bf16_multi_sg16, "q4s_dec_bf16_multi_sg16")
    q4s_check_kernel<q4s_k_dec_q4k_four_rows<4>>(q, 64, "q4s_dec_q4k_four_rows<4>");
    q4s_check_kernel<q4s_k_dec_q4k_four_rows<2>>(q, 64, "q4s_dec_q4k_four_rows<2>");
    q4s_check_kernel<q4s_k_dec_q4k_four_rows_multi<4>>(q, 64, "q4s_dec_q4k_four_rows_multi<4>");
    q4s_check_kernel<q4s_k_dec_q4k_four_rows_multi<2>>(q, 64, "q4s_dec_q4k_four_rows_multi<2>");
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4k_sg16, "q4s_dec_q4k_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4k_multi_sg16, "q4s_dec_q4k_multi_sg16")
    q4s_check_kernel<q4s_k_dec_q5k_four_rows<4>>(q, 64, "q4s_dec_q5k_four_rows<4>");
    q4s_check_kernel<q4s_k_dec_q5k_four_rows<2>>(q, 64, "q4s_dec_q5k_four_rows<2>");
    q4s_check_kernel<q4s_k_dec_q5k_four_rows_multi<4>>(q, 64, "q4s_dec_q5k_four_rows_multi<4>");
    q4s_check_kernel<q4s_k_dec_q5k_four_rows_multi<2>>(q, 64, "q4s_dec_q5k_four_rows_multi<2>");
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q5k_sg16, "q4s_dec_q5k_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q5k_multi_sg16, "q4s_dec_q5k_multi_sg16")
    q4s_check_kernel<q4s_k_dec_q6k_four_rows<4>>(q, 64, "q4s_dec_q6k_four_rows<4>");
    q4s_check_kernel<q4s_k_dec_q6k_four_rows<2>>(q, 64, "q4s_dec_q6k_four_rows<2>");
    q4s_check_kernel<q4s_k_dec_q6k_four_rows_multi<4>>(q, 64, "q4s_dec_q6k_four_rows_multi<4>");
    q4s_check_kernel<q4s_k_dec_q6k_four_rows_multi<2>>(q, 64, "q4s_dec_q6k_four_rows_multi<2>");
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q6k_sg16, "q4s_dec_q6k_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q6k_multi_sg16, "q4s_dec_q6k_multi_sg16")
    q4s_check_kernel<q4s_k_dec_q8_0_four_rows<4>>(q, 64, "q4s_dec_q8_0_four_rows<4>");
    q4s_check_kernel<q4s_k_dec_q8_0_four_rows<2>>(q, 64, "q4s_dec_q8_0_four_rows<2>");
    q4s_check_kernel<q4s_k_dec_q8_0_four_rows_multi<4>>(q, 64, "q4s_dec_q8_0_four_rows_multi<4>");
    q4s_check_kernel<q4s_k_dec_q8_0_four_rows_multi<2>>(q, 64, "q4s_dec_q8_0_four_rows_multi<2>");
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q8_0_row_sg16, "q4s_dec_q8_0_row_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q8_0_multi_sg16, "q4s_dec_q8_0_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_mxfp4_sg16, "q4s_dec_mxfp4_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_mxfp4_multi_sg16, "q4s_dec_mxfp4_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_nvfp4_sg16, "q4s_dec_nvfp4_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_nvfp4_multi_sg16, "q4s_dec_nvfp4_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4_0_sg16, "q4s_dec_q4_0_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4_0_multi_sg16, "q4s_dec_q4_0_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq2_xxs_sg16, "q4s_dec_iq2_xxs_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq2_xxs_multi_sg16, "q4s_dec_iq2_xxs_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq2_s_sg16, "q4s_dec_iq2_s_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq2_s_multi_sg16, "q4s_dec_iq2_s_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq3_xxs_sg16, "q4s_dec_iq3_xxs_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq3_xxs_multi_sg16, "q4s_dec_iq3_xxs_multi_sg16")
    q4s_check_kernel<q4s_k_shexp_gu_swiglu_q5k_sk2>(q, 64, "q4s_shexp_gu_swiglu_q5k_sk2");
    q4s_check_kernel<q4s_k_shexp_gu_swiglu_q8_0_sk2>(q, 64, "q4s_shexp_gu_swiglu_q8_0_sk2");
    Q4S_DEC_CHK_SG16_ALL(q4s_k_shexp_gu_swiglu_q5k_sg16, "q4s_shexp_gu_swiglu_q5k_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_shexp_gu_swiglu_q8_0_sg16, "q4s_shexp_gu_swiglu_q8_0_sg16")
    q4s_check_kernel<q4s_k_dec_q8_0_sg16_t1_fast>(q, 64, "q4s_dec_q8_0_sg16_t1_fast");
    q4s_check_kernel<q4s_k_dec_f32_t1_fast>(q, q4k_dec_nt, "q4s_dec_f32_t1_fast");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<1>>(q, 64, "q4s_dec_q8_0_sg16<1>");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<2>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<2>");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<4>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<4>");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<8>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<8>");
#    undef Q4S_DEC_CHK_SG16_ALL
#    undef Q4S_DEC_CHK_SG16_RPB
#else
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 1, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 4, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 1, "q4k_dec_bf16_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 4, "q4k_dec_bf16_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 1, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 2, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 4, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 1, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 2, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 4, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 1, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 2, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 4, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 1, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 2, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 4, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_shexp_gu_swiglu_q5k, 4, "q4k_shexp_gu_swiglu_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q8_0, 8, "q4k_dec_q8_0")
#endif
#undef Q4S_DEC_CHK_TC
}
