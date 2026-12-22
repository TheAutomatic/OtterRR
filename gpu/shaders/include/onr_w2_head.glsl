// SPDX-License-Identifier: MIT
// Isolated single-head body for W2 (onr_block_w2.glsl), supporting per-head static attention (W2_HD_FA2=0/1).
#ifndef W2_HD_FA2
#define W2_HD_FA2 0
#endif
        uint wq = hd * 32u * ENC_C;
#if FP8QV
#if W2_HD_FA2 && defined(LT_PV8)
        // Per-head static attention: skip in_a (Q projection) and W2Q LDS completely; compute V_h^T only.
        {
            uint64_t wb8 = uint64_t(pc.in_b) + uint64_t(QV8_OFF);
            QC8 fv00 = QC8(0.0), fv01 = QC8(0.0), fv10 = QC8(0.0), fv11 = QC8(0.0);
#define V_K8(n, ya, yb) { QA8 xa_, xb_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xa_[i_] = (ya)[i_]; xb_[i_] = (yb)[i_]; } \
            QB8 b0_, b1_; coopMatLoad(b0_, E4View(wb8).v, wq + (n) * 16u, ENC_C, COL); coopMatLoad(b1_, E4View(wb8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, COL); \
            MMA(fv00, xa_, b0_) MMA(fv01, xa_, b1_) MMA(fv10, xb_, b0_) MMA(fv11, xb_, b1_) }
#define V_K8N(n) V_K8(uint(n), y0##n, y1##n)
            W2T(V_K8N)
#undef V_K8
#undef V_K8N
            if (hd > 0u) WG_SYNC();
            lds2[(W2V >> 2) + (2u * w) * 64u + ln] = pv8_pack(fv00);
            lds2[(W2V >> 2) + (2u * w) * 64u + 32u + ln] = pv8_pack(fv01);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + ln] = pv8_pack(fv10);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + 32u + ln] = pv8_pack(fv11);
        }
#elif defined(LT_W2_Q16) && defined(LT_W2_QK8) && defined(LT_PV8)
        // Low-Rank Q16 (32 -> 16 key dims): compute only q00 / q10 (first 16 rows of in_a per head), halve W2Q LDS.
        QB8 q00, q10;
        {
            uint64_t wa8 = uint64_t(pc.in_a) + uint64_t(QV8_OFF), wb8 = uint64_t(pc.in_b) + uint64_t(QV8_OFF);
            QC8 fq00 = QC8(0.0), fq10 = QC8(0.0);
            QC8 fv00 = QC8(0.0), fv01 = QC8(0.0), fv10 = QC8(0.0), fv11 = QC8(0.0);
#define QV16_K8(n, ya, yb) { QA8 a0_; \
            coopMatLoad(a0_, E4View(wa8).v, wq + (n) * 16u, ENC_C, ROW); \
            MMA(fq00, a0_, ya) MMA(fq10, a0_, yb) \
            QA8 xa_, xb_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xa_[i_] = (ya)[i_]; xb_[i_] = (yb)[i_]; } \
            QB8 b0_, b1_; coopMatLoad(b0_, E4View(wb8).v, wq + (n) * 16u, ENC_C, COL); coopMatLoad(b1_, E4View(wb8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, COL); \
            MMA(fv00, xa_, b0_) MMA(fv01, xa_, b1_) MMA(fv10, xb_, b0_) MMA(fv11, xb_, b1_) }
#define QV16_K8N(n) QV16_K8(uint(n), y0##n, y1##n)
            W2T(QV16_K8N)
#undef QV16_K8
#undef QV16_K8N
            if (hd > 0u) WG_SYNC();
            QK8_PACK_Q(q00, fq00, (W2Q >> 2) + (2u * w) * 32u + ln)
            QK8_PACK_Q(q10, fq10, (W2Q >> 2) + (2u * w + 1u) * 32u + ln)
            lds2[(W2V >> 2) + (2u * w) * 64u + ln] = pv8_pack(fv00);
            lds2[(W2V >> 2) + (2u * w) * 64u + 32u + ln] = pv8_pack(fv01);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + ln] = pv8_pack(fv10);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + 32u + ln] = pv8_pack(fv11);
        }
#else
        // Q^T, V^T [dim tile][token tile] = in_a x^T, in_b x^T on e4m3 x e4m3 -> fp32, one rounding to fp16 (or direct e4m3 under LT_W2_QK8)
#if defined(LT_W2_QK8) && defined(LT_PV8)
        QB8 q00, q01, q10, q11;
#else
        ACC q00, q01, q10, q11;
#endif
#ifndef LT_PV8
        ACC v00, v01, v10, v11;
#endif
#if WOUT8_ON && defined(LT_W2_QK8) && defined(LT_PV8) && (NT > 4)
        // C=96 cross-head FP32 c0..c5 (96 VGPR): split independent Q and V loops (-32 VGPR peak, 0 extra WMMAs/loads/barriers, 0-ULP identical Q/V)
        {
            uint64_t wa8 = uint64_t(pc.in_a) + uint64_t(QV8_OFF);
            QC8 fq00 = QC8(0.0), fq01 = QC8(0.0), fq10 = QC8(0.0), fq11 = QC8(0.0);
#define Q_K8(n, ya, yb) { QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(wa8).v, wq + (n) * 16u, ENC_C, ROW); coopMatLoad(a1_, E4View(wa8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            MMA(fq00, a0_, ya) MMA(fq01, a1_, ya) MMA(fq10, a0_, yb) MMA(fq11, a1_, yb) }
#define Q_K8N(n) Q_K8(uint(n), y0##n, y1##n)
            W2T(Q_K8N)
            if (hd > 0u) WG_SYNC();
            QK8_PACK_Q(q00, fq00, (W2Q >> 2) + (2u * w) * 64u + ln)
            QK8_PACK_Q(q01, fq01, (W2Q >> 2) + (2u * w) * 64u + 32u + ln)
            QK8_PACK_Q(q10, fq10, (W2Q >> 2) + (2u * w + 1u) * 64u + ln)
            QK8_PACK_Q(q11, fq11, (W2Q >> 2) + (2u * w + 1u) * 64u + 32u + ln)
        }
        {
            uint64_t wb8 = uint64_t(pc.in_b) + uint64_t(QV8_OFF);
            QC8 fv00 = QC8(0.0), fv01 = QC8(0.0), fv10 = QC8(0.0), fv11 = QC8(0.0);
#define V_K8(n, ya, yb) { QA8 xa_, xb_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xa_[i_] = (ya)[i_]; xb_[i_] = (yb)[i_]; } \
            QB8 b0_, b1_; coopMatLoad(b0_, E4View(wb8).v, wq + (n) * 16u, ENC_C, COL); coopMatLoad(b1_, E4View(wb8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, COL); \
            MMA(fv00, xa_, b0_) MMA(fv01, xa_, b1_) MMA(fv10, xb_, b0_) MMA(fv11, xb_, b1_) }
#define V_K8N(n) V_K8(uint(n), y0##n, y1##n)
            W2T(V_K8N)
            lds2[(W2V >> 2) + (2u * w) * 64u + ln] = pv8_pack(fv00);
            lds2[(W2V >> 2) + (2u * w) * 64u + 32u + ln] = pv8_pack(fv01);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + ln] = pv8_pack(fv10);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + 32u + ln] = pv8_pack(fv11);
        }
#else
        {
            uint64_t wa8 = uint64_t(pc.in_a) + uint64_t(QV8_OFF), wb8 = uint64_t(pc.in_b) + uint64_t(QV8_OFF);
            QC8 fq00 = QC8(0.0), fq01 = QC8(0.0), fq10 = QC8(0.0), fq11 = QC8(0.0);
            QC8 fv00 = QC8(0.0), fv01 = QC8(0.0), fv10 = QC8(0.0), fv11 = QC8(0.0);
#ifdef LT_PV8
#define QV_K8(n, ya, yb) { QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(wa8).v, wq + (n) * 16u, ENC_C, ROW); coopMatLoad(a1_, E4View(wa8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            MMA(fq00, a0_, ya) MMA(fq01, a1_, ya) MMA(fq10, a0_, yb) MMA(fq11, a1_, yb) \
            QA8 xa_, xb_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xa_[i_] = (ya)[i_]; xb_[i_] = (yb)[i_]; } \
            QB8 b0_, b1_; coopMatLoad(b0_, E4View(wb8).v, wq + (n) * 16u, ENC_C, COL); coopMatLoad(b1_, E4View(wb8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, COL); \
            MMA(fv00, xa_, b0_) MMA(fv01, xa_, b1_) MMA(fv10, xb_, b0_) MMA(fv11, xb_, b1_) }
#else
#define QV_K8(n, ya, yb) { QA8 a0_, a1_, b0_, b1_; \
            coopMatLoad(a0_, E4View(wa8).v, wq + (n) * 16u, ENC_C, ROW); coopMatLoad(a1_, E4View(wa8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            coopMatLoad(b0_, E4View(wb8).v, wq + (n) * 16u, ENC_C, ROW); coopMatLoad(b1_, E4View(wb8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            MMA(fq00, a0_, ya) MMA(fq01, a1_, ya) MMA(fq10, a0_, yb) MMA(fq11, a1_, yb) \
            MMA(fv00, b0_, ya) MMA(fv01, b1_, ya) MMA(fv10, b0_, yb) MMA(fv11, b1_, yb) }
#endif
#define QV_K8N(n) QV_K8(uint(n), y0##n, y1##n)
            W2T(QV_K8N)
#if defined(LT_W2_QK8) && defined(LT_PV8)
            if (hd > 0u) WG_SYNC();
            QK8_PACK_Q(q00, fq00, (W2Q >> 2) + (2u * w) * 64u + ln)
            QK8_PACK_Q(q01, fq01, (W2Q >> 2) + (2u * w) * 64u + 32u + ln)
            QK8_PACK_Q(q10, fq10, (W2Q >> 2) + (2u * w + 1u) * 64u + ln)
            QK8_PACK_Q(q11, fq11, (W2Q >> 2) + (2u * w + 1u) * 64u + 32u + ln)
            lds2[(W2V >> 2) + (2u * w) * 64u + ln] = pv8_pack(fv00);
            lds2[(W2V >> 2) + (2u * w) * 64u + 32u + ln] = pv8_pack(fv01);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + ln] = pv8_pack(fv10);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + 32u + ln] = pv8_pack(fv11);
#elif defined(LT_PV8)
            q00 = MH(fq00), q01 = MH(fq01), q10 = MH(fq10), q11 = MH(fq11);
            if (hd > 0u) WG_SYNC();
            lds2[(W2V >> 2) + (2u * w) * 64u + ln] = pv8_pack(fv00);
            lds2[(W2V >> 2) + (2u * w) * 64u + 32u + ln] = pv8_pack(fv01);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + ln] = pv8_pack(fv10);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + 32u + ln] = pv8_pack(fv11);
#else
            q00 = MH(fq00), q01 = MH(fq01), q10 = MH(fq10), q11 = MH(fq11);
            v00 = MH(fv00), v01 = MH(fv01), v10 = MH(fv10), v11 = MH(fv11);
#endif
        }
#endif
#endif
#define VLAY ROW
#else
#define VLAY COL
#if W2_HD_FA2 && ONR_GFX11
        // Only V is needed. Preserve the dynamic head's shared-memory layout.
        ACC v00 = ACC(0.0), v01 = ACC(0.0), v10 = ACC(0.0), v11 = ACC(0.0);
#define QV_KN(n) { MA a_; MB lo_, hi_; \
            WLD(lo_, pc.in_b.v, wq + uint(n) * 16u, ENC_C, COL); \
            WLD(hi_, pc.in_b.v, wq + 16u * ENC_C + uint(n) * 16u, ENC_C, COL); \
            XPA(a_, x0##n) MMA(v00, a_, lo_) MMA(v01, a_, hi_) \
            XPA(a_, x1##n) MMA(v10, a_, lo_) MMA(v11, a_, hi_) }
        W2T(QV_KN)
#else
        // Q^T [dim tile][token tile] = in_a x^T, V [token tile][dim tile] = x in_b^T; K = channel tiles in order
        ACC q00 = ACC(0.0), q01 = ACC(0.0), q10 = ACC(0.0), q11 = ACC(0.0);
        ACC v00 = ACC(0.0), v01 = ACC(0.0), v10 = ACC(0.0), v11 = ACC(0.0);
#define QV_TOK(xt, qa, qb, va, vb) { MB b_; XPB(b_, xt) MMA(qa, wa0, b_) MMA(qb, wa1, b_) \
            MA a_; XPA(a_, xt) MMA(va, a_, wb0) MMA(vb, a_, wb1) }
#define QV_K(n, xa, xb) { MA wa0, wa1; MB wb0, wb1; \
            WLD(wa0, pc.in_a.v, wq + (n) * 16u, ENC_C, ROW); WLD(wa1, pc.in_a.v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            WLD(wb0, pc.in_b.v, wq + (n) * 16u, ENC_C, COL); WLD(wb1, pc.in_b.v, wq + 16u * ENC_C + (n) * 16u, ENC_C, COL); \
            QV_TOK(xa, q00, q01, v00, v01) QV_TOK(xb, q10, q11, v10, v11) }
#define QV_KN(n) QV_K(uint(n), x0##n, x1##n)
        W2T(QV_KN)
#endif
#endif
        // the other subgroup has read the keys of the previous head before they are overwritten
#if !(FP8QV && defined(LT_PV8))
        if (hd > 0u) WG_SYNC();
#endif
        // Q rows: Q^T stored column-major; V^T rows: V stored column-major (FP8QV: V^T row-major)
#if !(ONR_GFX11 && W2_HD_FA2) && !(FP8QV && defined(LT_PV8) && (defined(LT_W2_QK8) || W2_HD_FA2))
        coopMatStore(q00, lds, W2Q + ra * QST, QST, COL); coopMatStore(q01, lds, W2Q + ra * QST + 16u, QST, COL);
        coopMatStore(q10, lds, W2Q + rb * QST, QST, COL); coopMatStore(q11, lds, W2Q + rb * QST + 16u, QST, COL);
#endif
#if !(FP8QV && defined(LT_PV8))
        coopMatStore(v00, lds, W2V + ra, VST, VLAY); coopMatStore(v01, lds, W2V + 16u * VST + ra, VST, VLAY);
        coopMatStore(v10, lds, W2V + rb, VST, VLAY); coopMatStore(v11, lds, W2V + 16u * VST + rb, VST, VLAY);
#endif
#if WOUT8_ON
        uint64_t wout8_hd_ = uint64_t(pc.wout) + uint64_t(5u * ENC_C * ENC_X) + uint64_t(hd) * uint64_t(32u * ENC_C);
#define WOUT8_LD(f_, n, hl) coopMatLoad(f_, E4View(wout8_hd_).v, uint(n) * 512u + uint(hl) * 256u, 16u, ROW);
#endif
#if !W2_DEFER
#if WOUT8_ON
        QA8 wo00, wo01, wo10, wo11, wo20, wo21, wo30, wo31;
        WOUT8_LD(wo00, 0, 0) WOUT8_LD(wo01, 0, 1)
        WOUT8_LD(wo10, 1, 0) WOUT8_LD(wo11, 1, 1)
        WOUT8_LD(wo20, 2, 0) WOUT8_LD(wo21, 2, 1)
        WOUT8_LD(wo30, 3, 0) WOUT8_LD(wo31, 3, 1)
#else
        // out projection fragments of the head: [channel tile][dim tile], K = 32 hd + dims
        MA wo00, wo01, wo10, wo11, wo20, wo21, wo30, wo31;
        WLD(wo00, pc.wout.v, WT_OUT(hd * 32u), WS_OUT, ROW); WLD(wo01, pc.wout.v, WT_OUT(hd * 32u + 16u), WS_OUT, ROW);
        WLD(wo10, pc.wout.v, WT_OUT(16u * ENC_X + hd * 32u), WS_OUT, ROW); WLD(wo11, pc.wout.v, WT_OUT(16u * ENC_X + hd * 32u + 16u), WS_OUT, ROW);
        WLD(wo20, pc.wout.v, WT_OUT(32u * ENC_X + hd * 32u), WS_OUT, ROW); WLD(wo21, pc.wout.v, WT_OUT(32u * ENC_X + hd * 32u + 16u), WS_OUT, ROW);
        WLD(wo30, pc.wout.v, WT_OUT(48u * ENC_X + hd * 32u), WS_OUT, ROW); WLD(wo31, pc.wout.v, WT_OUT(48u * ENC_X + hd * 32u + 16u), WS_OUT, ROW);
#endif
#endif
        WG_SYNC();
        // own token tile: S^T [64 keys][16] = Q_keys Q_own^T + bias^T, softmax in registers (the transposed body's
        // tree), O^T = V^T P^T into o0, o1
#if defined(LT_PV8) && FP8QV
#define W2_PV8_T(p, kt) { QB8 pb_; [[unroll]] for (int e_ = 0; e_ < 8; e_ += 2) { \
                fe4m3vec2 q_ = qe4_pair32(vec2(f16vec2((p)[e_], (p)[e_ + 1])) * r256_); \
                pb_[e_] = q_.x, pb_[e_ + 1] = q_.y; } \
            QA8 va_; PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + ln) o0_8 = coopMatMulAdd(va_, pb_, o0_8); \
            PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + 32u + ln) o1_8 = coopMatMulAdd(va_, pb_, o1_8); }
#if defined(LT_W2_SYM) && LT_W2_SYM == 2 && defined(LT_W2_QK8) && !ONR_GFX11
// Exact (0, 1, 2, 3) key order on BOTH w=0 and w=1 -> 100% 0-ULP bit-exact to 7d38831!
// Quantize p0..p3 into 2-dword uvec2 (exact qe4_pair32), branchlessly permute (2,3,1,0)->(0,1,2,3) on w=1
// via 8x 32-bit v_cndmask_b32, then accumulate with constant W2V offsets 0..3 (100% CSE'd across ATT_A/ATT_B).
#define W2_PV8_PACK(p) uvec2( \
            qe4_pack2(qe4_pair32(vec2(f16vec2((p)[0], (p)[1])) * r256_), qe4_pair32(vec2(f16vec2((p)[2], (p)[3])) * r256_)), \
            qe4_pack2(qe4_pair32(vec2(f16vec2((p)[4], (p)[5])) * r256_), qe4_pair32(vec2(f16vec2((p)[6], (p)[7])) * r256_)))
#define W2_PV8_UNPACK_M(u_, kt) { QB8 pb_; u8vec4 b0_ = unpack8((u_).x), b1_ = unpack8((u_).y); \
            pb_[0] = uintBitsToFloate4m3EXT(b0_.x), pb_[1] = uintBitsToFloate4m3EXT(b0_.y), \
            pb_[2] = uintBitsToFloate4m3EXT(b0_.z), pb_[3] = uintBitsToFloate4m3EXT(b0_.w), \
            pb_[4] = uintBitsToFloate4m3EXT(b1_.x), pb_[5] = uintBitsToFloate4m3EXT(b1_.y), \
            pb_[6] = uintBitsToFloate4m3EXT(b1_.z), pb_[7] = uintBitsToFloate4m3EXT(b1_.w); \
            QA8 va_; PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + ln) o0_8 = coopMatMulAdd(va_, pb_, o0_8); \
            PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + 32u + ln) o1_8 = coopMatMulAdd(va_, pb_, o1_8); }
#define W2_PV_ALL { \
            uvec2 u0_ = W2_PV8_PACK(p0), u1_ = W2_PV8_PACK(p1), u2_ = W2_PV8_PACK(p2), u3_ = W2_PV8_PACK(p3); \
            bool w0_ = (w == 0u); \
            uvec2 k0u_ = w0_ ? u0_ : u3_, k1u_ = w0_ ? u1_ : u2_, k2u_ = w0_ ? u2_ : u0_, k3u_ = w0_ ? u3_ : u1_; \
            IFK((r0_) >> 4, 0u) W2_PV8_UNPACK_M(k0u_, 0u) IFK((r0_) >> 4, 1u) W2_PV8_UNPACK_M(k1u_, 1u) \
            IFK((r0_) >> 4, 2u) W2_PV8_UNPACK_M(k2u_, 2u) IFK((r0_) >> 4, 3u) W2_PV8_UNPACK_M(k3u_, 3u) }
#if WOUT8_ON
#define W2_ATT_PV_SYM(o0, o1) { float r256_ = float(RCP_SUM(sum)) * 256.0; \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            W2_PV_ALL \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                fe4m3vec2 q0_ = qe4_pair32(vec2(o0_8[i_], o0_8[i_ + 1]) * (1.0 / 256.0)); \
                fe4m3vec2 q1_ = qe4_pair32(vec2(o1_8[i_], o1_8[i_ + 1]) * (1.0 / 256.0)); \
                (o0)[i_] = q0_.x, (o0)[i_ + 1] = q0_.y, (o1)[i_] = q1_.x, (o1)[i_ + 1] = q1_.y; } }
#else
#define W2_ATT_PV_SYM(o0, o1) { float r256_ = float(RCP_SUM(sum)) * 256.0; \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            W2_PV_ALL \
            MH o0_h_, o1_h_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { \
                o0_h_[i_] = float16_t(o0_8[i_] * (1.0 / 256.0)); o1_h_[i_] = float16_t(o1_8[i_] * (1.0 / 256.0)); } \
            o0 = ACC(o0_h_); o1 = ACC(o1_h_); }
#endif
#endif
#if WOUT8_ON
// Direct single-rounding f32 -> e4m3 from PV8's QC8 accumulator straight into W_out8 QB8 operands (no f16 round-trip, no v_perm phi).
#define W2_ATT_PV(o0, o1) { float r256_ = float(RCP_SUM(sum)) * 256.0; \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            IFK((r0_) >> 4, 0u) W2_PV8_T(p0, 0u) IFK((r0_) >> 4, 1u) W2_PV8_T(p1, 1u) \
            IFK((r0_) >> 4, 2u) W2_PV8_T(p2, 2u) IFK((r0_) >> 4, 3u) W2_PV8_T(p3, 3u) \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                fe4m3vec2 q0_ = qe4_pair32(vec2(o0_8[i_], o0_8[i_ + 1]) * (1.0 / 256.0)); \
                fe4m3vec2 q1_ = qe4_pair32(vec2(o1_8[i_], o1_8[i_ + 1]) * (1.0 / 256.0)); \
                (o0)[i_] = q0_.x, (o0)[i_ + 1] = q0_.y, (o1)[i_] = q1_.x, (o1)[i_ + 1] = q1_.y; } }
#else
#define W2_ATT_PV(o0, o1) { float r256_ = float(RCP_SUM(sum)) * 256.0; \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            IFK((r0_) >> 4, 0u) W2_PV8_T(p0, 0u) IFK((r0_) >> 4, 1u) W2_PV8_T(p1, 1u) \
            IFK((r0_) >> 4, 2u) W2_PV8_T(p2, 2u) IFK((r0_) >> 4, 3u) W2_PV8_T(p3, 3u) \
            MH o0_h_, o1_h_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { \
                o0_h_[i_] = float16_t(o0_8[i_] * (1.0 / 256.0)); o1_h_[i_] = float16_t(o1_8[i_] * (1.0 / 256.0)); } \
            o0 = ACC(o0_h_); o1 = ACC(o1_h_); }
#endif
#else
#define W2_ATT_PV(o0, o1) { float16_t r = RCP_SUM(sum); \
            [[unroll]] for (int e = 0; e < 8; e += 2) { \
                precise f16vec2 u0 = f16vec2(p0[e], p0[e + 1]) * r, u1 = f16vec2(p1[e], p1[e + 1]) * r; \
                precise f16vec2 u2 = f16vec2(p2[e], p2[e + 1]) * r, u3 = f16vec2(p3[e], p3[e + 1]) * r; \
                p0[e] = u0.x, p0[e + 1] = u0.y, p1[e] = u1.x, p1[e + 1] = u1.y; \
                p2[e] = u2.x, p2[e + 1] = u2.y, p3[e] = u3.x, p3[e + 1] = u3.y; \
            } \
            { MB b_; MA a_; \
              IFK((r0_) >> 4, 0u) { CPB(b_, p0) coopMatLoad(a_, lds, W2V, VST, ROW); MMA(o0, a_, b_) coopMatLoad(a_, lds, W2V + 16u * VST, VST, ROW); MMA(o1, a_, b_) } \
              IFK((r0_) >> 4, 1u) { CPB(b_, p1) coopMatLoad(a_, lds, W2V + 16u, VST, ROW); MMA(o0, a_, b_) coopMatLoad(a_, lds, W2V + 16u * VST + 16u, VST, ROW); MMA(o1, a_, b_) } \
              IFK((r0_) >> 4, 2u) { CPB(b_, p2) coopMatLoad(a_, lds, W2V + 32u, VST, ROW); MMA(o0, a_, b_) coopMatLoad(a_, lds, W2V + 16u * VST + 32u, VST, ROW); MMA(o1, a_, b_) } \
              IFK((r0_) >> 4, 3u) { CPB(b_, p3) coopMatLoad(a_, lds, W2V + 48u, VST, ROW); MMA(o0, a_, b_) coopMatLoad(a_, lds, W2V + 16u * VST + 48u, VST, ROW); MMA(o1, a_, b_) } } }
#endif
#if W2_HD_FA2 && ONR_GFX11
        // P was expanded once on upload. V^T [dim,key] * P^T [key,query].
#define W2_FIXED_TILE(rr, kt, o0, o1) IFK((rr) >> 4, kt) { MA a_; MB b_; \
            coopMatLoad(b_, pc.bias.v, hd * 4096u + (rr) * 64u + (kt) * 16u, 64u, COL); \
            coopMatLoad(a_, lds, W2V + (kt) * 16u, VST, ROW); MMA(o0, a_, b_) \
            coopMatLoad(a_, lds, W2V + 16u * VST + (kt) * 16u, VST, ROW); MMA(o1, a_, b_) }
#define ATT_FA2(rr, o0, o1) { W2_FIXED_TILE(rr, 0u, o0, o1) W2_FIXED_TILE(rr, 1u, o0, o1) \
                              W2_FIXED_TILE(rr, 2u, o0, o1) W2_FIXED_TILE(rr, 3u, o0, o1) }
#define ATT_CALL_A(o0, o1) ATT_FA2(ra, o0, o1)
#define ATT_CALL_B(o0, o1) ATT_FA2(rb, o0, o1)
#elif W2_HD_FA2 && defined(LT_PV8) && FP8QV
        // Pre-normalized FP8 P[q, k] = e4m3(256 * softmax(bias)) at byte offset hd * W2_FA_BIAS_STRIDE (0 QK^T, 0 exp/norm, 0 W2S/WG_SYNC)
#define W2_FA2_PV8_T(r0_, kt) { \
            QB8 pb_; coopMatLoad(pb_, E4View(uint64_t(pc.bias)).v, hd * W2_FA_BIAS_STRIDE + (r0_) * 64u + (kt) * 16u, 64u, COL); \
            QA8 va_; PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + ln) o0_8 = coopMatMulAdd(va_, pb_, o0_8); \
            PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + 32u + ln) o1_8 = coopMatMulAdd(va_, pb_, o1_8); }
#if WOUT8_ON
#define ATT_FA2(r0_, o0, o1) { \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            IFK((r0_) >> 4, 0u) W2_FA2_PV8_T(r0_, 0u) IFK((r0_) >> 4, 1u) W2_FA2_PV8_T(r0_, 1u) \
            IFK((r0_) >> 4, 2u) W2_FA2_PV8_T(r0_, 2u) IFK((r0_) >> 4, 3u) W2_FA2_PV8_T(r0_, 3u) \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                fe4m3vec2 q0_ = qe4_pair32(vec2(o0_8[i_], o0_8[i_ + 1]) * (1.0 / 256.0)); \
                fe4m3vec2 q1_ = qe4_pair32(vec2(o1_8[i_], o1_8[i_ + 1]) * (1.0 / 256.0)); \
                (o0)[i_] = q0_.x, (o0)[i_ + 1] = q0_.y, (o1)[i_] = q1_.x, (o1)[i_ + 1] = q1_.y; } }
#else
#define ATT_FA2(r0_, o0, o1) { \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            IFK((r0_) >> 4, 0u) W2_FA2_PV8_T(r0_, 0u) IFK((r0_) >> 4, 1u) W2_FA2_PV8_T(r0_, 1u) \
            IFK((r0_) >> 4, 2u) W2_FA2_PV8_T(r0_, 2u) IFK((r0_) >> 4, 3u) W2_FA2_PV8_T(r0_, 3u) \
            MH o0_h_, o1_h_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { \
                o0_h_[i_] = float16_t(o0_8[i_] * (1.0 / 256.0)); o1_h_[i_] = float16_t(o1_8[i_] * (1.0 / 256.0)); } \
            o0 = ACC(o0_h_); o1 = ACC(o1_h_); }
#endif
#define ATT_CALL_A(o0, o1) ATT_FA2(ra, o0, o1)
#define ATT_CALL_B(o0, o1) ATT_FA2(rb, o0, o1)
#elif defined(LT_W2_QK8) && defined(LT_PV8) && FP8QV
#if defined(LT_W2_Q16)
#define W2_QK8_S(rr_, p, kt, boff, qo0, qo1) MH p; { \
            QC8 s_ = QC8(0.0); \
            IFK((rr_) >> 4, kt) { \
                QA8 qa_; PV8_LOAD_A(qa_, (W2Q >> 2) + (kt) * 32u + ln) s_ = coopMatMulAdd(qa_, qo0, s_); } \
            MH bh_; coopMatLoad(bh_, pc.bias.v, hd * 4096u + (rr_) * 64u + (boff), 64u, COL); \
            const float invs2_ = float(1.0 / (float(LT_W2_QSCALE) * float(LT_W2_QSCALE))); \
            [[unroll]] for (int e_ = 0; e_ < 8; ++e_) p[e_] = float16_t(fma(s_[e_], invs2_, float(bh_[e_]))); }
#else
#define W2_QK8_S(rr_, p, kt, boff, qo0, qo1) MH p; { \
            QC8 s_ = QC8(0.0); \
            IFK((rr_) >> 4, kt) { \
                QA8 qa_; PV8_LOAD_A(qa_, (W2Q >> 2) + (kt) * 64u + ln) s_ = coopMatMulAdd(qa_, qo0, s_); \
                PV8_LOAD_A(qa_, (W2Q >> 2) + (kt) * 64u + 32u + ln) s_ = coopMatMulAdd(qa_, qo1, s_); } \
            MH bh_; coopMatLoad(bh_, pc.bias.v, hd * 4096u + (rr_) * 64u + (boff), 64u, COL); \
            const float invs2_ = float(1.0 / (float(LT_W2_QSCALE) * float(LT_W2_QSCALE))); \
            [[unroll]] for (int e_ = 0; e_ < 8; ++e_) p[e_] = float16_t(fma(s_[e_], invs2_, float(bh_[e_]))); }
#endif
#if defined(LT_W2_SYM) && LT_W2_SYM == 2 && !ONR_GFX11
#if defined(LT_W2_Q16)
#define W2S 1536u
#define W2Q_STRIDE 32u
#else
#define W2S 2048u
#define W2Q_STRIDE 64u
#endif
        uint k0_ = 2u * w, k1_ = k0_ + 1u, k_oth_ = k0_ ^ 2u;
        uint k_ca_ = k_oth_ + w, k_cb_ = k_oth_ + (1u - w);
#if defined(LT_W2_Q16)
#define W2_QK8_EL(rr_, p, kt, boff, qoff_, qo0, qo1) { \
            QA8 qa0_; PV8_LOAD_A(qa0_, qoff_) \
            QC8 s_ = QC8(0.0); \
            IFK((rr_) >> 4, kt) { s_ = coopMatMulAdd(qa0_, qo0, s_); } \
            MH bh_; coopMatLoad(bh_, pc.bias.v, hd * 4096u + (rr_) * 64u + (boff), 64u, COL); \
            const float invs2_ = float(1.0 / (float(LT_W2_QSCALE) * float(LT_W2_QSCALE))); \
            [[unroll]] for (int e_ = 0; e_ < 8; e_ += 2) { \
                f16vec2 s2_ = f16vec2(float16_t(fma(s_[e_], invs2_, float(bh_[e_]))), \
                                      float16_t(fma(s_[e_ + 1], invs2_, float(bh_[e_ + 1])))); \
                f16vec2 t_ = TK((rr_) >> 4, kt, unpackFloat2x16(exp_bits2(s2_))); \
                p[e_] = t_.x, p[e_ + 1] = t_.y; } }
#else
#define W2_QK8_EK(rr_, p, kt, boff, qa0_, qa1_, qo0, qo1) { \
            QC8 s_ = QC8(0.0); \
            IFK((rr_) >> 4, kt) { s_ = coopMatMulAdd(qa0_, qo0, s_); s_ = coopMatMulAdd(qa1_, qo1, s_); } \
            MH bh_; coopMatLoad(bh_, pc.bias.v, hd * 4096u + (rr_) * 64u + (boff), 64u, COL); \
            const float invs2_ = float(1.0 / (float(LT_W2_QSCALE) * float(LT_W2_QSCALE))); \
            [[unroll]] for (int e_ = 0; e_ < 8; e_ += 2) { \
                f16vec2 s2_ = f16vec2(float16_t(fma(s_[e_], invs2_, float(bh_[e_]))), \
                                      float16_t(fma(s_[e_ + 1], invs2_, float(bh_[e_ + 1])))); \
                f16vec2 t_ = TK((rr_) >> 4, kt, unpackFloat2x16(exp_bits2(s2_))); \
                p[e_] = t_.x, p[e_ + 1] = t_.y; } }
#define W2_QK8_EL(rr_, p, kt, boff, qoff_, qo0, qo1) { \
            QA8 qa0_, qa1_; PV8_LOAD_A(qa0_, qoff_) PV8_LOAD_A(qa1_, (qoff_) + 32u) \
            W2_QK8_EK(rr_, p, kt, boff, qa0_, qa1_, qo0, qo1) }
#endif
#define W2_SYM_LOAD_SLOT(p, slot_) { \
            uint sb_ = W2S + (slot_) * 256u + hh * 128u + (ln & 15u); \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                f16vec2 pr_ = f16vec2(lds[sb_ + uint(i_) * 16u], lds[sb_ + uint(i_ + 1) * 16u]); \
                (p)[i_] = pr_.x; (p)[i_ + 1] = pr_.y; } }
        MH pc_a_, pi_a_;
        {
            W2_QK8_EL(ra, pc_a_, k_ca_, k_ca_ * 16u, (W2Q >> 2) + k_ca_ * W2Q_STRIDE + ln, q00, q01)
            coopMatStore(pc_a_, lds, W2S + (2u * w) * 256u, 16u, COL);
            MH pc_b_;
            W2_QK8_EL(rb, pc_b_, k_cb_, k_cb_ * 16u, (W2Q >> 2) + k_cb_ * W2Q_STRIDE + ln, q10, q11)
            coopMatStore(pc_b_, lds, W2S + (2u * w + 1u) * 256u, 16u, COL);
            W2_QK8_EL(ra, pi_a_, k1_, rb, (W2Q >> 2) + k1_ * W2Q_STRIDE + ln, q00, q01)
            coopMatStore(pi_a_, lds, W2S + (4u + w) * 256u, 16u, COL);
        }
        WG_SYNC();
#define ATT_A(r0_, qo0, qo1, o0, o1) { \
            MH p0, p1 = pi_a_, p2 = pc_a_, p3; \
            W2_QK8_EL(r0_, p0, k0_, ra, (W2Q >> 2) + k0_ * W2Q_STRIDE + ln, qo0, qo1) \
            W2_SYM_LOAD_SLOT(p3, 3u * (1u - w)) \
            SM_E2(e2, p0, p1, p2, p3) \
            SM_SUMR(sum, e2, p0, p1, p2, p3) \
            W2_ATT_PV_SYM(o0, o1) }
#define ATT_B(r0_, qo0, qo1, o0, o1) { \
            MH p0, p1, p2, p3; \
            W2_SYM_LOAD_SLOT(p0, 4u + w) \
            W2_QK8_EL(r0_, p1, k1_, rb, (W2Q >> 2) + k1_ * W2Q_STRIDE + ln, qo0, qo1) \
            W2_SYM_LOAD_SLOT(p2, 2u - w) \
            coopMatLoad(p3, lds, W2S + (2u * w + 1u) * 256u, 16u, COL); \
            SM_E2(e2, p0, p1, p2, p3) \
            SM_SUMR(sum, e2, p0, p1, p2, p3) \
            W2_ATT_PV_SYM(o0, o1) }
#else
#define ATT(r0_, qo0, qo1, o0, o1) { \
            W2_QK8_S(r0_, p0, 0u, 0u, qo0, qo1) W2_QK8_S(r0_, p1, 1u, 16u, qo0, qo1) \
            W2_QK8_S(r0_, p2, 2u, 32u, qo0, qo1) W2_QK8_S(r0_, p3, 3u, 48u, qo0, qo1) \
            f16vec2 e2[4]; \
            [[unroll]] for (int e = 0; e < 8; e += 2) { \
                f16vec2 t0 = TK((r0_) >> 4, 0u, unpackFloat2x16(exp_bits2(f16vec2(p0[e], p0[e + 1])))); \
                f16vec2 t1 = TK((r0_) >> 4, 1u, unpackFloat2x16(exp_bits2(f16vec2(p1[e], p1[e + 1])))); \
                f16vec2 t2 = TK((r0_) >> 4, 2u, unpackFloat2x16(exp_bits2(f16vec2(p2[e], p2[e + 1])))); \
                f16vec2 t3 = TK((r0_) >> 4, 3u, unpackFloat2x16(exp_bits2(f16vec2(p3[e], p3[e + 1])))); \
                p0[e] = t0.x, p0[e + 1] = t0.y, p1[e] = t1.x, p1[e + 1] = t1.y; \
                p2[e] = t2.x, p2[e + 1] = t2.y, p3[e] = t3.x, p3[e + 1] = t3.y; \
                precise f16vec2 sm = (t0 + t1) + (t2 + t3); \
                e2[e >> 1] = sm; \
            } \
            SM_SUM(sum, e2, p0, p1, p2, p3) \
            W2_ATT_PV(o0, o1) }
#define ATT_A ATT
#define ATT_B ATT
#endif
#else
#define ATT(r0_, qo0, qo1, o0, o1) { \
            MH bh; \
            coopMatLoad(bh, pc.bias.v, hd * 4096u + (r0_) * 64u, 64u, COL); ACC s0 = ACC(bh); \
            coopMatLoad(bh, pc.bias.v, hd * 4096u + (r0_) * 64u + 16u, 64u, COL); ACC s1 = ACC(bh); \
            coopMatLoad(bh, pc.bias.v, hd * 4096u + (r0_) * 64u + 32u, 64u, COL); ACC s2 = ACC(bh); \
            coopMatLoad(bh, pc.bias.v, hd * 4096u + (r0_) * 64u + 48u, 64u, COL); ACC s3 = ACC(bh); \
            { MB b_; MA a_; CPB(b_, qo0) \
              IFK((r0_) >> 4, 0u) { coopMatLoad(a_, lds, W2Q, QST, ROW); MMA(s0, a_, b_) } IFK((r0_) >> 4, 1u) { coopMatLoad(a_, lds, W2Q + 16u * QST, QST, ROW); MMA(s1, a_, b_) } \
              IFK((r0_) >> 4, 2u) { coopMatLoad(a_, lds, W2Q + 32u * QST, QST, ROW); MMA(s2, a_, b_) } IFK((r0_) >> 4, 3u) { coopMatLoad(a_, lds, W2Q + 48u * QST, QST, ROW); MMA(s3, a_, b_) } \
              CPB(b_, qo1) \
              IFK((r0_) >> 4, 0u) { coopMatLoad(a_, lds, W2Q + 16u, QST, ROW); MMA(s0, a_, b_) } IFK((r0_) >> 4, 1u) { coopMatLoad(a_, lds, W2Q + 16u * QST + 16u, QST, ROW); MMA(s1, a_, b_) } \
              IFK((r0_) >> 4, 2u) { coopMatLoad(a_, lds, W2Q + 32u * QST + 16u, QST, ROW); MMA(s2, a_, b_) } IFK((r0_) >> 4, 3u) { coopMatLoad(a_, lds, W2Q + 48u * QST + 16u, QST, ROW); MMA(s3, a_, b_) } } \
            MH p0 = MH(s0), p1 = MH(s1), p2 = MH(s2), p3 = MH(s3); \
            f16vec2 e2[4]; \
            [[unroll]] for (int e = 0; e < 8; e += 2) { \
                f16vec2 t0 = TK((r0_) >> 4, 0u, unpackFloat2x16(exp_bits2(f16vec2(p0[e], p0[e + 1])))); \
                f16vec2 t1 = TK((r0_) >> 4, 1u, unpackFloat2x16(exp_bits2(f16vec2(p1[e], p1[e + 1])))); \
                f16vec2 t2 = TK((r0_) >> 4, 2u, unpackFloat2x16(exp_bits2(f16vec2(p2[e], p2[e + 1])))); \
                f16vec2 t3 = TK((r0_) >> 4, 3u, unpackFloat2x16(exp_bits2(f16vec2(p3[e], p3[e + 1])))); \
                p0[e] = t0.x, p0[e + 1] = t0.y, p1[e] = t1.x, p1[e + 1] = t1.y; \
                p2[e] = t2.x, p2[e + 1] = t2.y, p3[e] = t3.x, p3[e + 1] = t3.y; \
                precise f16vec2 sm = (t0 + t1) + (t2 + t3); \
                e2[e >> 1] = sm; \
            } \
            SM_SUM(sum, e2, p0, p1, p2, p3) \
            W2_ATT_PV(o0, o1) }
#define ATT_A ATT
#define ATT_B ATT
#endif
#ifndef ATT_CALL_A
#if defined(LT_W2_Q16)
#define ATT_CALL_A(o0, o1) ATT_A(ra, q00, q00, o0, o1)
#define ATT_CALL_B(o0, o1) ATT_B(rb, q10, q10, o0, o1)
#else
#define ATT_CALL_A(o0, o1) ATT_A(ra, q00, q01, o0, o1)
#define ATT_CALL_B(o0, o1) ATT_B(rb, q10, q11, o0, o1)
#endif
#endif
#if W2_DEFER
#if WOUT8_ON
        // C=96 deferred out projection on head-major tiled e4m3 W_out + cross-head FP32 accumulation
        QB8 oa0, oa1, ob0, ob1;
        ATT_CALL_A(oa0, oa1)
        ATT_CALL_B(ob0, ob1)
        {
#define OMM8(n, f0_, f1_) MMA(c0##n, f0_, oa0) MMA(c1##n, f0_, ob0) MMA(c0##n, f1_, oa1) MMA(c1##n, f1_, ob1)
#if NT == 6
            { QA8 p0, p1, q0, q1;
              WOUT8_LD(p0, 0, 0) WOUT8_LD(p1, 0, 1) WOUT8_LD(q0, 1, 0) WOUT8_LD(q1, 1, 1)
              OMM8(0, p0, p1) WOUT8_LD(p0, 2, 0) WOUT8_LD(p1, 2, 1)
              OMM8(1, q0, q1) WOUT8_LD(q0, 3, 0) WOUT8_LD(q1, 3, 1)
              OMM8(2, p0, p1) WOUT8_LD(p0, 4, 0) WOUT8_LD(p1, 4, 1)
              OMM8(3, q0, q1) WOUT8_LD(q0, 5, 0) WOUT8_LD(q1, 5, 1)
              OMM8(4, p0, p1) OMM8(5, q0, q1) }
#else
#define OUTP8(n) { QA8 f0_, f1_; WOUT8_LD(f0_, n, 0) WOUT8_LD(f1_, n, 1) OMM8(n, f0_, f1_) }
            W2T(OUTP8)
#endif
        }
#else
        // both token tiles first, then the out projection with each fragment serving both
        ACC oa0 = ACC(0.0), oa1 = ACC(0.0), ob0 = ACC(0.0), ob1 = ACC(0.0);
        ATT_CALL_A(oa0, oa1)
        ATT_CALL_B(ob0, ob1)
        {
            MB ba0, ba1, bb0, bb1;
            MH oh = MH(oa0); CPB(ba0, oh) oh = MH(oa1); CPB(ba1, oh) oh = MH(ob0); CPB(bb0, oh) oh = MH(ob1); CPB(bb1, oh)
#define OUTP(n) { MA wo_; WLD(wo_, pc.wout.v, WT_OUT(uint(n) * 16u * ENC_X + hd * 32u), WS_OUT, ROW); MMA(c0##n, wo_, ba0) MMA(c1##n, wo_, bb0) \
            WLD(wo_, pc.wout.v, WT_OUT(uint(n) * 16u * ENC_X + hd * 32u + 16u), WS_OUT, ROW); MMA(c0##n, wo_, ba1) MMA(c1##n, wo_, bb1) }
#if NT == 6
            // the wout fragments of channel tile n + 1 issued before the products of tile n
#define OLD(f_, n, hl) WLD(f_, pc.wout.v, uint(n) * 16u * ENC_X + hd * 32u + (hl) * 16u, ENC_X, ROW);
#define OMM(n, f0_, f1_) MMA(c0##n, f0_, ba0) MMA(c1##n, f0_, bb0) MMA(c0##n, f1_, ba1) MMA(c1##n, f1_, bb1)
            { MA p0, p1, q0, q1;
              OLD(p0, 0, 0) OLD(p1, 0, 1) OLD(q0, 1, 0) OLD(q1, 1, 1)
              OMM(0, p0, p1) OLD(p0, 2, 0) OLD(p1, 2, 1)
              OMM(1, q0, q1) OLD(q0, 3, 0) OLD(q1, 3, 1)
              OMM(2, p0, p1) OLD(p0, 4, 0) OLD(p1, 4, 1)
              OMM(3, q0, q1) OLD(q0, 5, 0) OLD(q1, 5, 1)
              OMM(4, p0, p1) OMM(5, q0, q1) }
#else
            W2T(OUTP)
#endif
        }
#endif
#else
#if WOUT8_ON
#define OUT4(o0, o1, ca0, ca1, ca2, ca3) { \
            MMA(ca0, wo00, o0) MMA(ca1, wo10, o0) MMA(ca2, wo20, o0) MMA(ca3, wo30, o0) \
            MMA(ca0, wo01, o1) MMA(ca1, wo11, o1) MMA(ca2, wo21, o1) MMA(ca3, wo31, o1) }
        { QB8 o0, o1; ATT_CALL_A(o0, o1) OUT4(o0, o1, c00, c01, c02, c03) }
        { QB8 o0, o1; ATT_CALL_B(o0, o1) OUT4(o0, o1, c10, c11, c12, c13) }
#else
#define OUT4(o0, o1, ca0, ca1, ca2, ca3) { MB b_; \
            MH oh = MH(o0); CPB(b_, oh) MMA(ca0, wo00, b_) MMA(ca1, wo10, b_) MMA(ca2, wo20, b_) MMA(ca3, wo30, b_) \
            oh = MH(o1); CPB(b_, oh) MMA(ca0, wo01, b_) MMA(ca1, wo11, b_) MMA(ca2, wo21, b_) MMA(ca3, wo31, b_) }
        { ACC o0 = ACC(0.0), o1 = ACC(0.0); ATT_CALL_A(o0, o1) OUT4(o0, o1, c00, c01, c02, c03) }
        { ACC o0 = ACC(0.0), o1 = ACC(0.0); ATT_CALL_B(o0, o1) OUT4(o0, o1, c10, c11, c12, c13) }
#endif
#endif

// Clean up per-head local macros so dual-head inclusion (W2_HD_FA2=0/1) has zero redefinitions.
#undef Q_K8
#undef Q_K8N
#undef V_K8
#undef V_K8N
#undef QV_K8
#undef QV_K8N
#undef QV_TOK
#undef QV_K
#undef QV_KN
#undef VLAY
#undef WOUT8_LD
#undef W2_PV8_T
#undef W2_PV8_PACK
#undef W2_PV8_UNPACK_M
#undef W2_PV_ALL
#undef W2_ATT_PV_SYM
#undef W2_ATT_PV
#undef W2_FA2_PV8_T
#undef W2_FIXED_TILE
#undef ATT_FA2
#undef W2_QK8_S
#undef W2S
#undef W2Q_STRIDE
#undef W2_QK8_EK
#undef W2_QK8_EL
#undef W2_SYM_LOAD_SLOT
#undef ATT_A
#undef ATT_B
#undef ATT
#undef ATT_CALL_A
#undef ATT_CALL_B
#undef OMM8
#undef OUTP8
#undef OUTP
#undef OLD
#undef OMM
#undef OUT4
