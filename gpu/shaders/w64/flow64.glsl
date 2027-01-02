// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Derived from d4r (dlss 4 radeon), engine/flow64.glsl (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
//
// 2D 3x3 window-level producer/consumer synchronization over BDA `coherent` buffers (never `readonly`).
// A window signals its flag once its outputs are written; a consumer window waits on the at-most 3x3
// producer windows covering the tokens it reads (through mirror()).
//
// Notes:
// - Dispatches on one queue launch in order, so a waiting window's producers already run. Waits are
//   bounded by FLOW_SPIN_LIMIT (1 << 18) so a lost flag cannot hang the GPU.
// - Mesa ACO does not invalidate L0/L1 caches on shader barrier(): Arena and Flow BDA buffers must
//   always stay `coherent` and never `readonly`.
// - flowWait/flowSignal use Vulkan memory model gl_ScopeQueueFamily Acquire/Release atomics (for
//   coopmat shaders). A release atomic forces RADV/ACO to drain pending stores even when a workgroup
//   is a single Wave64 (where barrier() alone is a no-op).
// - Works with both single-Wave64 (local_size_x = 64) and 4xWave64 (local_size_x = 256) workgroups:
//   only invocations with gl_LocalInvocationIndex < 9 poll flags, then all invocations hit barrier()
//   and memoryBarrierBuffer(); only invocation 0 signals after memoryBarrierBuffer() and barrier().
// - Includer must include w64_common.glsl and declare W64_PUSH_CONSTANTS before including this file.
#ifndef ONR_W64_FLOW64_GLSL
#define ONR_W64_FLOW64_GLSL

#extension GL_KHR_memory_scope_semantics : require

#ifndef FLOW_WORD
#define FLOW_WORD(i) W64_FLOW_WORD(i)
#endif
#ifndef FLOW_W
#define FLOW_W int(W64_PRM(W64_P_EX))
#endif
#ifndef FLOW_H
#define FLOW_H int(W64_PRM(W64_P_EY))
#endif
#ifndef FLOW_FLAG
#define FLOW_FLAG(i) W64FlowBuf(pc.flow_addr + uint64_t(uint(i) * 4u)).v[0]
#endif
#ifndef FLOW_SPIN_LIMIT
#define FLOW_SPIN_LIMIT (1 << 18)
#endif

#define FLOW_IN    FLOW_WORD(0)  // first flag index of producer layer (0 = none)
#define FLOW_OUT   FLOW_WORD(1)  // first flag index of this layer (0 = none)
#define FLOW_GX    FLOW_WORD(2)  // producer window grid columns
#define FLOW_GY    FLOW_WORD(3)  // producer window grid rows
#define FLOW_SHIFT FLOW_WORD(4)  // producer window shift, x | (y << 16)
#define FLOW_MODE  FLOW_WORD(5)  // 0: same level, 1: producer 2x finer (merge), 2: 2x coarser (expand)
#define FLOW_COLS  FLOW_WORD(6)  // this layer's window grid columns
#define FLOW_EPOCH FLOW_WORD(7)  // monotonic frame epoch (never 0)

// Windows of the producer layer along one axis that hold tokens c0 .. c0 + 7 read through mirror().
ivec2 flowRange(int c0, int shift, int size)
{
    int a = c0, b = c0 + 7;
    if (FLOW_MODE == 2u) { a = c0 >> 1; b = (c0 + 7) >> 1; size >>= 1; }
    int lo = max(a, 0), hi = min(b, size - 1);
    if (a < 0) hi = max(hi, min(-a, size - 1));
    if (b > size - 1) lo = min(lo, max(2 * size - 2 - b, 0));
    if (FLOW_MODE == 1u) { lo = 2 * lo; hi = 2 * hi + 1; }
    return (ivec2(lo, hi) + shift) >> 3;
}

// Wait for up to 3x3 producer windows covering [x0..x0+7] x [y0..y0+7].
// Uniform call: every invocation in the workgroup must reach this.
void flowWait(int x0, int y0)
{
#if defined(W64_FLOW) && W64_FLOW
    if (FLOW_IN != 0u) {
#else
    if ((pc.stage_flags & W64_FLAG_FLOW) != 0u && pc.flow_addr != 0ul && FLOW_IN != 0u) {
#endif
        const uint lane = gl_LocalInvocationIndex;
        if (lane < 9u) {
            const ivec2 rx = flowRange(x0, int(FLOW_SHIFT & 0xffffu), FLOW_W);
            const ivec2 ry = flowRange(y0, int(FLOW_SHIFT >> 16u), FLOW_H);
            const ivec2 n = ivec2(rx.x + int(lane % 3u), ry.x + int(lane / 3u));
#if defined(W64_HALFBAND) && W64_HALFBAND
            const uint prod_wy = W64_PRM(W64_P_PROD_WY);
            const int py_lo = int(prod_wy & 0xffffu);
            const int py_hi = int(prod_wy >> 16u);
            if (n.x <= rx.y && n.y <= ry.y && n.x < int(FLOW_GX) && n.y >= py_lo && n.y < py_hi) {
#else
            if (n.x <= rx.y && n.y <= ry.y && n.x < int(FLOW_GX) && n.y < int(FLOW_GY)) {
#endif
                const uint idx = uint(n.y) * FLOW_GX + uint(n.x);
                const uint64_t fbase = pc.flow_addr + uint64_t(FLOW_IN * 4u);
                const uint epoch = FLOW_EPOCH;
#if defined(W64_SPIN_DIAG) && W64_SPIN_DIAG
                uint obs = 0u;
                int spin = 0;
                for (; spin < FLOW_SPIN_LIMIT; ++spin) {
                    obs = atomicLoad(W64FlowBuf(fbase + uint64_t(idx * 4u)).v[0],
                                     gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquire);
                    if (obs == epoch) break;
                }
                if (spin >= FLOW_SPIN_LIMIT) {
                    const uint64_t dbase = pc.flow_addr + 32ul;
                    if (atomicCompSwap(W64FlowBuf(dbase).v[0], 0u, 1u) == 0u) {
#if defined(W64_HALFBAND) && W64_HALFBAND
                        const uvec2 wg = uvec2(gl_WorkGroupID.x, gl_WorkGroupID.y + W64_PRM(W64_P_WY_OFF));
#else
                        const uvec2 wg = gl_WorkGroupID.xy;
#endif
                        W64FlowBuf(dbase + 4ul).v[0]  = epoch;
                        W64FlowBuf(dbase + 8ul).v[0]  = FLOW_IN;
                        W64FlowBuf(dbase + 12ul).v[0] = (wg.x & 0xffffu) | (wg.y << 16u);
                        W64FlowBuf(dbase + 16ul).v[0] = obs;
                        W64FlowBuf(dbase + 20ul).v[0] = epoch;
                        W64FlowBuf(dbase + 24ul).v[0] = FLOW_IN + idx;
                        W64FlowBuf(dbase + 28ul).v[0] = uint(FLOW_SPIN_LIMIT);
                    }
                }
#else
                for (int spin = 0;
                     spin < FLOW_SPIN_LIMIT &&
                     atomicLoad(W64FlowBuf(fbase + uint64_t(idx * 4u)).v[0],
                                gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquire) != epoch;
                     ++spin) {}
#endif
            }
        }
        barrier();
        memoryBarrierBuffer();
    }
}

// Publish completion of logical window `wg` in this layer's Flow flag array.
// Uniform call: every invocation in the workgroup must reach this after all Arena writes.
void flowSignalWg(uvec2 wg)
{
#if defined(W64_FLOW) && W64_FLOW
    if (FLOW_OUT != 0u) {
#else
    if ((pc.stage_flags & W64_FLAG_FLOW) != 0u && pc.flow_addr != 0ul && FLOW_OUT != 0u) {
#endif
        memoryBarrierBuffer();
        barrier();
        if (gl_LocalInvocationIndex == 0u) {
            const uint64_t fbase = pc.flow_addr + uint64_t(FLOW_OUT * 4u);
            const uint idx = wg.y * FLOW_COLS + wg.x;
            atomicStore(W64FlowBuf(fbase + uint64_t(idx * 4u)).v[0], FLOW_EPOCH,
                        gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
        }
    }
}

// Publish completion of the current workgroup's window.
// Uniform call: every invocation in the workgroup must reach this after all Arena writes.
void flowSignal()
{
    flowSignalWg(gl_WorkGroupID.xy);
}

#endif  // ONR_W64_FLOW64_GLSL
