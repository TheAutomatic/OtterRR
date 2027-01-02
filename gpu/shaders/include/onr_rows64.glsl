// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Derived from d4r (dlss 4 radeon), engine/rows64.glsl (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
//
// Row-granular producer/consumer synchronization counters over buffer device address (BDA).
// Uses gl_ScopeDevice Acquire/Release atomics (never gl_ScopeQueueFamily) so non-coopmat
// shaders stay valid under GLSL's memory model in spirv-val. The buffer reference is
// explicitly `coherent` (never `readonly`).
#ifndef ONR_ROWS64_GLSL
#define ONR_ROWS64_GLSL

#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require

layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer RowCounterBuf {
    uint v[];
};

#ifndef ROWS64_SPIN_CAP
#define ROWS64_SPIN_CAP (1 << 18)
#endif

// Publish completion of one producer workgroup in `row`.
// Uniform call: every invocation in the workgroup must reach this.
void row_signal(RowCounterBuf buf, uint base, int row) {
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
    barrier();
    if (gl_SubgroupID == 0u && gl_SubgroupInvocationID == 0u) {
        atomicAdd(RowCounterBuf(uint64_t(buf) + uint64_t((base + uint(row)) * 4u)).v[0], 1u,
                  gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
    }
}

void row_signal(uint64_t addr, uint base, int row) {
    row_signal(RowCounterBuf(addr), base, row);
}

// Wait until every producer row in [first_row, last_row] has signaled at least `needed_count`
// workgroups. Handles arbitrary row spans in parallel across all workgroup invocations with a
// bounded spin cap. When W64_SPIN_DIAG=1 and diag_word_off != 0u, latches the first spin-cap
// timeout into buf[diag_word_off .. diag_word_off + 7]. Uniform call.
void row_wait_range_diag(RowCounterBuf buf, uint base, int first_row, int last_row,
                         uint needed_count, uint diag_word_off, uint stage_id,
                         uint epoch, uvec2 wg_xy) {
    if (first_row <= last_row && needed_count > 0u) {
        const uint span = uint(last_row - first_row + 1);
        const uint stride = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
        for (uint k = gl_LocalInvocationIndex; k < span; k += stride) {
            const uint at = base + uint(first_row) + k;
#if defined(W64_SPIN_DIAG) && W64_SPIN_DIAG
            uint obs = 0u;
            int spin = 0;
            for (; spin < ROWS64_SPIN_CAP; ++spin) {
                obs = atomicLoad(RowCounterBuf(uint64_t(buf) + uint64_t(at * 4u)).v[0],
                                 gl_ScopeDevice, gl_StorageSemanticsBuffer,
                                 gl_SemanticsAcquire);
                if (obs >= needed_count) {
                    break;
                }
            }
            if (spin >= ROWS64_SPIN_CAP && diag_word_off != 0u) {
                const uint64_t dbase = uint64_t(buf) + uint64_t(diag_word_off * 4u);
                if (atomicCompSwap(RowCounterBuf(dbase).v[0], 0u, 1u) == 0u) {
                    RowCounterBuf(dbase + 4ul).v[0]  = epoch;
                    RowCounterBuf(dbase + 8ul).v[0]  = stage_id;
                    RowCounterBuf(dbase + 12ul).v[0] = (wg_xy.x & 0xffffu) | (wg_xy.y << 16u);
                    RowCounterBuf(dbase + 16ul).v[0] = obs;
                    RowCounterBuf(dbase + 20ul).v[0] = needed_count;
                    RowCounterBuf(dbase + 24ul).v[0] = at;
                    RowCounterBuf(dbase + 28ul).v[0] = uint(ROWS64_SPIN_CAP);
                }
            }
#else
            for (int spin = 0; spin < ROWS64_SPIN_CAP; ++spin) {
                if (atomicLoad(RowCounterBuf(uint64_t(buf) + uint64_t(at * 4u)).v[0],
                               gl_ScopeDevice, gl_StorageSemanticsBuffer,
                               gl_SemanticsAcquire) >= needed_count) {
                    break;
                }
            }
#endif
        }
    }
    barrier();
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquire);
}

void row_wait_range_diag(uint64_t addr, uint base, int first_row, int last_row,
                         uint needed_count, uint diag_word_off, uint stage_id,
                         uint epoch, uvec2 wg_xy) {
    row_wait_range_diag(RowCounterBuf(addr), base, first_row, last_row,
                        needed_count, diag_word_off, stage_id, epoch, wg_xy);
}

void row_wait_range(RowCounterBuf buf, uint base, int first_row, int last_row, uint needed_count) {
    row_wait_range_diag(buf, base, first_row, last_row, needed_count, 0u, 0u, 0u, uvec2(0u));
}

void row_wait_range(uint64_t addr, uint base, int first_row, int last_row, uint needed_count) {
    row_wait_range_diag(RowCounterBuf(addr), base, first_row, last_row, needed_count, 0u, 0u, 0u, uvec2(0u));
}

#endif
