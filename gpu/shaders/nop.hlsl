// SPDX-License-Identifier: MIT
// Empty compute shader used to bind our root signature when chaining a PAL ELF
// through IAmdExtD3DDevice5::CreateComputePipelineState (gpu/src/d3d12.cpp).
// Regenerate gpu/src/nop_cs.inc with:
//   dxc -T cs_6_0 -E main -Qstrip_reflect -Qstrip_debug -Fo nop_cs.cso gpu/shaders/nop.hlsl
[numthreads(1, 1, 1)]
void main() {}
