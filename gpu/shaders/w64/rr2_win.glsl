// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
// Derived from d4r (dlss 4 radeon), engine/rr/rr2_win.glsl and engine/d3d12/rr64.hlsli
// (Copyright (c) d4r contributors; used under direct author permission, see NOTICE).
//
// Where a 64-lane gfx12 wave finds its 8x8-token window's tokens (rr2_x.glsl, rr2_w.glsl).
// Lane mapping matches radv_nir_lower_cooperative_matrix.c on gfx12:
//   col = lane & 15u
//   cb  = ((lane & 16u) >> 1u) | ((lane & 32u) >> 3u)
// A lane reads one token per 16-token slice: token inter(16 * wv + col) lies at
// (WIN_LX, WIN_LY + WIN_DY(wv)) in the window, so the four slices' addresses differ by whole rows.
// Windows wholly inside the level picture take one address plus a scalar row offset per slice;
// edge windows mirror coordinates and clamp to [0, n - 1] for levels with <= 6 tokens.
// Window shifts are always even, so 2x2 sub-group positions are identical across windows.
#ifndef ONR_W64_RR2_WIN_GLSL
#define ONR_W64_RR2_WIN_GLSL

#define WIN_LX ((col & 1u) | ((col >> 2u) << 1u))
#define WIN_LY (col & 2u)
#define WIN_DY(wv) (((wv) & 1u) + 4u * ((wv) >> 1u))

uint win_at[4];   // [slice]: token index in level picture * 8 (word index in a 32-ch FP8 plane)
bool win_in[4];   // true if token lies inside the picture (not mirrored margin)
bool win_whole;   // true if all 64 tokens of the window lie inside the picture (wave-uniform)

int rr2_win_mirror(int v, int n)
{
    v = abs(v);
    return int(min(uint(min(v, 2 * n - 2 - v)), uint(n - 1)));
}

void win_find_into(int x0, int y0, int ex, int ey, out uint at[4], out bool in_[4], out bool whole)
{
    whole = x0 >= 0 && y0 >= 0 && x0 + 8 <= ex && y0 + 8 <= ey;
    [[branch]] if (whole) {
        const uint l = (WIN_LY != 0u ? 16u * uint(ex) : 0u) + 8u * WIN_LX;
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            at[wv] = l + 8u * uint((y0 + int(WIN_DY(wv))) * ex + x0);
            in_[wv] = true;
        }
    } else {
        const int tx = x0 + int(WIN_LX);
        const uint mx = 8u * uint(rr2_win_mirror(tx, ex));
        const bool ix = tx >= 0 && tx < ex;
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            const int ty = y0 + int(WIN_LY + WIN_DY(wv));
            at[wv] = uint(rr2_win_mirror(ty, ey) * ex) * 8u + mx;
            in_[wv] = ix && ty >= 0 && ty < ey;
        }
    }
}

void win_find(int x0, int y0, int ex, int ey)
{
    win_find_into(x0, y0, ex, ey, win_at, win_in, win_whole);
}

#endif  // ONR_W64_RR2_WIN_GLSL
