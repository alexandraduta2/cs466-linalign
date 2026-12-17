"""Numba-compiled dynamic-programming kernels.

Every kernel works on sequences encoded as ``uint8`` arrays and on output arrays
that the caller allocates with NumPy. Allocating in Python (not inside the
compiled code) keeps every DP buffer visible to ``tracemalloc``.

Conventions shared by all kernels
---------------------------------
* Scores are maximised; ``NEG`` stands for minus infinity.
* ``i`` indexes the first sequence ``a`` (rows), ``j`` the second sequence ``b``
  (columns). Cell ``(i, j)`` means "a[:i] aligned with b[:j]".
* A band is a range of diagonals ``L <= j - i <= U``. Callers pass ``L, U``
  already clipped to ``-m <= L <= min(0, n - m)`` and ``max(0, n - m) <= U <= n``
  so that both corners lie inside it. ``L = -m, U = n`` means no band.
* Alignment operations: ``0`` = a[i] aligned with b[j] (match or mismatch),
  ``1`` = a[i] aligned with a gap (deletion, vertical step),
  ``2`` = gap aligned with b[j] (insertion, horizontal step).

Setting the environment variable ``NUMBA_DISABLE_JIT=1`` runs all of these as
plain Python, which is slow but handy for debugging.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Minus infinity. Score rows are int32 to halve memory traffic; real scores
# stay far above this and far below int32 limits for sequences under ~100 Mb.
NEG = -(1 << 30)

OP_PAIR = 0
OP_DEL = 1
OP_INS = 2


# ----------------------------------------------------------------------------
# Linear gap costs (Needleman-Wunsch / Hirschberg)
# ----------------------------------------------------------------------------


@njit(cache=True)
def nw_fill(a, b, match, mismatch, gap, row, ptr):
    """Full-matrix Needleman-Wunsch. Fills ``ptr`` (m+1, n+1) with 2-bit
    back-pointers (0 diagonal, 1 up/deletion, 2 left/insertion). ``row`` is a
    scratch int64 array of length n+1. Returns the optimal score."""
    m = a.shape[0]
    n = b.shape[0]
    row[0] = 0
    ptr[0, 0] = 0
    for j in range(1, n + 1):
        row[j] = gap * j
        ptr[0, j] = 2
    for i in range(1, m + 1):
        diag = row[0]
        row[0] = gap * i
        ptr[i, 0] = 1
        ai = a[i - 1]
        for j in range(1, n + 1):
            up = row[j]
            v = diag + (match if ai == b[j - 1] else mismatch)
            p = 0
            u = up + gap
            if u > v:
                v = u
                p = 1
            left = row[j - 1] + gap
            if left > v:
                v = left
                p = 2
            row[j] = v
            ptr[i, j] = p
            diag = up
    return row[n]


@njit(cache=True)
def nw_traceback(ptr, m, n, ops):
    """Follow NW back-pointers from (m, n). Writes ops in reverse order and
    returns how many were written."""
    i = m
    j = n
    k = 0
    while i > 0 or j > 0:
        p = ptr[i, j]
        if p == 0:
            i -= 1
            j -= 1
        elif p == 1:
            i -= 1
        else:
            j -= 1
        ops[k] = p
        k += 1
    return k


@njit(cache=True)
def nw_last_row(a, b, match, mismatch, gap, row):
    """Scores of aligning all of ``a`` with every prefix b[:j] (linear space).
    Writes them to ``row`` (length n+1) and returns the number of cells computed."""
    m = a.shape[0]
    n = b.shape[0]
    for j in range(n + 1):
        row[j] = gap * j
    for i in range(1, m + 1):
        diag = row[0]
        row[0] = gap * i
        ai = a[i - 1]
        for j in range(1, n + 1):
            up = row[j]
            v = diag + (match if ai == b[j - 1] else mismatch)
            u = up + gap
            if u > v:
                v = u
            left = row[j - 1] + gap
            if left > v:
                v = left
            row[j] = v
            diag = up
    return (m + 1) * (n + 1)


# ----------------------------------------------------------------------------
# Affine gap costs (Gotoh), optionally banded, with boundary gap-open scores
# ----------------------------------------------------------------------------


@njit(cache=True)
def gotoh_fill(a, b, match, mismatch, G, H, tb, L, U, ptr, pM, pX, pY, cM, cX, cY, ends):
    """Three-state affine DP (Gotoh) inside the band ``L <= j - i <= U``.

    States: M = ends with a pair, X = ends with a deletion (a over gap),
    Y = ends with an insertion (gap over b). A gap of length k scores G + k*H.
    ``tb`` replaces G for a deletion run that starts at the top-left corner
    (column 0); this is what Myers-Miller sub-problems need.

    ``ptr`` has shape (m+1, width) with width >= min(U - L, n) + 1; cell (i, j)
    is stored at column ``j - max(0, i + L)``. Each byte holds three 2-bit
    back-pointers: bits 0-1 for M, bits 2-3 for X, bits 4-5 for Y (0 = from M,
    1 = from X, 2 = from Y). The six row buffers have length n+1.

    Writes the final M, X, Y scores at (m, n) into ``ends`` and returns the
    number of cells computed. Requires m >= 1 and n >= 1.
    """
    m = a.shape[0]
    n = b.shape[0]
    for j in range(n + 1):
        pM[j] = NEG
        pX[j] = NEG
        pY[j] = NEG
        cM[j] = NEG
        cX[j] = NEG
        cY[j] = NEG

    # Row 0: only insertions are possible.
    hi = n if U > n else U
    pM[0] = 0
    ptr[0, 0] = 0
    lm = 0
    lx = NEG
    ly = NEG
    for j in range(1, hi + 1):
        l0 = lm + G + H
        l1 = lx + G + H
        l2 = ly + H
        if l0 >= l1 and l0 >= l2:
            vy = l0
            ys = 0
        elif l1 >= l2:
            vy = l1
            ys = 1
        else:
            vy = l2
            ys = 2
        pY[j] = vy
        ptr[0, j] = ys << 4
        lm = NEG
        lx = NEG
        ly = vy
    cells = hi + 1

    for i in range(1, m + 1):
        lo = i + L
        if lo < 0:
            lo = 0
        hi = i + U
        if hi > n:
            hi = n
        ai = a[i - 1]
        if lo == 0:
            # Column 0: a deletion run from the top-left corner, opened with tb.
            cM[0] = NEG
            cY[0] = NEG
            cX[0] = tb + H * i
            ptr[i, 0] = (0 if i == 1 else 1) << 2
            lm = NEG
            lx = cX[0]
            ly = NEG
            jstart = 1
            cells += 1
        else:
            lm = NEG
            lx = NEG
            ly = NEG
            jstart = lo
        for j in range(jstart, hi + 1):
            # M: diagonal step from (i-1, j-1)
            dm = pM[j - 1]
            dx = pX[j - 1]
            dy = pY[j - 1]
            if dm >= dx and dm >= dy:
                best = dm
                ms = 0
            elif dx >= dy:
                best = dx
                ms = 1
            else:
                best = dy
                ms = 2
            vm = best + (match if ai == b[j - 1] else mismatch)
            # X: vertical step from (i-1, j)
            u0 = pM[j] + G + H
            u1 = pX[j] + H
            u2 = pY[j] + G + H
            if u0 >= u1 and u0 >= u2:
                vx = u0
                xs = 0
            elif u1 >= u2:
                vx = u1
                xs = 1
            else:
                vx = u2
                xs = 2
            # Y: horizontal step from (i, j-1)
            l0 = lm + G + H
            l1 = lx + G + H
            l2 = ly + H
            if l0 >= l1 and l0 >= l2:
                vy = l0
                ys = 0
            elif l1 >= l2:
                vy = l1
                ys = 1
            else:
                vy = l2
                ys = 2
            cM[j] = vm
            cX[j] = vx
            cY[j] = vy
            ptr[i, j - lo] = ms | (xs << 2) | (ys << 4)
            lm = vm
            lx = vx
            ly = vy
        cells += hi - jstart + 1
        # Swap row buffers (current row becomes previous row).
        tM = pM
        pM = cM
        cM = tM
        tX = pX
        pX = cX
        cX = tX
        tY = pY
        pY = cY
        cY = tY

    ends[0] = pM[n]
    ends[1] = pX[n]
    ends[2] = pY[n]
    return cells


@njit(cache=True)
def gotoh_traceback(ptr, L, m, n, state, ops):
    """Follow Gotoh back-pointers from (m, n) starting in ``state`` (0 M, 1 X,
    2 Y). Writes ops in reverse order and returns how many were written."""
    i = m
    j = n
    k = 0
    while i > 0 or j > 0:
        lo = i + L
        if lo < 0:
            lo = 0
        p = ptr[i, j - lo]
        if state == 0:
            ops[k] = 0
            nxt = p & 3
            i -= 1
            j -= 1
        elif state == 1:
            ops[k] = 1
            nxt = (p >> 2) & 3
            i -= 1
        else:
            ops[k] = 2
            nxt = (p >> 4) & 3
            j -= 1
        state = nxt
        k += 1
    return k


@njit(cache=True)
def affine_last_row(a, b, match, mismatch, G, H, tb, L, U, CC, DD):
    """Linear-space forward pass of Myers-Miller, optionally banded.

    After the call, ``CC[j]`` is the best score of aligning all of ``a`` with
    b[:j] and ``DD[j]`` the best such score that ends with a deletion
    (a[-1] over a gap). ``tb`` is the open score for a deletion run starting
    at the top-left corner. Cells outside the band of the last row are NEG.
    Both arrays have length n+1. Returns the number of cells computed.
    Requires len(a) >= 1.
    """
    m = a.shape[0]
    n = b.shape[0]
    for j in range(n + 1):
        CC[j] = NEG
        DD[j] = NEG
    hi = n if U > n else U
    CC[0] = 0
    t = G
    for j in range(1, hi + 1):
        t += H
        CC[j] = t
        DD[j] = t + G
    cells = hi + 1

    t = tb
    lo = 0
    for i in range(1, m + 1):
        lo = i + L
        if lo < 0:
            lo = 0
        hi = i + U
        if hi > n:
            hi = n
        ai = a[i - 1]
        t += H
        if lo == 0:
            s = CC[0]
            c = t
            CC[0] = c
            e = t + G
            jstart = 1
            cells += 1
        else:
            s = CC[lo - 1]
            c = NEG
            e = NEG
            jstart = lo
        for j in range(jstart, hi + 1):
            # insertion ending at (i, j)
            v = c + G
            if e > v:
                v = e
            e = v + H
            # deletion ending at (i, j)
            d = CC[j] + G
            if DD[j] > d:
                d = DD[j]
            d = d + H
            DD[j] = d
            # best of the three
            v = s + (match if ai == b[j - 1] else mismatch)
            if d > v:
                v = d
            if e > v:
                v = e
            s = CC[j]
            CC[j] = v
            c = v
        cells += hi - jstart + 1

    if lo == 0:
        DD[0] = CC[0]
    for j in range(0, lo):
        CC[j] = NEG
        DD[j] = NEG
    return cells


@njit(cache=True)
def rescore_ops(a, b, ops, match, mismatch, G, H):
    """Score an alignment given as forward-ordered ops (independent check)."""
    i = 0
    j = 0
    score = 0
    prev = -1
    for k in range(ops.shape[0]):
        op = ops[k]
        if op == 0:
            score += match if a[i] == b[j] else mismatch
            i += 1
            j += 1
        elif op == 1:
            score += H
            if prev != 1:
                score += G
            i += 1
        else:
            score += H
            if prev != 2:
                score += G
            j += 1
        prev = op
    return score, i, j
