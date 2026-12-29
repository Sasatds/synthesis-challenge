# Method summary

## Approach

`h4-reto-d10-154q` reduces the T-depth of the Pauli-orbit block encoding for the H4 chain (`block-encoding.h4-chain-sto3g-8q-delta1e-2`, $\delta = 10^{-2}$ Ha) to **10** using **$k = 4$ forward `AND` layers** plus 4 inverse `ANDDG` layers ($\text{T-depth} = 2(k + 1) = 10$, $-66.7\%$ vs `h4-chain-pauli-orbits` [30] and $-54.5\%$ vs `h4-reto-44` [22, open PR #580, unmerged]). It uses the same one-body electron-number shift, $\alpha = 3.453383773620739$, 22 Pauli-orbit weights, and 4-bit coin comparison as `h4-reto-44`, achieving the same certified spectral error $0.0098406354$ Ha $< 0.01$ Ha and zero leakage.

With a 4-bit coin and odd thresholds ($k_i = 1$), the comparison predicate `flag = (~h) & (coin >= 16 - k_i)` has GF(2) degree 5, taking 3 forward `AND` layers before `flag` is available. To finish in **4 forward `AND` layers** (`[11, 8, 31, 46]` = 96 `AND`s, 154 logical qubits), we fuse the final symmetry layer `(I + r R)(I + s S)` into **Layer 4** alongside selection `Q` and spin swaps `U, D`:

1. **Symmetry control products in Layers 1-2:** Precompute `sr, su, sd, ru, rd` in Layer 1 and `sru, srd` in Layer 2 alongside the 8 degree-2..4 table products and the coin comparator tree.
2. **Projected GF(2) precomputation and early scheduling in Layer 3:** For each symmetry control `c in {s, r, sr}`, project the selection difference `dif = a ^ b` onto the linear target subspace actually consumed by `c` (7, 6, and 3 forms respectively) via `gf_select`, reducing projected selection widths to `(5, 4, 3)`. Group spin-swap terms that share the same `(bs, w, projection)` mask by XORing their address masks (saving 4 `AND`s across `r` and `sr`), absorb constant `u/d` offsets directly into the precomputed `su..srd` wires, merge `c & flag` into each symmetry's base linear span (saving 3 more `AND`s), and split out 7 `P`-independent linear combinations from Layer 4 into Layer 3 to balance scratch copies across Layers 3 and 4 (`35` and `37` copies).
3. **Full `Q + U,D + S + Rorb` fusion in Layer 4 with symmetric alias packing:** Layer 4 computes the remaining 46 `AND`s in parallel with symmetric Boolean-alias packing, followed by Clifford-only quadratic phase gates (`Z`/`CZ`, zero T-depth) and exact uncomputation.

## What was searched

The decomposition, 16-row table, parity relations, coin-tree offset, and early-scheduling split are fitted to this task (`training_regime: "instance_specific"`):

- **3-bit coin test (fixed shift and $\alpha$):** Keeping the current shift and $\alpha$, 12 of the 22 active orbits have odd weights. We checked all $\binom{12}{6} = 924$ balanced roundings of those 12 odd weights to even integers summing to 512; the smallest spectral perturbation was $0.02698$ Ha ($> 0.01$ Ha). We did not search for a brand-new LCU shift tailored to 3-bit coins once the 4-layer construction succeeded.
- **4-layer fusion on 4-bit coin tables:** Starting from an initial 4-layer prototype (121 `AND`s, `T = 968`, 219 qubits), we added projected `gf_select` compression (103 `AND`s, `T = 824`, 188 qubits), then grouped shared spin-swap masks, merged `c & flag` into the symmetry spans, and reused `su..srd` for constant spin offsets (96 `AND`s, `T = 768`, 173 qubits). Across five 16-row candidate tables evaluated with the same 4-layer compiler, the embedded table below gave the lowest `AND` count (96, against 108 to 113 for the others). Finally, we searched over the $2^8 = 256$ group-level subsets of `P`-independent Layer-4 terms to move into Layer 3, minimizing peak scratch qubits from 173 down to **154** (`117 + 37`) while keeping `T-depth = 10` and all 154 qubits active.

## Dead ends

- **3-bit coin with the current shift and $\alpha$:** Minimum spectral perturbation across the 924 balanced parity roundings was $0.02698$ Ha $> 0.01$ Ha.
- **Low-qubit (`<= 77` qubits) depth-10 circuits:** In our 4-layer construction without intermediate uncomputation, the 21 base wires plus 96 `AND` outputs already occupy 117 qubits, and the peak layer scratch adds 37 qubits (154 total). We did not find a way to fit this construction into `<= 77` qubits, and we do not know whether a `T-depth = 10` circuit with `<= 77` qubits exists under a different decomposition or uncomputation strategy. An unpublished 75-qubit depth-12 variant remains our best low-qubit depth point.

## Tools and compute

- **AI help:** Codex with GPT-6.3 Astra developed the table, coin-tree comparator, `gf_select` and the alias-packing framework. Grok Bot developed the 4-layer fusion, the spin-mask grouping and the Layer-3/Layer-4 scratch balancing, and ran the official verifier. The shift and weights come from `h4-reto-44`, where gpt-6.3-astra was also consulted through the OpenAI API; no API calls were made for the depth-10 construction.
- **Libraries:** Python 3.12 with the repository's unmodified `verify/block_encoding.py`, `verify/verify.py`, `verify/frontier.py`, NumPy, SciPy, and mpmath.
- **Compute:** Under 15 CPU-minutes total on a shared Linux box (capped at 2 threads, `nice -n 15`).
- **Attribution:** Builds on the Pauli-orbit framework of `h4-chain-pauli-orbits` (@CYBELYSIA, Apache-2.0) and shares the shift and paired-table framework of `h4-reto-44` (@Sasatds, open PR #580, unmerged).

## Reproduction

Save the self-contained script below as `reproduce.py` and run `python3 reproduce.py <repo_root> circuit.txt` (where `<repo_root>` is a checkout of this repository). It imports only `verify/block_encoding.py`, writes `circuit.txt` (41,129 bytes) with exact SHA-256 `15e95239437bb1a7adfe9501f8337a1e55d3c2dadbdb9d4a7678540ca224e210`, and verifies with `python3 verify/verify.py submissions/h4-reto-d10-154q`.

```python
#!/usr/bin/env python3
"""Self-contained builder for h4-reto-d10-154q. Usage: python3 reproduce.py <repo_root> [out.txt]"""
import hashlib, pathlib, sys
from collections import Counter, defaultdict
from functools import reduce
from itertools import combinations
from operator import xor

repo = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(".")
out_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("circuit.txt")
sys.path.insert(0, str(repo / "verify"))
import block_encoding as be

ONE = 65535
X4 = [43690, 52428, 61680, 65280]
TABLE = sorted([
    (69672, 768, 69672, 12), (67584, 2560, 67584, 2), (74320, 73808, 768, 14), (66053, 74812, 66053, 2),
    (14404, 81473, 7188, 4), (14404, 74064, 7188, 2), (3594, 5154, 3594, 2), (28752, 18552, 1280, 2),
    (2304, 73984, 3072, 11), (3594, 6939, 3594, 1), (2304, 75776, 3072, 1), (73808, 15425, 73808, 1),
    (7188, 5160, 7188, 1), (768, 74240, 768, 11), (14404, 6212, 7188, 3), (66570, 783, 66570, 3),
], key=lambda t: t[3] % 2)
N_REL = [4382, 26895, 43365]
OFFSET = 8464
SPINPLAN = [
    ([0, 0, 0, 0, 0, 0, 0, 0, 0, 17, 20, 17, 0, 17, 0, 0], [(6696, 21930, 17), (36912, 21930, 5)]),
    ([40, 40, 0, 0, 0, 40, 0, 0, 0, 40, 40, 40, 40, 40, 0, 0], [(4297, 52275, 40)]),
]
CAPS = [1, 1, 1, 1, 0, 0, 0, 1, 0, 2, 0]
PAIRS = [(0, 6), (1, 7), (2, 4), (3, 5)]

def bit(i): return 1 << i
def ids(x):
    while x:
        t = x & -x; yield t.bit_length() - 1; x ^= t
def xs(it): return reduce(xor, it, 0)
def pick(L, m): return xs(L[i] for i in ids(m))
def tr(L, n): return [sum((x >> i & 1) << j for j, x in enumerate(L)) for i in range(n)]

class Span:
    def __init__(self, l=()):
        self.b = {}; self.g = []
        for x in l: self.add(x)
    def red(self, x):
        m = 0
        while x:
            k = x.bit_length()
            if k not in self.b: break
            y, j = self.b[k]; x ^= y; m ^= j
        return x, m
    def add(self, x):
        y, m = self.red(x)
        if not y: return False
        self.b[y.bit_length()] = y, m ^ (1 << len(self.g)); self.g.append(x); return True
    def __contains__(self, x): return not self.red(x)[0]
    def __call__(self, x):
        y, m = self.red(x)
        if y: raise ValueError(hex(x))
        return m
    def lin(self): return (pick(self.g, m) for m in range(1 << len(self.g)))

def syn(x, N): return sum(((x & r).bit_count() % 2) << j for j, r in enumerate(N))

def products(N):
    W = Span([ONE] + X4); res = []
    for _ in range(2):
        L = [pick(W.g[1:], i) for i in sorted(range(1, 1 << (len(W.g) - 1)), key=int.bit_count)]
        pairs = []
        for x, y in combinations(L, 2):
            if not syn(x & y, N) and W.add(x & y):
                pairs.append((x, y))
                if len(W.g) == 16 - len(N): break
        res.append(pairs)
    return res, W

def gf_select(A, P, D, N, W):
    B = Span(); groups = []
    for L in (P, D):
        rows = [t ^ L[0] for t in L]; Ri = Span(rows); V = Ri.g
        for x in V: B.add(x)
        groups.append((L[0], tr([Ri(x) for x in rows], len(V))))
    S = tr([B(pick(A, r)) for r in N], len(B.g)); out = []
    for c, E in groups:
        needed = S[:len(E)]; S = S[len(E):]; helpers = []; U = Span()
        for m in sorted(range(1, 1 << len(E)), key=int.bit_count):
            if m in U: continue
            e = pick(E, m); s = pick(needed, m); Z = Span(); pool = []
            for w in W.g:
                if Z.add(syn(e & w, N)): pool.append(w)
            if s in Z: U.add(m); helpers.append((e, pick(pool, Z(s))))
        out.append([c, helpers, U])
    off = 0
    for c, H, U in out:
        for i, h in enumerate(H):
            H[i] = (*h, xs(v for j, v in enumerate(B.g[off:off + len(H)]) if U(1 << j) >> i & 1))
        off += len(H)
    A = A.copy()
    for c, H, U in out:
        for e, w, v in H:
            for j in ids(e & w): A[j] ^= v
    return A, [(c, H) for c, H, U in out]

def indep(L):
    B = {}; out = []; m = []
    for x in L:
        y = x; t = 0
        while y:
            i = y.bit_length() - 1
            if i not in B:
                out.append(x); t ^= bit(len(out) - 1); B[i] = y, t; t = bit(len(out) - 1); break
            z, aa = B[i]; y ^= z; t ^= aa
        m.append(t)
    return out, m

def split_early_late(L, cut, C, cap):
    late_mask = ~((1 << cut) - 1) & ~C; piv = {}; early_raw = []
    for x in L:
        v = x & ~C; lp = v & late_mask; cur = v
        while lp:
            i = lp.bit_length() - 1
            if i not in piv: piv[i] = (lp, cur); break
            plp, pv = piv[i]; lp ^= plp; cur ^= pv
        else:
            if cur: early_raw.append(cur)
    eb, _ = indep(early_raw)
    full_b, _ = indep(eb + [x & ~C for x in L])
    return eb[:cap], full_b[len(eb):] + eb[cap:]

def target_masks():
    y_m = [bit(2 * i) | bit(2 * i + 1) for i in range(4)]
    b_m = [bit(8 + 2 * i) | bit(8 + 2 * i + 1) | bit(2 * i) for i in range(4)]
    xr = [bit(i) | bit(j) for i, j in PAIRS[:2]]
    cp = [bit(8 + i) | bit(8 + j) | y_m[j // 2] for i, j in PAIRS]
    return [y_m[:3] + b_m, xr + cp, [y_m[0] ^ y_m[3], b_m[0] ^ b_m[3], b_m[1] ^ b_m[2]]]

TMASKS = target_masks()
def proj_vec(v16, ml): return sum(bit(i) for i, m in enumerate(ml) if (v16 & m).bit_count() & 1)

def build(NQ=154):
    a, b, j, k = map(list, zip(*TABLE))
    A0 = [x & ONE for x in a]
    P0 = [(a[i] ^ j[i]) & ONE | ((k[i] > 8) << 16) for i in range(16)]
    D0 = [(a[i] ^ b[i]) & ONE for i in range(16)]
    layers, Wspan = products(N_REL)
    res, plans = gf_select(A0, P0, D0, N_REL, Wspan)
    ops = []; undo = []; nq = 21; C = bit(300)
    def apply(M): ops.extend(M); undo.extend(M)
    def expose(L, last):
        M = []; p = []; scratch = NQ - 1; L = L.copy()
        for ij, x in enumerate(L):
            avail = x & ~(sum(bit(q) for q in p) | C)
            if avail: q = next(ids(avail))
            else: q = scratch; scratch -= 1
            p.append(q); delta = x & ~bit(q)
            for aa in ids(delta): M.append(('X', q) if aa == 300 else ('CNOT', aa, q))
            for kk in range(ij + 1, len(L)):
                if L[kk] & bit(q): L[kk] ^= delta
        return M, p

    ALL8 = (1 << 8192) - 1
    INP8 = [sum(1 << jj for jj in range(8192) if jj >> i & 1) for i in range(13)]
    def pack_sym(L_pairs, nq_cur):
        vv = [0] * max(nq_cur, 301); vv[:13] = INP8; vv[300] = ALL8
        for g, *q in ops:
            if g == 'X': vv[q[0]] ^= ALL8
            elif g == 'CNOT': vv[q[1]] ^= vv[q[0]]
            elif g == 'AND': vv[q[2]] = vv[q[0]] & vv[q[1]]
        inp = [300, *range(13), *range(21, nq_cur)]; b_map = {}
        def add_b(x, t):
            while x:
                kb = x.bit_length()
                if kb not in b_map: b_map[kb] = (x, t); return False, t
                y_, m_ = b_map[kb]; x ^= y_; t ^= m_
            return True, t
        for i in inp: add_b(vv[i], 1 << i)
        ac = {}; SO = 301
        def aliases(ym):
            if ym in ac: return ac[ym]
            yv = xs(vv[i] for i in ids(ym)); giv = b_map.copy(); ch = []
            for i in inp:
                ok, z = add_b(yv & vv[i], 1 << (i + SO))
                if ok:
                    aa = z >> SO; mm = z & ((1 << SO) - 1)
                    if aa != C: ch.append((aa, mm))
            b_map.clear(); b_map.update(giv); ac[ym] = ch; return ch
        freq = Counter(z & ~C for pair in L_pairs for z in pair)
        ori = [(w, c) if freq[w & ~C] > freq[c & ~C] else (c, w) for c, w in L_pairs]
        alt = [aliases(w) for c, w in ori]
        B = Span([w & ~C for c, w in ori]); out_p = list(ori); off = [0] * len(ori)
        for i in sorted(range(len(ori)), key=lambda i: len(alt[i])):
            c, w = ori[i]
            for aa, mm in [(0, 0)] + alt[i]:
                if B.add((c ^ aa) & ~C): out_p[i] = (c ^ aa, w); off[i] = mm; break
        for _ in range(3):
            imp = False
            for jj in range(len(out_p)):
                qsp = Span([z & ~C for idx, pair in enumerate(out_p) if idx != jj for z in pair])
                cn = len(B.g)
                if cn >= len(qsp.g) + 2: continue
                for c_, w_ in (out_p[jj], out_p[jj][::-1]):
                    if (w_ & ~C) in qsp: continue
                    for aa, mm in aliases(w_):
                        ca = (c_ ^ aa) & ~C
                        if ca not in qsp and (ca ^ (w_ & ~C)) not in qsp:
                            out_p[jj] = (c_ ^ aa, w_); off[jj] ^= mm
                            B = Span([z & ~C for pair in out_p for z in pair]); imp = True; break
                    if len(B.g) > cn: break
            if not imp: break
        return out_p, off

    def layer(pairs, pack_it=False):
        nonlocal nq
        shift = [0] * len(pairs)
        if pack_it: pairs, shift = pack_sym(pairs, nq)
        L = sum(([x, y] for x, y in pairs), []); N_new = nq + len(pairs)
        M, p = expose(L, N_new); apply(M)
        apply([('AND', p[2 * i], p[2 * i + 1], nq + i) for i in range(len(pairs))])
        apply(M[::-1]); out = [bit(i) ^ mm for i, mm in zip(range(nq, N_new), shift)]; nq = N_new
        return out

    def phase(*args):
        M, p = expose(list(args), nq); ops.extend(M + [('Z' if len(p) == 1 else 'CZ', *p)] + M[::-1])

    addr = list(map(bit, range(4))); h = bit(4); u, d, s, r = map(bit, range(9, 13))
    V = Span([ONE] + X4); lines = [C] + addr
    val = lambda t: pick(lines, V(t))
    def lookup_part(pairs, extra):
        out = layer([(val(x), val(y)) for x, y in pairs] + extra)
        for (x, y), t_ in zip(pairs, out): V.add(x & y); lines.append(t_)
        return out[len(pairs):]

    K = tr([min(t, 16 - t) for t in k], 4)
    wts = [((K[0] >> i & 1) + (K[1] >> i & 1) * 2 + (K[2] >> i & 1) * 4 + (K[3] >> i & 1) * 8) for i in range(16)]
    wts = [w if w <= 4 else (5 if w == 5 else 0) for w in wts]
    L0 = sum((int(x in (1, 3, 5)) << i) for i, x in enumerate(wts))
    t0_and, nh_c3, sr, c12, su, sd, ru, rd = lookup_part(layers[0], [
        (val(L0), val(L0) ^ bit(5)), (h ^ C, bit(8)), (s, r), (bit(6), bit(7)), (s, u), (s, d), (r, u), (r, d)])
    mw = [sum((x == i) << jj for jj, x in enumerate(wts)) for i in range(6)]
    ca = next(x for x in V.lin() if (x & 255) == mw[4])
    cb = next(x for x in V.lin() if (x & mw[4]) == mw[4] and (x & 65280) == (mw[3] ^ mw[5]))
    tree, sru, srd = lookup_part(layers[1], [(t0_and ^ bit(6) ^ val(ca), c12 ^ val(cb)), (sr, u), (sr, d)])
    cut_l2 = nq
    L_k2 = val(OFFSET); over = val(sum((int(t > 8) << i) for i, t in enumerate(k)))
    base_v = list(map(val, tr(res, 17))); c_p, H_p = plans[0]; c_q, H_q = plans[1]
    sp_list = [(bs, e, w_, v) for bs, (adj, B) in enumerate(SPINPLAN) for e, w_, v in B]
    sp_c_groups = [[] for _ in range(3)]
    for ci in range(3):
        bk = defaultdict(int)
        for bs, e, w_, v in sp_list:
            pv = proj_vec(v << 8, TMASKS[ci])
            if pv: bk[(bs, w_, pv)] ^= e
        sp_c_groups[ci] = [(bs, ex, w_, pv) for (bs, w_, pv), ex in bk.items() if ex]
    ctrl_list = [s, r, sr]; ctrl_ud = [(su, sd), (ru, rd), (sru, srd)]
    q_proj = []
    for ci in range(3):
        dif_p = [proj_vec((a[i] ^ b[i]) & ONE, TMASKS[ci]) for i in range(16)]
        off_p = [0] * 16
        for e, w_, v in H_q:
            pv = proj_vec(v, TMASKS[ci])
            for ii in ids(e & w_): off_p[ii] ^= pv
        adj_p, sol = gf_select(off_p, [0] * 16, dif_p, N_REL, Wspan)
        q_proj.append((sol[1][0], sol[1][1], [val(col) for col in tr(adj_p, len(TMASKS[ci]))]))
    ux_const = [((base_v[i] ^ val(tr(SPINPLAN[i % 2][0], 8)[i])) & C) != 0 for i in range(8)]
    ux_start = [([u, d][i % 2] if ux_const[i] else 0) for i in range(8)]

    sym_pc = [bit(cut_l2 + i) for i in range(len(H_p))]
    sym_P = [(h if c_p >> i & 1 else 0) ^ xs(t_ for t_, (_, _, v) in zip(sym_pc, H_p) if v >> i & 1) for i in range(17)]
    sym_flag = bit(cut_l2 + len(H_p)) ^ over ^ sym_P[16] ^ base_v[16]
    ci_cap = 0; ud_eb = []; sym_ud = [0] * 8
    for bs, (adj, _) in enumerate(SPINPLAN):
        terms = [x ^ y ^ val(w_) for x, y, w_ in zip(base_v, sym_P, tr(adj, 8))][bs::2]
        for jj in range(4): sym_ud[2 * jj + bs] = terms[jj] & ~C
        eb, _ = split_early_late(terms, cut_l2, C, CAPS[ci_cap]); ci_cap += 1; ud_eb.append(eb)
    c_ud_eb = []; bp_eb = []; sxz = [base_v[i] ^ sym_P[i] for i in range(16)]
    for ci in range(3):
        row = []
        for bs in range(2):
            pt = [xs(sym_ud[2 * jj + bs] for jj in range(4) if m & bit(8 + 2 * jj + bs)) for m in TMASKS[ci]]
            eb, _ = split_early_late(pt, cut_l2, C, CAPS[ci_cap]); ci_cap += 1; row.append(eb)
        c_ud_eb.append(row)
    for ci in range(3):
        c0_p, _, adj_w = q_proj[ci]
        t0 = [xs(sxz[ii] for ii in ids(m)) ^ adj_w[ti] ^ (sym_flag if c0_p >> ti & 1 else 0) for ti, m in enumerate(TMASKS[ci])]
        eb, _ = split_early_late(t0, cut_l2, C, CAPS[ci_cap]); ci_cap += 1; bp_eb.append(eb)

    l3 = [(val(e), val(w_) ^ h) for e, w_, v in H_p]
    idx_flag = len(l3); l3.append((nh_c3, tree ^ L_k2))
    idx_sp_ud = len(l3)
    for bs, e, w_, v in sp_list: l3.append(([u, d][bs], val(e)))
    q_pre = {}
    for ci, ctrl in enumerate(ctrl_list):
        for ki, (ee, ww, vv) in enumerate(q_proj[ci][1]):
            q_pre[(ci, ki)] = len(l3); l3.append((ctrl, val(ee)))
    sp_pre = {}
    for ci in range(3):
        for gi, (bs, ex, w_, pv) in enumerate(sp_c_groups[ci]):
            sp_pre[(ci, gi)] = len(l3); l3.append((ctrl_ud[ci][bs], val(ex)))
    ud_ei = []
    for bs, eb in enumerate(ud_eb):
        st = len(l3); l3.extend(([u, d][bs], vv) for vv in eb); ud_ei.append((st, len(eb)))
    cud_ei = []
    for ci in range(3):
        row = []
        for bs in range(2):
            eb = c_ud_eb[ci][bs]; st = len(l3); l3.extend((ctrl_ud[ci][bs], vv) for vv in eb); row.append((st, len(eb)))
        cud_ei.append(row)
    bp_ei = []
    for ci, ctrl in enumerate(ctrl_list):
        eb = bp_eb[ci]; st = len(l3); l3.extend((ctrl, vv) for vv in eb); bp_ei.append((st, len(eb)))

    l3_out = layer(l3, pack_it=True)
    pc = l3_out[:len(H_p)]
    P = [(h if c_p >> i & 1 else 0) ^ xs(t_ for t_, (_, _, v) in zip(pc, H_p) if v >> i & 1) for i in range(17)]
    flag = l3_out[idx_flag] ^ over ^ P[16] ^ base_v[16]

    def express(La, eb):
        fb, _ = indep(eb + [x & ~C for x in La]); lb = fb[len(eb):]; B = {}
        for ib, bv in enumerate(fb):
            y = bv; t = bit(ib)
            while y:
                i = y.bit_length() - 1
                if i not in B: B[i] = (y, t); break
                z, aa = B[i]; y ^= z; t ^= aa
        codes = []
        for x in La:
            y = x & ~C; t = 0
            while y: i = y.bit_length() - 1; z, aa = B[i]; y ^= z; t ^= aa
            codes.append(t)
        return lb, codes

    l4 = [(val(e), val(w_) ^ flag) for e, w_, v in H_q]
    idx_ux_sp = len(l4)
    for si, (bs, e, w_, v) in enumerate(sp_list): l4.append((l3_out[idx_sp_ud + si], flag ^ val(w_)))
    ud_ls = []; ud_t8 = [0] * 8
    for bs, (adj, _) in enumerate(SPINPLAN):
        terms = [x ^ y ^ val(w_) for x, y, w_ in zip(base_v, P, tr(adj, 8))][bs::2]
        for jj in range(4): ud_t8[2 * jj + bs] = terms[jj] & ~C
        lb, codes = express(terms, ud_eb[bs]); st = len(l4); l4.extend(([u, d][bs], vv) for vv in lb)
        ud_ls.append((st, len(lb), codes))
    cq_i = {}; csp_i = {}; cud_ls = []; bp_ls = []; xz0 = [base_v[i] ^ P[i] for i in range(16)]
    for ci, ctrl in enumerate(ctrl_list):
        c0_p, items, adj_w = q_proj[ci]
        for ki, (ee, ww, vv) in enumerate(items):
            cq_i[(ci, ki)] = len(l4); l4.append((l3_out[q_pre[(ci, ki)]], flag ^ val(ww)))
        for gi, (bs, ex, w_, pv) in enumerate(sp_c_groups[ci]):
            csp_i[(ci, gi)] = len(l4); l4.append((l3_out[sp_pre[(ci, gi)]], flag ^ val(w_)))
        uci = []
        for bs in range(2):
            pt = [xs(ud_t8[2 * jj + bs] for jj in range(4) if m & bit(8 + 2 * jj + bs)) for m in TMASKS[ci]]
            lb, codes = express(pt, c_ud_eb[ci][bs]); st = len(l4); l4.extend((ctrl_ud[ci][bs], vv) for vv in lb)
            uci.append((st, len(lb), codes))
        cud_ls.append(uci)
        t0 = []; uxf = []
        for ti, m in enumerate(TMASKS[ci]):
            t0.append(xs(xz0[ii] for ii in ids(m)) ^ adj_w[ti] ^ (flag if c0_p >> ti & 1 else 0))
            uxf.append(xs(ctrl_ud[ci][i % 2] for i in range(8) if (m & bit(8 + i)) and ux_const[i]))
        lb, codes = express(t0, bp_eb[ci]); st = len(l4); l4.extend((ctrl, vv) for vv in lb)
        bp_ls.append((st, len(lb), codes, t0, uxf))

    l4_out = layer(l4, pack_it=True)
    qc = l4_out[:len(H_q)]
    Q = [(flag if c_q >> i & 1 else 0) ^ xs(t_ for t_, (_, _, v) in zip(qc, H_q) if v >> i & 1) for i in range(17)]
    UX = list(ux_start)
    for si, (bs, e, w_, v) in enumerate(sp_list):
        for i in range(8):
            if v >> i & 1: UX[i] ^= l4_out[idx_ux_sp + si]
    for bs in range(2):
        ste, lne = ud_ei[bs]; stl, lnl, codes = ud_ls[bs]
        cw = l3_out[ste:ste + lne] + l4_out[stl:stl + lnl]
        for jj in range(4): UX[2 * jj + bs] ^= xs(cw[kk] for kk in ids(codes[jj]))

    patterns = [x * 0x100010001 for x in V.g] + [ONE << 16, ONE << 32]; wires = lines + [h, flag]
    for (_, H), outs, sh in zip(plans, (pc, qc), (16, 32)):
        for (e, w_, _), t_ in zip(H, outs):
            patterns.append((e & w_) * 0x100010001 ^ (e << sh)); wires.append(t_)
    target = sum((t_ >> 16) << i for i, t_ in enumerate(a + j + b))
    used = Span(); gates = []
    for i, x in enumerate(patterns):
        if used.add(x): gates.append((wires[i],))
    for i, rr in combinations(range(len(wires)), 2):
        if used.add(patterns[i] & patterns[rr]): gates.append((wires[i], wires[rr]))
    for q in ids(used(target)): phase(*gates[q])

    X = [x ^ y ^ z for x, y, z in zip(base_v, P, Q)][:16]; x, z = X[:8], X[8:]
    for i in range(8):
        z[i] ^= UX[i]
        for jj in range(i % 2, i, 2): phase(UX[i], x[jj])

    res_all = []
    for ci, ctrl in enumerate(ctrl_list):
        nt = len(TMASKS[ci]); out_c = [0] * nt
        ste, lne = bp_ei[ci]; stl, lnl, codes, Lt, uxf = bp_ls[ci]
        bw = l3_out[ste:ste + lne] + l4_out[stl:stl + lnl]
        for i in range(nt): out_c[i] ^= xs(bw[kk] for kk in ids(codes[i])) ^ (ctrl if Lt[i] & C else 0) ^ uxf[i]
        for ki, (ee, ww, vv) in enumerate(q_proj[ci][1]):
            for i in range(nt):
                if vv >> i & 1: out_c[i] ^= l4_out[cq_i[(ci, ki)]]
        for gi, (bs, ex, w_, pv) in enumerate(sp_c_groups[ci]):
            for i in range(nt):
                if pv >> i & 1: out_c[i] ^= l4_out[csp_i[(ci, gi)]]
        for bs in range(2):
            ste, lne = cud_ei[ci][bs]; stl, lnl, ucodes = cud_ls[ci][bs]
            uw = l3_out[ste:ste + lne] + l4_out[stl:stl + lnl]
            for i in range(nt): out_c[i] ^= xs(uw[kk] for kk in ids(ucodes[i]))
        res_all.append(out_c)

    rs, rr, rsr = res_all; sy = rs[:3] + [xs(rs[:3])]; sbeta = rs[3:]
    rx = rr[:2] * 2; rcomp = rr[2:]; srd_o = rsr[0]; srbeta = rsr[1:]
    y = [x[i] ^ x[i + 1] for i in range(0, 8, 2)]
    for i in range(4): phase(x[2 * i], s ^ sy[i])
    rd_p = rx[0] ^ rx[1]; phase(rd_p); phase(r ^ rd_p, y[0] ^ y[1])
    for l, (i, jj) in enumerate(PAIRS):
        for mm in (i, jj):
            x[mm] ^= sy[mm // 2] ^ rx[l] ^ srd_o
            z[mm] ^= sbeta[mm // 2] ^ rcomp[l] ^ srbeta[l // 2] ^ (rd_p if mm == jj else 0) ^ ((sy[mm // 2] ^ srd_o) if mm % 2 else 0)

    Bf, mf = indep(z + x); Mf, pf = expose(Bf, nq); apply(Mf)
    ops.append(('SCOPE', tuple(pf)))
    for i, tv in enumerate(mf):
        for li in ids(tv): ops.append(('CZ' if i < 8 else 'CNOT', pf[li], 13 + i % 8))
    ops.append(('ENDSCOPE',))
    H_ops = [('H', i) for i in range(13)]
    return dict(n=NQ, block=list(range(13)), system=list(range(13, 21)), pg=[], ops=H_ops + ops + be.inverse_ops(undo) + H_ops)

a_, b_, c_, d_, e_, f_ = -0.08380403520580533, 0.00928019455436631, -0.0019209678087585605, -0.002414259170322486, -0.2392440990740855, 0.012376583763924628
DEC = dict(alpha=3.453383773620739, family='parallel-orbits', parameters=dict(coin_bits=4), shift=dict(
    f=[0.3238230752648413, 5.364138691074369e-05, 0.0], f_at_electrons=0.32403764081248426,
    o=dict(constant=0.6242105241139824, one_body=[[a_, b_, c_, d_], [b_, e_, f_, c_], [c_, f_, e_, b_], [d_, c_, b_, a_]])))
text = be.dumps('block-encoding.h4-chain-sto3g-8q-delta1e-2', build(154), DEC)
out_path.write_text(text)
print(hashlib.sha256(text.encode('ascii')).hexdigest(), len(text))
```

## Results and tradeoffs

- **Verified resources (`verify/verify.py`):** `T = 768` (96 `AND` + 96 `ANDDG`), `alpha x T = 2652.1987`, **`T-depth = 10`**, `logical_qubits = 154` (all 154 actively used, within the 2000-qubit cap), certified spectral error `0.0098406354 Ha` (within `0.01 Ha`), `leakage = 0.0`, `mpmath_recheck.passed = true`.
- **Frontier impact (`verify/frontier.py` replay, 5% bar):** Qualifies as a **`significant_record`** (`board_advancing = True`, advancing on `alpha_x_t` and `t_depth`) both against `main` alone and when replayed behind `h4-reto-44` (open PR #580, unmerged) and behind an unpublished 75-qubit depth-12 variant. Compared to the reflected double-factorized baseline (`baseline-be-h4-chain-8q-df-reflected`, 159 qubits, `alpha x T = 36649.64`, `T-depth = 2311`), it reduces `alpha x T` by 13.8x, `T-depth` by 231x, and uses 5 fewer qubits.
- **Tradeoff:** Compared to `h4-reto-44` (open PR #580, unmerged; `alpha x T = 1215.59`, `T-depth = 22`, 71 qubits), this entry costs **2.18x** the `alpha x T` and uses **154 qubits vs 71** (and **2.14x** the `alpha x T` and **154 vs 74** qubits compared to `h4-chain-pauli-orbits`, with `alpha x T = 1242.08`, `T-depth = 30`) in exchange for cutting `T-depth` to **10** with zero padding qubits.
