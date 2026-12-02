# Faster inversion of the deepest-tier blocks (experimental, 2 Dec 2026)

Branch `experimental/spectral-blocks`. Code: `src/nonmarkovian_neural_dynamics/spectral_blocks.py`,
tests: `tests/test_spectral_blocks.py`, benchmark: `benchmarks/heom_steady_state/spectral_blocks_bench.py`
→ `benchmarks/heom_steady_state/results/spectral_blocks.json` (cloud VM, 2 cores, one BLAS thread).

## Structure check

For every QuTiP generator tested (Anderson impurity; serial double dot, spinless d = 4 and
spinful d = 16), each deepest-tier block equals `L_S − g_j I` to ≤ 2e-15, with
`L_S = −i[H_S, ·]` and `g_j` the summed decay rates. Both new inverses are exact
(agreement with the dense inverse ≤ 1e-15; reconstructed solutions agree to ≤ 1e-14).

## Three ways to invert D

| Method | Setup | Apply | Storage | Needs |
|---|---|---|---|---|
| dense (current): `np.linalg.inv` of each d²×d² block | O(n d⁶) | sparse matvec | sparse (zeros survive) but a dense O(n d⁴) temporary | – |
| **sector**: connected components of the sparsity of `L_S` (symmetry sectors), inverted sector by sector, batched over ADOs | O(n Σ k_s³) | same sparse matvec | same sparse inverse, no dense temporary | nothing |
| **spectral**: one eigendecomposition of H_S, `X = U[(U†YU)/(−i(E_a−E_b)−g_j)]U†` | O(d³) + O(n d²) | O(n d³), matrix-free | O(n d²) | H_S |

Key finding: the O(d⁴) application cost assumed for the dense approach does not occur in
practice. In the occupation basis, conserved quantities (here particle numbers of ket and
bra) split `L_S` into small sectors (81 sectors of ≤ 16 states for d = 16, 9 of ≤ 4 for
d = 4), and the inverse inherits that sparsity (2 % of each 256 × 256 block is nonzero).
The dense approach therefore already applies a sparse inverse; what it wastes is the
O(d⁶) dense inversion during setup. A first version of the explicit spectral inverse
lost these exact zeros to rounding and made the direct solve 10× slower; it now drops
entries below 1e-13 of the maximum.

## Results (double dot)

| d | N_k | n | unknowns | setup dense / sector / spectral | GMRES end-to-end dense / sector / spectral | GMRES peak memory (incremental) | direct end-to-end dense / sector |
|---|---|---|---|---|---|---|---|
| 4 | 3 | 4 | 40,272 | 0.10 / 0.007 / 0.0008 s | 0.95 / 0.82 / 0.99 s | 30 / 33 / 28 MiB | 3.9 / 3.6 s |
| 4 | 3 | 5 | 110,160 | 0.24 / 0.016 / 0.0011 s | 5.0 / 3.9 / 5.3 s | 120 / 91 / 80 MiB | – |
| 16 | 1 | 2 | 35,072 | 0.92 / 0.019 / 0.0023 s | 1.14 / 0.49 / 0.92 s | 259 / 34 / 18 MiB | 0.90 / 0.13 s |
| 16 | 2 | 2 | 77,056 | 1.81 / 0.031 / 0.0022 s | 2.43 / 0.67 / 1.72 s | 590 / 55 / 25 MiB | 2.16 / 0.31 s |
| 16 | 1 | 3 | 178,432 | 3.88 / 0.077 / 0.0031 s | 8.28 / 6.86 / 6.85 s | 1182 / 157 / 83 MiB | 19.1 / 21.6 s |

- **Sector** is the best general choice for these models: setup 15–60× faster than
  dense, identical sparse inverse and apply cost, end-to-end GMRES up to 3.6× faster and
  direct solves up to 7× faster at d = 16 when the block inversion dominated; peak
  memory 7–11× lower. When the factorisation dominates (d = 16, depth 3) it gives no gain.
- **Spectral** has the cheapest setup and the lowest memory, but in Python each
  application is 2–5× slower than the sparse matvec (it does O(d³) dense work where the
  symmetry-sparse inverse needs less), and restarted GMRES(100) took 30–60 % more
  iterations with it at d = 16 although both operators agree to 1e-15 — a sign that the
  restarted iteration is sensitive to rounding there, not a property of the method. Its
  natural use is systems without conserved quantities in the chosen basis (large
  sectors), or when memory is the constraint.
- Recommendation: use the sector inverse by default, fall back to spectral when the
  largest sector exceeds a threshold (e.g. d²/4), keep dense only as a reference.

Not yet done: the same in Julia (HEOMTierElimination.jl), a case without particle-number
conservation (only parity), and timing the dense/sector/spectral choice inside the
preconditioned solver.
