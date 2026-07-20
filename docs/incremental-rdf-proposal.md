# A native incremental partial-RDF backend for mosaic-materials — proposal

## Summary

`mosaic-materials` currently obtains its partial radial distribution functions
`g_ab(r)` from LAMMPS (`compute rdf` + a `run 1` recompute on every constraint
evaluation), while the downstream transform `g(r) → S(Q)/F(Q)/G(r)` and the χ²
are already native NumPy/Numba. Because the RMC cost must be evaluated for every
*proposed* move, and `compute rdf` is a **full all-pairs recompute** (the RDF
`r_max = min(cell)/2` makes its neighbour shell ~half the box, so the histogram
is effectively `O(N²)` per evaluation), the package repeatedly recomputes an
`O(N²)` observable to reflect a move that perturbed a single molecule.

This proposes a **native, transactional, move-local incremental partial-RDF
backend** that maintains the raw per-pair distance histograms as the sufficient
statistic and updates only the moved atoms' contributions per trial —
`O(mN)` per move instead of `O(N²)` — with a periodic full recompute for drift
control. It removes LAMMPS from the scattering path entirely, and it is a CPU
port of a pattern already built and validated in the sister package `irmof-gpu`
(`IncrementalScatteringState`, milestone M9-A). A reciprocal-space (FFT)
evaluator is proposed as the *full-recompute* path for large systems and as the
route to a future low-`Q`/diffuse observable — not as the per-move path.

We would like external review of: the exactness of the incremental update and
its normalisation; the transactional/rollback discipline and drift control;
the direct-vs-FFT choice for the full recompute; the triclinic/minimum-image and
NPT-volume-move handling; and the validation plan against the existing LAMMPS
`compute rdf` as the parity oracle.

---

## 1. Context: what mosaic-materials does today

`mosaic-materials` is an MIT-licensed hybrid reverse-Monte-Carlo (RMC) package
for fitting atomistic models to total-scattering data. LAMMPS (via
`pylammpsmpi`) holds the geometry and provides an energy term; MC moves
translate/rotate individual molecules (and a volume move for NPT). The scattering
constraints work as follows (validated from the source):

- **`RDFConstraint`** issues `compute {id} all rdf {n_bins} {pairs} cutoff
  {r_max}` with `r_max = min(cell)/2` and `bin_width = 0.02 Å`, and on each
  evaluation does `run 1` then `extract_compute` to pull the per-pair `g_ab(r)`
  into `state.rdf`. It is the only piece of the scattering pipeline on LAMMPS.
- **`StructureFactorConstraint`** transforms `g_ab(r) → S(Q)` natively:
  `partials = (g − 1) · rsum` with `rsum = r² dr · sinc(Qr)` (a precomputed
  sine-transform matrix), summed over pairs, then χ² against the data. Numba is
  used only for the analytic scale minimisation. `TotalRDFConstraint` similarly
  produces `G(r)/D(r)` natively.

So the transform, weighting, scale profiling, and χ² are **already native**. The
LAMMPS dependency and the cost bottleneck are both localised to the `g_ab(r)`
computation.

## 2. The problem, quantified

For a (near-)cubic box of side `L` with `N` atoms at number density `ρ`, the RDF
cutoff `r_max = L/2` gives a neighbour shell of volume `(4/3)π(L/2)³`, i.e. each
atom has

$$
\langle n_\text{neigh}\rangle = \tfrac{4}{3}\pi\!\left(\tfrac{L}{2}\right)^{3}\rho
= \tfrac{\pi}{6}\,L^3\rho = \tfrac{\pi}{6}\,N \approx 0.52\,N
$$

neighbours within `r_max` — essentially every other atom. The full partial
histogram is therefore `O(N²)`, and it is rebuilt on **every evaluated trial
move**. In an RMC run of millions of trials on a 10³–10⁴-atom box this is the
overwhelming cost, and it scales quadratically in system size exactly where large
boxes are needed to resolve long-range/diffuse correlations. A single trial move,
however, displaces one molecule (a handful of atoms), so all but `O(mN)` of that
`O(N²)` work is recomputing unchanged pair distances.

## 3. The incremental partial RDF

### 3.1 The sufficient statistic

Maintain the **raw per-pair count histograms** rather than the normalised
`g_ab(r)`:

$$
H_{ab}[k] = \#\{(i,j): i\in a,\ j\in b,\ i<j,\ r_{ij}\in \text{bin } k\},
$$

with minimum-image `r_{ij}` under the current (triclinic) cell, stored once per
physical pair on a **canonical unordered channel** `a ≤ b`. `H_{ab}` is the
sufficient statistic: the normalised partial follows at evaluation time from the
ideal-gas expectation (external-review-corrected form),

$$
g_{ab}[k] = \frac{(1+\delta_{ab})\,H_{ab}[k]}{N_a\,(N_b-\delta_{ab})\,f_k},
\qquad
f_k = \frac{V_k}{V},\quad V_k = \tfrac{4}{3}\pi\big(r_{k+1}^3 - r_k^3\big),
$$

i.e. `H/(N_a N_b f_k)` for `a≠b` and `2H/(N_a(N_a−1) f_k)` for `a=b` — a blanket
`½ N_a N_b` prefactor is wrong for unlike-species channels. This matches LAMMPS
`compute rdf` for **disjoint** species channels; the first API is restricted to
disjoint channels (one scattering-species ID per atom) to avoid LAMMPS's
overlapping-type-set correction. Shell volumes use the exact cubic-edge
difference above, not `4πr_k²Δr`. Keeping counts, not `g(r)`, is what makes the update
exact and additive — the same choice `irmof-gpu`'s M9-A makes with the raw KDE
density `[S,S,R]`.

### 3.2 The move-local update

For a trial move of the atom set `M` (one molecule) from `{r_i}` to `{r_i'}`, the
histogram changes only through pairs that include a moved atom:

$$
\Delta H_{ab}[k] =
  -\!\!\sum_{\substack{i\in M\cap a\\ j\notin M,\ j\in b}}\!\!\mathbb 1[r_{ij}\in k]
  \;+\!\!\sum_{\substack{i\in M\cap a\\ j\notin M,\ j\in b}}\!\!\mathbb 1[r'_{ij}\in k]
  \;+\;\Delta H^{\text{(int)}}_{ab}[k],
$$

where `ΔH^(int)` accounts for **moved–moved** pairs (both endpoints in `M`),
which must be counted **once**, not twice — the classic incremental double-count
trap (M9-A has an explicit test for it). Cost is `O(mN)` for the moved-vs-fixed
part (`m = |M|`) plus `O(m²)` for the internal part. With `r_max = L/2` the
moved-vs-fixed neighbour set is ~all atoms, so a **brute-force vectorised
distance** from the `m` moved atoms to all others (NumPy broadcasting) is the
right primitive — a cell list buys little when the shell is half the box. If a
user sets a small `r_max`, a cell list keyed to `r_max` recovers `O(m·n_neigh)`.

### 3.3 Transactional accept/reject

The engine evaluates χ² for every trial, so the update must be reversible:

1. Compute `ΔH_ab` for the trial (do **not** mutate `H_ab`).
2. Form the trial `g_ab(r)` (or propagate incrementally to `S(Q)`, §3.4),
   evaluate Δχ² through the existing transform, decide accept/reject.
3. **Commit** `H_ab += ΔH_ab` and the moved positions only on acceptance;
   on rejection leave every cache untouched.

Rejected moves must be bit-for-bit no-ops on the histogram — the same
transactional contract M9-A enforces and tests.

### 3.4 The transform is linear, so S(Q) is incrementally updatable too

Because `partials(Q) = ρ₀ · (g_ab − 1) · rsum` is **linear** in `g_ab`, and a
move changes `g_ab` in only the handful of bins touched by `ΔH_ab`, the partial
structure factor updates as

$$
\Delta S_{ab}(Q) = \rho_0\,\big(\Delta g_{ab}\big)\cdot \text{rsum},
$$

a sparse `(n_changed\_bins × n_Q)` product rather than the full
`(n_pairs·n_bins × n_Q)` matmul. So the cached `S(Q)` (and hence χ²) can be kept
current at the cost of the changed bins alone. This is optional — the full matmul
is already cheap — but it removes the last `O(n_bins·n_Q)` term from the per-move
path if profiling wants it.

### 3.5 Drift control (mandatory)

Incremental accumulators have one characteristic failure: a tiny error compounds
over millions of moves while every local test looks plausible. Mitigate exactly
as M9-A does — a **periodic full recompute** (`rebase()`) that rebuilds `H_ab`
from scratch and asserts agreement with the running histogram to a tolerance
(integer counts should agree *exactly*; any drift is a bug, not round-off) — and
keep the assertion enabled in validation runs.

### 3.6 NPT volume moves are global — recompute, don't patch

A volume move rescales **all** positions and the cell, changing every pair
distance, `r_max = min(cell)/2`, and the normalising density. It is not
move-local: handle it with a full recompute (and a re-bin if `r_max` changed),
which is rare enough not to matter. Flag it explicitly so it cannot silently go
through the incremental path.

## 4. The full-recompute path: direct vs reciprocal (FFT)

The `rebase()` and the initial-state evaluation need a from-scratch `H_ab`. Two
backends, chosen by size:

- **Direct** (`O(N²)`): the brute-force vectorised histogram — simplest, and the
  parity reference against LAMMPS `compute rdf`. Fine up to a few thousand atoms.
- **Reciprocal / FFT** (`O(N + M\log M)`): grid the per-species density, FFT, form
  `|Σ_a b_a ρ_a(k)|²`, shell-average `|k|→Q` to get `S(Q)` directly (the
  structure factor is the Fourier transform of the density); inverse-transform for
  `g(r)` if wanted. On CPU, `numpy.fft` suffices. This beats the `O(N²)` direct
  build for large boxes and is the natural route to a **low-`Q`/diffuse or
  single-crystal `S(Q)`** observable, where a real-space `r_max` cutoff is weakest.

The reciprocal route carries the caveats set out in the companion `irmof-gpu`
proposal (`report/reciprocal-scattering-proposal.md`): high `Q_max` forces a fine
mesh, and it cannot be cheaply patched per move — which is precisely why it is the
*full-recompute* backend here and the incremental histogram is the *per-move*
backend. The two coexist behind one interface.

## 5. Implementation approach

### 5.1 A drop-in native backend behind the existing interface

Add a native `IncrementalRDF` that produces `state.rdf` (the per-pair `g_ab(r)`
matrix) with the identical shape/normalisation LAMMPS returns, so
`StructureFactorConstraint` / `TotalRDFConstraint` are unchanged. Expose a switch
on `RDFConstraint` (or a sibling constraint):

- `backend="lammps"` — the current `compute rdf` path (default; the parity
  oracle);
- `backend="native"` — the incremental engine of this document;
- optionally `full_recompute="direct"|"fft"` for the rebase/initial path.

### 5.2 Positions and geometry

Maintain a native `float64` position array and the (triclinic) cell in the engine,
updated by the moves (which already know the moved atoms and their old/new
coordinates). Minimum-image displacements use the same prism/cell mosaic already
carries (`System.prism`, `System.cell`); this must be correct for skewed cells —
a dedicated test on a strongly sheared cell against a brute-force reference (the
`irmof-gpu` reciprocal-basis lesson). LAMMPS can remain the energy/geometry engine
or be decoupled later; the RDF no longer needs `run 1`.

### 5.3 Per-pair channels

Route distances to the correct `(a,b)` histogram via the element/type of each
atom (mosaic already builds `element_pairs`/`element_pair_patterns` and contiguous
type groups). `np.add.at`/`np.bincount` per pair channel; self-pairs excluded; the
`i<j` ordering and the `(2−δ_ab)` factor matched to LAMMPS' convention.

### 5.4 Performance primitive

For the default `r_max = L/2`, the per-move kernel is: broadcast the `m` moved
atoms against all `N` others, minimum-image, `‖·‖`, bin, subtract old / add new.
Vectorised NumPy is adequate; if it is ever the bottleneck, a small Numba
(`njit(parallel=True)`) kernel — mosaic already uses Numba — recovers C-like
speed with cache-friendly per-pair binning. No GPU required, per the brief.

### 5.5 Reuse the irmof-gpu M9-A design

`IncrementalScatteringState` already encodes the sufficient-statistic choice, the
moved–moved double-count handling, the transactional commit/rollback, and the
`rebase()` drift assertion, all tested. Porting the *logic* (not the Torch/GPU
substrate) keeps the two packages conceptually aligned and imports a validated
design rather than re-deriving it.

### 5.6 Validation plan (hard gates)

- **Parity vs LAMMPS `compute rdf`**: identical `g_ab(r)` (to the shared
  normalisation) on the same configuration, across all pair channels, cubic **and
  sheared** cells.
- **Incremental ≡ full**: after a long mixed accept/reject sequence, the running
  `H_ab` equals a fresh full recompute **exactly** (integer counts).
- **Rollback**: a rejected move leaves `H_ab`, `state.rdf`, and cached `S(Q)`
  bit-identical.
- **Double-count**: a move of a multi-atom molecule (moved–moved pairs present)
  matches the full recompute — the trap test.
- **Down-stream χ² parity**: the native path reproduces the LAMMPS-path χ² through
  the existing transform to the tolerance of the RDF parity.
- **FFT full-recompute parity**: the reciprocal `S(Q)` matches the direct build
  (and a Debye-sum reference on a small system), with the low-`Q`/finite-size
  behaviour characterised.

## 6. Pros and cons

**Pros.**

- `O(mN)`-per-move vs `O(N²)`-per-move — potentially ~`N×` on the dominant RMC
  cost; the difference between comfortable and painful at 10³–10⁴ atoms.
- Removes LAMMPS from the scattering path (the stated goal); no `run 1`, no
  `pylammpsmpi` round-trip per evaluation.
- Reuses mosaic's already-native transform/χ² and the validated M9-A logic.
- CPU-only, NumPy/Numba; no new heavy dependency.
- The linear transform makes even `S(Q)` incrementally updatable if wanted.
- Opt-in behind the existing interface; LAMMPS path stays as the parity oracle.

**Cons / risks.**

- Incremental-accumulator drift — mitigated by the mandatory `rebase()` and exact
  integer-count assertion, but it is real and must be gated, not trusted.
- A correctness surface (minimum image on skewed cells, moved–moved counting,
  exclusions, rollback-on-reject) that the LAMMPS black box handled for us.
- Volume/NPT moves fall back to full recompute (acceptable, but must be routed
  explicitly).
- Maintaining a native position array in sync with LAMMPS (if LAMMPS is retained
  for energy) adds a consistency invariant to test.
- The reciprocal full-recompute inherits the high-`Q_max` mesh caveat; it is a
  large-`N`/diffuse tool, not a universal replacement.

## 7. Questions for the reviewer

1. Is the raw-count sufficient statistic + move-local delta exact as stated, and
   is the normalisation to `g_ab(r)` matched to LAMMPS `compute rdf` (self-pair,
   `i<j`, `(2−δ_ab)`, shell-volume conventions)?
2. Is a periodic exact-count `rebase()` sufficient drift control for RMC runs of
   `10⁶`–`10⁸` moves, or is a stronger scheme warranted?
3. For the default `r_max = L/2` (shell ≈ half the box), is brute-force
   moved-vs-all the right primitive, and where is the crossover to a cell list as
   `r_max` shrinks?
4. Direct vs FFT for the full recompute at mosaic's sizes and `Q`-ranges — and is
   the FFT worth carrying purely for a future low-`Q`/diffuse observable?
5. Any hazard in the incremental path under the *global* nature of the
   scattering χ² (the same cross-term subtlety that affects parallel/batched
   moves), given RMC here is single-chain and serial?
6. Is decoupling the RDF from LAMMPS while retaining LAMMPS for energy the right
   intermediate, or should the whole state move native?

## 8. References

- McGreevy & Pusztai, *Reverse Monte Carlo simulation*, Mol. Simul. 1, 359
  (1988) — RMC and incremental scattering updates.
- Tucker, Keen, Dove, Goodwin, Hui, *RMCProfile*, J. Phys.: Condens. Matter 19,
  335218 (2007) — big-box total-scattering RMC; cached/incremental g(r).
- Gereben & Pusztai, on histogram vs direct RDF routes in RMC — the accounting
  conventions.
- Aoun, *fullrmc*, J. Comput. Chem. 37, 1102 (2016) — a modern RMC engine's move
  and update design.
- Keen, *J. Appl. Cryst.* 34, 172 (2001) — the total-scattering conventions the
  transform already follows.
- Frenkel & Smit, *Understanding Molecular Simulation* — `S(k)` as the Fourier
  transform of the density (the FFT full-recompute).
- Salacuse, Denton, Egelstaff, *Phys. Rev. E* 53, 2382 (1996) — finite-size
  effects in the FFT structure factor at low `Q`.
- `irmof-gpu` `IncrementalScatteringState` (milestone M9-A) — the validated
  transactional incremental design this ports.
