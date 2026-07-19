# mosaic-materials — V1 native incremental partial-RDF backend (implementer spec)

## Context

Replace the LAMMPS `compute rdf` backend in `mosaic-materials` with a native,
transactional, move-local partial-RDF engine. The transform (`g(r)→S(Q)`),
weighting, scale profiling, and χ² are already native NumPy/Numba
(`constraints/total_scattering.py`); only `g_ab(r)` is on LAMMPS
(`constraints/rdf.py`, via `compute rdf` + `run 1` on every evaluation), and it is
a full recompute per trial. Design and prior art are in
`docs/incremental-rdf-proposal.md`; this spec is the **narrowed V1** an external
review converged on. Build exactly this scope — no more.

**Do not** implement the FFT/reciprocal path, a persistently-updated floating-point
`S(Q)` cache, or sparse-bin propagation in V1. They are deferred and, in the FFT's
case, cannot serve as an exact rebase (below).

## Scope of V1

Supported: **local molecular moves** (translate / rotate / translate-rotate) and
**isotropic volume moves** (full rebuild). Every other state change —
type/species swap, insertion/deletion, topology or exclusion change, molecular
membership change, isotopic substitution, general cell shear — must **fail loudly**
rather than silently entering the local-move path.

## 1. State: the integer histogram

Maintain `int64` raw count histograms on **canonical unordered channels** `a ≤ b`,
one physical pair counted once:

```
H_ab[k] = #{ i<j : {species(i),species(j)} = {a,b}, r_ij ∈ [r_k, r_{k+1}) }
```

`H` is the sufficient statistic given: species populations `N_a`, cell volume `V`,
fixed bin edges, the pair-channel map, and the pair-inclusion policy. Normalise at
evaluation time:

```
g_ab[k] = (1 + δ_ab) · H_ab[k] / ( N_a · (N_b − δ_ab) · f_k )
f_k = V_k / V,   V_k = (4π/3)(r_{k+1}³ − r_k³)
```

— i.e. `H/(N_a N_b f_k)` for `a≠b`, `2H/(N_a(N_a−1) f_k)` for `a=b`. A blanket
`½N_aN_b` prefactor is **wrong** for unlike channels. Shell volumes use the exact
cubic-edge difference, **not** `4πr_k²Δr`.

**Species, not LAMMPS types.** Assign each atom exactly one scattering-species ID
(several LAMMPS types may map to one species). Expose only **disjoint** species
channels in V1 — this avoids LAMMPS's overlapping-type-set overlap correction and
is scientifically clearer.

**Bins are frozen for the whole Markov chain**: fix `bin_width`, `r_max`, the bin
edges, and `n_bins` at initialisation. Bins are `[r_k, r_{k+1})`; `r = r_max` is
excluded. Do **not** let `r_max = ½·min(cell)` float under NPT (it would change
`n_bins`, the transform matrix, and the number of χ² residuals). Choose `r_max`
to stay geometrically valid across the allowed volume range; a cell move that
violates it **raises** (see §4). That is a deliberate policy, not a shortcut:
auto-rejecting such moves would silently impose a hard wall in V and bias the
NPT ensemble, whereas a crash forces the user to choose an `r_max` with margin
for the intended volume range.

## 2. The move-local update

For a trial move of atom set `M` (`m = |M|`), decompose the affected pairs into two
**disjoint** sets and difference old vs new — do not "correct a double-counted
loop":

```
P_cross    = M × F,           F = {1..N} \ M
P_internal = { {i,j} : i,j ∈ M, i<j }

ΔH = (H_cross^new − H_cross^old) + (H_internal^new − H_internal^old)
```

Route each pair by the sorted species tuple `(min, max)`. For a rigid
translation/rotation the internal distances are invariant, so the internal term is
zero — but **compute it anyway** in V1: it is cheap (`O(m²)`), supports flexible
moves, and catches rigidity violations. Cost is `Θ(mN + m²)`, i.e. `Θ(mN)` for
`m ≪ N`. The update is **exact** for fixed cell/bins/species/inclusion rules —
not an approximation of the global objective.

Performance primitive: for `r_max ≈ L/2` the cross set is ~all atoms, so a
vectorised `m×N` broadcast (NumPy, or a small `njit(parallel=True)` kernel with
per-pair binning) is right. A cell list only pays as the retained spatial fraction
`4πr_max³/3L³` gets small (0.52 at `L/2`, 0.065 at `L/4`) — gate that on a
benchmark, not on `N`.

## 3. Transactional accept/reject (owned at the sampler level)

The two-phase commit must sit **above** the RDF constraint and wrap **all**
participating state:

1. Preserve committed positions, cell, `H`, and every derived cache.
2. Compute the proposal-local `ΔH` **without mutating** anything.
3. Form the trial `g/S(Q)` and trial χ² (derive fresh from `H+ΔH`; see §5).
4. Get the energy term from LAMMPS.
5. One global accept/reject decision.
6. Commit **all** state together, or none.

A rejected move must be a bit-for-bit no-op on: `H`, positions, cell, LAMMPS
coordinates and image flags, cached `g`/`S`, fitted scale parameters, energy state,
and any neighbour-list validity flag. (Single-chain serial RMC: the global χ² is
fine because the whole trial curve is evaluated before the one decision. The
quadratic cross-term only bites if several proposals are scored against the same
base state and committed together — not done here.)

## 4. Full recompute and `rebase()` — direct only, as an invariant check

The authoritative full recompute is a **blocked direct O(N²)** histogram
(blockwise upper-triangle, thread-local histograms, deterministic integer
reduction — not an `N×N×3` array). It produces the *same integer object* as the
incremental engine and is the parity reference.

`rebase()` is an **invariant check, not drift correction**: with `int64` counts,
integer deltas, atomic commit, and no in-place mutation during trial evaluation,
there is no floating-point drift — after `10⁸` moves `H` is still exactly the
histogram of the committed coordinates. On a mismatch, **halt and dump** (old/new
coordinates, the move record, the differing channels/bins); never silently
overwrite `H` with the recompute (that would hide a correctness bug). Rebuild
exactly at: initialisation/restart; after every accepted volume/cell move; after
any (unsupported-in-V1, so erroring) type/topology/population change; and compare
at checkpoints and on a validation interval (~`10⁵` **accepted** local moves to
start, relaxable after measured reliability).

**FFT is not a valid rebase backend** and is out of V1: gridding + FFT gives an
approximate reciprocal observable (assignment window, aliasing, mesh resolution,
shell averaging, self-scattering subtraction) that cannot reproduce the integer
histogram bin-for-bin. A future low-`Q` reciprocal *constraint* should use
move-local structure amplitudes `A_a(q) = Σ_{i∈a} e^{iq·r_i}`, updated
`ΔA_a(q) = Σ_{i∈M∩a}(e^{iq·r'} − e^{iq·r})` in `O(mK)` over a specified `q`-set —
exact and transactionally patchable — **not** an FFT. Keep the interface able to
host such a constraint; do not build it now.

## 5. Caches: derive fresh from `H`

Do **not** persist a floating-point `S(Q)`/`g(r)`/scale/χ² cache across moves in
V1 — those can accumulate round-off even when `H` is exact. Re-derive the
observable from `H` each trial; the existing histogram→`S(Q)` matrix product is far
cheaper than the distance work and has a much smaller correctness surface. (The
"only a handful of bins change" claim is too optimistic — `mN` distances touch many
bins; add sparse-bin propagation only if profiling later justifies it.)

## 6. Triclinic geometry — the single biggest correctness risk

Componentwise fractional rounding `Δs ← Δs − round(Δs)` does **not** give the
nearest Euclidean image for a general/unreduced cell — the shortest lattice
translation can be a combination like `a − b`. Use a robust nearest-lattice-vector
minimum image (search the relevant integer combinations, e.g. the 3×3×3 shell of
image vectors, or a reduced-basis method). The geometrically safe RDF cutoff is

```
r_max ≤ ½ · min_{n ∈ ℤ³ \ 0} ‖ h·n ‖
```

half the shortest **nonzero lattice translation** — not half the shortest cell
edge, and never half a minimum matrix element. Validate this so `r_max` stays
valid across the NPT volume range.

**Critical test discipline:** the incremental and direct native paths share the
min-image function, so `rebase()` will agree *even if that function is wrong*.
Parity must therefore also be checked against an **independent lattice-image
enumeration** and against **LAMMPS `compute rdf`**. Tests: random reduced and
deliberately unreduced cells; pairs near competing image boundaries (`nextafter`
on both sides of each bin edge and image boundary); rigid molecules crossing
periodic faces; and cells where a vector combination is shorter than any basis
vector. A single sheared-cell parity test is insufficient.

## 7. Exclusions — a scientific choice, stated explicitly

LAMMPS's RDF inherits `special_bonds` exclusions from its neighbour list, so a
"LAMMPS-matching" RDF can silently drop bonded 1-2/1-3/1-4 pairs — but a
total-scattering RDF normally **must contain** intramolecular bonded pairs.
Provide two explicit policies:

- `all_physical_pairs` — every distinct atom pair (the correct default for total
  scattering);
- `lammps_compat` — reproduce the current special-bond/group exclusions (for
  parity only).

Document the denominator convention: exact LAMMPS parity keeps the full-population
denominator even when pairs are excluded; do not silently switch to an
eligible-pair denominator.

## 8. State authority and LAMMPS synchronisation

Make **native positions and cell authoritative**. The move generator proposes from
native state; LAMMPS is synced *temporarily* to evaluate energy; the global
transaction commits or restores both. Sync by **stable atom ID** with an explicit
ID→native-index map (array index is unsafe if LAMMPS reorders atoms). The contract
must pin: wrapped vs unwrapped positions, image flags, box origin, tilt factors,
atom ordering, NPT cell remapping, molecules split across boundaries, and
restart/checkpoint reconstruction. Rebuilding `H` from native positions does
**not** detect divergence from LAMMPS — add a separate periodic gather-and-compare
consistency check.

## 9. Validation gates

- **LAMMPS parity**: native `g_ab(r)` equals `compute rdf` (shared normalisation,
  `all_physical_pairs` vs `lammps_compat` as configured) on cubic, reduced-triclinic,
  and unreduced-triclinic cells, all channels.
- **Independent-enumeration parity** of the minimum image and the histogram (not
  just incremental-vs-direct).
- **Incremental ≡ full**: after a long mixed accept/reject sequence, running `H`
  equals a fresh direct rebuild **exactly** (integer counts).
- **Rollback**: a rejected move is bit-identical on all state in §3.
- **Moved–moved trap**: a multi-atom molecular move matches the full recompute.
- **Boundary**: `nextafter` tests either side of every bin edge and image boundary.
- **Down-stream χ² parity**: the native path reproduces the LAMMPS-path χ² through
  the existing transform, to the RDF-parity tolerance.
- **Volume move**: an accepted isotropic volume move triggers a full rebuild and the
  correct renormalisation, preserving `n_bins`/`r_max`.

## 10. Deliverable

A native `IncrementalRDF` producing `state.rdf` with the shape/normalisation the
scattering constraints already consume, selectable via a backend switch
(`backend="lammps"` default/oracle, `backend="native"`), with the blocked direct
recompute as `full_recompute`. Mirror the validated `irmof-gpu`
`IncrementalScatteringState` (M9-A) logic — sufficient statistic, moved–moved
handling, transactional commit/rollback, rebase invariant — ported to CPU
NumPy/Numba. Match mosaic's existing style (NumPy/Numba, no new heavy deps).
Land in reviewable commits, each with tests green.
