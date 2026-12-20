# Interpretation Guide — Evaluating Docked Poses, Clusters, RMSD, PoseBusters Validity & Ligand Strain

A favorable docking score is necessary but never sufficient to trust a binding pose. Druse provides dedicated diagnostic commands (`results`, `rmsd`, `validity`, `strain`) to verify geometric convergence, physical realism, and conformational strain.

## Diagnostic Commands
- `results [top=10] [sort=score|cluster|rmsd] [cluster=N]` — ranked pose table (`sort=cluster` shows the representative of each 2 Å cluster; `sort=rmsd` sorts by proximity to the input crystal pose).
- `results show <n>` — full audit of pose `#n`: every energy term, Drusina correction, MMFF94 strain, pocket interaction energy, GFN2-xTB energy (if refined), constraint penalty, and validity flags.
- `results clusters` — 2.0 Å RMSD leader-clustering table: cluster ID (`C0`, `C1`, …), member count, best score, and mean score.
- `results compare [poses=1,2,3] [top=5] [mode=all|rmsd|interactions]` — side-by-side heavy-atom RMSD matrix and per-residue interaction matrix across multiple poses (GUI: **Multi-Pose Analysis**).
- `rmsd <a> <b>` — heavy-atom RMSD between two docked poses.
- `rmsd matrix [top=5]` — pairwise RMSD matrix of top N poses.
- `rmsd reference [top=10]` — heavy-atom RMSD of top N poses against the input/crystal ligand coordinates (standard redocking validation metric).
- `validity [pose=1] [ligand=on|off] [top=10]` — PoseBusters-style physical sanity checks.
- `strain [top=50] [threshold=6] [weight=0.5]` — MMFF94 intramolecular strain evaluation.

## How to Interpret Each Diagnostic

### 1. Cluster Convergence (`results clusters`)
- **High confidence**: Cluster `C0` has the largest population AND a clear energy gap (`≥ 0.8–1.0 kcal/mol`) ahead of `C1`. This means independent GA/REMC restarts repeatedly converged on one binding mode.
- **Ambiguous / competing modes**: `C0` and `C1` are within `≤ 0.5 kcal/mol` of each other with different orientations (`rmsd 1 2 > 2.5 Å`). Action: compare their contacts (`results compare top=5 mode=interactions`), check experimental SAR/constraints, or run higher-level physics refinement (`refine complex mode=induced-fit top=10` or `refine gfn2 top=5 solvation=alpb`).
- **Poor convergence**: Many singleton clusters of size 1 with scattered scores → increase sampling budget (`preset=thorough`, more `runs=10`, or switch `search=remc` / `search=fragment` for flexible ligands) or check if the grid box is overly huge.

### 2. Redocking RMSD (`rmsd reference`)
- **`< 1.0 Å`**: excellent atomic reproduction of the crystal pose.
- **`1.0 – 2.0 Å`**: standard redocking success (binding mode & core interactions accurately captured).
- **`> 2.0 Å`**: redocking failed or found an alternate binding mode. Troubleshooting checklist:
  1. Check protonation & His tautomers (`prep states type=his`, `prep states type=shifted`, or run `prep complex-protonate`).
  2. Check for conserved bridging waters (`pocket waters show` → try `prep waters=pocket` + `dock set water=displaceable`).
  3. Check for structural metals (`pocket metals show` → use `scoring=drusina`).
  4. Check receptor induced fit (`flex auto on` or `refine complex mode=induced-fit`).
  5. Verify the grid box encloses the entire site with ≥5–6 Å margin (`pocket box show`).

### 3. PoseBusters Physical Validity (`validity`)
Checks six structural criteria per pose:
- **Bond lengths & bond angles** (flags distorted rings or covalent warhead geometries)
- **Internal ligand clashes** (non-bonded self-overlap)
- **Protein–ligand steric clashes** (atom overlaps exceeding 0.4 Å)
- **Molecular connectivity & spatial extent**
- **Action**: Reject poses failing clash or geometry checks, or relax them with `refine complex` / `refine gfn2` and re-run `validity` to verify the clashes resolve cleanly.

### 4. MMFF94 Intramolecular Strain (`strain`)
Computed as `E_MMFF94(docked pose) − E_MMFF94(relaxed conformer)`:
- **`0 – 4.0 kcal/mol`**: low, physically realistic bioactive conformation.
- **`4.0 – 6.0 kcal/mol`**: moderate strain (flagged in the Results UI as a caution — verify whether strong directional interactions justify the conformational cost).
- **`> 6.0 kcal/mol`**: high strain (penalized by default at `weight=0.5` kcal/mol per kcal/mol excess). A pose with a great intermolecular score but `> 8–10 kcal/mol` strain is frequently a docking artifact!

### 5. Dynamic Pose Stability & PLIF Persistence (`stability`)
Short tethered pocket Langevin MD (`50 ps`, `300 K`, OBC-II GBSA on Metal GPU by default) measures whether the docked pose holds its geometry under thermal fluctuations:
- **Verdict thresholds** (ligand heavy-atom RMSD relative to initial docked pose):
  - **`Stable`**: `mean RMSD ≤ 1.5 Å` AND `final RMSD ≤ 2.0 Å` — well-anchored binding mode.
  - **`Moderate Drift`**: `mean RMSD ≤ 2.5 Å` — local relaxation or flexible solvent-exposed tail moving while core stays bound (scrub 3D trajectory frames in the GUI sheet to see *which* group moved!).
  - **`Unstable`**: `mean RMSD > 2.5 Å` — ligand slides out of its docked orientation; verify protonation, bridging waters, or compare against alternative cluster representatives (`stability pose=2`).
- **PLIF Interaction Occupancy (% of MD frames)**:
  - **`≥ 70%` (green)**: persistent, load-bearing anchor contact (strong evidence of a genuine binding interaction).
  - **`40 – 69%` (amber)**: transient / dynamic contact (water-mediated or flexible sidechain).
  - **`< 40%` (grey)**: fleeting contact present mainly in the static docked snapshot.
