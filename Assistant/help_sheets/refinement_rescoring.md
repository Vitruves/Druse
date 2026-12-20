# Post-Docking Refinement, Implicit-Solvent Rescoring & MMFF94 Strain (`refine`, `rescore`, `strain`)

After docking generates top pose candidates, Druse provides force-field relaxation (Metal GPU OBC-II GBSA & OpenMM), semi-empirical quantum refinement (GFN2-xTB), alternative ML/thermodynamic rescorers, and MMFF94 intramolecular strain evaluation.

## 1. Joint Ligand + Pocket OBC-II GBSA Refinement on Metal (`refine complex`)
```
refine complex [mode=rigid|induced-fit] [top=10] [solvation=obc|none]
               [tether-sc=1.0] [tether-bb=15.0] [steps=150] [rerank=on|off] [update=on|off]
```
- Performs continuous all-atom force-field L-BFGS minimization natively on Metal GPU with OBC-II Generalized Born Surface Area (`solvation=obc`, default) or vacuum (`none`), followed by GBVI/WSA rescoring.
- `mode=induced-fit` (default): jointly relaxes ligand AND pocket sidechains (`tether-sc=1.0` kcal/mol/Å²) and backbone (`tether-bb=15.0` kcal/mol/Å²).
- `mode=rigid`: minimizes ligand coordinates only inside a rigid pocket.
- `rerank=on` (default): re-orders poses by GBVI/WSA refined score; `update=on` (default): writes refined 3D coordinates back to the poses.
- To run automatically after every docking job: `dock set complex-refine=on complex-mode=induced-fit`.

## 2. Pocket Relaxation (`refine openmm`)
- `refine openmm [top=3]` — relaxes pocket atoms around the top N poses using OpenMM and records the minimized pocket interaction energy (`ranking` is left unchanged).
- Automatic post-dock setting: `dock set pocket-refine=metal|openmm|off`.

## 3. Semi-Empirical Quantum Refinement (`refine gfn2`)
```
refine gfn2 [top=20] [solvation=none|alpb|gbsa] [level=crude|normal|tight]
            [steps=0] [blend=0.3] [restraint=0.005] [max-rmsd=2.0] [update=on|off]
```
- Optimizes the top docked poses with **GFN2-xTB** including D4 dispersion and implicit water solvation (`alpb` Analytical Linearized Poisson–Boltzmann, `gbsa`, or `none` gas phase).
- `restraint=0.005` Hartree/Å² (~0.3 Å allowed motion) keeps atoms tethered near the docked pose; `max-rmsd=2.0` Å rejects any geometry that drifted too far.
- `blend=0.3` (0–1): weight of relative GFN2 energy blended into final ranking (`blend=0` annotates without re-ranking).
- `level=`: `crude`, `normal`, or `tight` convergence (`steps=0` selects automatic iteration limit).
- Automatic post-dock settings: `dock set gfn2=on gfn2-top=10 gfn2-solvation=alpb gfn2-level=normal gfn2-blend=0.3 gfn2-restraint=0.005 gfn2-max-rmsd=2.0 gfn2-update=on`.

## 4. Rescoring Existing Poses Without Moving Them (`rescore`)
- `rescore drusml1` — re-ranks current rigid-receptor poses by DrusML1 predicted geometric pose quality (`Pose_Rank_Delta`) and relaxed interaction energy.
- `rescore pignet2` — re-ranks current poses on Metal GPU with the physics-informed PIGNet2 GNN (Morse vdW, H-bond, metal, hydrophobic, rotor entropy).
- `rescore gbwsa [top=20] [solvation=obc|none]` — evaluates GBVI/WSA implicit-solvent thermodynamic binding cycle on the top N poses without running geometry optimization.

## 5. MMFF94 Intramolecular Ligand Strain (`strain`)
- `strain [top=50] [threshold=6] [weight=0.5]`
  - Computes `strain = E_MMFF94(docked) − E_MMFF94(relaxed)` for the top N poses.
  - Poses exceeding `threshold` kcal/mol receive `weight × (strain − threshold)` added to their score (`weight=0` reports strain values without altering scores).
  - Automatic post-dock settings: `dock set strain=on strain-threshold=6 strain-weight=0.5` (skipped for Vina and DrusML1).

## 6. Dynamic Pose Stability Check — Metal GPU & OpenMM Mini-MD (`stability`)
```
stability [pose=1] [ps=50] [temp=300] [frames=40] [gbsa=on|off] [backend=auto|metal|openmm]
```
- Runs short tethered Langevin Middle (BAOAB) molecular dynamics (3 fs heavy-atom timestep, 10 Å cutoff) on the ligand inside an exact spherical 8 Å culled pocket (mobile sidechains within 6.5 Å softly tethered, backbone/outer shell frozen; GUI: *Stability Check* button in Results & Results Database).
- `backend=auto` (default): runs natively on **Metal GPU** using a fused single-threadgroup kernel (`ComplexMD.metal`, 24 KB on-chip SRAM, 1 dispatch per frame, precomputed rigid-shell Born radii), with automatic fallback to **OpenMM CPU** (multithreaded ARM NEON `fvec4`). Force a specific engine with `backend=metal` or `backend=openmm`.
- `gbsa=on` (default): OBC-II implicit solvent; `gbsa=off`: faster implicit ε=4 electrostatic screening.
- Reports engine used, wall time, initial/mean/final/max heavy-atom ligand RMSD (Å), per-contact PLIF persistence (%) across frames, and a verdict (`Stable` / `Moderate Drift` / `Unstable`). In the GUI sheet, scrub trajectory frames live in the 3D viewport.

## Worked Refinement & Stability Pipelines
```
# Induced-fit OBC-II GBSA refinement + Metal GPU mini-MD stability verification
dock scoring=drusina preset=standard
refine complex mode=induced-fit top=10 solvation=obc rerank=on update=on
results top=10
stability pose=1 ps=50 temp=300 frames=40 gbsa=on backend=metal

# Semi-empirical GFN2-xTB optimization + PIGNet2 rescoring
dock scoring=vina preset=standard
refine gfn2 top=5 solvation=alpb level=normal blend=0.3
rescore pignet2
strain top=20 threshold=4 weight=0.5
```
