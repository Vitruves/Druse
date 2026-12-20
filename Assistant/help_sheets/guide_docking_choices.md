# Decision Guide — Choosing Pocket, Scoring, Search, Flexibility, Constraints & Refinement Options

Use this guide to choose the right docking workflow and settings in either the Studio GUI (**Site**, **Pharma**, **Dock…**) or DruseScript (`pocket`, `dock`, `flex`, `constraint`, `refine`).

## 1. Choosing Pocket Detection & Grid Box Size (`pocket`)
- **Known co-crystallized ligand present**: Use `pocket detect method=ligand` + `pocket box fit around=ligand padding=5` (or `6` Å for larger/substituted analogs).
- **Apo protein / unknown binding site (blind docking)**: Use `pocket detect method=auto` (hybrid CoreML GNN + Alpha-Sphere/DBSCAN), inspect `pocket list` (prefer high druggability, volume `200–1200 Å³`, buriedness `>0.4`), and select with `pocket select <n>`.
- **Cryptic or shallow pocket**: Try `pocket detect method=ml` (CoreML GNN often detects sites that geometric probes miss).
- **Known catalytic / allosteric residues**: Use `pocket residues A:RES1 A:RES2 padding=5` (or `select …; selection pocket`).
- **Grid box size rule of thumb**: Keep box edges roughly `18–26 Å` (covering ligand diameter + `5–6 Å` margin on each side). Too small → atoms hit the 10 kcal/mol boundary wall (`Intra+` spikes). Too large (`>35 Å`) → dilutes GA/REMC sampling and increases VRAM.
- **Grid spacing**: `0.375 Å` for high-accuracy docking (default ≤10k protein atoms); `0.500 Å` for large boxes, virtual screening (`screen`), or very large proteins.

## 2. Choosing the Scoring Function (`scoring=`)
- **`drusina`** *(recommended general default)*: Best overall pose accuracy and chemistry coverage — explicitly scores directional buried H-bonds, π–π, amide–π, π–cation, CH–π, salt bridges, halogen/chalcogen bonds, and Zn/Mg/Fe/Mn/Ca metal coordination.
- **`vina`**: Choose when you need numbers directly comparable to AutoDock Vina benchmarks. For a known rigid site with strong polar/metal/ionic anchors, pair `scoring=vina` with `vina-ranking=site search=remc flex-auto=off ls-frequency=1`.
- **`drusml1`**: Choose to fast-rerank rigid-receptor Vina candidates by predicted geometric pose quality (`Pose_Rank_Delta`). Do not compare its raw interaction energy to kcal/mol ΔG.
- **`pignet2`**: Choose for physics-informed neural reranking of Vina pose ensembles (verify ligand ≤128 heavy atoms and pocket ≤256 heavy atoms).

## 3. Choosing Search Algorithm (`search=`) & Budget (`preset=`)
| Ligand Flexibility / Difficulty | Recommended `search=` | Recommended `preset=` | Rationale |
|---|---|---|---|
| **Rigid / Fragment** (0–3 rot. bonds) | `ga` (or `auto`) | `fast` or `standard` | Small conformational space; fast convergence. |
| **Standard drug-like** (4–6 rot. bonds) | `ga` (or `auto`) | `standard` or `auto` | Two-phase Lamarckian GA with analytical gradients explores efficiently. |
| **Flexible ligand** (7–10 rot. bonds) | `remc` (or `auto`) | `standard` or `thorough` | Parallel Tempering temperature swaps escape deep torsion traps. |
| **Very flexible / Peptidomimetic** (>10 rot. bonds) | `fragment` (or `auto`) | `thorough` | Anchor-and-grow beam search prevents combinatorial torsion explosion. Use `fragment-scaffold="<SMARTS>"` if the core binding motif is known. |
| **Locked core / Congeneric SAR series** | `ga` + `dock template` | `standard` | Keeps shared scaffold aligned to a 3D crystal reference (`mode=tethered`, `radius=0.5`, `tether-k=10`) while sampling R-groups accurately. |
| **Covalent inhibitor (warhead)** | `dock covalent` | *(built-in + GBSA)* | Automatically matches warhead to reactive residue (`CYS`/`SER`/`THR`/`LYS`/`TYR`/`HIS`) and refines the covalent complex. |

- **Placement (`placement=`)**: Keep `hybrid` (default: Triangle Matcher + random) for best coverage; use `triangle` for rapid shape-guided placement in well-defined cavities.
- **Reproducibility**: Always set a non-zero `seed=42` for benchmarks, publications, or A/B parameter tests.

## 4. Choosing Receptor Flexibility (Escalation Ladder)
Start simple and escalate only when biology demands it (extra flexibility increases false positives if unneeded):
1. **Rigid receptor** *(default)*: Best for redocking holo structures and congeneric series matching the crystal conformation.
2. **Post-docking induced-fit refinement** (`refine complex mode=induced-fit top=10 solvation=obc`): Best first step for minor side-chain adjustments (`~0.5–1.5 Å`) without widening the search space!
3. **Soft automatic side-chain flexibility** (`flex auto on`): Rotates up to 6 pocket-lining sidechains during search — good when a gating residue partially blocks an apo pocket.
4. **Targeted manual sidechains** (`flex add A:TYR95 A:PHE120`, max 6): Best when you know *which* 1–4 gatekeeper residues rotate (e.g., Phe/Tyr rotamer flip).
5. **Multi-receptor ensemble** (`dock ensemble-receptors`): Required when backbone/loop rearrangements occur (e.g., kinase DFG-in vs DFG-out, αC-helix shift, GPCR active/inactive states).

## 5. Choosing Pharmacophore Constraints (`constraint`)
- Prefer **`strength=soft`** (`weight=5–10` kcal/mol/Å²) first: biases poses toward known key contacts (e.g., kinase hinge H-bond or trypsin Asp189 salt bridge) while still surfacing diagnostic poses if the ligand cannot geometrically reach the residue.
- Use **`strength=hard`** only when a contact is strictly mandatory and you want non-compliant poses completely discarded.
- Start with `scope=residue` (`radius=3.5–4.0 Å`); narrow to `atom=OG` (`scope=atom`) only when a specific atom contact is required.

## 6. Choosing Post-Docking Refinement (`refine`)
- **Routine medicinal chemistry / SAR**: `refine complex mode=induced-fit top=10 solvation=obc rerank=on` — fast Metal GPU all-atom OBC-II GBSA relaxation + GBVI/WSA rescoring.
- **Quantum-level accuracy (metals, halogens, covalent/unusual electronics, tight pose disambiguation)**: `refine gfn2 top=5 solvation=alpb level=normal restraint=0.005 max-rmsd=2.0 blend=0.3`.
- **Fast pocket energy check without changing rank**: `refine openmm top=3` (or `dock set pocket-refine=metal`).

## 7. Recommended Post-Docking Verification Pipeline (End-to-End)
Before advancing a docked pose into synthesis or Lead Optimization, walk through this fast verification ladder:
1. **Convergence & Geometry**: `results clusters` + `validity top=5` + `strain top=10` (confirm dominant cluster, zero steric clashes, strain `< 6 kcal/mol`).
2. **Induced-Fit Physics**: `refine complex mode=induced-fit top=10 solvation=obc rerank=on` (resolves minor sidechain clashes and accounts for polar desolvation).
3. **Interaction & Hotspot Audit**: `interactions pose=1`, `breakdown pose=1 mode=drusina atoms=on color=on`, `bupa pose=1`, `complementarity pose=1` (spot stabilizing anchors, buried unsatisfied polar atoms, and unfilled subpockets).
4. **Dynamic Stability**: `stability pose=1 ps=50 gbsa=on` (Metal GPU mini-MD confirms `mean RMSD ≤ 1.5 Å` and persistent ≥70% PLIF contacts).
5. **Reproducible Report**: `export report analysis_report.html pose=1` (self-contained HTML report with SVG plots, PoseBusters, hotspots, BUPA/ΔSASA, PLIF, and stability summary).
