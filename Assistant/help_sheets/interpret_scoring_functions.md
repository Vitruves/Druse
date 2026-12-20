# Interpretation Guide — Scoring Functions & Energy Decomposition

Choosing the right scoring function and reading its per-term breakdown correctly is critical for avoiding misinterpretation of docking energies.

## 1. Comparing Druse's Four Scoring Functions (`dock set scoring=…`)

| Function | Units | Mechanism | Best Use Cases & Important Caveats |
|---|---|---|---|
| **`vina`** | kcal/mol | AutoDock Vina empirical 5-term grid potential (gauss1, gauss2, steric repulsion, hydrophobic, H-bond) normalized by `1 / (1 + 0.05846 · N_rot)`, re-referenced to best pose intramolecular energy (`E_i = conf_ind(inter_i + intra_i − intra_best)`). | **Best for**: baseline redocking, literature comparability with AutoDock Vina 1.1/1.2. **Optional**: `dock set vina-ranking=site` (with rigid site + `search=remc`) orders poses by directional polar contacts, salt bridges, metal coordination, and consensus (`Site_Rank_Delta`, `0` = preferred pose, which may have slightly higher raw Vina kcal/mol than another pose). |
| **`drusina`** *(Flagship)* | kcal/mol | Calibrated physics on Metal: 70/30 Vina/Vinardo steric–hydrophobic core + **14 explicit physical-chemistry terms** evaluated on Metal grids & explicit L-BFGS: directional buried H-bonds (`0.50×` exposed → `1.95×` deeply buried), AMBER ff14SB × MMFF94 screened electrostatics (`ε = 4r`), group-centroid salt bridges (≤4.0 Å), AutoDock4Zn-calibrated metal coordination (`Zn/Mg/Fe/Mn/Ca`), parallel-displaced & T-shaped π–π stacking, backbone amide–π, π–cation, CH–π, σ-hole halogen (`Cl/Br/I`, >140°) & chalcogen (`S–π`) bonds, and amide torsion strain. Gated by pose quality so clashing poses cannot be rescued by bonuses; floored at −5.5 kcal/mol. | **Best for**: default choice for medicinal chemistry, especially pockets with aromatic stacking, halogens, metalloproteins, or ionic interactions. Validated on CASF-2016 (~94.0% / 89.8% Top-1 < 2 Å) and PDBbind redocking (80.0% < 2 Å). Top `rerank-clusters` poses also receive GFN2-xTB D4 dispersion annotation. |
| **`drusml1`** | kcal/mol + `Pose_Rank_Delta` | Runs Vina search collecting up to 64 rigid-receptor candidates, then ranks them on Metal by predicted geometric pose quality (`Pose_Rank_Delta`, unitless cost relative to rank #1 = `0`) while reporting predicted relaxed pocket Coulomb + LJ interaction energy. | **Best for**: fast ML pose-quality ranking of rigid-receptor Vina ensembles (~0.38 s/complex). **CRITICAL CAVEAT**: `Energy` is unscreened Coulomb + LJ interaction energy excluding solvation & entropy — charged ligands can show very large negative numbers (e.g., −80 kcal/mol). **NEVER interpret DrusML1 Energy as experimental ΔG, Ki, or ligand efficiency!** |
| **`pignet2`** | kcal/mol | Vina-guided search (keeps geometries physically clean) followed by Metal GPU reranking using the PIGNet2 physics-informed GNN (3 GatedGAT + 3 InteractionNet/GRU layers, 5 Å cutoff, Morse vdW + H-bond + metal + hydrophobic + rotor entropy; heavy-atom pocket ≤10 Å, max 256 protein / 128 ligand atoms). | **Best for**: neural reranking of Vina pose sets with interpretable per-term physics decomposition. Requires bundled `PIGNet2.weights`. |

## 2. How to Read `results` & `results show <n>` Energy Breakdown
For **Vina** and **Drusina**, the five columns sum **exactly** to the reported total score:
- **`Steric` (vdW)**: `gauss1 + gauss2 + repulsion` (short- and long-range van der Waals fit minus steric clashes).
- **`Hydroph`**: lipophilic contact desolvation gain.
- **`HBond`**: hydrogen-bond reward.
- **`Torsion`**: rotatable-bond entropy normalization cost (`normalized(inter + Δintra) − inter − Δintra`). Large positive values warn that ligand flexibility is eroding affinity.
- **`Other` (`Intra+`)**: residual closing term = `total − steric − hydrophobic − hbond − torsion`. Contains:
  1. Relative ligand intramolecular energy (`ΔE_intra`),
  2. Any out-of-box boundary penalty (10 kcal/mol quadratic wall — **if large, your grid box is too small or misplaced!**),
  3. Pharmacophore constraint penalties (`cst`),
  4. The **Drusina correction** (`drusinaCorrection`, broken out in `results show <n>`).

## 3. Practical Score Interpretation Benchmarks (Vina / Drusina)
- **`< −9.0 kcal/mol`**: strong predicted binding (typically nM–sub-μM range for drug-like ligands).
- **`−7.0 to −9.0 kcal/mol`**: good / plausible binder (typical μM hit range).
- **`−5.0 to −7.0 kcal/mol`**: moderate or fragment-sized binder (evaluate **Ligand Efficiency** `LE = −Score / N_heavy_atoms`; `LE ≥ 0.30` is strong for fragments!).
- **`> −5.0 kcal/mol` or positive**: weak fit or steric clash — check `validity`, box placement (`pocket box show`), and receptor protonation (`prep states`).
- **Rule of thumb**: never judge a pose by raw score alone. Always check **cluster convergence** (`results clusters`), **PoseBusters validity** (`validity`), **ligand strain** (`strain`), **dynamic stability** (`stability`), and **key interactions** (`interactions pose=1`).

## 4. Comparing Post-Docking Rescoring & Refinement Energies
Do **not** compare raw numerical values directly across different energy engines — each uses a different physical reference state:
- **GBVI/WSA (`refine complex`, `rescore gbwsa`)**: computes the 3-state thermodynamic binding cycle (`ΔG = E_complex − E_receptor − E_ligand`) decomposing into `ΔElec`, `ΔGB` (polar desolvation penalty), `ΔVdW`, `ΔSA` (apolar burial), ligand strain, and rotatable-bond entropy. Ideal for ranking congeneric series and comparing induced-fit poses where polar desolvation matters.
- **GFN2-xTB (`refine gfn2`)**: semi-empirical quantum mechanical total energy (reported as relative ΔE in kcal/mol across the refined top poses and blended via `blend=0.3`). Best for separating close binding modes involving halogen σ-holes, chalcogen/π interactions, tautomers, or metal coordination.
- **Consensus Ranking (`consensus`)**: combines multiple orthogonal scorers (e.g., Drusina + GBVI/WSA + PIGNet2 + GFN2) via Reciprocal Rank Fusion (RRF) or Z-score averaging to eliminate single-scorer blind spots.
