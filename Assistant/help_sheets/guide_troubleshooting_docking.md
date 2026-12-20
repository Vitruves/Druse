# Troubleshooting & Diagnostic Guide — Fixing Bad Docking Scores, Clashes, High RMSD & Convergence Issues

Use this symptom → root cause → action guide whenever docking, preparation, or screening produces unexpected results.

## 1. Positive or Surprisingly Weak Scores (`> −4 kcal/mol` or `+50 kcal/mol`)
- **Likely cause A — Ligand clipped outside the docking box**: Check `results show 1` → look at `Intra+` (`Other`). A huge positive `Intra+` usually means atoms hit the `10 kcal/mol` quadratic out-of-box boundary wall!
  - **Fix**: Run `pocket box show` and refit with generous margin (`pocket box fit around=ligand padding=6` or enlarge `pocket box size=24,24,24`).
- **Likely cause B — Steric clash with retained waters, cofactors, or closed apo sidechain**:
  - **Fix**: Inspect `residue list het` and `pocket waters show`. Remove crystallization buffers (`prep nonstandard`), set `water=displaceable` or `prep waters remove`, or allow pocket relaxation (`flex auto on` / `refine complex mode=induced-fit`).
- **Likely cause C — Wrong protonation / electrostatic clash**:
  - **Fix**: Check `prep states type=his` and `ligand forms <name>` — a wrong charge state can create strong same-charge repulsion in Drusina!

## 2. Redocking RMSD > 2.0 Å (`rmsd reference`)
Check these 5 causes in order:
1. **Bridging water removed**: Run `pocket waters show` on the original crystal structure. If a conserved water bridges protein–ligand H-bonds, keep pocket waters (`prep waters=pocket radius=4.5`) and set `dock set water=displaceable`.
2. **Wrong protonation or histidine tautomer / Asp dyad**: Check `prep states type=his` and `prep states type=shifted`. For coupled active sites (e.g. HIV protease, BACE-1), run `prep complex-protonate ph=7.4`. Ensure ligand pH matches receptor pH!
3. **Metal coordination or halogen/π interactions under-scored by Vina**: Switch to `dock set scoring=drusina` (explicitly scores Zn/Mg/Fe/Mn/Ca coordination, σ-hole halogens, π–π, amide–π, and buried directional H-bonds).
4. **Insufficient conformational sampling (flexible ligand)**: Check rotatable bond count (`ligand show <name>`). For `7–10` rotatable bonds use `search=remc preset=thorough`; for `>10` use `search=fragment`. Increase `runs=10`.
5. **Strained or poor input conformer / wrong torsion policy**: For redocking tests, check `dock config torsions` (`torsion-preset=balanced` or `redocking`) and ensure `ligand-flex=on`.

## 3. PoseBusters Validity Failures (`validity`)
- **Protein–ligand clashes (>0.4 Å overlap)**: Run `refine complex mode=induced-fit top=10 solvation=obc update=on` (relaxes both ligand and pocket sidechains) and re-check `validity top=5`.
- **Distorted ligand bond lengths/angles or internal clashes**: Check ligand preparation (`ligand show <name>` — ensure MMFF94 minimization ran) or run `refine gfn2 top=5 solvation=alpb update=on`.

## 4. High Ligand Strain (`strain > 6 kcal/mol`)
- **Meaning**: The docking search twisted the ligand into a high-energy conformation (`E_docked − E_relaxed > 6 kcal/mol`) to reach distant pocket contacts, artificially inflating the intermolecular score.
- **Fix**: Enable strain penalization (`dock set strain=on strain-threshold=6 strain-weight=0.5`, or run `strain top=20 threshold=4 weight=0.5` post-hoc) and re-inspect cluster representatives (`results sort=cluster`).

## 5. Competing Clusters With Nearly Equal Scores (`C0` vs `C1` within `< 0.5 kcal/mol`)
- **Meaning**: Empirical grid scoring alone cannot separate two binding orientations (`results clusters`).
- **Fix**:
  1. Compare their contacts directly: `results compare top=5 mode=all` and `plif compute reference=ligand`.
  2. Check physical validity & strain: `validity top=5` and `strain top=5`.
  3. Disambiguate with higher-level physics: `refine complex mode=induced-fit top=10 solvation=obc rerank=on` and/or `refine gfn2 top=5 solvation=alpb level=normal`.
  4. If biochemical SAR requires a specific interaction, add a soft constraint (`constraint add … strength=soft`) and re-dock.

## 6. DrusML1 Shows Huge Negative Energies (e.g. `−60` to `−150 kcal/mol`)
- **Not a bug**: DrusML1 predicts unscreened Coulomb + Lennard-Jones interaction energy (no desolvation or entropy penalty), so charged ligands produce large magnitudes. Rank poses by **`Pose_Rank_Delta`** (`0` = best predicted geometry), NOT by interpreting `Energy` as ΔG or Ki!

## 7. `prep pack` (FASPR) Fails or Refuses to Run
- **Cause**: Hydrogens are already present on the protein (FASPR uses a heavy-atom energy model).
- **Fix**: Run `prep hydrogens remove` → `prep pack residues=incomplete` → `prep protonate ph=7.4` → `prep hydrogens add ph=7.4`.

## 8. Grid Spacing Auto-Coarsened or Slow GPU Runs
- **Cause**: Very large grid box at `0.375 Å` exceeds VRAM budget, or `population × generations × runs` is unnecessarily high.
- **Fix**: Tighten box around the actual pocket (`pocket box fit around=pocket padding=4` instead of whole protein), use `grid-spacing=0.5` for large sites/screening, and use `screen` (not `dock batch`) for libraries >200 compounds.

## 9. Mini-MD Stability (`stability`) Shows High Drift (`> 2.5 Å` / Unstable) or Runs Slowly
- **Pose drifts rapidly out of pocket**:
  1. Check initial clashes & validity (`validity pose=1`) — if clashing, run `refine complex mode=induced-fit` before `stability`.
  2. Check protonation & charges (`prep states`, `ligand forms`): an incorrectly neutralized salt-bridge partner or missing structural metal / bridging water causes rapid drift.
  3. Inspect **PLIF Persistence** in the stability report: if key hinge/catalytic contacts drop below 40% occupancy while the ligand slides, the pose is likely a false positive — test cluster `C1` (`stability pose=2`)!
- **Slow Mini-MD**: Ensure `backend=auto` (or `backend=metal`, which uses the fused single-threadgroup Metal GPU kernel in `ComplexMD.metal`). For rapid triage across many poses, set `gbsa=off` (fast implicit ε=4) or `ps=20`.

## 10. QSAR Model Overfits (`Train R² >> CV Q²`) or Has Poor Scaffold-Split Accuracy
- **Fix 1 — Switch to Auto-QSAR**: Run `qsar train features=auto` (or **Auto (Best CV R²)** in QSAR Studio) to benchmark 6 feature sets strictly on CV without leakage.
- **Fix 2 — Reduce tree variance**: Use `boost=oblivious` or `boost=extra_trees`, increase `smooth=10.0`, or try `model=pls` / `ridge` / `elasticnet` on small datasets (<150 compounds).
- **Fix 3 — Handle noisy assays & outliers**: Pass `loss=huber` (Pseudo-Huber loss) and filter ChEMBL queries to a single consistent assay metric (`metric=ic50` or `metric=ki` instead of `metric=all`).
- **Fix 4 — Out-of-Domain extrapolation**: Enable `linear=on` (Linear Leaves) for physicochemical regression and check the Williams plot + Validation Molecules `Out of Domain` filter.

## 11. Drusio Assistant Slow, Offline, or API Errors
- **Local MLX feels slow on 8–16 GB Macs**: Switch to `Drusio Compact` in **Settings ▸ Drusio**, OR add a free **OpenRouter** API key (no credit card needed; `:free` models run in the cloud with full `.md` docs and zero local GPU/RAM usage).
- **OpenRouter rate-limited / offline**: Drusio automatically skips busy `:free` models in its priority chain and falls back seamlessly to your local Apple Silicon MLX model when offline.
