# Interpretation Guide — QSAR Validation Metrics, Applicability Domain, ADMET & pKa Populations

This sheet explains how to judge whether a trained QSAR model is trustworthy, how to read Applicability Domain flags on new predictions, and how to interpret Druse's ADMET and pKa outputs.

## 1. Evaluating QSAR Models (`qsar train`, `qsar export`)

### Murcko Scaffold Split (`split=scaffold`, default) vs Random Split (`split=random`)
- **Scaffold split** places all compounds sharing the same Murcko ring core into the same fold/split, directly measuring how well the model generalizes to **novel chemical scaffolds**. It is harder and much more realistic for drug discovery than random splitting.
- **Random split** allows close analogs of test molecules into training, inflating R²/AUC; useful only for interpolation within a single congeneric series.

### Regression Metrics (pIC50, pKi, logS, logD, ΔG)
- **`Q²` (k-fold CV)** vs **`R²` (held-out test)**:
  - Check consistency: if `Q² ≈ R²`, the model generalizes stably. If `R² << Q²` or training score `>> Q²`, reduce complexity (`boost=oblivious` or `extra_trees`, increase `smooth=`, try `features=recommended` or `ridge`/`pls`).
  - Typical strong targets:
    - **Physicochemical properties** (solubility, logD, hydration): `R² = 0.85–0.94` (Druse achieves `R² = 0.934`, `Q² = 0.924`, RMSE `0.528` on MoleculeNet ESOL with `features=cchem linear=on`).
    - **Heterogeneous bioactivity** (ChEMBL IC50/Ki, BACE-1): `R² = 0.60–0.75` and Spearman `ρ = 0.78–0.85` are very strong given experimental assay noise (Druse achieves `R² = 0.671`, `ρ = 0.839` on ChEMBL EGFR and `R² = 0.694`, `ρ = 0.821` on BACE-1).
    - **`R² < 0.40`**: noisy target or poorly informative features → try `loss=huber` (robust to ChEMBL outliers), switch between `features=cchem`, `fingerprints`, and `hybrid`, or inspect dataset curation (`metric=ic50` instead of mixing `all`).
- **Spearman `ρ`** (rank correlation): often more actionable than `R²` for prioritizing synthesis or screening lists because it measures whether actives rank above inactives even if absolute predictions have a slight offset.
- **RMSE & MAE**: average prediction error in the target's physical units (e.g., `MAE = 0.45` pIC50 units ≈ 2.8-fold IC50 uncertainty).

### Binary Classification Metrics (e.g., BBBP, toxicity)
- **ROC-AUC**: `0.50` = random, `0.75–0.85` = useful, `> 0.90` = excellent (Druse achieves `AUC = 0.935`, Balanced Accuracy `87.5%` on BBBP).
- **Balanced Accuracy** (`(Sensitivity + Specificity) / 2`, threshold calibrated via Youden's J statistic with auto `scale_pos_weight`): always check alongside ROC-AUC on imbalanced datasets!

### Applicability Domain (AD — Standardized 5-Nearest-Neighbor Distance) & Williams Plot
Every `qsar predict` and `qsar export` row checks the compound's standardized 5-NN distance to the training set against the **95th-percentile Leave-One-Out (LOO)** training threshold (`d_thresh`):
- **In-Domain (`d ≤ d_thresh`)**: structurally/physicochemically covered by training data → expected error matches CV RMSE.
- **Out-of-Domain (`d > d_thresh`)**: extrapolating outside known chemical space → treat prediction as high uncertainty; consider enabling `linear=on` (Linear Leaves extrapolate better than flat step trees) or adding closer training compounds.
- **Reading the Williams Plot** (*Residuals vs 5-NN Distance* in QSAR Studio):
  - **Low distance + low residual** *(bottom/middle-left)*: well-interpolated compounds (ideal).
  - **Low distance + high residual** *(top/bottom-left)*: **activity cliffs** (small structural change causing a large potency jump) or experimental assay noise/outliers — inspect them in the **Validation Molecules** table with the 2D structure viewer!
  - **High distance + low residual** *(middle-right)*: structurally novel scaffolds that the model generalizes to accurately.
  - **High distance + high residual** *(top/bottom-right)*: extrapolation failures outside the applicability domain (use the **Out of Domain** filter in the Validation Molecules table to review them).

### Reading Feature Importances & Auto-QSAR Leaderboard
- **Feature prefixes** tell you *what chemistry* drives the model: `MLFER_*` / `SolvGB_*` / `WCLogP` (solvation & lipophilicity), `AC2D_*` (2D property autocorrelations), `WaveFP_*` (multi-octave wave bioisosteres), `PharmFP_*` (pharmacophore roles), `ECFP4_*` / `MACCS_*` (specific substructures), `VSEPR_*` / `HSAB_*` / `NBO_*` (electronic/steric quantum-inspired descriptors).
- For linear/PLS models (`ridge`, `elasticnet`, `pls`), green bars indicate **positive** correlation with the target and red bars indicate **negative** correlation; for tree ensembles (`xgb`, `gbdt`, `rf`), bars show non-negative relative split-gain importance (%).
- In **Auto-QSAR**, the leaderboard ranks candidates strictly by **CV Q² / CV ROC-AUC** (never test set) to prevent selection bias; click **Customize Winner** to load the winning feature set and hyperparameters into **Configure** for fine-tuning.

## 2. Interpreting ADMET & Drug-Likeness (`ligand admet`, `ligand descriptors`)
- **Lipinski Rule of 5** (oral absorption heuristic): `MW ≤ 500 Da`, `cLogP ≤ 5`, `HBD ≤ 5`, `HBA ≤ 10` (≤1 violation typically tolerated).
- **Veber Rules** (oral bioavailability): `TPSA ≤ 140 Å²` and `rotatable bonds ≤ 10`.
- **Critical safety/PK flags**:
  - **`hERG > 0.5`**: elevated hERG K⁺ channel blockade / cardiac QT prolongation risk (often driven by basic amines + high lipophilicity; reduce `logP` or attenuate basic pKa).
  - **`CYP2D6` / `CYP3A4 > 0.5`**: drug–drug interaction liability via cytochrome P450 inhibition.
  - **`logS < −5` to `−6`**: poor aqueous solubility (risk of assay precipitation / poor absorption; increase polarity or `Fsp3`).
  - **`BBB`**: blood–brain barrier penetration (desirable for CNS targets; undesirable for peripheral targets to avoid CNS side effects).

## 3. Interpreting pKa & Boltzmann Populations (`ligand pka`, `ligand forms`)
- **When to use ensemble docking**: If `ligand forms <name>` shows multiple protomers or tautomers with Boltzmann population `≥ 5%` at target pH (typically any site with `|pKa − pH| < 2.0`), do **not** assume the neutral/dominant form is the bioactive species! Enable `dock set ensemble=on ensemble-cutoff=0.05 ensemble-boltzmann=on` so Druse docks every populated state and adds the exact `−RT ln(population)` free-energy cost (e.g., a 10% populated form incurs `+1.36 kcal/mol` at 298 K — easily overcome if it forms a strong salt bridge!).
