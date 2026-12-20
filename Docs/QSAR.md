# QSAR Studio

**QSAR Studio** is Druse's dedicated quantitative structure–activity relationship (QSAR) modeling environment, accessible from the native macOS menu bar (**QSAR ▸ Open QSAR Studio**, `⌥⌘Q`, or **View ▸ QSAR Studio**) and headlessly through **DruseScript**.

It integrates **3,824 native C11 molecular descriptors** from [`cchem`](https://github.com/Vitruves/cchem) (including **Abraham MLFER solvation parameters**) and optional **WaveFP / Autocorr2D / PharmFP / Morgan ECFP4/ECFP6 + MACCS 166 structural fingerprints** directly into `CppCore`, alongside **six native learning engines** led by a custom **Metal GPU Histogram Boosting engine** (XGBoost / LightGBM / CatBoost strategies), remote bioactivity & property fetchers, and a streaming multi-format importer for massive local compound databases — with **zero Python or external runtime dependency**.

---

## Opening QSAR Studio

- **Menu Bar:** **QSAR ▸ Open QSAR Studio** (`⌥⌘Q`) or **View ▸ QSAR Studio**.
- **Direct Fetch Shortcuts:** The **QSAR** menu jumps straight to ChEMBL search, Wikipedia Chembox/Drugbox extraction, MoleculeNet benchmarks, Ligand Database import, massive SDF/SMI/TSV/CSV import, the descriptor browser, and model load/save dialogs.

---

## Dataset Sources

### 1. ChEMBL REST API
Search targets by preferred name, gene symbol, UniProt accession, or ChEMBL ID (or click **Use Loaded Protein** to pre-fill from the receptor currently open in Druse). Druse downloads paginated bioactivities (`pChEMBL` for `IC50`, `Ki`, `Kd`, `EC50` with `standard_relation = '='`), canonicalizes and sanitizes SMILES via `cchem`, and averages duplicate measurements per canonical structure.

### 2. Wikipedia (Chembox & Drugbox)
Search Wikipedia drug or chemical categories and `List of …` pages (or choose a curated preset such as *Benzodiazepines*, *Beta blockers*, *NSAIDs*, *Statins*, *Protein kinase inhibitors*, *Phenols*, *Alkanols*). Druse batches MediaWiki API requests and extracts SMILES paired with numeric properties from `{{Chembox}}` and `{{Infobox drug}}` templates:

- Melting Point (°C) & Boiling Point (°C) — converts K / °F and midpoint ranges automatically
- LogP, pKa, Molar Mass (g/mol)
- Oral Bioavailability (%), Elimination Half-Life (hours), Plasma Protein Binding (%)

### 3. MoleculeNet Benchmarks
One-click download with local disk caching (`~/Library/Caches/Druse/qsar/`):

| Benchmark | Target | Task | Size |
|---|---|---|---|
| **ESOL (Delaney)** | Measured logS (mol/L) | Regression | ~1,128 |
| **FreeSolv** | Hydration free energy (kcal/mol) | Regression | ~642 |
| **Lipophilicity** | Experimental LogD 7.4 | Regression | ~4,200 |
| **BACE-1** | Human β-secretase 1 pIC50 | Regression | ~1,513 |
| **BBBP** | Blood-brain barrier permeability | Binary (0/1) | ~2,039 |

### 4. Massive Local Databases (`SDF`, `SMI`, `TSV`, `CSV`)
Designed for large chemical libraries without loading multi-hundred-megabyte files into RAM:

- **Instant 256 KB preview:** Auto-detects file format, delimiter (`,`, `\t`, `;`, whitespace), header presence, and SDF `> <TAG>` fields, and highlights your chosen **SMILES / Structure**, **Target (y)**, and **Compound Name** columns in a live preview table.
- **2 MB parallel streaming:** Streams records in 2 MB chunks across all CPU cores (converting SDF MolBlocks via RDKit or reading an explicit SMILES tag directly), with optional row caps (`1k`–`100k` or all), canonical SMILES deduplication, and on-demand Murcko scaffold computation.

### 5. Druse Ligand Database Integration
Import compounds directly from the workspace **Ligand Database** using `pKi`, `pIC50` (converted from `IC50` nM), `Ki`, batch docking scores, or any numeric `userProperties` column. Conversely, send top dataset compounds into the Ligand Database for 3D docking, or write QSAR predictions back into `LigandEntry.userProperties`.

---

## 3,824 Native `cchem` Descriptors & Structural Fingerprints

| Category | Count | Highlights |
|---|---:|---|
| **Properties** | 1,396 | **Abraham MLFER** solvation (`MLFER_A`, `MLFER_BH`, `MLFER_BO`, `MLFER_S`, `MLFER_E`, `MLFER_L`), `WCLogP`, `ccLogD74`, `CLogS`, COSMO-2D/GB-2D solvation, VSA (SlogP/SMR/PEOE/EState), BCUT, Broto–Moreau Autocorrelations (ATS/MATS/GATS), CPSA, Moments, Aromatic patterns, Framework, Pharmacophore |
| **Counts** | 896 | Element counts, bond types, rings, functional groups, MQN (42), E-State atom counts, Atom Pairs |
| **Steric** | 497 | Van der Waals & McGowan volumes, TPSA, Kappa shape, Chi connectivity, Walk counts, Ring complexity, steric occlusion, Sterimol |
| **Electronic** | 430 | Gasteiger–Marsili PEOE partial charges, E-State sums, polarizability, refractivity, Hückel π-response, frontier/HSAB chemistry |
| **Custom (Graph)** | 304 | Graph density, centrality, clustering, spectral radius, Ricci curvature, Hodge/WaterShell, persistent homology, ETA, Information Content |
| **Energetic** | 128 | Born solvation proxies, FMO hardness, elastic phonon modes, Hansen solubility parameters (`HansenHBond`) |
| **Ratios** | 77 | Elemental stoichiometry, hybridization, electronegativity, ionization ratios |
| **Constitutional** | 36 | Element combinations, bond environments, conjugation counts |
| **Bitstring** | 30 | Electronic case bits, dipoles, popcounts, structural masks |
| **Fingerprint** | 30 | SMILES n-gram hashes, MinHash signatures |

- **Structural Fingerprints (Optional Toggles):** Pair or replace `cchem` descriptors with **Morgan ECFP4 / ECFP6** (`1024` or `2048` bits) and **MACCS 166 structural keys** (computed in parallel via RDKit). One-click presets switch between **cchem**, **Fingerprints**, and **Hybrid** (`cchem` + ECFP4).
- Descriptors are computed in parallel across dedicated 8 MB stack worker threads using `cchem`'s batch-resolved cache (`descriptors_compute_resolved`). The computed matrix is cached per dataset and can be exported directly to CSV.

---

## Models, Metal GPU Boosting & Applicability Domain

All preprocessing (missing-value handling, low-variance filtering, greedy collinearity pruning on continuous descriptors, support-preserving binary fingerprint retention, and z-score standardization) is fitted **strictly inside each training fold** to prevent data leakage.

- **Six Native Engines:**
  - **XGBoost / LightGBM / CatBoost (Metal GPU — Default):** Custom Apple Silicon Metal 3.1 histogram engine (`QSARHistGBDT.metal`) with zero-copy unified memory (`MTLResourceStorageModeShared`), zero-atomic `simd_sum` binary kernel for ECFP/MACCS bits, parallel 256-thread SIMD prefix-sum & argmax, in-place *Histogram Subtraction Trick*, native missing-value (`NaN`) direction learning (`defaultLeft`), L1 (`α`) / L2 (`λ`) / `γ` regularization, automatic Binary Log-Loss with Youden threshold calibration & auto `scale_pos_weight`, optional **Pseudo-Huber** robust loss, and internal early stopping. Supports **five tree strategies**:
    - **3× Hybrid Ensemble** *(default)* — combines **Leaf-wise + Oblivious + Extra-Trees** in a single Metal GPU session and folds them into one flat ensemble.
    - **Leaf-wise (LGBM/XGB)** — batched best-first `lossguide` (`maxLeaves`, default 31) with `colsample_bynode`.
    - **Oblivious (CatBoost)** — symmetric level-wise trees via fused `qsarHistObliviousReduce` GPU kernel.
    - **Extra-Trees (LGBM)** — randomized split thresholds for reduced scaffold variance.
    - **DART** — dropout boosting with exact weight conservation.
    - Plus optional **Linear Leaves** (local Ridge regression on root-to-leaf path features for extrapolation), **GOSS** (*Gradient-based One-Side Sampling*, auto $\ge 4\,000$ molecules), and **EFB** (*Exclusive Feature Bundling* for sparse fingerprint bits).
  - **Ridge Regression (L2):** Primal (`p ≤ n`) / dual (`p > n`) Cholesky solver via Eigen.
  - **ElasticNet (L1 + L2):** Coordinate descent for sparse, interpretable linear models.
  - **PLS (Partial Least Squares):** NIPALS latent-variable regression with **VIP** (Variable Importance in Projection) scores.
  - **Random Forest:** TBB-parallel bootstrap CART ensemble with tree-variance epistemic uncertainty.
  - **Gradient Boosted Trees (CPU GBDT):** Sequential L2-regularized trees with row/column subsampling.
- **Splitting & Validation:** Random split or **Murcko Scaffold split** (DeepChem largest-scaffold-first protocol with seeded tie-breaking and binary class-balance guard, also enforced across k-fold CV folds). Reports $R^2$, $Q^2$ (CV), RMSE, MAE, Pearson $r$, Spearman $\rho$, plus **ROC-AUC** and **Balanced Accuracy** on binary targets.
- **Applicability Domain (AD):** Standardized 5-nearest-neighbor distance to the training set with a 95th-percentile LOO threshold, plotted against residuals in the evaluation dashboard and flagged on every new prediction.
- **Model Persistence:** Save and reload self-contained `.druseqs.json` model files (including scaler parameters, selected feature indices, optional linear leaves & EFB bundles, AD reference set, and weights/trees).

---

## Verified Bioactivity, ADME & Descriptor Benchmarks

All benchmarks below use **Murcko Scaffold Split (80/20)** + **5-Fold Scaffold Cross-Validation** on Apple Silicon.

### 1. Druse Native Metal GPU Engine (1,630 `cchem` Descriptors + MLFER / Fingerprints)

| Dataset | Task | Features & Strategy | 5-Fold CV | Held-Out Test | Runtime |
|---|---|---|---|---|---:|
| **BACE-1** (1,513 mols) | Bioactivity (`pIC50`) | `ECFP4+MACCS` · 3× Ensemble | $Q^2$ = 0.634 | **$R^2$ = 0.694** ($\rho$ = **0.821**) | 12.3 s |
| **ChEMBL EGFR** (616 mols) | Bioactivity (`pIC50`) | `Hybrid` (`cchem`+ECFP4) · 3× Ensemble | **$Q^2$ = 0.657** ($\rho$ = 0.811) | **$R^2$ = 0.656** ($\rho$ = **0.822**) | 6.3 s |
| **ChEMBL EGFR** (616 mols) | Bioactivity (`pIC50`) | `ECFP4+MACCS` · 3× Ensemble | **$Q^2$ = 0.675** ($\rho$ = 0.822) | **$R^2$ = 0.671** ($\rho$ = **0.839**) | 14.0 s |
| **BBBP** (1,983 mols) | ADME (Binary BBB) | `cchem` (1,630 + MLFER) · Leaf-wise | AUC = 0.901 (Bal 82.1%) | **AUC = 0.935** (Bal 85.8%) | **5.4 s** |
| **BBBP** (1,983 mols) | ADME (Binary BBB) | `Hybrid` (1,630 + ECFP4) · 3× Ensemble | **AUC = 0.910** (Bal 82.6%) | **AUC = 0.935** (Bal **87.5%**) | 35.2 s |
| **ESOL** (1,117 mols) | Solubility (`logS`) | `cchem` (1,630) · 3× Ensemble + Linear | **$Q^2$ = 0.924** (RMSE 0.577) | **$R^2$ = 0.934** (RMSE 0.528, $\rho$ = 0.971) | 16.8 s |

### 2. Apples-to-Apples Package Comparison (Same Split & XGBoost 3.4.1 on 5,300 Molecules)

| Descriptor Engine | 2D Descriptors | Extraction (5,300 mols) | EGFR Test $R^2$ | BACE-1 Test $R^2$ | BBBP Test AUC | ESOL Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| **`cchem` (Druse C11)** | **1,630** | **12.7 s** *(419 mol/s)* | **0.686** | 0.655 | 0.906 *(0.935 w/ MLFER)* | 0.914 |
| **RDKit 2D** | 217 | 23.6 s *(225 mol/s)* | 0.673 | 0.665 | 0.902 | 0.916 |
| **Mordred 2D** | 1,613 | 178.8 s *(14× slower)* | 0.603 | 0.615 | 0.911 | 0.913 |
| **PaDEL 2D (Java 8)** | 1,444 | 764.3 s *(60× slower)* | 0.614 | 0.649 | 0.952 | 0.921 |
| **ECFP4 + MACCS** | 2,214 | 18.0 s *(295 mol/s)* | **0.702** | **0.690** | 0.914 | 0.802 |

---

## DruseScript Reference

```bash
# List cchem descriptor categories (3,824 descriptors including Abraham MLFER)
druse --eval "qsar descriptors"

# Fetch MoleculeNet BBBP and train Metal GPU XGBoost (3x Hybrid Ensemble) on cchem + ECFP4
druse --eval "qsar fetch moleculenet bbbp; qsar train model=xgb features=hybrid boost=ensemble split=scaffold cv=5"

# Fetch MoleculeNet ESOL, train with Linear Leaves for extrapolation, and predict Aspirin
druse --eval 'qsar fetch moleculenet esol; qsar train model=xgb features=cchem boost=ensemble linear=true split=scaffold cv=5; qsar predict "CC(=O)Oc1ccccc1C(=O)O"'

# Fetch ChEMBL bioactivities for EGFR (CHEMBL203) and train on Morgan ECFP4 + MACCS
druse --eval "qsar fetch chembl CHEMBL203 metric=ic50 max=1000; qsar train model=xgb features=fingerprints boost=ensemble split=scaffold cv=5"

# CatBoost-style Oblivious Trees or Pseudo-Huber robust loss for noisy ChEMBL assays
druse --eval "qsar fetch moleculenet bace; qsar train model=xgb features=hybrid boost=oblivious loss=huber split=scaffold cv=5"

# Stream-import a massive local SDF / SMI / TSV / CSV database with GOSS & EFB acceleration
druse --eval "qsar load compounds.sdf target=pIC50 max=50000; qsar train model=xgb features=hybrid boost=leafwise goss=on efb=on split=scaffold cv=5"
```
