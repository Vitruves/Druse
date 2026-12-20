# QSAR Studio — Datasets, 3,824 Native `cchem` Descriptors, Metal GPU Boosting & Prediction (`qsar`)

QSAR Studio (GUI: **QSAR ▸ Open QSAR Studio** `⌥⌘Q` or left-rail **QSAR** modal; CLI: `qsar`) builds regression and binary-classification QSAR/QSPR models natively on Apple Silicon with **zero Python**:
- **3,824 ARM NEON C11 `cchem` molecular descriptors**, including **Abraham MLFER solvation** (`MLFER_A/BH/BO/S/E/L`), `WCLogP`, `ccLogD74`, `CLogS`, VSA, BCUT, Broto–Moreau autocorrelations, CPSA, MQN (42), E-State, Chi/Kappa, graph invariants, Ollivier/Forman-Ricci curvature (`Ricci_`), elastic phonon modes & B-factors (`Phonon_`, `SpecDim_`), 0D persistent homology (`PersHom_`), 2D Generalized-Born solvation (`SolvGB_`), IMHB/COSMO-RS (`HBShield_`, `DipoleRes_`, `Crystal_`), steric occlusion (`StericOcc_`), topological fields (`Torsion2D_`, `WalkAsym_`, `Kirchhoff_`, `RingDual_`), frontier domains (`Chiral3D_`, `MetabSOM_`, `TautPka_`, `AnisoNC_`, `InfoWalk_`, `TopoShape_`, `Hodge_`, `WaterShell_`, `RotFlex_`, `MotifGeo_`, `SpecMom_`, `GraphDyn_`), site-conditioned context (`Site*`), Hückel π-response (`PiMO_`), and VSEPR/NBO/HSAB/Sterimol chemistry (`VSEPR_`, `Strain_`, `NBO_`, `HSAB_`, `CovMet_`, `PiCirc_`, `SterCone_`, `DipVSEPR_`, `GordyVib_`, `ChemSite_`).
- **Native pure-C bioisostere & pharmacophore fingerprints** (~10× faster featurization than 3,824 `cchem` descriptors):
  - **WaveFP (Kuramoto Wave)**: continuous multi-octave harmonic wave interference fingerprint (`r=2` or `r=3`, `512d` or `1024d`).
  - **Autocorr2D (310)**: bit-parallel 2D property autocorrelations (Broto–Moreau ATS/ATSC, Moran MATS, Geary GATS).
  - **PharmFP / FCFP4 (1024-bit)**: circular pharmacophore fingerprint seeded with HBD/HBA/Pos/Neg/Lipophilic/Halogen/Aromatic roles.
- **Structural fingerprints**: Morgan ECFP4/ECFP6 (`256–4096` bits, default `2048`) and MACCS 166 keys via RDKit.
- **Auto-QSAR Best CV R² Search & 2-Stage Studio UI**:
  - In **Train & Validate**, the full-width **Configure** screen lets you pick **Auto (Best CV R²)** (automatically tests up to 6 feature combinations strictly on CV with zero test leakage, refines finalists with 3× Metal GPU ensemble, and shows an Auto-QSAR leaderboard with **Customize Winner**) or **Custom** (2-column layout with algorithm, features, validation, and hyperparameters).
  - Launching training automatically transitions to the **Training & Results** screen showing live progress + 2D dataset molecule gallery, followed by Train/CV/Test metrics, Predicted vs Observed & Williams Applicability Domain plots, a filterable **Validation Molecules** table with 2D structure inspector, Top-20 Feature Importances, and multi-model comparison.
- **Six native learning engines**, led by a custom **Metal GPU Histogram Boosting engine** (`QSARHistGBDT.metal`) supporting XGBoost/LightGBM/CatBoost strategies, plus Ridge, ElasticNet, PLS (NIPALS with VIP scores), Random Forest, and CPU GBDT.
- **Leakage-free preprocessing**: missing-value imputation, low-variance pruning, collinearity filtering, and z-score standardization are fitted strictly inside every training/CV fold.

## 1. Descriptor Catalog & Dataset Sources
- `qsar descriptors [category=text]` — list all 10 `cchem` descriptor categories and counts (or list descriptors in a specific category).
- **ChEMBL REST API**: `qsar fetch chembl <target> [metric=all|ic50|ki|kd|ec50] [max=1000]`
  - Downloads curated `pChEMBL` bioactivities (`standard_relation = '='`), sanitizes/canonicalizes SMILES, and averages duplicate measurements (e.g., `CHEMBL203` for EGFR; `max` `50–5000`).
- **Wikipedia Chembox/Drugbox**: `qsar fetch wikipedia <category…> [property=mp|bp|logp|pka|bioavailability|halflife|ppb|mw] [max=120]`
  - Extracts SMILES + physicochemical/PK properties from Wikipedia categories (`Benzodiazepines`, `NSAIDs`, `Statins`, etc.; `max` `10–400`).
- **MoleculeNet Benchmarks** (one-click, cached in `~/Library/Caches/Druse/qsar/`):
  - `qsar fetch moleculenet <esol|freesolv|lipophilicity|bace|bbbp>`
  - `esol` (Delaney logS solubility, ~1,128 mols, reg) · `freesolv` (hydration ΔG, ~642, reg) · `lipophilicity` (logD7.4, ~4,200, reg) · `bace` (BACE-1 pIC50, ~1,513, reg) · `bbbp` (blood–brain barrier, ~2,039, binary 0/1).
- **Massive Local Databases (`.sdf`, `.smi`, `.tsv`, `.csv`)**:
  - `qsar load <file> [smiles=col] [target=col] [name=col] [max=0]`
  - 2 MB parallel streaming across all CPU cores (`max=0` imports all rows up to `1,000,000`; omit `smiles=` for SDF MolBlocks).

## 2. Training, Predicting & Exporting (`qsar train`, `qsar predict`, `qsar export`)
```
qsar train [model=xgb|xgboost|gbdt|rf|pls|elasticnet|ridge]
           [features=auto|recommended|wave+autocorr2d|wave|autocorr2d|pharmfp|cchem|fingerprints|hybrid]
           [bits=2048] [split=scaffold|random] [cv=5] [test=0.2]
           [loss=auto|huber] [leaves=31]
           [boost=ensemble|leafwise|oblivious|extra_trees|dart]
           [linear=on|off] [goss=auto|on|off] [efb=auto|on|off]
           [smooth=5.0] [tanimoto=auto|on|off]
```
### Key Training Options
- `model=xgb` (default, alias `xgboost`): Metal GPU Histogram Boosting. Other engines: `gbdt` (CPU), `rf`, `pls`, `elasticnet`, `ridge`.
- `features=`: `auto` (tests 6 combinations on CV and refines top 2), `cchem` (3,824 descriptors), `fingerprints` (ECFP4 + MACCS), `hybrid` (`cchem` + ECFP4), `recommended`, `pharmfp`, `wave`, `autocorr2d`, `wave+autocorr2d`.
- `boost=`: `ensemble` (default: 3× Hybrid Leaf-wise + Oblivious + Extra-Trees folded into one ensemble), `leafwise` (`leaves=31`, `0`=depthwise), `oblivious` (CatBoost-style symmetric trees), `extra_trees`, `dart`.
- `linear=on`: LightGBM Linear Leaves for superior regression extrapolation (e.g., ESOL `R² = 0.934`, `Q² = 0.924`).
- `loss=huber`: Pseudo-Huber robust loss for noisy bioactivity assays (e.g., ChEMBL/BACE).
- `goss=auto|on|off` (Gradient-based One-Side Sampling, auto ≥4,000 mols) & `efb=auto|on|off` (Exclusive Feature Bundling for sparse fingerprints).
- `split=scaffold` (default: Murcko Scaffold split, also enforced across k-fold CV) or `random`; `cv=5` (`0–10`); `test=0.2` (`0–0.5`).
- `qsar predict "<SMILES>"` — predicts target value + standardized 5-NN Applicability Domain flag.
- `qsar export <file.csv|.json>` — exports held-out evaluation table (observed, predicted, AD; JSON also saves metrics). Models can be saved/reloaded as self-contained `.druseqs.json` files from the GUI QSAR menu.

## Worked QSAR Recipes
```
# ChEMBL EGFR bioactivity model + aspirin prediction
qsar fetch chembl CHEMBL203 metric=ic50 max=1000
qsar train model=xgb features=hybrid boost=ensemble split=scaffold cv=5
qsar predict "CC(=O)Oc1ccccc1C(=O)O"
qsar export egfr_eval.json

# ESOL aqueous solubility with Linear Leaves
qsar fetch moleculenet esol
qsar train model=xgb features=cchem boost=ensemble linear=on split=scaffold cv=5
qsar predict "CC(=O)Oc1ccccc1C(=O)O"

# Large local SDF database with GOSS + EFB + Huber loss
qsar load compounds.sdf target=pIC50 max=50000
qsar train model=xgb features=hybrid boost=leafwise goss=on efb=on loss=huber split=scaffold cv=5
```
