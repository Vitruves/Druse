# Decision Guide — Choosing Virtual Screening, Lead Optimization & QSAR Strategies

Use this guide to pick the right multi-compound workflow and configure QSAR / Lead Optimization options effectively in GUI or CLI.

## 1. Choosing Between `screen`, `dock batch`, and `leadopt`
- **100 to 100,000+ diverse compounds (hit finding)** → **`screen <lib.smi|.sdf>`**
  - Uses fast rigid Metal prescreening (`prescreen-poses=72`) to filter down to a `shortlist` (default 35%, clamped 128–4096) before running batched GA docking.
  - Tuning tip: For very large libraries (`>20,000` compounds), lower `shortlist=0.10`–`0.15` and keep `grid-spacing=0.5` and `openmm-top=25` for fast turnaround; for smaller focused libraries (`500–2,000`), raise `shortlist=0.5` and `population=80 generations=60`.
  - Follow-up: Export top hits (`export hits top50.sdf top=50`), import into Ligand Database (`ligand load top50.sdf prep=on mode=enumerate`), and re-dock with full `scoring=drusina preset=standard` + `plif compute`!
- **2 to ~200 focused analogs with experimental affinities or tautomer ensembles** → **`dock batch`**
  - Runs full ligand preparation (protomers × tautomers × conformers) and full `dock` settings, and supports **Correlation Analysis** (score vs experimental `Ki`/`pKi`) in Results Database (`⇧⌘R`).
- **Starting from 1 docked hit to design better analogs** → **`leadopt`**
  - Automatically explores medicinal-chemistry modifications (`scan`, `swap`, `bioisostere`), filters on ADMET, and mini-docks candidates directly in the same pocket.

## 2. Lead Optimization Strategy Guide (`leadopt`)
- **3D Pocket-Guided Exploration (Recommended when a docked pose exists)**:
  - Run `leadopt vectors view=on` first to inspect open 3D **exit vectors** (ranked by available pocket clearance Å and nearby unsatisfied polar/hydrophobic subpockets).
  - Use `pocket-guided=on` with `core-mode=tethered` (allows gentle core relaxation while keeping Core RMSD ≤ 1.5 Å) or `core-mode=hard` (locks the core scaffold rigidly).
- **Early potency exploration around a validated core**:
  - `keep-scaffold=on`, `edits=scan,swap,bioisostere,fluorine-scan`, `similarity=0.6`, `count=50`.
  - Keep `groups=default` (or focus with e.g. `groups=F,Cl,Me,OMe,CF3,CN,OH,H`), enable medicinal-chemistry hygiene filters (`pains=on brenk=on min-qed=0.45 max-sa=4.5`), and block toxicophores (`exclude=NO2,Guan`).
- **Breaking flatness & rigidifying bioactive conformations**:
  - Add `edits=escape-flatness,ring-closure` and `min-fsp3=0.25` to raise sp³ character (`Fsp3`), improve solubility, and reduce entropic torsion cost.
- **Avoiding "molecular obesity" (gaining score only by adding greasy mass)**:
  - Enable `limit-growth=on max-dmw=40 max-dlogp=0.8` and `max-logp=4.5` so hits must genuinely improve **Ligand Efficiency (LE)** and **Lipophilic Ligand Efficiency (LLE = pIC50 − logP)**!
- **Fixing specific ADMET liabilities**:
  - Too lipophilic / poor solubility (`logS` low): `lipophilicity=-0.6 polarity=0.5 max-logp=4.0`.
  - High hERG liability (`herg > 0.5`): `herg=on polarity=0.4 lipophilicity=-0.5` (attenuates basic/lipophilic hERG pharmacophore).
  - Too flexible / poor Veber bioavailability: `rigidity=0.6 veber=on lipinski=on`.
  - Metabolic CYP inhibition: `cyp=on` + test fluorine/blocking swaps (`edits=fluorine-scan,swap groups=F,CF3,OMe,CN`).
- **Ionizable analogs**: enable `enumerate-states=on` so protomers/stereoisomers of generated analogs are evaluated before ranking.
- **Validating Lead Opt hits**: `leadopt dock` uses a fast reduced budget for triage. Always promote top hits via `leadopt send database`, then run full `dock batch preset=standard scoring=drusina` + `refine complex mode=induced-fit` + `stability` + `plif compute`!

## 3. QSAR Strategy Guide (`qsar train`)

### Choosing Feature Sets (`features=`)
| Endpoint Type | Best Feature Set | Why |
|---|---|---|
| **Unsure / Best hands-off default** | `features=auto` *(GUI: Auto Best CV R²)* | Benchmarks up to 6 feature combinations strictly inside CV (zero test leakage) and refines finalists with 3× Metal GPU Ensemble; click **Customize Winner** to tweak further. |
| **Fast general default / bioisostere & scaffold generalization** | `features=wave+autocorr2d` or `recommended` (`WaveFP + Autocorr2D + ECFP4`) | Pure-C multi-octave Kuramoto **WaveFP** + 310 bit-parallel **Autocorr2D** featurizes **~10× faster** than 3,824 `cchem` descriptors while achieving strong scaffold-split accuracy (ESOL `R² ≈ 0.895`). |
| **Physicochemical & ADME** (solubility logS, logD, BBBP, MP/BP, pKa) | `features=cchem` (3,824 descriptors incl. Abraham MLFER, SolvGB, COSMO-RS, Phonon, VSEPR/HSAB) or `hybrid` | Whole-molecule electronic, steric, surface-area, and solvation descriptors directly govern physical properties (ESOL `R²=0.934`, BBBP `AUC=0.935`). |
| **Target Bioactivity** (ChEMBL IC50/Ki, BACE-1, kinase/GPCR SAR) | `features=fingerprints` (ECFP4 + MACCS), `pharmfp` (FCFP4 1024-bit), or `hybrid` (`cchem` + ECFP4) | Substructural and pharmacophore fingerprints capture specific receptor-recognition motifs (EGFR `R²=0.671`, BACE-1 `R²=0.694`). Pair with `tanimoto=auto` (or `on`) to blend Tanimoto kernel similarity. |
| **Small / interpretable dataset** (<150 compounds) | `features=recommended` or `cchem` + `model=pls` or `ridge` or `elasticnet` | Reduces overfitting risk and gives signed coefficients / VIP scores. |

### Choosing Model Engine (`model=`) & Boosting Mode (`boost=`)
- **`model=xgb boost=ensemble`** *(default)*: 3× Hybrid Metal GPU Ensemble (Leaf-wise + Oblivious + Extra-Trees). Strongest all-around accuracy on 150–100,000+ compounds.
- **`tanimoto=auto|on|off`**: Blends a Tanimoto similarity kernel on fingerprint blocks with gradient boosting for stronger bioactivity scaffold-split accuracy.
- **`linear=on`**: Enable LightGBM **Linear Leaves** on regression tasks where predicting outside training property extremes matters (dramatically improves solubility/logD extrapolation).
- **`loss=huber`**: Enable **Pseudo-Huber** robust loss on noisy public ChEMBL/literature bioactivity datasets with measurement outliers.
- **`boost=oblivious`** (CatBoost-style symmetric trees) or **`boost=extra_trees`**: Lower variance on tough **Murcko scaffold splits** when `leafwise` overfits.
- **`goss=on efb=on`**: Accelerate massive local datasets (`≥4,000`–`100,000` compounds) with sparse fingerprints.
- **`split=scaffold` (always recommended for drug discovery)**: Proves the model works on new chemical series, not just close analogs. Use `cv=5` and inspect **Applicability Domain** and the **Validation Molecules** 2D inspector on every trained model!
