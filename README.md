<p align="center">
  <img src="Resources/Assets.xcassets/AppIcon.appiconset/icon_256x256.png" alt="Druse" width="120" height="120">
</p>

<h1 align="center">Druse</h1>

<p align="center">
  <strong>The only all-in-one, GPU-accelerated molecular docking, lead optimization &amp; Auto-QSAR suite built natively for macOS and Apple Silicon.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-macOS_26+-000000?style=flat-square&logo=apple&logoColor=white" alt="macOS">
  <img src="https://img.shields.io/badge/Chip-Apple_Silicon-333333?style=flat-square&logo=apple&logoColor=white" alt="Apple Silicon">
  <img src="https://img.shields.io/badge/GPU-Metal_3-6366F1?style=flat-square&logo=apple&logoColor=white" alt="Metal">
  <img src="https://img.shields.io/badge/Version-1.0.0-10B981?style=flat-square" alt="Version">
  <a href="https://vitruves.github.io/Druse/"><img src="https://img.shields.io/badge/Website-vitruves.github.io%2FDruse-38BDF8?style=flat-square" alt="Website"></a>
  <img src="https://img.shields.io/badge/License-Apache_2.0-D22128?style=flat-square" alt="License: Apache 2.0">
</p>

<p align="center">
  No other application on macOS combines <strong>sub-half-second receptor preparation</strong>, <strong>custom neural pocket &amp; pK<sub>a</sub> prediction</strong>, <strong>hand-written Metal 3 GPU docking &amp; physics (Drusina)</strong>, <strong>quantum GFN2-xTB &amp; mini-MD pose stability</strong>, <strong>3D pocket-guided lead optimization</strong>, <strong>zero-leakage Metal GPU Auto-QSAR (3,824 native <code>cchem</code> descriptors)</strong>, and an <strong>on-device Apple Silicon AI assistant (Drusio)</strong> in a single signed, zero-dependency bundle — fully accessible from both the native SwiftUI Studio interface and headless <strong>DruseScript</strong>.
</p>

<p align="center">
  <a href="#install">Install</a> &nbsp;·&nbsp;
  <a href="#innovations">Innovations</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#drusina">Drusina</a> &nbsp;·&nbsp;
  <a href="#preparation">Prep &amp; Site</a> &nbsp;·&nbsp;
  <a href="#docking">Docking &amp; Refine</a> &nbsp;·&nbsp;
  <a href="#visualization">3D &amp; Analysis</a> &nbsp;·&nbsp;
  <a href="#leadopt">Lead Opt</a> &nbsp;·&nbsp;
  <a href="#qsar">QSAR Studio</a> &nbsp;·&nbsp;
  <a href="#drusio">Drusio AI</a> &nbsp;·&nbsp;
  <a href="#cli">CLI</a> &nbsp;·&nbsp;
  <a href="#docs">Docs</a>
</p>

<br>

<a id="install"></a>
<p align="center"><img src="img/icons/div_download.svg" width="100%" height="32" alt=""></p>

## ⬇ Download & Installation

<p align="center">
  <a href="https://github.com/Vitruves/Druse/releases/download/1.0.0/Druse-1.0.0.dmg">
    <img src="https://img.shields.io/badge/%E2%AC%87%20Download%20Druse%201.0.0%20(Apple%20Silicon)-10B981?style=for-the-badge&logo=apple&logoColor=white&labelColor=0D1117" alt="Download Druse 1.0.0">
  </a>
</p>

- **Zero external runtime:** macOS 26.0+ on Apple Silicon (M1 / M2 / M3 / M4). **Signed &amp; Apple-notarized** Developer ID bundle — drag `Druse.app` to `/Applications` and launch immediately. RDKit, `cchem`, gemmi, OpenMM, Ketcher, Dunbrack rotamers, CoreML/Metal neural weights and native GFN2-xTB are all self-contained inside the app.
- **Install with Homebrew (GUI + `druse` CLI):**
  ```bash
  brew install --cask vitruves/druse/druse
  ```
- **Command-line tool (`druse`) &amp; shell completions (zsh / bash / fish):**
  ```bash
  /Applications/Druse.app/Contents/MacOS/Druse --eval "cli install; cli completions install"
  ```
- **Build from source:** `make deps && make` (or `make dmg` for a portable DMG). See **[Docs/Installation.md](Docs/Installation.md)**.

<p align="center">
  <a href="img/welcome.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/welcome.png">
      <source media="(prefers-color-scheme: light)" srcset="img/light/welcome.png">
      <img src="img/welcome.png" alt="Druse 1.0 native macOS Studio interface (adapts automatically to Light & Dark Mode)" width="900">
    </picture>
  </a>
  <br>
  <sub><em>Native macOS SwiftUI Studio adapting automatically to Light &amp; Dark Mode — with live Apple Silicon telemetry, built-in DruseScript terminal, and floating 3D Drusio assistant. Click any screenshot across this page to view full resolution.</em></sub>
</p>

<br>

<a id="innovations"></a>
<p align="center"><img src="img/icons/div_drusina.svg" width="100%" height="32" alt=""></p>

## ✦ In-House Innovations

Druse is engineered from the ground up for Apple Silicon unified memory and Metal 3 — shipping bespoke physics engines, custom neural networks and pure-C/NEON cheminformatics you will not find together anywhere else on macOS:

| Innovation | Architecture | Why It Matters |
|---|---|---|
| **Drusina** | Hand-written 13-term Metal 3 physical-chemistry potential &amp; analytic L-BFGS | **76.7% `< 2 Å`** (+25.0 pts vs Vina, **5.1× faster**), **0.93 Å median RMSD** with full prep, and **94.0% CASF-2016** (surpassing GOLD ChemPLP &amp; AutoDock Vina) |
| **DrusML1** | Bespoke 10.5k-parameter tiled Metal neural pose ranker | **75.0% `< 2 Å`** and **91.7% `< 5 Å`** across 60 trials in **67.1 s** (**6.2× faster** than 8-CPU Vina) — zero CoreML dispatch overhead |
| **CoreML Pocket Detector** | Custom neural cavity predictor paired with alpha-sphere + DBSCAN + 26-ray buriedness | Automatic druggable pocket discovery (`pocket detect method=auto\|ml\|geometric\|ligand`) plus water-displacement &amp; metal-site analysis |
| **Ligand pK<sub>a</sub> GNN** | Custom Metal graph neural network for per-site ionizable pK<sub>a</sub> prediction | Accurate Boltzmann-weighted protomer &amp; tautomer ensembles at target pH (`0–14`), coupled with Protonate3D-style active-site receptor protonation |
| **`cchem` + Metal Auto-QSAR** | Pure C11 + ARM NEON (**3,824 descriptors** + WaveFP/Autocorr2D/PharmFP) + Metal Histogram GBDT | **29,082 mol/s** (**1,017× faster than Mordred**), zero-leakage Murcko-scaffold Auto-QSAR reaching **0.914 Test ROC-AUC** in seconds |
| **Compensated Metal L-BFGS &amp; Mini-MD** | FP32+residual Metal force-field relaxation, Joint Complex OBC-II GBSA &amp; Langevin Mini-MD | **37–45× faster than OpenMM** (`< 10⁻⁵ kcal/mol` agreement); adds just **~10 ms/trial** for pocket relaxation plus native Metal **GFN2-xTB** QM |
| **Drusio AI Assistant** | On-device Apple Silicon MLX LLM + ColBERT-350M RAG + free OpenRouter cloud failover | Generates parser-verified DruseScript pipelines, diagnoses docked poses (BUPA, energy hotspots, exit vectors) and runs locally offline |

→ **[Docs/Architecture.md](Docs/Architecture.md)**

<br>

<a id="benchmarks"></a>
<p align="center"><img src="img/icons/div_benchmarks.svg" width="100%" height="32" alt=""></p>

## 📊 Benchmarks vs AutoDock Vina & GOLD

Uncontended Apple Silicon measurements on the **30-complex PDBbind refined reference panel** (30 distinct complexes × 2 seeds = **60 trials** per configuration) against **AutoDock Vina 1.2.7** running on all 8 CPU cores (`--cpu 8 --exhaustiveness 8`). Every ligand is rebuilt from connectivity only (`ETKDGv3 + UFF`, crystal coordinates discarded); accuracy is **Top-1 symmetry-aware heavy-atom RMSD without alignment**, and runtime is total wall-clock time across all 60 trials (including launch, I/O, preparation/grids, search, rescoring and export).

<p align="center">
  <a href="img/benchmark_accuracy_dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/benchmark_accuracy_dark.png">
      <source media="(prefers-color-scheme: light)" srcset="img/benchmark_accuracy_light.png">
      <img src="img/benchmark_accuracy_dark.png" alt="Druse 1.0 pose prediction accuracy on 30 PDBbind complexes and CASF-2016 vs AutoDock Vina and GOLD" width="900">
    </picture>
  </a>
</p>

<p align="center">
  <a href="img/benchmark_speed_dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/benchmark_speed_dark.png">
      <source media="(prefers-color-scheme: light)" srcset="img/benchmark_speed_light.png">
      <img src="img/benchmark_speed_dark.png" alt="Druse 1.0 absolute wall-clock runtime across 60 trials vs 8-CPU AutoDock Vina 1.2.7" width="900">
    </picture>
  </a>
</p>

<p align="center">
  <a href="img/benchmark_pipeline_dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/benchmark_pipeline_dark.png">
      <source media="(prefers-color-scheme: light)" srcset="img/benchmark_pipeline_light.png">
      <img src="img/benchmark_pipeline_dark.png" alt="Full 30-complex pipeline ablation: Receptor Preparation, Grid Selection, Search Algorithms, and Post-Docking Refinement vs AutoDock Vina" width="900">
    </picture>
  </a>
</p>

<details>
<summary><strong>Complete 30-Complex Benchmark Matrix (1,080 measured trials) &amp; CASF-2016 Tables</strong></summary>

<br>

**1. Scoring Functions &amp; Full Preparation Pipeline** *(30 PDBbind complexes × 2 seeds = 60 trials, 24 Å box)*:

| Configuration | `< 1 Å` | `< 2 Å` | `< 5 Å` | Median RMSD | Total Time (60) | Speedup vs Vina |
|---|---:|---:|---:|---:|---:|---:|
| **Drusina** *(REMC + explicit rerank)* | 48.3% | **76.7%** | 88.3% | 1.10 Å | 81.1 s | **5.1×** |
| **Full Prep Pipeline + Drusina** *(loops, FASPR, pH 7.4, charges)* | **51.7%** | 75.0% | 88.3% | **0.93 Å** | 93.3 s | **4.4×** |
| **DrusML1** *(bespoke Metal neural ranker)* | 43.3% | 75.0% | **91.7%** | 1.07 Å | 67.1 s | **6.2×** |
| **Drusina** *(grid only, no explicit rerank)* | 48.3% | 75.0% | 88.3% | 1.11 Å | 76.2 s | **5.4×** |
| **Druse Vina + PIGNet2**\* *(physics-informed GNN)* | 35.0% | 66.7% | 86.7% | 1.59 Å | 71.3 s | **5.8×** |
| **Druse Vina** *(+ analytical site ranking)* | 38.3% | 65.0% | 83.3% | 1.41 Å | 65.6 s | **6.3×** |
| **Druse Vina** *(raw energy, no rescoring)* | 25.0% | 60.0% | 65.0% | 1.64 Å | 65.7 s | **6.3×** |
| **AutoDock Vina 1.2.7** *(8 CPU, exh. 8, no prep)* | 25.0% | 51.7% | 68.3% | 1.82 Å | 414.7 s | 1.0× |

**2. Grid Selection, Search Algorithms &amp; Post-Docking Refinement Ablations** *(same 30 complexes × 2 seeds = 60 trials)*:

| Axis | Option Tested | `< 1 Å` | `< 2 Å` | `< 5 Å` | Median RMSD | Total Time | vs Vina |
|---|---|---:|---:|---:|---:|---:|---:|
| **Grid Selection** | Known 24 Å box + Full Prep | **51.7%** | **75.0%** | **88.3%** | **0.93 Å** | 93.3 s | **4.4×** |
| **Grid Selection** | Compact 20 Å grid + Full Prep | 48.3% | 71.7% | 85.0% | 1.02 Å | 92.9 s | **4.5×** |
| **Grid Selection** | Fitted pocket-residue grid + Full Prep | 41.7% | 60.0% | 81.7% | 1.69 Å | 93.2 s | **4.4×** |
| **Grid Selection** | Blind `pocket detect method=auto` (zero ligand info)\*\* | 23.3% | 40.0% | 48.3% | 5.13 Å | 98.1 s | **4.2×** |
| **Algorithm** | **REMC** (8 temperature replicas, Drusina) | **48.3%** | **76.7%** | **88.3%** | **1.10 Å** | 81.1 s | **5.1×** |
| **Algorithm** | **GA/ILS Default** (`300×300×3`, Hybrid placement) | 36.7% | 63.3% | 75.0% | 1.47 Å | 90.0 s | **4.6×** |
| **Algorithm** | **GA/ILS Fast** (`200×200×2`, Hybrid placement) | 33.3% | 51.7% | 71.7% | 1.61 Å | **52.8 s** | **7.9×** |
| **Algorithm** | **GA/ILS + Triangle Matcher** (`placement=triangle`) | 33.3% | 50.0% | 70.0% | 2.00 Å | 52.9 s | **7.8×** |
| **Refinement** | Raw Grid Only (no rerank / relax / strain) | 48.3% | 75.0% | 88.3% | 1.11 Å | 75.4 s | **5.5×** |
| **Refinement** | + Explicit-Atom Basin-Hopping Rerank | 48.3% | **76.7%** | 88.3% | 1.10 Å | 81.1 s | **5.1×** |
| **Refinement** | + Metal L-BFGS Pocket Relaxation *(+10 ms/trial)* | 48.3% | **76.7%** | 88.3% | 1.10 Å | 81.7 s | **5.1×** |
| **Refinement** | + MMFF94 Ligand Strain Penalty | 48.3% | **76.7%** | 88.3% | 1.10 Å | 81.7 s | **5.1×** |

**3. CASF-2016 Docking Power** *(285 complexes, Top-1 `< 2 Å`; baselines from Su et al., JCIM 2019)*:

| Method | Incl. native | Decoys only |
|---|---:|---:|
| **Drusina** *(Druse 1.0, purely analytical)* | **94.0%** | **89.8%** |
| **GOLD (ChemPLP)** | 91.6% | 86.0% |
| **AutoDock Vina** | 90.9% | 85.6% |

<sub>\*Bundled PIGNet2 checkpoint was trained on PDBbind; **Drusina** is purely analytical with zero ML overlap. \*\*Blind auto-pocket detection has zero crystal-ligand coordinates; on homodimers (e.g. `10gs`) it can legitimately select the symmetric chain's identical cavity.</sub>

</details>

→ **[Docs/Benchmark.md](Docs/Benchmark.md)**

<br>

<a id="drusina"></a>
<p align="center"><img src="img/icons/div_drusina.svg" width="100%" height="32" alt=""></p>

## ⚡ Drusina — Calibrated Physics on Metal

Where AutoDock Vina relies on five isotropic distance terms that are blind to charges, H-bond linearity, aromatic rings, halogens and metals, **Drusina** pairs a calibrated 70/30 Vina/Vinardo steric backbone with eight explicit physical-chemistry modules evaluated natively on Apple Metal 3:

<p align="center">
  <a href="img/drusina_vs_vina.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/drusina_vs_vina.png">
      <source media="(prefers-color-scheme: light)" srcset="img/drusina_vs_vina_light.png">
      <img src="img/drusina_vs_vina.png" alt="Physical chemistry in AutoDock Vina vs Drusina on Metal" width="900">
    </picture>
  </a>
</p>

- **Directional Buried H-Bonds:** Weights every contact by `D–H···A` linearity (`cos²θ`) and 3D concave pocket burial (`0.50×` solvent-exposed to `1.95×` deeply shielded).
- **AMBER × MMFF94 Electrostatics &amp; Salt Bridges:** Explicit-H Coulomb screening with exact analytical L-BFGS gradients, Donald salt-bridge geometry and like-charge repulsion.
- **Metal Coordination:** AutoDock4Zn-calibrated monodentate coordination (`Zn²⁺`, `Mg²⁺`, `Fe`, `Mn`, `Ca²⁺`), automatic lone-pair masking on coordinating `HIS ND1/NE2` and sulfonyl steric wall.
- **Aromatic, Amide, Halogen &amp; Chalcogen Physics:** Parallel &amp; T-shaped π–π stacking (Togo), peptide amide–π (Harder), π–cation, σ-hole halogen bonds (`Cl/Br/I···O`), fluorophilic `C–F···C=O` and `S–π` contacts (Bissantz).
- **Burial Desolvation &amp; Torsion Strain:** Asymmetric penalty on buried unsatisfied polar atoms (BUPA) plus analytical Blondel–Karplus dihedrals and 1–4 steric clashes inside continuous explicit-atom L-BFGS.

→ **[Docs/Scoring.md](Docs/Scoring.md)**

<br>

<a id="preparation"></a>
<p align="center"><img src="img/icons/div_preparation.svg" width="100%" height="32" alt=""></p>

## 🔧 Receptor Preparation & Binding Site

Turn raw PDB or mmCIF structures into protonated, charge-assigned, docking-ready receptors in **0.18–0.45 s on Apple Silicon** (only **+0.20 s/complex** end-to-end overhead in our 30-complex benchmark — boosting sub-Ångström `< 1 Å` accuracy to **51.7%** and cutting median RMSD to **0.93 Å**!).

- **One-Pass Cleanup &amp; Repair:** Preferred altloc selection, water policies (`remove`, `keep`, `pocket` within radius), structural metal preservation (`Zn²⁺/Mg²⁺/Fe/Mn/Ca²⁺`), missing heavy-atom reconstruction, automatic **loop modelling up to 15 residues** (SEQRES-aware + GPU/OpenMM relaxation), **ACE/NME** capping, and GPU **FASPR** Dunbrack side-chain repacking.
- **pH Protonation &amp; Coupled Active-Site Optimization:** PROPKA-style titration (pH `0–14`), clique-optimized Asn/Gln flips + 6 His tautomers + rotatable polar H, **Protonate3D-style coupled protein+ligand protonation** (`prep complex-protonate`), and five partial-charge models (**GPU EEM**, **QEq** with Klopman–Ohno shielding, **Gasteiger**, **RDKit templates**, **GFN2-xTB**).
- **Multi-Mode Binding Site &amp; Grid Selection:** **CoreML neural pocket detector**, **Alpha-sphere + DBSCAN** geometric probing with 26-direction buriedness &amp; druggability scoring, ligand-centered / residue-defined pockets, explicit/fitted grid boxes, plus **pocket water displacement** (`pocket waters show`) and **vacant metal coordination-site** (`pocket metals show`) analyzers.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="img/prepare.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/prepare.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/prepare.png">
          <img src="img/prepare.png" alt="One-pass Protein Preparation panel" width="440">
        </picture>
      </a>
      <br><sub><strong>Protein Preparation</strong> — loops, FASPR, pH 7.4, coupled H &amp; charges</sub>
    </td>
    <td align="center" width="50%">
      <a href="img/binding_site.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/binding_site.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/binding_site.png">
          <img src="img/binding_site.png" alt="Site Finder with CoreML and Alpha-Sphere pocket detection" width="440">
        </picture>
      </a>
      <br><sub><strong>Site Finder</strong> — CoreML + Alpha-sphere pockets &amp; grid framing</sub>
    </td>
  </tr>
</table>

→ **[Docs/Preparation.md](Docs/Preparation.md)** · **[Docs/BindingSite.md](Docs/BindingSite.md)**

<br>

<a id="docking"></a>
<p align="center"><img src="img/icons/div_docking.svg" width="100%" height="32" alt=""></p>

## 🧬 Docking, Scoring & Refinement

Every search engine, scoring function, specialized docking mode and post-docking refinement stage runs natively on Metal 3:

- **Placement &amp; Search Engines:** Alpha-sphere **Triangle Matcher**, **Hybrid** or **Random** initial placement paired with **GA/ILS** (analytical SIMD gradients, ~28× fewer evaluations), **Replica-Exchange Monte Carlo (REMC)**, or hierarchical **Fragment Growth** with beam-search pruning and optional SMARTS scaffold anchoring.
- **Specialized Docking Modes:**
  - **Flexible Sidechains (`flex` / `flex-auto`):** Soft induced-fit rotation of up to 6 pocket-lining sidechains.
  - **Displaceable Pocket Waters (`water=displaceable`):** Crystallographic water bridging &amp; displacement energy modelling (`fixed` / `strip` / `displaceable`).
  - **Template / Core-Constrained Docking:** `tethered` (flat-bottom harmonic) or `hard` scaffold restraint to a 3D reference pose.
  - **Covalent Warhead Docking:** Built-in library of **16 covalent reaction mechanisms** targeting catalytic `CYS`, `SER`, `LYS` and more.
  - **Receptor &amp; Ligand Ensembles:** Multi-conformation **Receptor Ensemble** docking + Boltzmann-weighted **Ligand Ensemble** (`protomers × tautomers × conformers` with `-RT·ln(p)` offset).
  - **Pharmacophore Constraints &amp; 2D Ketcher Editor:** Paint preferred H-bond, π-stack, halogen, metal, ionic or hydrophobic interactions directly in 2D/3D (`hard` / `soft` weights).
- **Scoring &amp; Rescoring:** **Drusina**, **DrusML1**, **Vina** (+ analytical site rank), **PIGNet2** (physics-informed GNN) and **GBVI/WSA** rescoring (`rescore`).
- **Post-Docking Refinement &amp; Mini-MD Stability:** Explicit-atom basin-hopping rerank, **compensated-precision Metal L-BFGS pocket relaxation** (OpenMM fallback), **Joint Metal Complex FF + OBC-II GBSA** (`rigid` or `induced-fit`), **MMFF94 strain penalty**, **native Metal GFN2-xTB** semiempirical refinement (`ALPB`/`GBSA`), and **Langevin Mini-MD Pose Stability** (`stability`, Metal GPU or OpenMM CPU) tracking pose RMSD drift and PLIF persistence!

<table>
  <tr>
    <td align="center" width="50%">
      <a href="img/docking.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/docking.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/docking.png">
          <img src="img/docking.png" alt="Compute Dock Setup panel" width="440">
        </picture>
      </a>
      <br><sub><strong>Compute · Dock</strong> — placement, scoring, waters, covalent &amp; refinement</sub>
    </td>
    <td align="center" width="50%">
      <a href="img/results.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/results.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/results.png">
          <img src="img/results.png" alt="Docking and Screening Results panel" width="440">
        </picture>
      </a>
      <br><sub><strong>Results &amp; QC</strong> — PoseBusters checks, energy terms, Refine &amp; Drusio</sub>
    </td>
  </tr>
</table>

→ **[Docs/Docking.md](Docs/Docking.md)** · **[Docs/Scoring.md](Docs/Scoring.md)** · **[Docs/VirtualScreening.md](Docs/VirtualScreening.md)**

<br>

<a id="visualization"></a>
<p align="center"><img src="img/icons/div_visualization.svg" width="100%" height="32" alt=""></p>

## 🔬 3D Visualization, Analysis & Interaction Diagrams

A triple-buffered Metal 3 viewport renders analytic impostor spheres &amp; cylinders, secondary-structure ribbons, **Connolly molecular surfaces** (ESP, hydrophobicity, pharmacophore), interactive **Z-slab pocket clipping**, 3D interaction dashes, ghost poses, GPU object-ID picking, interactive Sequence Editor and arbitrary-resolution headless snapshots.

- **Deep Pose &amp; Screening Analytics:** Leader RMSD clustering, **PoseBusters geometric validity**, **per-residue &amp; per-atom energy breakdown (`breakdown`)**, **BUPA** (buried unsatisfied polar atoms), **ΔSASA &amp; shape complementarity (`complementarity`)**, **11-bit PLIF fingerprints (`plif`)**, virtual screening **enrichment (ROC-AUC, PR-AUC, BEDROC, EF 1%/5%/10%)**, **multi-scorer consensus**, **Murcko-diverse hit picking (LE / LLE / LELP)**, **cross-docking selectivity matrices**, and structured report/SDF/CSV/PDB export.
- **Publication-Ready 2D Interaction Diagrams (`interactions diagram`):** Automatic non-overlapping 2D layout exported directly to **PNG, PDF or SVG** with prepared protonation states, exact bond distances and full interaction legends.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="img/doxepin_docking.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/doxepin_docking.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/doxepin_docking.png">
          <img src="img/doxepin_docking.png" alt="Doxepin docked in 3RZE on Metal 3" width="440">
        </picture>
      </a>
      <br><sub><strong>3D Metal Viewport</strong> — 3RZE + Doxepin (−11.4 kcal/mol, interactions &amp; grid)</sub>
    </td>
    <td align="center" width="50%">
      <a href="img/doxepin_surface.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/doxepin_surface.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/doxepin_surface.png">
          <img src="img/doxepin_surface.png" alt="Z-slab clipped Connolly hydrophobicity surface of 3RZE" width="440">
        </picture>
      </a>
      <br><sub><strong>Connolly Surface + Z-Slab Clipping</strong> — hydrophobic amber &amp; polar patches</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="img/diagram.png">
        <img src="img/diagram.png" alt="2D interaction diagram of Doxepin in 3RZE" width="440">
      </a>
      <br><sub><strong>2D Interaction Diagram (3RZE · Doxepin, 0.4 Å)</strong> — Asp107 salt bridge, Tyr431 H-bond, Tyr108 CH–π</sub>
    </td>
    <td align="center" width="50%">
      <a href="img/diagram_venetoclax.png">
        <img src="img/diagram_venetoclax.png" alt="2D interaction diagram of Venetoclax in BCL-2 (6O0K)" width="440">
      </a>
      <br><sub><strong>2D Interaction Diagram (6O0K · Venetoclax, 61 heavy atoms, 0.3 Å)</strong> — exported as PNG/PDF/SVG</sub>
    </td>
  </tr>
</table>

→ **[Docs/Visualization.md](Docs/Visualization.md)** · **[Docs/Analysis.md](Docs/Analysis.md)**

<br>

<a id="leadopt"></a>
<p align="center"><img src="img/icons/div_leadopt.svg" width="100%" height="32" alt=""></p>

## 🧪 Ligand Library & Lead Optimization

Build, sketch (built-in **Ketcher 2D editor**) or batch-import compounds from `SDF`, `MOL2`, `PDB`, `SMILES` or `CSV/TSV`, enumerate Boltzmann-weighted protomers/tautomers with Druse's **pK<sub>a</sub> GNN** and generate GPU-accelerated MMFF94 conformers. Then evolve any docked hit directly inside the binding pocket with **Lead Optimization**:

- **3D Pocket Exit-Vector Analysis (`leadopt vectors`):** Maps every accessible growth vector on the docked reference pose with exact 3D pocket clearance (Å), subpocket polarity, nearby BUPA hotspots and optional 3D viewport arrows (`pocket-guided=on`, `min-clearance=2.5`, targeted `sites=`).
- **Six Medicinal-Chemistry Edit Families (`edits=`):**
  1. `scan` — aromatic &amp; sp³ C–H / N–H substituent scan
  2. `swap` — functional-group swaps from the customizable catalog (`groups=` / `exclude=`)
  3. `bioisostere` — **71 curated bioisosteric replacements**
  4. `fluorine-scan` — systematic C–H → C–F metabolic/electrostatic probing
  5. `escape-flatness` — aromatic-to-sp³ saturation edits to boost Fsp³
  6. `ring-closure` — intramolecular cyclization / rigidification
- **4-Axis Property Steering &amp; Exhaustive MedChem/ADMET Filters:** Bias generation along `polarity`, `rigidity`, `lipophilicity` and `size` (`-1…+1`), enforce `keep-scaffold` &amp; Tanimoto `similarity`, and gate with **Lipinski**, **Veber**, **RDKit PAINS (A/B/C)**, **Brenk alerts**, **QED**, **SA score**, **Fsp³**, **hERG**, **CYP2D6/3A4**, **BBB**, `max-logp`, `max-mw`, `max-tpsa`, `max-rotb` and `min-logs`.
- **Core-Constrained Mini-Docking &amp; Hit Triage:** Enumerates dominant pH protomers &amp; stereoisomers (`enumerate-states=on`), mini-docks analogs in-panel with **tethered / hard core constraints** (`core-mode=tethered|hard|off`, `mini-budget=fast|balanced|thorough`), and ranks hits by `ΔScore`, `Core Å`, `LE` and growth caps (`min-gain`, `limit-growth`, `max-dmw`, `max-dlogp`).

<table>
  <tr>
    <td align="center" width="50%">
      <a href="img/ligand_database.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/ligand_database.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/ligand_database.png">
          <img src="img/ligand_database.png" alt="Ligand Database with pKa GNN microspecies and properties" width="440">
        </picture>
      </a>
      <br><sub><strong>Ligand Database</strong> — pH 7.4 prep, Ro5/Veber/Fsp³ &amp; per-site <strong>pK<sub>a</sub> GNN</strong></sub>
    </td>
    <td align="center" width="50%">
      <a href="img/lead_optimization.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/lead_optimization.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/lead_optimization.png">
          <img src="img/lead_optimization.png" alt="Lead Optimization analog table, radar profile and core-tethered mini-docking" width="440">
        </picture>
      </a>
      <br><sub><strong>Lead Optimization</strong> — 50 mini-docked analogs, ΔScore, Core Å, QED &amp; radar SAR</sub>
    </td>
  </tr>
</table>

→ **[Docs/Ligands.md](Docs/Ligands.md)** · **[Docs/LeadOptimization.md](Docs/LeadOptimization.md)**

<br>

<a id="qsar"></a>
<p align="center"><img src="img/icons/div_qsar.svg" width="100%" height="32" alt=""></p>

## 📈 QSAR Studio — Zero-Leakage ROC & 3,824 Native `cchem` Descriptors

Open **QSAR Studio** (`⌥⌘Q`) or run headlessly with `qsar`. Powered by vendored C11 + ARM NEON **[`cchem`](https://github.com/Vitruves/cchem)** (**3,824 descriptors** across 10 categories — Abraham MLFER, COSMO-2D/GB-2D solvation, multi-pH micro-pK<sub>a</sub>, Galvez/MDE, NEON interaction tensors + pure-C **WaveFP**, **Autocorr2D**, **PharmFP/FCFP4**, Murcko scaffolds) alongside Morgan **ECFP4/6** + **MACCS 166**, **Auto-QSAR**, and **six native C++20 / Metal GPU engines** (Metal GPU Histogram Boosting: **3× Hybrid Ensemble**, Leaf-wise, Oblivious/CatBoost, Extra-Trees, DART, Linear Leaves, GOSS, EFB, Smooth Tanimoto Kernel blending; plus Ridge, ElasticNet, PLS, Random Forest &amp; CPU GBDT) with **zero Python dependency**.

- **Strict Zero-Leakage Protocol:** Every benchmark below evaluates an **experimental biological or ADME binary endpoint** (zero target-leaking physicochemical proxy descriptors) under a **strict Murcko scaffold split** (zero scaffold overlap between train &amp; test) with **strictly in-fold** variance/correlation selection, imputation, scaling and Auto-QSAR CV selection.
- **Built-In Data Sources &amp; Streaming:** Live **ChEMBL REST API** target fetcher, **Wikipedia Chembox/Drugbox** extractor, **MoleculeNet** presets, direct **Ligand Database** sync, and **2 MB parallel chunked streaming** for massive local `SDF/SMI/TSV/CSV` files.

<p align="center">
  <a href="img/benchmark_qsar_roc_dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/benchmark_qsar_roc_dark.png">
      <source media="(prefers-color-scheme: light)" srcset="img/benchmark_qsar_roc_light.png">
      <img src="img/benchmark_qsar_roc_dark.png" alt="Zero-leakage Murcko-scaffold QSAR ROC curves across 6 biological/ADME datasets and cchem descriptor throughput" width="900">
    </picture>
  </a>
</p>

<details>
<summary><strong>Zero-Leakage QSAR Classification Table (6 Experimental Endpoints) &amp; Descriptor Throughput</strong></summary>

<br>

**Measured Murcko-Scaffold Binary Classification (Apple Silicon Metal GPU, 5-Fold CV, Zero Descriptor Leakage):**

| Dataset (Experimental Endpoint) | Compounds | Scaffolds | Engine | 5-Fold CV AUC | Held-Out Test AUC | Test BalAcc | Train Time |
|---|---:|---:|---|---:|---:|---:|---:|
| **ChEMBL JAK2** (`CHEMBL2971`, pChEMBL ≥ 7.5) | 1,578 | 813 | Auto-QSAR Metal GPU | 0.837 | **0.914** | 81.7% | 23.1 s |
| **ChEMBL EGFR** (`CHEMBL203`, pChEMBL ≥ 7.0) | 1,306 | 384 | Auto-QSAR Metal GPU | 0.904 | **0.911** | 81.7% | 15.4 s |
| **MoleculeNet BBBP** (Blood–Brain Barrier) | 1,966 | 1,114 | XGB-GPU Hybrid Leaf-wise | 0.910 | **0.908** | **84.4%** | **2.65 s** |
| **MoleculeNet BBBP** (Blood–Brain Barrier) | 1,966 | 1,114 | Auto-QSAR Metal GPU | **0.916** | 0.903 | 83.7% | 57.8 s |
| **ChEMBL Thrombin** (`CHEMBL204`, pChEMBL ≥ 7.0) | 1,847 | 773 | Auto-QSAR Metal GPU | 0.880 | **0.889** | 81.3% | 32.0 s |
| **ChEMBL hERG** (`CHEMBL240`, pChEMBL ≥ 6.0) | 1,538 | 812 | Auto-QSAR Metal GPU | 0.830 | **0.852** | 75.0% | 30.5 s |
| **MoleculeNet BACE-1** (β-Secretase 1) | 1,512 | 653 | Auto-QSAR Metal GPU | 0.891 | **0.841** | 77.0% | 37.4 s |

**2D Descriptor Computation Throughput** *(5,000-molecule batch on Apple Silicon)*:

| Engine | Language | 2D Descriptors | Throughput | Time (5,000 mol) | Relative Speed |
|---|---|---:|---:|---:|---:|
| [**`cchem`**](https://github.com/Vitruves/cchem) *(Druse QSAR Studio)* | Pure C11 + SIMD | **1,630** | **29,082 mol/s** | **0.17 s** | **1,017× vs Mordred** |
| **RDKit** | C++ / Python | 132 | 438 mol/s | 11.4 s | 66× slower *(12× fewer)* |
| **Mordred** | Python / RDKit | 1,613 | 28.6 mol/s | 174.9 s | 1,017× slower |
| **PaDEL-Descriptor** *(CDK)* | Java | 1,444 | ~14.3 mol/s | ~350 s | ~2,000× slower |

</details>

<p align="center">
  <a href="img/qsar_studio.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/qsar_studio.png">
      <source media="(prefers-color-scheme: light)" srcset="img/light/qsar_studio.png">
      <img src="img/qsar_studio.png" alt="Druse QSAR Studio with 3,824 cchem descriptors, Auto-QSAR leaderboard and Williams AD plot" width="880">
    </picture>
  </a>
</p>

→ **[Docs/QSAR.md](Docs/QSAR.md)** · **[github.com/Vitruves/cchem](https://github.com/Vitruves/cchem)**

<br>

<a id="drusio"></a>
<p align="center"><img src="img/icons/div_drusio.svg" width="100%" height="32" alt=""></p>

## ✨ Drusio — Built-In Apple Silicon AI Assistant

Meet **Drusio**, Druse's integrated computational-chemistry copilot (`⇧⌘A` or click the floating 3D crystal mascot):

- **100% Local Offline Mode (Apple Silicon MLX):** Runs hardware-adaptive local LLMs via MLX with XGrammar constrained decoding + a local `LFM2.5-ColBERT-350M` MaxSim RAG index over Druse's entire documentation library.
- **Free Cloud Supercharge &amp; Automatic Failover:** Optionally link a free **OpenRouter** API key ($0/token `:free` models verified live at launch, plus OpenAI, Mistral, Groq or local Ollama/LM Studio) — with automatic failover and seamless offline fallback to local MLX.
- **Parser-Verified DruseScript &amp; Pose Diagnosis:** Every generated script is validated against Druse's real command parser before you click **Run in Terminal**; click **Drusio** in Results to diagnose per-residue energy hotspots, BUPA findings, ΔSASA complementarity and open 3D exit vectors into targeted `leadopt` edits.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="img/drusio.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/drusio.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/drusio.png">
          <img src="img/drusio.png" alt="Drusio AI Assistant generating a parser-verified DruseScript pipeline" width="440">
        </picture>
      </a>
      <br><sub><strong>Drusio AI Assistant</strong> — verified DruseScript + one-click Run in Terminal</sub>
    </td>
    <td align="center" width="50%">
      <a href="img/console.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="img/console.png">
          <source media="(prefers-color-scheme: light)" srcset="img/light/console.png">
          <img src="img/console.png" alt="Built-in DruseScript Terminal with live 3D Metal view and Drusio mascot" width="440">
        </picture>
      </a>
      <br><sub><strong>Live Studio + Terminal</strong> — interactive REPL, 3D Metal view &amp; Drusio</sub>
    </td>
  </tr>
</table>

→ **[Drusio Guide](Assistant/help_sheets/drusio_assistant.md)**

<br>

<a id="cli"></a>
<p align="center"><img src="img/icons/div_console.svg" width="100%" height="32" alt=""></p>

## 💻 DruseScript, Interactive REPL & Headless CLI

Every single GUI action maps 1-to-1 to **DruseScript** — usable inside the built-in terminal (`⌃\``), in an interactive shell REPL (`druse`), or in headless automated pipelines:

```bash
# End-to-end docking + 2D interaction diagram + mini-MD pose stability check
druse --eval "fetch 3rze; prep waters=remove; pocket detect; dock set scoring=drusina; dock; \
              results top=5; interactions diagram doxepin.png; stability backend=metal"

# Zero-leakage QSAR classification on Metal GPU (Murcko scaffold split, 5-fold CV)
druse --eval "qsar fetch moleculenet bbbp; qsar train model=xgb features=hybrid boost=leafwise split=scaffold cv=5"

# 3D pocket-guided Lead Optimization with PAINS/Brenk filters & core-tethered mini-docking
druse --eval "leadopt reference pose=1; leadopt set edits=scan,swap,bioisostere,fluorine-scan \
              pocket-guided=on pains=on brenk=on core-mode=tethered; leadopt generate; leadopt dock; leadopt list hits=on"
```

→ **[Docs/Console.md](Docs/Console.md)** · **[Docs/DruseScript.md](Docs/DruseScript.md)** · **[Examples/](Examples)**

<br>

<a id="docs"></a>
<p align="center"><img src="img/icons/div_docs.svg" width="100%" height="32" alt=""></p>

## 📚 Documentation & Scientific References

| Guide | Topics | Guide | Topics |
|---|---|---|---|
| [Installation](Docs/Installation.md) | Requirements, Homebrew, source build, DMG | [Lead Optimization](Docs/LeadOptimization.md) | Exit vectors, 6 edit families, ADMET, mini-dock |
| [Preparation](Docs/Preparation.md) | Loops, FASPR, pH titration, coupled H, charges | [QSAR Studio](Docs/QSAR.md) | 3,824 `cchem` descriptors, Auto-QSAR Metal GPU |
| [Binding Site](Docs/BindingSite.md) | CoreML + alpha-sphere, waters, metals, grid | [Visualization](Docs/Visualization.md) | Metal renderer, Connolly surfaces, Z-slab, snapshots |
| [Docking](Docs/Docking.md) | GA/ILS, REMC, Fragment, Flex, Covalent, Template | [Analysis](Docs/Analysis.md) | PoseBusters, 2D diagrams, PLIF, BUPA, breakdown |
| [Scoring](Docs/Scoring.md) | Drusina, DrusML1, Vina, PIGNet2, GBSA, GFN2-xTB | [Virtual Screening](Docs/VirtualScreening.md) | Library screening, ROC/BEDROC/EF, consensus |
| [Ligands](Docs/Ligands.md) | pK<sub>a</sub> GNN, protomers, tautomers, conformers | [DruseScript &amp; CLI](Docs/DruseScript.md) | Complete command &amp; headless reference |
| [Benchmark](Docs/Benchmark.md) | 30-complex &amp; CASF-2016 protocols | [Architecture](Docs/Architecture.md) | C++ core, Metal 3 kernels, SwiftUI Studio |
| [Drusio AI](Assistant/help_sheets/drusio_assistant.md) | Local MLX, ColBERT RAG &amp; free OpenRouter | [Settings](Docs/Settings.md) | Cores, theme, telemetry, CLI installation |

<details>
<summary><strong>Scientific References (Drusina Physics, Preparation, QM, Neural Rescoring &amp; Benchmarks)</strong></summary>

<br>

- **Vina &amp; Vinardo baselines:** Trott &amp; Olson, *J. Comput. Chem.* **2010**, 31, 455–461 · Quiroga &amp; Villarreal, *PLoS ONE* **2016**, 11, e0155183.
- **Medicinal chemistry interaction geometries, halogens &amp; desolvation:** Bissantz, Kuhn &amp; Stahl, *J. Med. Chem.* **2010**, 53, 5061–5084 · Williams et al., *Chem. Soc. Rev.* **2013**, 42, 6506–6537 · Labute, *J. Chem. Inf. Model.* **2018**, 58, 121–139.
- **Directional H-bonds, clash softening &amp; local basin relaxation:** Verdonk et al., *Proteins* **2003**, 52, 609–623 (GOLD / ChemScore) · Korb, Stützle &amp; Exner, *J. Chem. Inf. Model.* **2009**, 49, 84–96 (ChemPLP).
- **Salt bridges, amide–π &amp; heteroarene π–π stacking:** Donald, Kulp &amp; DeGrado, *Proteins* **2011**, 79, 898–915 · Harder et al., *J. Med. Chem.* **2013**, 56, 9805–9813 · Togo et al., *J. Med. Chem.* **2023**, 66, 13443–13455.
- **Metal coordination &amp; dihedral gradients:** Santos-Martins et al., *J. Chem. Inf. Model.* **2014**, 54, 2371–2379 (AutoDock4Zn) · Blondel &amp; Karplus, *J. Comput. Chem.* **1996**, 17, 1132–1141.
- **Receptor prep, neural rescoring, QM &amp; CASF-2016:** Olsson et al., *J. Chem. Theory Comput.* **2011**, 7, 525–537 (PROPKA3) · Huang, Pearce &amp; Zhang, *Bioinformatics* **2020**, 36, 3758–3765 (FASPR) · Bannwarth, Ehlert &amp; Grimme, *J. Chem. Theory Comput.* **2019**, 15, 1652–1671 (GFN2-xTB) · Moon et al., *Chem. Sci.* **2022**, 13, 3661–3673 (PIGNet2) · Su et al., *J. Chem. Inf. Model.* **2019**, 59, 895–913 (CASF-2016).

</details>

<br>

<p align="center"><img src="img/icons/div_license.svg" width="100%" height="32" alt=""></p>

## 🛡 License

Apache License 2.0 — see [LICENSE](LICENSE). Third-party attributions and citations are listed in [NOTICE](NOTICE).

<p align="center">
  <sub>Copyright © 2026 Johan H.G. Natter</sub>
</p>
