# Apple Silicon Acceleration, Metal GPU Engines & Performance Tuning

Druse is built natively for Apple Silicon (M1 / M2 / M3 / M4) using **Metal compute shaders**, **ARM64 NEON SIMD**, **Apple Accelerate**, **Grand Central Dispatch (GCD)**, and **MLX** on unified memory — with zero Python runtime overhead.

## 1. What Runs on Metal GPU vs ARM64 NEON CPU

### Metal GPU Compute Engines
- **Molecular Docking** (`DockingGridMaps.metal`, `DockingGA.metal`, `DockingMonteCarlo.metal`, `DockingLocalSearch.metal`, `DockingScoring.metal`, `FlexDocking.metal`, `FragmentDocking.metal`, `DrusinaKernels.metal`): grid map precomputation, Genetic Algorithm, Replica-Exchange Monte Carlo (REMC), BFGS/Nelder–Mead local search, flexible sidechains, and fragment docking.
- **3D Conformer Generation & Force Field** (`FastDG.metal`, `MMFF94.metal`): batched 4D→3D Distance Geometry conformer generation (`ligand bench3d` compares Metal FastDG+MMFF94 vs RDKit CPU ETKDGv3) and batched MMFF94 minimization / ligand strain.
- **Joint Complex Refinement & GBVI/WSA** (`ComplexMinimize.metal`): tiled OBC-II GBSA + AMBER/GAFF nonbonded + bonded L-BFGS minimization (`refine complex`, `rescore gbwsa`).
- **Dynamic Stability Mini-MD** (`ComplexMD.metal`): fused single-threadgroup BAOAB Langevin MD (`stability`, default `backend=metal`), keeping all pocket atoms (`N ≤ 512`) in 24 KB on-chip threadgroup SRAM with rigid-shell Born precomputation and 3 fs heavy-atom timesteps (~1 dispatch per frame).
- **Neural Scoring & pKa** (`DrusML1.metal`, `PIGNet2Compute.metal`, `PKaGNNCompute.metal`): Metal GPU inference for DrusML1, PIGNet2, and MicrostateGPS pKa GNN.
- **QSAR GPU Histogram Boosting** (`QSARHistGBDT.metal`): 256-bin `gpu_hist` XGBoost/LightGBM/CatBoost ensemble training (`qsar train model=xgb`).
- **Protein Prep & Visualization** (`FASPREnergyCompute.metal`, `LoopRefineCompute.metal`, `PreparationMinimizeCompute.metal`, `SurfaceCompute.metal`, `RenderShaders.metal`, `XTBCompute.metal`): sidechain packing, loop refinement, molecular surfaces, and 60+ fps 3D rendering.
- **Local Drusio AI Assistant (MLX)**: on-device LLM + ColBERT help-index inference on unified memory.

### ARM64 NEON SIMD & Multi-Core GCD CPU Engines
- **`cchem` Native C11 Engine**: 3,824 molecular descriptors, **WaveFP** (Kuramoto wave interference), **Autocorr2D** (310 bit-parallel autocorrelations), **PharmFP / FCFP4**, Murcko scaffold splitting, and 2 MB parallel CSV/SDF streaming.
- **OpenMM CPU Platform (NEON `fvec4` + OpenMP)**: multithreaded SIMD fallback for `stability backend=openmm`, `refine openmm`, and loop refinement (plugins loaded automatically from the bundled `plugins/` directory).
- **RDKit, Gemmi & GFN2-xTB**: SMILES parsing, sanitization, substructure/MCS matching, PDB/mmCIF I/O, and semi-empirical quantum refinement (`refine gfn2`).

## 2. Practical Speed & Tuning Tips
- **CPU Core Limit**: adjust in **Settings ▸ Performance** (`⌘,`) or via CLI `settings set cores=<N>` / `--cores <N>` (keeps the Mac responsive during long CPU jobs like GFN2-xTB or large `cchem` runs).
- **Fast Docking vs Thorough Docking**: use `dock preset=fast` (or `standard`) for initial exploration and `thorough` / `refine complex` / `refine gfn2` only on shortlisted hits. Keeping `grid-spacing=0.375` Å balances accuracy and GPU memory.
- **Fast Mini-MD Stability**: `stability` defaults to `backend=metal` (`gbsa=on`). Switch to `gbsa=off` (fast implicit ε=4) for sub-second rapid screening across many poses, or `backend=openmm` to cross-check on OpenMM CPU NEON.
- **Large QSAR Datasets (≥ 4,000–1,000,000 mols)**: use `features=wave+autocorr2d` (~10× faster featurization than 3,824 `cchem` descriptors), enable `goss=on` and `efb=on` (or `auto`), and `model=xgb` (Metal GPU).
- **Benchmarking Conformer Speed**: run `ligand bench3d` in Terminal to measure Metal FastDG + MMFF94 speedup over CPU RDKit ETKDGv3 on your Mac.
- **Unified Memory Guidance**:
  - **8–16 GB Macs**: use `Drusio Compact` (or free OpenRouter API for zero local LLM RAM), keep batch/QSAR datasets modest or stream with `goss=on`.
  - **≥ 24 GB Macs (Pro/Max/Ultra)**: comfortably run `Drusio Standard`, large QSAR ensembles, multi-receptor ensemble docking, and full `refine complex` + `stability` workflows simultaneously.
