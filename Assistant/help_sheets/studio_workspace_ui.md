# Druse Studio Workspace, Live Telemetry, Inspector, Settings & Shortcuts

Druse is organized as an integrated native macOS Studio workspace combining a compact left command rail, a maximized 3D Metal viewport, a right Inspector, a collapsible bottom Terminal/Logs dock, and a customizable live hardware telemetry toolbar.

## 1. Main Window Layout
- **Left Command Rail (74 pt, toggle `⌃⌘S`)**: grouped into three pipeline sections that open floating, resizable tool windows so the 3D canvas stays unobstructed:
  - **PREPARE**: **Fetch** (RCSB PDB search & local import), **Prot Prep** (cleanup, repair, loops, protonation, charges & minimization), **Sequence** (chains, residues, secondary structure & subsets), **Ligands** (Ligand Database: 1 compound = 1 row, 2D/3D viewer, protomers & Metal GPU conformers).
  - **DOCKING**: **Site** (Alpha-Sphere / ML / ligand binding-site finder & grid box), **Pharma** (2D scaffold sketcher & pharmacophore constraint designer), **Dock…** (scoring, search, refinement, covalent, waters, batch & flexible docking), **Results** (sortable pose, batch & virtual-screening results table).
  - **ANALYZE**: **Diagram** (2D LigX-style protein–ligand interaction diagram), **PLIF** (11-bit per-residue interaction fingerprints), **Lead Opt** (analog design, 3D exit vectors & mini-docking), **QSAR** (QSAR Studio window).
- **3D Metal Viewport (Center)**:
  - Drag to orbit, scroll/pinch to zoom, Option-drag or right-drag to pan, double-click or press `⌘0` to fit structure.
  - **Drag-and-Drop**: drop `.pdb`, `.cif`, `.sdf`, `.mol2`, `.smi`, or `.druse` project files anywhere on the window to load them immediately (or drop `.druse` scripts to inspect and run in Terminal).
- **Right Studio Inspector (toggle `⌥⌘0`, resizable)**:
  - **Camera & Centering** quick bar (Fit Scene, Protein, Ligand, Pocket, Selection).
  - **Receptor Chains** (per-chain visibility toggle, color swatches, isolate/extract/remove).
  - **Active Ligand** (render mode, carbon color swatches, formal charge, conformer stepper, center).
  - **Global Style** (Ribbon, Cartoon, Ball & Stick, Stick, Surface, hydrogens `⌃⌘H`, sidechains, lighting).
  - **Molecular Surface** (Solvent-accessible / Connolly surface, ESP electrostatic & hydrophobicity coloring, opacity).
  - **Z-Slab Clipping** (front/back clipping planes for deep pockets) and **Selection & Subsets** readout.
- **Bottom Dock (Terminal `⌃\`` & Logs `⇧⌘Y`)**:
  - Hosts the interactive **DruseScript Terminal** and **Activity Logs** (both resizable by dragging the top edge; Terminal can also be detached into its own window via **View ▸ Open Terminal in Separate Window**).
- **Floating Drusio 3D Mascot (`⇧⌘A`)**:
  - Click the floating mascot in the corner to open the Drusio chat bubble popover, drag to reposition anywhere in the window, or right-click to customize hints, color tint, quiet/active animation, chime, **Hide Drusio Icon**, or **Open Drusio in Separate Window**.

## 2. Top Toolbar: Live Telemetry & Activity Capsule
- **Live Telemetry Strip**: displays the active complex / best docking score pill, real-time **CPU** and **Metal GPU** 60-second sparkline load graphs, and **App RAM** footprint. Click the slider icon (`slider.horizontal.2.square`) next to it (or open **Settings ▸ General**) to toggle each widget independently.
- **Activity Capsule**: expands dynamically across available toolbar space to show the currently running operation, live progress bar, and a stop button. Click the capsule to open the **Recent Activity** log popover (or jump to the full Logs panel).

## 3. Standalone Windows, Guided Demo & Bug Reports
- **Show Me Around (Guided Demo)**: available on the Welcome Screen — runs a narrated end-to-end walkthrough docking nafamostat into trypsin (fetch, prep, pocket detection, docking, scoring & interactions).
- **Dedicated Windows**:
  - **Ligand Database** (`⌘L`): full compound library manager with 2D Ketcher sketcher, protomer/tautomer enumeration, pKa/ADMET, and batch docking.
  - **Results Database** (`⇧⌘R`): cross-pose / batch / virtual screening results table, PoseBusters validity, PLIF, **Multi-Pose Analysis** (pairwise RMSD matrix & residue contact heatmap), **Dynamic Stability Check (Mini-MD)**, and HTML/Markdown/SDF/CSV export.
  - **QSAR Studio** (`⌥⌘Q`): dataset acquisition, 3,824 `cchem` descriptors, Metal GPU training, and SMILES prediction.
- **Bug Report** (**Help ▸ Report Bug…**): collects system hardware specs and recent logs into a structured diagnostic report.

## 4. Settings (`⌘,`) — Seven Preference Tabs
1. **General**: appearance theme (`Automatic` / `Light` / `Dark`), toolbar telemetry widget toggles, docking confirmation prompt.
2. **Viewport**: 3D rendering defaults, background/lighting, camera behavior.
3. **Docking**: default scoring, presets, and advanced section visibility.
4. **Logging**: log level, persistent log file toggle, directory (`~/Library/Logs/Druse`), and retention days.
5. **Performance**: CPU core thread limit for parallel CPU engines (RDKit, `cchem`, OpenMM CPU, GFN2-xTB).
6. **Terminal & CLI**: install/uninstall the `druse` symlink (`/usr/local/bin/druse` or `~/.local/bin/druse`) and shell completions (`zsh`, `bash`, `fish`).
7. **Drusio**: Local Apple Silicon MLX vs External API (OpenRouter `:free` models, OpenAI, Mistral, Groq, Ollama/Custom), workspace context sharing, and local package cache.

## 5. Typical End-to-End GUI Workflow in Druse Studio
1. **Load & Prepare**: click **Fetch** (`PREPARE ▸ Fetch`) to download a PDB ID (or drop a `.pdb`/`.cif` on the canvas) → open **Prot Prep** (`PREPARE ▸ Prot Prep`) to clean waters, repair missing atoms/loops, protonate at target pH, assign charges, and minimize.
2. **Prepare Ligands**: open **Ligands** (`PREPARE ▸ Ligands` or `⌘L`) to paste SMILES, import `.sdf`/`.csv`, or sketch in 2D with **Ketcher** → click **Prepare** to enumerate pH protomers/tautomers and Metal FastDG conformers.
3. **Define Binding Site & Optional Constraints**: open **Site** (`DOCKING ▸ Site`) to detect pockets (`Hybrid ML + Geometric`, `ML`, `Geometric`, or `Around Ligand`) and fit the docking box → optionally open **Pharma** (`DOCKING ▸ Pharma`) to paint 2D pharmacophore constraints.
4. **Dock & Refine**: open **Dock…** (`DOCKING ▸ Dock…`) to pick scoring (`Drusina`, `Vina`, `DrusML1`, `PIGNet2`), search (`GA`, `REMC`, `Fragment`), preset, and optional post-dock refinement (`OBC-II GBSA` or `GFN2-xTB`). Monitor live progress in the top toolbar activity capsule.
5. **Analyze & Optimize**: open **Results** (`DOCKING ▸ Results` or `⇧⌘R`) to inspect poses, **PoseBusters** validity, **Energy Breakdown** (with 3D coloring), **Dynamic Stability (Mini-MD)**, **Multi-Pose Analysis**, **2D Diagram**, **PLIF**, **AI Diagnose**, **Lead Opt**, or **QSAR Studio** (`⌥⌘Q`, with 2-stage **Configure** → **Training & Results** + 2D molecule inspection) and export HTML/Markdown reports.

## 6. Essential Keyboard Shortcuts
| Shortcut | Action |
|---|---|
| `⌘O` / `⇧⌘O` / `⌘S` | Open File / Open Project / Save Project |
| `⌃⌘S` / `⌥⌘0` | Toggle Left Navigator Rail / Toggle Right Inspector |
| `⌃\`` / `⇧⌘Y` | Toggle Terminal / Toggle Activity Logs |
| `⇧⌘A` | Show or Hide Floating Drusio Icon |
| `⌘L` / `⇧⌘R` / `⌥⌘Q` | Open Ligand Database / Results Database / QSAR Studio |
| `⌘0` / `⌃⌘H` | Fit Structure to View / Toggle Hydrogens |
| `⌃⌘1`…`⌃⌘5` | Switch 3D Render Mode |
| `⌘,` / `⌘?` | Open Settings / Open Druse Help |
