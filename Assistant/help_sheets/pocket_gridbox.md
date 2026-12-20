# Binding Site Detection, Pocket Metrics, Grid Box, Waters & Structural Metals (`pocket`)

Before running `dock`, `dock batch`, or `screen`, Druse needs a defined binding site (pocket) and a 3D docking grid box (GUI: left-rail **Site** modal `⌘4`).

## Pocket Detection Methods (`pocket detect`)
- `pocket detect [method=auto|geometric|ml|ligand]`
  Runs detection and automatically selects rank #1:
  1. **`method=auto` (Hybrid, default)**: Combines Druse's CoreML Graph Neural Network pocket predictor (`PocketDetector.mlpackage`) with geometric Alpha-Sphere / DBSCAN detection, merging and ranking pockets by druggability. Recommended for blind docking.
  2. **`method=ml`**: CoreML GNN trained on known binding sites — excels at cryptic, shallow, or induced-fit pockets that purely geometric probe methods miss.
  3. **`method=geometric`**: Alpha-Sphere / DBSCAN cavity finder: places probe points on a 1.0 Å grid around the protein, keeps probes 2.0–5.5 Å from the nearest protein atom, casts 26 rays to score buriedness (≥30% occluded required), clusters probes with DBSCAN (`ε = 3.5 Å`, `minPts = 8`), and ranks pockets by `druggability = volume × buriedness × (residue_count / 100)`.
  4. **`method=ligand`**: Centers the pocket and grid box tightly around the currently active ligand (ideal for redocking a crystal ligand or docking analogs into a known co-crystal site).

## Listing, Selecting & Defining Pockets from Residues
- `pocket list` — prints all detected pockets with rank, druggability score, volume (Å³), buriedness fraction, residue count, and center coordinates (`*` marks the selected pocket).
- `pocket select <n>` — selects pocket `#n` (1-based index from `pocket list`) and frames it in the 3D viewport.
- `pocket residues <residues…> [padding=4]` — defines a custom pocket directly around specific residues (e.g., `pocket residues A:ASP189 A:SER195 A:HIS57 padding=5`), sizing the grid box to enclose their atoms plus `padding` Å on every side. Alternatively, use `select …; selection pocket`.

## Configuring & Fitting the Docking Grid Box (`pocket box`)
The grid box defines the 3D volume where precomputed affinity maps are evaluated on the Metal GPU (ligand atoms outside the box incur a steep quadratic boundary penalty of 10 kcal/mol):
- `pocket box fit [around=ligand|pocket] [padding=4] [grid-spacing=x]`
  - Fits the box automatically around the active ligand (`around=ligand`, default if a ligand is loaded) or selected pocket residues (`around=pocket`) with `padding` Å margin on every face (recommended `5–6 Å` for redocking/flexible ligands).
- `pocket box [center=x,y,z] [size=x,y,z] [grid-spacing=x]`
  - Sets box geometry explicitly (`size=` is full box edge lengths in Å, e.g., `size=22,22,22`; omitted center or size keeps the current value).
  - `grid-spacing=` (0.2–1.0 Å): affinity map resolution. Defaults to `0.375 Å` (high accuracy, proteins ≤10k atoms) or `0.500 Å` (larger proteins / faster). Automatically coarsened if the grid would exceed GPU memory.
  - In the GUI 3D viewport, `⌘-drag` translates the wireframe box and `⇧⌘-drag` resizes it interactively.
- `pocket box show` — prints box center, full edge lengths, grid dimensions, grid spacing, and estimated GPU VRAM usage.

## Inspecting Pocket Waters & Structural Metals
- `pocket waters show` — analyzes crystallographic water molecules inside the selected pocket, reporting their H-bond environment and estimated displacement energy penalties (helps decide between `water=strip`, `water=fixed`, or `water=displaceable`).
- `pocket metals show` — analyzes structural metal ions (`Zn²⁺`, `Mg²⁺`, `Fe`, `Mn`, `Ca²⁺`) in the site, reporting coordination geometry, coordinating protein residues, and vacant coordination sites available for ligand chelation (automatically handled by Drusina's AutoDock4Zn-calibrated metal term).

## Worked Examples
```
# Redocking: tight site + 6 Å padded high-resolution box
pocket detect method=ligand
pocket box fit around=ligand padding=6 grid-spacing=0.375
pocket box show
pocket waters show
pocket metals show

# Blind pocket search: inspect candidates and pick pocket #2
pocket detect method=auto
pocket list
pocket select 2

# Catalytic triad pocket
pocket residues A:HIS57 A:ASP102 A:SER195 padding=5
```
