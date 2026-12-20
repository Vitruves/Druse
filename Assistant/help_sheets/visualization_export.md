# 3D Visualization, Surfaces, Z-Slab Clipping, Offscreen Snapshots & File Export (`view`, `export`)

Druse's Metal 3D renderer supports publication-quality interactive and **headless offscreen** rendering (`view snapshot` works in both GUI and CLI headless mode without opening a window!). Pure camera/visibility commands (`fit`, `rotate`, `zoom`, `hide`, `show`, `center`, `step`, `pose show`) are GUI-only and safely ignored in headless runs.

## 1. 3D Display Modes, Coloring & Surfaces (`view`)
- `view [mode=ballstick|space|wire|ribbon] [ligand-mode=ballstick|space|wire|auto] [hydrogens=on|off] [lighting=uniform|directional] [scheme=element|ligand-focus|chain] [surface=on|off] [side-chains=none|interacting|selected|all]`
  - `scheme=element` (CPK colors), `ligand-focus` (muted grey protein + highlighted gold ligand — ideal for figures), or `chain` (distinct color per chain).
  - `side-chains=interacting` draws only pocket residues interacting with the shown pose while keeping the rest of the protein as clean ribbon.
- `view protein [visible=on|off] [mode=…] [color=element|chain|<name|#rrggbb|r,g,b>] [scope=carbons|all] [side-chains=…]`
- `view ligand [visible=on|off] [mode=ballstick|space|wire|auto] [carbon-color=<color|default>] [carbons-only=on|off]`
- `view chain <id> [visible=on|off] [color=cpk|chain|<color>] [scope=carbons|all]`
- `view surface [on|off] [color=uniform|esp|hydrophobicity|pharmacophore] [opacity=0.85] [probe=1.4] [spacing=0.5]`
  - Computes Connolly molecular surface natively on Metal GPU; `esp` = electrostatic potential, `hydrophobicity` = lipophilicity map, `pharmacophore` = HBD/HBA/aromatic/charged patches.
- `view background <0..1>` — backdrop gradient opacity (`0` = flat pure white in Light theme or flat black in Dark theme, ideal for journal figures).
- `view clip [on|off] [thickness=2..40] [offset=-20..20]` — Z-slab depth clipping around the view center or focused pocket (GUI presets: Tight 8 Å, Medium 16 Å, Wide 30 Å).
- `view grid [on|off] [width=0.5..10] [color=<color>]` — docking grid box wireframe.
- `view interactions <on|off>` — toggle 3D dashed protein–ligand contact lines.
- **3D Analysis Overlays**: `breakdown color=on` colors ligand atoms in 3D by per-atom energy contribution (green stabilizing → red clashing/desolvated); `leadopt vectors view=on|off` displays 3D pocket exit-vector clearance arrows.
- `view fit [all|protein|ligand|pocket|selection]` · `view reset` · `view rotate [x=deg] [y=deg] [z=deg]` · `view zoom <0.05..20>` · `view status`.
- `hide selection|chain <id>` · `show all|chain <id>` · `center selection|ligand|protein` · `pose show <n>` · `step search|preparation|ligands|site|docking|results|leadopt|sequence`.

## 2. Publication-Quality Offscreen Snapshots (`view snapshot`)
- `view snapshot <file.png|.jpg|.tiff> [width=1600] [height=1200] [fit=all|protein|ligand|pocket|selection] [theme=dark|light]`
  - Renders directly offscreen on Metal GPU — works identically in GUI and headless CLI scripts!
  - Example:
    ```
    view mode=ribbon ligand-mode=ballstick side-chains=interacting scheme=ligand-focus
    view surface on color=esp opacity=0.45
    view background 0
    view snapshot figures/pose1.png width=2400 height=1600 fit=pocket theme=light
    ```

## 3. Complete Export Reference (`export`)
| Command | Output Formats | Key Options & What It Writes |
|---|---|---|
| `export poses <file>` | `.sdf`, `.pdb` | `top=50`, `cluster-representatives=on\|off`, `protein=on\|off` (PDB only: writes receptor once + poses as chain X). SDF includes every score term as SD tags. |
| `export pose <n> <file>` | `.sdf`, `.pdb` | Single docked ligand pose `#n` without protein. |
| `export complex <n> <file>` | `.pdb` | Prepared receptor + docked pose `#n` merged into one complex PDB. |
| `export results <file>` | `.csv` | `top=N`, `cluster-representatives=on\|off` — full table with total score, Steric, Hydroph, HBond, Torsion, Intra+, cluster, validity, refinement. |
| `export protein <file>` | `.pdb` | `hydrogens=on\|off` (default `on`), `ligand=on\|off` (appends active ligand as HETATM). |
| `export ligand <file>` | `.sdf`, `.mol`, `.pdb` | Active ligand at its current 3D coordinates. |
| `export ligands <file>` | `.sdf`, `.csv`, `.smi`, `.json` | `format=auto\|…`, `subset=all\|prepared\|dockable\|forms`, `conformers=best\|all` (same as `ligand db export`). |
| `export interactions <file>` | `.csv` | `pose=1`, `types=all\|scored` — residue, atom pair, interaction type, distance. |
| `interactions diagram <file>` | `.png`, `.pdf`, `.svg` | `pose=1`, `ligand=on\|off`, `all=on\|off` — the 2D interaction diagram with its legend, on white (works headless). |
| `export breakdown <file>` | `.csv` | `pose=1`, `mode=drusina\|gbsa` — per-residue energy breakdown (Steric, HBond, Elec, Hydroph, Metal, Desolv). |
| `export report <file>` | `.html`, `.md` | `pose=1` — reproducible self-contained HTML (with embedded SVG plots) or Markdown post-analysis report. |
| `export analogs <file>` | `.csv`, `.sdf` | `status=all\|passed\|docked` — Lead Optimization analogs with Core RMSD, QED, SA Score, PAINS/Brenk, ADMET, and 3D docked poses. |
| `export hits <file>` | `.csv`, `.sdf` | `top=100` (SDF) — virtual screening hits from `screen`. |
| `export batch <file>` | `.csv` | Ranked summary from `dock batch`. |
| `export drusml1 <file>` | `.json` | `top=N`, `cluster-representatives=on\|off`, `reference=off\|metal\|openmm` — Metal-computed DrusML1 inputs. |
| `export session-log <file>` | `.txt`, `.log` | Full command history + activity log. |
