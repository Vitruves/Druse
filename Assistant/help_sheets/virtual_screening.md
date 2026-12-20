# Virtual Screening & High-Throughput Compound Libraries (`screen` vs `dock batch`)

Druse offers two multi-ligand docking workflows tailored to different library scales:

| Workflow | Command | Recommended Scale | How It Runs |
|---|---|---|---|
| **Virtual Screening** | `screen <library.smi\|.sdf>` | 100 to 100,000+ compounds | Streams file → parallel RDKit 3D prep → batched Metal GPU rigid prescreen → GA-docks the top shortlist → optional pocket/GFN2 refinement & ADMET prediction |
| **Batch Docking** | `dock batch` | 2 to ~200 compounds in Ligand Database | Full preparation (tautomers × protomers × conformers) → full `dock` budget per ligand → supports experimental Ki/pKi correlation plots |

## Virtual Screening Command (`screen`)
Prerequisites: a loaded/prepared protein and a selected binding pocket (`pocket detect` or `pocket box fit`). The active scoring function (`dock set scoring=vina|drusina|…`) governs screening scores.
```
screen <library> [max=100000] [max-rotatable=15] [grid-spacing=0.5]
       [prescreen-poses=72] [shortlist=0.35] [shortlist-min=128] [shortlist-max=4096]
       [population=50] [generations=30] [strain=off|on]
       [openmm-top=25] [pocket-refine=metal|openmm|off] [gfn2-top=0]
       [admet=on|off] [top=20]
```

### Parameter Guide
- `<library>` — path to a `.smi` (SMILES) or `.sdf` multi-molecule file.
- `max=100000` — cap total molecules processed from the file.
- `max-rotatable=15` — skip overly flexible ligands above this rotatable-bond limit.
- `grid-spacing=0.5` Å — coarser grid than single-ligand `dock` (0.375 Å) for higher throughput and lower VRAM.
- **Stage 1 (Batched Metal Prescreen)**: `prescreen-poses=72` (min 16) evaluates rigid poses in huge parallel batches on the Metal GPU to rapidly eliminate poor steric/energetic fits.
- **Stage 2 (Shortlist Promotion & Batched GA)**: `shortlist=0.35` promotes the top 35% of prescreened ligands (clamped between `shortlist-min=128` and `shortlist-max=4096`) to full flexible Genetic Algorithm docking (`population=50`, `generations=30`, mins 20 / 10).
- **Stage 3 (Post-Screening Refinement & ADMET)**:
  - `strain=off|on` — apply MMFF94 strain penalty to hits.
  - `openmm-top=25` + `pocket-refine=metal|openmm|off` — relax pocket around top N hits (`0` disables).
  - `gfn2-top=0` — compute GFN2-xTB single-point energy for top N hits (`0` disables).
  - `admet=on|off` — predict ADMET properties (Lipinski, Veber, logS, hERG, CYP, BBB) for top hits (default `on`).
  - `top=20` — number of top hits printed on completion.

## Reviewing, Stopping & Exporting Screening Hits
- `screen hits [top=20]` — re-display the ranked hit list from the last `screen` run.
- `screen stop` — gracefully cancel a screening job in progress.
- `export hits <file.csv|.sdf> [top=100]` — write hit table (`.csv`) or 3D best poses for top N hits (`.sdf`).

## Post-Screening Analytics: Enrichment, Consensus, Diversity & Multi-State (`enrichment`, `consensus`, `diverse`, `crossdock`)
Also available in GUI via **Results Database (`⇧⌘R`) → Enrichment & Consensus…** (5 tabs: *Correlation*, *ROC & BEDROC*, *Consensus*, *Diversity*, *States / Ensemble*):
- `enrichment [active-pki=6.0] [label-col=<col>] [alpha=20]`
  - Evaluates virtual screening early recognition on batch results: **ROC-AUC**, **PR-AUC**, **BEDROC** (α=20 & 80.5), and **Enrichment Factors (EF 1%, 5%, 10%)** using experimental pKi cutoff or a binary active/decoy column.
- `consensus [method=zscore|rank|rrf] [top=20]`
  - Combines available scoring/rescoring metrics across batch hits using Z-Score averaging, Rank-by-Rank, or Reciprocal Rank Fusion (RRF).
- `diverse [top=20] [max-per-scaffold=2] [min-tanimoto=0.0]`
  - Selects chemically diverse hits via Murcko scaffold clustering while reporting Ligand Efficiency (**LE**), Lipophilic Ligand Efficiency (**LLE**), **LELP**, and Boltzmann apparent affinity (**E_app**).
- `crossdock [temp=300]`
  - Aggregates enumerated protomer/tautomer/stereoisomer energies into Boltzmann apparent affinity (**E_app**) and builds a cross-docking / multi-mode selectivity matrix.

## Batch Docking (`dock batch`)
For smaller focused series in the Ligand Database with full tautomer/protomer ensemble handling:
```
ligand load series.csv smiles-col=SMILES name-col=ID pki-col=pKi prep=on
dock batch ligands=prepared scoring=drusina preset=standard
results batch top=30
export batch series_ranking.csv
```

## Full Headless Virtual Screening Script
Run via `druse screen_run.druse --var lib=enamine_10k.smi --cores 8`:
```
set onerror=stop
fetch 1HSG
prep waters=remove ph=7.4
pocket detect method=ligand
pocket box fit around=ligand padding=5
dock set scoring=drusina
screen $lib max=10000 shortlist=0.25 openmm-top=25 admet=on top=50
export hits screening_hits.csv
export hits top100_hits.sdf top=100
```
