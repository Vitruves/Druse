# Docking (1/2) — Presets, Search Algorithms, Placement, Torsions, Ensemble & Batch Docking (`dock`)

Every docking search in Druse runs natively on Apple Silicon Metal GPUs (GUI: left-rail **Dock…** modal `⌘5`, or CLI `dock`). Inline options passed to `dock` or `dock batch` persist for subsequent runs in the session.

## Core Commands
- `dock [preset=…] [search=…] [placement=…] [scoring=…] [charges=…] [population=N] [generations=N] [runs=N] [seed=N]`
  Docks the active ligand into the selected pocket.
- `dock batch [ligands=all|prepared|name1,name2] [same inline options…]`
  Docks multiple entries from the Ligand Database sequentially into the same pocket using shared affinity maps and ranks compounds (`results batch`, `export batch`).
- `dock set [option=value…]` — changes any docking parameter for the session without launching immediately.
- `dock config [section] [changed=on|off]` — prints current settings (`*` marks modified values). Sections: `method|budget|grid|operators|local|exploration|torsions|rerank|strain|ensemble|fragment|remc|gfn2|receptor`.
- `dock config reset [section]` — restores defaults (all sections or one section).
- `dock status` / `dock stop` — check or cancel an active docking run.

## Search Budget Presets & Auto-Tuning
| `preset=` | Population × Generations × Runs | When to Use |
|---|---|---|
| `auto` *(default)* | Adapts to system (`pop` 150–600, `gen` 120–500, `runs` 2–10) | General default: auto-picks search method, budget, and grid spacing from rotatable bonds, heavy atoms, pocket buriedness, and volume (`auto-tune=on`) |
| `fast` | `50 × 30 × 3` | Quick exploration, sanity checks, fast batch previews |
| `standard` | `150 × 80 × 5` | Balanced speed and pose accuracy for routine docking |
| `thorough` | `300 × 200 × 10` | High-confidence redocking, flexible ligands, publication runs |

- Reproducibility: `seed=0` (fresh seed every run) or `seed=42` (`1–2147483647`, deterministic reproducible search).

## Search Algorithms (`search=`) & Placement (`placement=`)
- `search=auto` (default): automatically selects `ga` for `≤6` rotatable bonds, `remc` for `7–10`, and `fragment` for `>10`.
- **`search=ga` (Two-Phase Lamarckian Genetic Algorithm)**:
  - Splits each run into broad exploration (`explore-ratio=0.55`, larger `explore-translation`, `explore-rotation`, `explore-mutation=0.25`, `explore-ls-frequency`) followed by focused refinement (`mutation-rate=0.10`, `crossover-rate`, `translation-step`, `rotation-step`, `torsion-step`, `mc-temperature=1.5` kcal/mol).
  - Basin-hopping local search (`ls-frequency=3`, `ls-steps`, `analytical-gradients=on` — exact trilinear grid derivatives, ~28× fewer energy evaluations than numerical finite differences).
- **`search=remc` (Replica-Exchange Monte Carlo / Parallel Tempering)**:
  - Ideal for medium-flexibility ligands (7–10 rotatable bonds) or deep rugged pockets. Runs parallel temperature replicas (`remc-replicas=8`, `remc-tmin=0.6`, `remc-tmax=4.0` kcal/mol, `remc-swap=5`, `remc-steps=200`), swapping conformations across temperatures to escape local minima.
- **`search=fragment` (Anchor-and-Grow Beam Search)**:
  - Ideal for highly flexible ligands (`>10` rotatable bonds) or locked scaffolds. Places the rigid anchor (`fragment-anchors=256`, or lock a core via `fragment-scaffold="<SMARTS>"|auto`) and grows remaining fragments step-by-step (`fragment-beam=32`, `fragment-torsions=36` = 10° steps, `fragment-prune`).
- **`placement=hybrid|triangle|random`**: `hybrid` (default) combines alpha-sphere Triangle Matcher geometric seeding with random poses; `triangle` uses pure geometric matching; `random` uses pure uniform sampling.

## Ligand Flexibility, Torsions, Chemical Ensembles & Water Policy
- **Ligand flexibility**: `ligand-flex=on` (default) samples rotatable bonds; `ligand-flex=off` performs rigid-body docking of the input conformer.
- **Torsion sampling policy**: `torsion-preset=balanced|redocking|exploratory|manual` (controls `torsion-exact`, `torsion-local`, `torsion-width`, `torsion-reset`, `torsion-scale`).
- **Chemical-form ensemble docking** (protomers × tautomers × conformers):
  - `dock set ensemble=on ensemble-cutoff=0.05 ensemble-conformers=0 ensemble-boltzmann=on`
  - Docks every qualifying form above `ensemble-cutoff` (Boltzmann fraction `0–1`), optionally applying the `−RT ln(population)` thermodynamic penalty (`ensemble-boltzmann=on`) when ranking across forms.
- **Explicit crystallographic water policy**: `dock set water=fixed|strip|displaceable`
  - `fixed`: waters remain part of the rigid receptor; `strip`: ignore waters; `displaceable`: allow poses to displace waters while accounting for bridging H-bonds and displacement cost.
- **Explicit cluster rerank**: `dock set rerank-clusters=N rerank-variants=N rerank-steps=N` rescores top cluster representatives against explicit receptor atoms (`0` disables).

## Worked Examples
```
# Standard Drusina run with reproducible seed
dock scoring=drusina preset=standard seed=42

# Flexible ligand with Parallel Tempering (REMC) and displaceable pocket waters
dock set search=remc remc-replicas=12 remc-tmax=6 water=displaceable
dock scoring=drusina runs=5

# Batch-dock every prepared ligand in the Ligand Database
dock batch ligands=prepared scoring=drusina preset=standard
results batch top=20
export batch batch_ranking.csv
```
