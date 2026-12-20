# Ligands (1/2) — Importing, Protomer/Tautomer/Stereoisomer Enumeration, Conformers & Ligand Database

Druse stores compounds in the **Ligand Database** (GUI: left-rail **Ligands** modal or dedicated window `⌘L`), where every parent compound can hold enumerated stereoisomers, tautomers, pH-dependent protomers, and multiple 3D conformers generated with RDKit ETKDGv3 or native Metal GPU FastDG + MMFF94 minimization. **A ligand must be prepared before docking.**

## Adding & Importing Ligands
- `ligand smiles "<SMILES>" [name=text] [prep=on|off] [use=on|off] [prep_options…]`
  - Builds a ligand from a quoted SMILES string (default name `Ligand_<n>`).
  - By default prepares immediately (`prep=on`) and promotes its dominant form to the active docking ligand (`use=on`). Set `prep=off` or `use=off` when batch-adding multiple SMILES.
- `ligand load <file> [format=auto|smi|csv|sdf|mol2|json] [smiles-col=…] [name-col=…] [ki-col=…] [pki-col=…] [ic50-col=…] [delimiter=auto|comma|tab|semicolon] [header=auto|on|off] [extra-cols=on|off] [prep=off] [prep_options…]`
  - Imports `.smi`, `.csv`/`.tsv`, `.sdf`/`.mol`, `.mol2`, or saved Druse `.json` database.
  - `prep=off` by default — SDF and MOL2 files keep their existing 3D coordinates untouched until prepared.
  - For CSV/TSV, pass column header names or 1-based column numbers to `smiles-col=`, `name-col=`, `ki-col=` (nM), `pki-col=` (−log10 Ki in M), `ic50-col=` (nM); `extra-cols=on` preserves unmapped columns as custom entry properties.
- `ligand db import <file> [same options, default prep=on]`
  - Identical to `ligand load`, except `prep=on` by default so imported compounds are immediately prepared.

## Preparation Pipeline & Options
Shared by `ligand smiles`, `ligand load`, `ligand db import`, `ligand prep`, and `ligand prep set`:
| Option | Allowed Values / Range | Default | Purpose |
|---|---|---|---|
| `mode=` | `enumerate\|dominant\|basic` | `enumerate` | `enumerate`: keep every qualifying protomer/tautomer/stereoisomer as child entries; `dominant`: keep only the highest-population form in place; `basic`: RDKit 3D + MMFF94 + Gasteiger without pH/tautomer enumeration |
| `ph=` | `0–14` | `7.4` | Target pH for protonation states and Boltzmann form populations |
| `pka=` | `gnn\|rules` | `gnn` | `gnn`: Metal GPU GNN pKa predictor (MAE ~1.0); `rules`: SMARTS lookup table (~230 functional groups) |
| `pka-threshold=` | `0–10` | `2` | Ionizable sites with `\|pKa − pH\| < threshold` generate both protonated and deprotonated states |
| `max-tautomers=` | `1–100` | `10` | Max tautomers enumerated per protomer |
| `max-protomers=` | `1–64` | `8` | Max protonation states per parent molecule |
| `energy-window=` | `0–100` kcal/mol | `10` | Discard forms > cutoff MMFF94 energy above best form |
| `conformers=` | `1–500` | `10` | 3D conformers generated per chemical form |
| `min-population=` | `0–100` % | `1` | Drop forms below Boltzmann % (dominant form always kept; `0` enumerates all sites) |
| `temperature=` | `100–1000` K | `298.15` | Boltzmann temperature for form population weighting |
| `stereo=` | `unassigned\|all\|off` | `unassigned` | Enumerate unassigned chiral/E-Z centers, all stereocenters, or none |
| `max-stereo=` | `1–128` | `16` | Max stereoisomers per parent |
| `macrocycle-conformers=` | `1–500` | `50` | Extra conformer budget when a macrocycle ring (≥10 atoms) is detected |
| `hydrogens=` / `minimize=` / `charges=` | `on\|off` | `on` | Only apply in `mode=basic` (always `on` in `enumerate`/`dominant`) |

## Preparing, Selecting Forms & Database Persistence
- `ligand prep <targets…> [prep_options…]` — `<targets>` accepts names, 1-based `#` indices, ranges (`2-5`), or keywords `all`, `unprepared`, `prepared`, `failed`.
- `ligand prep set [prep_options…]` — persist session preparation defaults (also mirrored in GUI Ligand Database).
- `ligand prep config` · `ligand prep reset` · `ligand prep stop`.
- `ligand use <ligand> [form=text] [conformer=N]` — set the active docking ligand (defaults to dominant form & lowest-energy conformer; `form=` accepts form index or label like `Taut1`).
- `ligand forms <ligand>` — table of enumerated protomers/tautomers with kind, Boltzmann population %, ΔE, formal charge, and conformer count.
- `ligand conformers <ligand> [list|generate] [count=10] [minimize=on|off]` — list MMFF94 energies of conformers or regenerate a fresh conformer ensemble.
- `ligand db stats` · `ligand db save` · `ligand db load`.
- `ligand db export <file> [format=auto|sdf|csv|smi|json] [subset=all|prepared|dockable|forms] [conformers=best|all]`.

## Worked Library Preparation Recipe
```
ligand prep set mode=enumerate ph=7.4 pka=gnn pka-threshold=2 max-tautomers=6 max-protomers=6 conformers=5 min-population=1
ligand load actives.csv smiles-col=SMILES name-col=ID pki-col=pKi prep=on
ligand list forms
ligand forms imatinib
ligand db stats
ligand db export prepared_library.sdf subset=dockable conformers=best
```
