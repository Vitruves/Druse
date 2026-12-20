# Ligands (2/2) — Inspection, pKa, RDKit Descriptors, ADMET, Experimental Affinity & Scaffold Analogs

In addition to 3D preparation, the `ligand` command suite inspects entries, predicts per-site pKa and ADMET profiles, stores experimental binding affinities for correlation plots, enumerates scaffold analogs, and benchmarks GPU 3D conformer generation.

## Inspecting & Editing Database Entries
- `ligand list [all|prepared|unprepared|forms|dockable|failed]`
  - Lists entries in the Ligand Database (enumerated child forms indented beneath their parent; `*` marks the active docking ligand).
  - `dockable` lists exactly the entries that `dock batch` will dock.
- `ligand show <ligand>`
  - Full inspection card: canonical SMILES, preparation status (or failure reason), 3D coordinate flag, RDKit physicochemical descriptors, Lipinski/Veber compliance, enumerated forms, conformer count, experimental affinity, and custom CSV columns.
- `ligand rename <ligand> <new-name>` — renames an entry (and automatically renames its child enumerated forms).
- `ligand remove <targets…>` — removes entries (names, `#numbers`, ranges `2-5`, or `all|unprepared|prepared|failed`; removing a parent removes its child forms).
- `ligand clear [all|forms|unprepared|failed]` — empties the database or prunes a specific subset (default `all`).

## Descriptors, ADMET & Per-Site pKa Analysis
- `ligand descriptors <targets…>`
  - Prints RDKit physicochemical descriptor table: Molecular Weight (MW), cLogP, TPSA, H-bond donors (HBD), H-bond acceptors (HBA), rotatable bonds, ring count, fraction sp³ carbons (Fsp3), Lipinski Rule-of-5 pass/fail, and Veber pass/fail.
- `ligand admet <targets…>`
  - Prints ADMET predictions: `logP`, `logD7.4`, aqueous solubility (`logS`), `hERG` cardiotoxicity probability, `CYP2D6` & `CYP3A4` inhibition, blood–brain barrier (`BBB`) permeability, metabolic stability, and overall drug-likeness.
- `ligand pka <ligand> [method=gnn|rules|both] [ph=x]`
  - Predicts every acidic/basic ionizable site's pKa and ionized fraction at `ph=` (defaults to session pH).
  - `method=both` (default) displays Druse's Metal GPU GNN (`gnn`, MAE ~1.0) side-by-side with the ~230-group SMARTS table (`rules`) so you can spot unusual functional-group shifts.

## Experimental Affinity Tracking (`ligand affinity`)
- `ligand affinity <ligand> [ki=nM] [pki=val] [ic50=nM] [clear=on|off]`
  - Shows or attaches experimental binding data (`Ki` in nM, `pKi = −log10(Ki in M)`, or `IC50` in nM).
  - Automatically propagated to all enumerated protomers/tautomers of that parent.
  - Used by the Results Database (`⇧⌘R`) **Correlation Analysis** scatter plot (docking score vs experimental affinity with linear regression R² and outlier detection) and importable directly into QSAR Studio.

## Scaffold Analog Enumeration & Metal 3D Benchmark
- `ligand scaffold-analogs "<scaffold>" [mode=rgroup|whole] [max=50] [min-sim=0.3] [allow=…] [deny=…] [lipinski=on|off] [max-logp=7.0] [add=on|off] [prefix=scaffold]`
  - Enumerates medicinal-chemistry analogs around a core scaffold SMILES.
  - `mode=rgroup` (default): decorates wildcard attachment points (`*` or `[*:n]`, e.g., `"c1ccc(*)cc1"`) with curated functional groups.
  - `mode=whole`: applies whole-molecule SMARTS transformations.
  - Filter via `min-sim=` (Tanimoto 0–1), `allow=` / `deny=` (comma-separated `FunctionalGroupCatalog` IDs), `lipinski=on`, `max-logp=`, and `add=on` to insert directly into the Ligand Database with `prefix=`.
- `ligand bench3d "<SMILES>" [count=20]`
  - Benchmarks Druse's native Metal GPU **FastDG + MMFF94** 3D conformer generator head-to-head against CPU RDKit ETKDGv3 + MMFF94 (1–256 conformers).

## Practical Examples
```
ligand pka imatinib method=both ph=7.4
ligand descriptors all
ligand admet prepared
ligand affinity imatinib ki=12.5
ligand scaffold-analogs "c1ccc(*)cc1" mode=rgroup max=30 lipinski=on max-logp=5 add=on prefix=phenyl
ligand bench3d "CC(=O)Oc1ccccc1C(=O)O" count=50
```
