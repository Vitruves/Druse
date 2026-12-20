# Structures, PDB Fetching, Projects, Chains & Residues

Druse opens proteins and ligands via drag-and-drop onto the 3D viewport, **File ▸ Open** (`⌘O`), the left-rail **Fetch** modal (`⌘1`), or DruseScript (`fetch`, `load`, `project`).

## Fetching from RCSB PDB & Loading Local Files
- `fetch <PDB_ID> [chains=A,B] [waters=keep|remove]`
  - Downloads a 4-character PDB entry from RCSB PDB (cached locally for 7 days in Settings ▸ General ▸ PDB download cache).
  - Automatically downloads the entire co-crystallized protein–ligand complex, extracts the bound HET ligand into the Ligand Database, and sets it as the active ligand — no separate `ligand` or `dock` step is needed just to load a co-crystallized complex.
  - `chains=A,B` retains only the specified chains (comma-separated, case-sensitive).
  - `waters=keep` (default) keeps crystallographic waters; `waters=remove` strips them on load.
  - Common Druse reference complexes: `3RZE` (histamine H1 receptor + doxepin), `1HSG` (HIV-1 protease + indinavir), `6LU7` (SARS-CoV-2 Mpro + N3), `1M17` (EGFR + erlotinib), `1STP` (streptavidin + biotin).
  - Examples: `fetch 3RZE`, `fetch 1HSG`, `fetch 4HHB chains=A,B waters=remove`.
- `load <file> [chains=A,B] [waters=keep|remove]`
  - `.pdb` / `.cif` (mmCIF): replaces the currently loaded protein (and extracts co-crystallized ligands).
  - `.sdf` / `.mol` / `.mol2`: loads ligand(s) with 3D coordinates and sets the active ligand.
  - `.smi` / `.csv`: imports compounds into the Ligand Database.
  - Examples: `load 1hsg.pdb`, `load complex.cif chains=A waters=remove`, `load aspirin.sdf`.

## Saving & Reopening Druse Projects (`.druse`)
- `project save <dir.druse>` / `project open <dir.druse>` (GUI: `⌘S` / `⇧⌘O`).
- A `.druse` project folder preserves the entire session: prepared protein, Ligand Database, docking results and poses, grid box, constraints, flexible residues, and workspace display settings.

## Inspecting Protein Summary (`protein`)
- `protein info` — prints total atoms, heavy atoms, residues, chains, crystallographic waters, HET groups, molecular mass (Da), net formal charge, secondary structure breakdown, and preparation state.

## Managing Chains & Sequences (`chain`)
Also available in the left-rail **Sequence** modal (`⌘8`):
- `chain list` — lists every chain with polymer/hetero type, residue number range, residue count, and atom count.
- `chain remove <id>` — permanently removes a chain (and its extracted ligand, if any). Case-sensitive.
- `chain rename <id> <new>` — renames chain `<id>` to `<new>` (1–3 printable characters).
- `chain merge <id> <into>` — moves every residue of chain `<id>` into chain `<into>`.
- `chain extract <id>` — removes a chain (e.g., a bound peptide or peptidomimetic chain `L`/`P`) from the receptor and promotes it to the active ligand in the Ligand Database.
- `chain sequence [id] [format=plain|fasta] [copy=on|off]`
  - Prints the 1-letter amino-acid sequence for chain `id` (or all protein chains if omitted).
  - `format=fasta` adds `>protein_chain` FASTA headers; `copy=on` copies to clipboard (GUI only).

## Inspecting & Editing Residues (`residue`)
### Universal Residue Specification Syntax
Used identically by `residue`, `select`, `pocket residues`, `flex`, and `constraint`:
- `[chain:]number` → `A:25`, `189`
- `[chain:]first-last` → `A:25-30`, `185-195`
- `[chain:]NAME` → `A:SO4`, `B:HOH`, `HIS`
- `[chain:]NAMEnumber` → `A:ASP189`, `HIS57`, `A:CYS145`

### Commands
- `residue list [chain=text] [type=all|amino|het|water] [name=text]`
  - `type=amino`: standard amino acids; `type=het`: ligands, ions, cofactors, modified residues (no water); `type=water`: HOH/WAT.
- `residue list het [chain=text]` — shorthand for all non-water hetero groups (useful to spot cofactors, buffers like `SO4`/`GOL`/`EDO`, and structural metals like `ZN`/`MG`).
- `residue info <residues…>` — prints every atom of matched residues with coordinates/element, partial charge, B-factor, and assigned protonation state (e.g. `HID`/`HIE`/`HIP`).
- `residue remove <residues…>` — deletes matched residues (cannot be undone; clears active selection and subsets).

## Common Cleanup Recipe
```
fetch 1HSG chains=A,B
protein info
chain list
residue list het
residue remove A:SO4 B:GOL
```
