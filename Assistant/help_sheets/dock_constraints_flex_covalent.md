# Docking (2/2) — Pharmacophore Constraints, Flexible Sidechains, Template, Covalent & Multi-Receptor Ensemble Docking

Beyond rigid-receptor docking, Druse supports five advanced docking modes natively on Metal GPU (GUI: **Pharma** modal, **Dock…** modal, and **Batch & Flexible Docking** modal, or CLI commands below).

## 1. Pharmacophore Constraints (`constraint`)
Guide (`soft`) or enforce (`hard`) key receptor–ligand interactions during the search:
- `constraint add <type> [residue=A:ASP189] [atom=OD1] [position=x,y,z] [scope=atom|residue] [radius=3.5] [strength=soft|hard] [weight=5]`
  - `<type>` (required): `donor | acceptor | salt-bridge | pi-stack | halogen | metal | hydrophobic`
  - Target: specify `residue=` (e.g., `A:ASP189`), optionally narrowed to a single `atom=` (e.g., `OD1`, implies `scope=atom`), OR an explicit 3D point `position=x,y,z`.
  - `scope=`: `residue` (default without `atom=`: satisfied by any matching atom of the residue) or `atom`.
  - `radius=`: distance cutoff in Å (`1.5–10`, default `3.5`).
  - `strength=`: `soft` (default: adds harmonic penalty `weight` kcal/mol/Å² outside `radius`, biasing search without killing convergence) or `hard` (poses violating the constraint are rejected).
  - `weight=`: soft penalty force constant (`0.1–100`, default `5` kcal/mol/Å²).
- Management: `constraint list` · `constraint enable <n>` · `constraint disable <n>` · `constraint remove <n>` · `constraint clear`.

## 2. Flexible Receptor Sidechains / Induced Fit (`flex`)
Sample receptor side-chain χ dihedral angles simultaneously with the ligand during docking:
- `flex add <residues…>` — marks up to **6** specific residues fully flexible (e.g., `flex add TYR95 A:ASP189 A:120`).
- `flex remove <residues…>` — returns residues to rigid.
- `flex auto [on|off]` (or `dock set flex-auto=on`) — enables automatic soft flexibility on up to 6 pocket-lining sidechains chosen at launch (replaces manual `flex add` residues).
- `flex list` · `flex clear` (resets receptor to fully rigid).
- Note: When flexible sidechains are enabled, Vina best-pose intramolecular re-referencing and DrusML1 rigid-receptor ranking are disabled.

## 3. Core-Constrained / Template Docking (`dock template`)
Keep a shared chemical core aligned to a known 3D reference ligand (via automatic Maximum Common Substructure or an explicit SMARTS pattern) while freely docking substituted R-groups:
- `dock template current [mode=tethered|hard] [smarts=text] [tether-k=10] [radius=0.5]` — uses the currently loaded 3D ligand as template.
- `dock template load <path> [mode=tethered|hard] [smarts=text] [tether-k=10] [radius=0.5]` — loads an `.sdf`, `.mol2`, or `.pdb` reference template.
  - `mode=tethered` (default): flat-bottom harmonic tether (`radius` Å free motion, `tether-k` kcal/mol/Å² outside).
  - `mode=hard`: strict geometric core lock.
- `dock template show` · `dock template clear`.

## 4. Covalent Docking (`dock covalent`)
Docks warhead-bearing inhibitors covalently onto nucleophilic receptor residues (`CYS`, `SER`, `THR`, `LYS`, `TYR`, `HIS`):
- `dock covalent reactions` — lists all built-in covalent warhead reactions (e.g., Michael acceptors / acrylamides, nitriles, chloroacetamides, epoxides, boronic acids, sulfonyl fluorides).
- `dock covalent [residue=A:CYS145] [reaction=auto|<id>] [refine=on|off]`
  - `residue=`: reactive protein residue (e.g., `A:CYS145` or `SER195`).
  - `reaction=`: built-in reaction ID or `auto` (detects matching warhead automatically).
  - `refine=on` (default): runs joint covalent complex OBC-II GBSA refinement after placement.

## 5. Multi-Receptor Ensemble Docking (`dock ensemble-receptors`)
Accounts for large backbone/loop conformational plasticity by docking against multiple crystal, NMR, or MD receptor conformations:
- `dock ensemble-receptors load <file1.pdb> <file2.pdb> …` — load separate PDB/mmCIF conformations.
- `dock ensemble-receptors models <multimodel.pdb>` — load every `MODEL` frame from a multi-model PDB.
- `dock ensemble-receptors align` — superpose all ensemble conformations onto the active receptor pocket Cα atoms.
- `dock ensemble-receptors list` · `dock ensemble-receptors clear`.
- `dock ensemble-receptors [aggregate=best|boltzmann|consensus]` (default `boltzmann`) — docks the active ligand against every loaded receptor frame and aggregates cross-receptor scores.

## Worked Examples
```
# Constrained induced-fit docking
flex add TYR95 ASP189
constraint add salt-bridge residue=A:ASP189 radius=4.0 strength=soft weight=8
constraint add acceptor residue=A:SER195 atom=OG radius=3.5 strength=hard
dock scoring=drusina preset=standard

# Covalent docking of an acrylamide onto SARS-CoV-2 Mpro Cys145
fetch 6LU7 chains=A
prep waters=remove ph=7.4
ligand smiles "O=C(C=C)Nc1ccccc1" name=acrylamide_lead ph=7.4
pocket residues A:CYS145 A:HIS41 padding=6
dock covalent residue=A:CYS145 reaction=auto refine=on
results top=10
export complex 1 covalent_pose1.pdb
```
