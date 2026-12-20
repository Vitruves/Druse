# Protein Preparation (2/2) — pH Protonation, H-Bond Network, Partial Charges & Minimization

Correct protonation and hydrogen-bond orientation are often the single biggest factor in accurate pose prediction and scoring. For example, at pH 4.0 Asp/Glu are largely neutral, whereas at pH 7.4 they are negatively charged; active-site histidines can shift between neutral `HID` (δ-protonated), `HIE` (ε-protonated), and doubly protonated `HIP` (+1) depending on local burial and neighboring charges.

## pKa-Aware Protonation & Hydrogens (`prep`)
- `prep protonate [ph=7.4]`
  - Runs Druse's PROPKA-style empirical pKa predictor accounting for residue burial (desolvation), hydrogen bonding, and local Coulomb electrostatics across all titratable residues (`ASP`, `GLU`, `HIS`, `LYS`, `ARG`, `CYS`, `TYR`, N/C-termini).
  - Assigns protonation states at target `ph=` (range `0–14`, default `7.4`, persists in session), adds polar hydrogens, and automatically optimizes the H-bond network.
- `prep states [type=all|charged|his|shifted]`
  - Inspects protonation states assigned by the last protonation step:
    - `all` (default): every titratable residue with intrinsic pKa, predicted pKa, ΔpKa shift, state, and formal charge.
    - `charged`: only non-neutral residues.
    - `his`: all histidines with assigned tautomer (`HID`, `HIE`, `HIP`).
    - `shifted`: residues whose pKa shifted by more than `1.0` pH unit from model values (often catalytic residues!).
- `prep hydrogens [add] [ph=7.4]` — adds all hydrogens (both polar and non-polar) from residue templates at `ph=`.
- `prep hydrogens remove` — strips every hydrogen from the protein (and active ligand). Required before re-protonating at a different pH or before running heavy-atom FASPR side-chain packing (`prep pack`).

## Hydrogen-Bond Network Optimization (`prep hbonds`)
- `prep hbonds`
  - Optimizes orientable polar hydrogens and flip-ambiguous side chains via spatial-hash clique decomposition and greedy energy minimization:
    - Hydroxyl rotations (`SER`, `THR`, `TYR` — 3 orientations each)
    - Thiol rotations (`CYS`) and amino rotations (`LYS`)
    - Amide flips (`ASN` OD1↔ND2, `GLN` OE1↔NE2 — correcting common crystallographic electron-density ambiguities)
    - Histidine states (6 total: 3 tautomers × 2 ring-flip orientations)

## Coupled Active-Site Complex Protonation (`prep complex-protonate`)
- `prep complex-protonate [ph=7.4] [cutoff=6.5] [apply=on|off]`
  - Protonate3D-style joint optimization of active-site protein residues within `cutoff` Å of the placed ligand **together** with the ligand's candidate protomers at `ph=`.
  - Captures reciprocal pKa shifts induced by a bound ligand (e.g., catalytic Asp dyad in HIV protease `1HSG` or BACE-1 where one Asp is protonated and the other deprotonated!).
  - `apply=on` (default) updates the loaded protein's residue protonation states.

## Partial Charges, Restrained Minimization & Audit Report
- `prep charges [method=gasteiger|eem|qeq|xtb]` (persists in session):
  - `gasteiger`: fast RDKit Gasteiger–Marsili PEOE charges (default; matches AutoDock Vina conventions).
  - `eem`: Electronegativity Equalization Method on Metal GPU (conformation-dependent polarization).
  - `qeq`: Charge Equilibration (Rappé & Goddard) on Metal GPU.
  - `xtb`: semi-empirical quantum GFN2-xTB partial charges (highest electronic fidelity, slower).
- `prep minimize [steps=100]`
  - Restrained Metal GPU L-BFGS geometry relaxation: backbone heavy atoms strongly tethered, side chains moderately tethered, hydrogens free to relax. Eliminates minor crystal steric clashes without drifting away from experimental coordinates.
- `prep report`
  - Prints a complete step-by-step audit of every preparation action performed on the current receptor and its final protonation, charge, and completeness status.

## Step-by-Step Protonation & Relaxation Recipe
```
prep hydrogens remove
prep protonate ph=6.5
prep states type=his
prep states type=shifted
prep hydrogens add ph=6.5
prep hbonds
prep charges method=eem
prep minimize steps=150
prep report
```
