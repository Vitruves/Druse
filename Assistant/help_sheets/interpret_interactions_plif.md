# Interpretation Guide — Protein–Ligand Interactions, Contacts, 2D Interaction Diagram & PLIF Fingerprints

Understanding *why* a ligand binds (which specific residues and physical interactions anchor it) is essential for hit triage, SAR interpretation, and lead optimization.

## 1. Interaction, Contact & Fingerprint Commands
- `interactions [pose=1] [ligand=on|off] [type=hbond|hydrophobic|salt-bridge|pi-stack|pi-cation|halogen|metal|ch-pi|amide-pi|chalcogen] [all=on|off]`
  - Lists every detected protein–ligand interaction grouped by type, showing residue ID, donor/acceptor atom names, and interatomic distance (Å).
  - `ligand=on`: analyzes the loaded crystal/input ligand in place (ideal baseline before comparing against docked poses).
  - `all=on`: reports all 10 physical interaction classes even if the active scoring function (e.g., `vina`) only scores a subset.
- `contacts [pose=1] [ligand=on|off] [cutoff=4]`
  - Lists every protein residue with at least one heavy atom within `cutoff` Å of the ligand, reporting closest atom distance and total contacting heavy-atom pairs.
- `fingerprint [top=5]`
  - Prints a compact residue × pose contact matrix with contact frequencies across the top N poses (quickly spots conserved anchor residues).
- `export interactions <file.csv> [pose=1] [types=all|scored]`.

## 1b. Per-Residue Energy Breakdown, BUPA & ΔSASA Complementarity (`breakdown`, `bupa`, `complementarity`)
- `breakdown [pose=1] [top=15] [mode=drusina|gbsa] [atoms=on|off] [color=on|off]`
  - Decomposes the pose's binding energy per pocket residue (Steric, H-Bond, Electrostatics, Hydrophobic, Metal, Desolvation) to pinpoint stabilizing anchors vs clashing/desolvated hotspots.
  - `atoms=on`: prints the per-atom ligand contribution table; `color=on`: projects green (favorable) to red (unfavorable) per-atom colors directly onto the ligand in the 3D viewport (GUI: *Energy Breakdown* sheet → *Color 3D by Energy*).
- `export breakdown <file.csv> [pose=1] [mode=drusina|gbsa]` — writes the full per-residue breakdown table as CSV.
- `bupa [pose=1]` — detects **Buried Unsatisfied Polar Atoms (BUPA)** on both the ligand (desolvation penalty to fix) and surrounding pocket residues (unfilled H-bond opportunities to target in Lead Opt).
- `complementarity [pose=1]` — computes Shrake–Rupley buried surface area **ΔSASA** (total, apolar, polar buried fractions), pocket shape complementarity, and unfilled subpocket cavity volume.
- **2D Diagram Overlays & Click-to-Target**: In the **2D Interaction Diagram** window, toggle **Energy / BUPA** to draw green/red energy halos and `BUPA` badges directly on ligand atoms, or click any ligand atom and press **Optimize from this vector** to target that exit vector in Lead Optimization.
- **AI Pose Diagnosis**: In the GUI **Results** step, click **AI Diagnose** to analyze the active pose's breakdown, BUPA, ΔSASA, and 3D exit vectors automatically.

## 2. Protein–Ligand Interaction Fingerprints (`plif`)
Druse computes **11-bit per-residue PLIF bitvectors** across every docked pose (GUI: left-rail **PLIF** modal, or CLI `plif`):
- `plif compute [reference=ligand|pose:<n>]`
  - Computes 11-bit per-residue fingerprints for all current poses; optionally computes **PLIF Tanimoto similarity** against the crystal pose (`reference=ligand`) or a chosen docked pose (`reference=pose:1`).
- `plif summary [min-freq=0.1]`
  - Prints an interaction-frequency histogram across all poses (shows which residue–interaction pairs occur in ≥`min-freq` fraction of poses).
- `plif filter <specs…> [match=all|any]`
  - Filters poses satisfying exact residue:interaction specifications (e.g., `plif filter A:ASP189:ionic A:SER195:hba match=all`).
  - `match=all` (AND, default) requires every listed contact; `match=any` (OR) accepts poses making at least one.
- `plif cluster [tanimoto=0.7]`
  - Clusters poses by **interaction similarity** rather than Cartesian RMSD — uniquely useful when comparing **different chemotypes / scaffold hops** that form the same pharmacophore contacts!
- `plif export <path> [format=auto|csv|json]`.

## 3. Chemical Geometry & 2D Interaction Diagram Color Legend
In the 2D **Interaction Diagram** window (GUI: left-rail **Diagram**, exportable as PNG/SVG/PDF) and `interactions` output:
- **Hydrogen Bonds (`hbond`, blue dashed)**: optimal heavy-atom D···A distance `2.6–3.2 Å`, linear D–H···A angle (`> 140°`, ideal `~180°`). Buried pocket H-bonds contribute far more net free energy than solvent-exposed surface H-bonds.
- **Salt Bridges / Ionic (`salt-bridge`, red)**: oppositely charged groups at heavy-atom distance `≤ 4.0 Å` (CSD median N···O `~2.79 Å`). Major drivers of affinity and isoform selectivity (e.g., Asp189 in trypsin S1 pocket).
- **Hydrophobic Contacts (`hydrophobic`, olive)**: non-polar carbon/aliphatic contacts at `3.5–4.5 Å`; primary entropic driving force via cavity desolvation.
- **π–π Stacking (`pi-stack`, green)**: aromatic ring–ring contacts (`3.2–5.8 Å`): face-to-face / parallel-displaced (`~3.5 Å`) or T-shaped edge-to-face (`~4.8 Å`).
- **π–Cation (`pi-cation`, pink)**: cation aligned within `60°` of aromatic ring normal (`~3.8 Å`, cutoff `5.5 Å`).
- **Halogen Bonds (`halogen`, teal)**: directional C–Cl/Br/I···O/N σ-hole interaction (`C–X···A > 140°`, optima: Cl `3.27 Å`, Br `3.24 Å`, I `3.17 Å`); fluorine does not form classical σ-hole bonds (forms orthogonal multipolar C–F···C=O contacts).
- **Metal Coordination (`metal`, bronze)**: ligand N/O/S donor coordinating structural `Zn²⁺/Mg²⁺/Fe/Mn/Ca²⁺` (`~2.1–2.5 Å`, cutoff `4.5 Å`).
- **Amide–π, CH–π & Chalcogen (`S–π`)**: secondary stabilizing contacts explicitly scored by **Drusina**.

## 4. Interpreting PLIF Tanimoto Similarity
- **`0.75 – 1.00`**: near-identical binding interaction profile to the reference ligand (strong validation for congeneric series and scaffold hops).
- **`0.45 – 0.75`**: shares core anchor contacts while engaging distinct sub-pockets (potential selectivity handle).
- **`< 0.40`**: fundamentally different binding mode — verify via `interactions` and 3D inspection before trusting.
