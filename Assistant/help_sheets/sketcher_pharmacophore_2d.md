# 2D Chemical Sketcher (Ketcher), Visual Pharmacophore Designer & 2D Diagrams

Druse bundles an offline 2D chemical structure editor (**Ketcher**) and dedicated 2D visual analysis tools for drawing ligands, painting docking pharmacophore constraints directly on scaffolds, and inspecting protein–ligand interactions.

## 1. Drawing Ligands in 2D (`Ligand Database → Draw`)
- Open **Ligands** from the left rail (or `⌘L` for the Ligand Database window) and click **Draw Molecule** to launch the bundled offline **Ketcher** 2D editor.
- Sketch any small molecule, macrocycle, heterocycle, or stereo-defined drug candidate (rings, chains, functional groups, formal charges, wedged/hashed stereobonds, or paste SMILES/Molblock directly into the canvas).
- On save, Druse automatically converts the 2D drawing into a validated 3D structure using **RDKit** / **Metal FastDG + MMFF94**, enumerates physiological protomers/tautomers at target pH, computes Lipinski/Veber/ADMET descriptors, and adds it to the Ligand Database ready for docking, QSAR prediction, or Lead Optimization.

## 2. Studio Visual Pharmacophore & Scaffold Constraint Designer (**Pharma**)
Open **Pharma** from the left command rail (`DOCKING ▸ Pharma`) to define visual 2D/3D pharmacophore constraints for GPU docking without manually typing coordinates. The modal has two tabs:

### Tab 1: Scaffold 2D Designer
1. **Choose a scaffold source** (`Source` picker):
   - **Draw**: sketch a core scaffold interactively in Ketcher.
   - **Ligand**: load the active ligand or any Ligand Database entry.
   - **MCS**: automatically extract the Maximum Common Substructure shared across selected ligands/analogs.
   - **SMILES**: paste any SMILES string directly.
2. **Paint interaction features onto atoms or rings**:
   - Select an interaction brush: **Auto-Suggest** (`Auto`), **H-Bond Donor** (`Don`), **H-Bond Acceptor** (`Acc`), **π-Stacking** (`Aro`), **Hydrophobic** (`Hyd`), **Salt Bridge** (`Ion`), **Halogen Bond** (`Hal`), or **Metal Coordination** (`Met`).
   - Click atoms or aromatic rings on the 2D canvas to place pharmacophore features.
3. **3D Pocket Anchoring**:
   - Druse generates 3D scaffold coordinates, anchors the painted features into the active binding-site box, and turns them into GPU docking constraints (`soft` bonus or `hard` filter) used automatically by `dock`.

### Tab 2: Active & 3D Pocket
- Inspect, toggle on/off, adjust radius/weight/hardness, or clear all active docking constraints.
- Add **receptor-residue constraints** directly from pocket residues (e.g., require an H-bond to hinge `MET793` or metal coordination to `ZN301`).
- Equivalent DruseScript commands: `constraint add`, `constraint list`, `constraint clear`, `constraint mode=soft|hard` (see `dock_constraints_flex_covalent`).

## 3. 2D Protein–Ligand Interaction Diagram (**Diagram**, LigX-Style)
- Click **Diagram** in the left rail (`ANALYZE ▸ Diagram`) or open from Results to view a publication-ready 2D protein–ligand contact map:
  - Renders the 2D ligand structure surrounded by interacting pocket residues color-coded by physicochemical class (polar, hydrophobic, acidic, basic, metal).
  - Draws dashed/styled interaction lines with distances (Å) for **H-bonds** (backbone vs sidechain, donor/acceptor direction), **salt bridges**, **π–π stacking**, **cation–π**, **halogen bonds**, **metal coordination**, and **hydrophobic / solvent exposure** contours.
  - **Energy & BUPA Overlay**: toggle **Energy / BUPA** directly on the 2D diagram to paint green (stabilizing) / red (unfavorable) per-atom contribution halos and `BUPA` badges on buried unsatisfied polar atoms.
  - **Click-to-Optimize Exit Vector**: click any ligand atom in the 2D diagram and choose **Optimize from this vector** to jump directly into **Lead Optimization** targeting that exact substitution position!
  - Exportable as high-resolution PNG/SVG/PDF (`interactions diagram out.svg` works headless too) or embedded automatically inside HTML/Markdown analysis reports (`export report`).

## 4. Multi-Pose Analysis Sheet (RMSD Matrix & Contact Heatmap)
- In **Results** or **Results Database** (`⇧⌘R`), multi-select 2 or more poses and click **Multi-Pose Analysis** to compare binding modes side by side:
  - **RMSD tab**: color-coded pairwise heavy-atom RMSD matrix across selected poses to verify cluster convergence and distinct binding modes.
  - **Interactions tab**: per-residue interaction fingerprint heatmap showing which pocket contacts are conserved across top poses versus pose-specific.
- Equivalent CLI commands: `rmsd`, `fingerprint`, `plif summary`, `plif cluster`.
