# Decision Guide — Choosing Protein & Ligand Preparation Options

Choosing the right preparation settings depends on your input structure (X-ray holo, apo, Cryo-EM, AlphaFold, metalloprotein) and chemical series. Use this guide to configure either the GUI (**Prot Prep** `⌘2`, **Ligands** `⌘L`) or CLI (`prep`, `ligand`).

## 1. Protein Preparation Decision Matrix (`prep`)

| Input Structure Scenario | Recommended Settings | Why |
|---|---|---|
| **Standard holo X-ray complex** (e.g., PDB with co-crystal ligand) | `prep waters=remove ph=7.4 charges=gasteiger` (or `waters=pocket` if a known bridging water mediates H-bonds) | Resolves altlocs, caps chain breaks, rebuilds missing atoms, optimizes H-bond network, and preserves crystal side-chain rotamers. |
| **Tightly bound catalytic/bridging water** (e.g., HIV protease flap water, kinase hinge water) | First run `pocket detect method=ligand` + `pocket waters show`, then `prep waters=pocket radius=4.5` and `dock set water=displaceable` | Keeps key bridging waters inside the pocket while letting ligands displace weakly bound waters when energetically favorable. |
| **Catalytic acid/base dyad or ligand-induced pKa shift** (e.g., HIV protease Asp25/Asp25', BACE-1) | Run `prep waters=remove ph=7.4`, inspect `prep states type=shifted`, then run `prep complex-protonate ph=7.4 cutoff=6.5 apply=on` | Standard apo pKa titration can leave both catalytic Asp residues deprotonated; coupled Protonate3D optimization jointly resolves receptor + ligand protonation states. |
| **Acidic / endosomal / gastric target** (e.g., BACE-1 pH 4.5, cathepsins pH 5.5) | `prep ph=4.5` (and prepare ligands at matching `ph=4.5`!) | Receptor and ligand pH MUST match the biological assay pH; protonation shifts on Asp/Glu/His/amines can change binding energy by >3 kcal/mol. |
| **Metalloprotein** (`Zn²⁺`, `Mg²⁺`, `Fe`, `Mn`, `Ca²⁺`) | `prep waters=remove nonstandard=remove ph=7.4` → verify with `pocket metals show` → use `scoring=drusina` | Druse always preserves structural metal ions during cleanup and automatically masks metal-bound His ND1/NE2 lone pairs (<2.50 Å). |
| **PDBbind / pre-protonated PDB** needing side-chain repair | `prep hydrogens remove` → `prep repair atoms` → `prep pack residues=incomplete` → `prep protonate ph=7.4` → `prep hydrogens add` | FASPR operates on heavy atoms only; hydrogens must be stripped before `prep pack`. |
| **AlphaFold / homology / apo structure** with collapsed pocket | `prep waters=remove ph=7.4` + consider `prep pack residues=selection` (only on pocket residues) or induced-fit docking (`flex auto on` / `refine complex mode=induced-fit`) | Avoid `prep pack residues=all` on good holo crystal structures (crystal rotamers are already ligand-adapted); restrict repacking to missing (`incomplete`) or apo pocket (`selection`) side chains. |

### Choosing Partial Charges (`charges=`)
- **`gasteiger`** *(default)*: Fast, consistent with AutoDock Vina and Drusina calibration. Best general default.
- **`eem` / `qeq`**: Conformation-dependent GPU electronegativity equalization. Good when polarization across conjugated systems or polar pockets matters.
- **`xtb`**: GFN2-xTB semi-empirical quantum charges. Slowest, best for unusual ligands, hypervalent atoms, or detailed single-complex electrostatic analysis.

### Checking Protonation Before Docking
Always check `prep states type=his` and `prep states type=shifted` for critical targets:
- Verify active-site histidines (`HID` vs `HIE` vs charged `HIP`) match biochemical mechanism.
- Verify any residue with `|ΔpKa| > 1.0` makes chemical sense in the binding cavity.

## 2. Ligand Preparation Decision Matrix (`ligand prep`)

| Option | When to Pick Each Choice |
|---|---|
| **`mode=enumerate`** *(default)* | **Best for real drug discovery & unknown bioactive species.** Generates all populated protomers × tautomers × stereoisomers above `min-population` (1%) and pairs with `dock set ensemble=on ensemble-boltzmann=on`. |
| **`mode=dominant`** | **Best for quick docking, redocking, or large batch runs** where you only want the single most populated state at target pH (`ph=7.4`). |
| **`mode=basic`** | **Best when input SDF/MOL2 already has verified protonation & tautomers** (e.g., curated benchmark sets like PDBbind/CASF where you want RDKit 3D/MMFF94/Gasteiger without altering ionization). |
| **`pka=gnn`** *(default)* | **Best for drug-like medicinal chemistry** (Metal GPU GNN, MAE ~1.0, captures electronic/inductive effects across complex heterocycles). |
| **`pka=rules`** | Faster SMARTS lookup (~230 groups). Useful for very large batches or cross-checking unusual functional groups with `ligand pka <name> method=both`. |
| **`conformers=`** | `5–10` for standard drug-like ligands (≤6 rotatable bonds); `15–25` for flexible ligands (7–12 rotatable bonds); macrocycles (≥10-atom rings) automatically use `macrocycle-conformers=50`. |
| **`stereo=`** | `unassigned` *(default)* enumerates only unspecified chiral/E-Z centers (preserves known stereochemistry); `all` explores every stereocenter (useful for racemate deconvolution); `off` keeps input geometry as-is. |
| **`pka-threshold=` & `min-population=`** | Default `pka-threshold=2` and `min-population=1` (%) captures every ionizable state with ≥1% Boltzmann weight at `ph=7.4`. Tighten to `min-population=5` for faster ensemble docking; widen to `min-population=0` for exhaustive mechanistic studies. |
