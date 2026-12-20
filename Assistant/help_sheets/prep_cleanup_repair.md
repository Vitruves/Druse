# Protein Preparation (1/2) — Full Pipeline, Cleanup, Structure Repair & FASPR Repacking

Deposited PDB/mmCIF crystal structures usually lack hydrogens, contain alternate conformations (altlocs), buffer salts, missing side-chain atoms or unresolved loops, and undefined protonation states. Proper receptor preparation is essential because missing atoms or wrong protonation states can shift docking energies by several kcal/mol. Druse runs the full preparation pipeline in ~0.18–0.45 s on Apple Silicon (GUI: left-rail **Prot Prep** modal `⌘2`, or CLI `prep`).

## One-Shot Automatic Pipeline (`prep` / `prep all`)
```
prep [ph=7.4] [charges=gasteiger|eem|qeq|xtb|none] [waters=keep|remove|pocket] [radius=5]
     [nonstandard=remove|keep] [caps=on|off] [loops=on|off] [hydrogens=all|polar|none]
```
Executes all stages in exact physical order:
1. **Loop modeling** (`loops=on`, default): rebuilds missing loops of up to 15 residues using SEQRES sequence when available (else polyalanine) and relaxes them on Metal GPU.
2. **Alternate locations (`altlocs`)**: retains the single preferred conformer per atom (highest occupancy, breaking ties by lowest B-factor).
3. **Non-standard residues** (`nonstandard=remove`, default): removes ligands, cofactors, crystallization buffers (`SO4`, `GOL`, `EDO`, `PEG`), and modified residues. **Structural metal ions (`Zn`, `Mg`, `Fe`, `Mn`, `Ca`) and ACE/NME caps are always preserved.**
4. **Water handling** (`waters=`):
   - `remove`: deletes all crystallographic waters.
   - `keep`: retains all crystallographic waters.
   - `pocket` (with `radius=5` Å, default): keeps only bridging waters within `radius` Å of the selected pocket center (define the pocket first with `pocket detect`).
5. **Chain-break capping** (`caps=on`, default): adds neutral `ACE` (N-term) and `NME` (C-term) caps at unresolved chain breaks (`Cα–Cα > 4.0 Å`) so artificial terminal charges do not distort docking electrostatics.
6. **Missing heavy-atom rebuild & FASPR repacking**: reconstructs missing side-chain atoms from standard residue templates and repacks incomplete side chains using the Dunbrack 2010 backbone-dependent rotamer library (FASPR).
7. **Restrained GPU L-BFGS minimization**: relieves steric clashes while keeping backbone strongly restrained.
8. **pKa-aware protonation at `ph=`** (default `7.4`, range `0–14`, persists in session) + **hydrogens** (`all` default, `polar`, or `none`) + **H-bond network optimization**.
9. **Partial charges** (`gasteiger`, `eem`, `qeq`, `xtb`, or `none`).

## Granular Cleanup Commands
- `prep clean [altlocs=on|off] [nonstandard=remove|keep] [waters=keep|remove|pocket] [radius=5] [caps=on|off]` (note: `caps` defaults to `off` in `prep clean` and requires `altlocs=on`).
- `prep altlocs` — resolve alternate locations only.
- `prep nonstandard` — drop non-standard hetero residues (preserves waters, caps, and structural metals).
- `prep waters [remove|pocket] [radius=5]` — strip all waters or retain only pocket waters.
- `prep caps` — cap uncapped chain breaks with ACE/NME.

## Diagnostics, Structure Repair & FASPR Side-Chain Packing
- `prep missing [all=on|off]` — audit missing residue gaps, chain breaks, and residues with missing or extra atoms (`all=on` prints every incomplete residue instead of the first 20).
- `prep repair` (alias `prep repair all`) — build short missing loops, rebuild missing heavy atoms, and re-protonate if hydrogens were present.
- `prep repair atoms` — rebuild missing heavy atoms of existing residues from standard templates.
- `prep repair loops [max-gap=15] [refine=gpu|openmm|none]` — build missing loops up to `max-gap` residues and relax via Metal GPU (`gpu`, default), OpenMM (`openmm`), or raw builder geometry (`none`).
- `prep pack [residues=incomplete|all|selection]` — repack side chains with **FASPR**:
  - `incomplete` (default): rebuild and repack only residues missing side-chain atoms.
  - `all`: repack every protein side chain.
  - `selection`: repack only currently selected residues.
  - **CRITICAL RULE**: FASPR uses a heavy-atom energy model. If the receptor already has hydrogens (e.g., PDBbind receptors), you **MUST** run `prep hydrogens remove` before `prep pack`, then re-add hydrogens afterwards (`prep protonate` / `prep hydrogens add`).

## Worked Examples
```
# Standard one-shot preparation without waters
prep waters=remove ph=7.4 charges=gasteiger

# Keep bridging waters within 4.5 Å of the crystal ligand pocket
pocket detect method=ligand
prep waters=pocket radius=4.5 ph=7.0 charges=eem

# Inspect missing regions, strip H for FASPR repacking, then rebuild & pack
prep missing all=on
prep altlocs; prep nonstandard; prep waters remove
prep hydrogens remove
prep repair atoms
prep pack residues=incomplete
```
