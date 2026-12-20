# Residue Selection, Spatial Queries & Named Subsets (`select`, `selection`, `subset`)

Selections let you inspect active-site environments, target specific allosteric or catalytic residues as a binding pocket (`selection pocket`), delete unwanted segments, or highlight key motifs in the 3D viewport.

## Selecting Residues (`select`)
- `select residue <residues…> [add=on|off]`
  - Matches residues using `[chain:]number`, `[chain:]first-last`, `[chain:]NAME`, or `[chain:]NAMEnumber`.
  - `add=off` (default) replaces the current selection; `add=on` appends to it.
  - Examples: `select residue A:25 A:27-30 HIS57`, `select residue B:HOH add=on`.
- `select chain <id>` — selects every residue in chain `<id>` (case-sensitive).
- `select within <distance> of <ligand|pocket|selection> [add=on|off] [pose=N]`
  - Selects protein residues having any atom within `<distance>` Å of the target.
  - **The literal word `of` is mandatory.**
  - `target=ligand`: measures from the active ligand (or docked pose `pose=N` when specified).
  - `target=pocket`: measures from the currently selected docking pocket probes.
  - `target=selection`: expands the current selection spatially by `<distance>` Å.
  - Examples: `select within 5 of ligand`, `select within 4.5 of ligand pose=1`, `select within 3.5 of selection`.
- `select ss <helix|sheet|turn|loop> [chain=text]`
  - Selects residues by secondary structure (assigned automatically from backbone H-bonds if the PDB lacks HELIX/SHEET records; `loop` = coil).
- `select pocket [add=on|off]` — selects all residues lining the currently selected docking pocket.
- `select all` — selects every protein residue.
- `select none` — clears the current selection.
- `select invert` — selects every unselected protein residue and deselects the current ones.
- `select extend [count=1]` — grows each selected sequence segment by `count` residues at both N- and C-terminal ends.
- `select shrink [count=1]` — trims `count` residues from both ends of each selected segment.

## Acting on the Active Selection (`selection`)
- `selection info [residues=on|off]`
  - Reports selected residue counts per chain, atom count, 3D centroid, and bounding-box extent.
  - Pass `residues=on` to print every selected residue with its 3-letter name and number.
- `selection pocket`
  - Converts the currently selected residues into the active docking pocket and fits the 3D docking grid box around them (ideal for targeting an allosteric site or known catalytic motif).
- `selection delete`
  - Permanently removes the selected residues from the loaded protein (cannot be undone).

## Named Residue Subsets (`subset`)
Save reusable residue groups for repeated selection, visualization, or inspection (also editable in the **Sequence** modal `⌘8`):
- `subset save <name>` — saves the current selection (quote names with spaces, e.g., `subset save "catalytic triad"`).
- `subset list` — lists all saved subsets and their residue counts.
- `subset select <name>` — restores a named subset as the active selection.
- `subset show <name>` / `subset hide <name>` — highlights or unhighlights the subset in the 3D viewport (GUI only; ignored headless).
- `subset remove <name>` — deletes the subset label (does not delete the residues).

## Practical Recipes
```
# Define a binding pocket 6 Å around the crystal ligand and save it as a named subset
select within 6 of ligand
selection info residues=on
subset save binding_shell
selection pocket

# Select and inspect all histidines in chain A within 8 Å of the ligand
select within 8 of ligand
selection info residues=on

# Remove an unwanted dimer chain B using selection
select chain B
selection delete
```
