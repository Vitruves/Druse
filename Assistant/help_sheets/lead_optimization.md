# Lead Optimization & Property-Directed Analog Design (`leadopt`)

Druse's Lead Optimization workflow (GUI: left-rail **Lead Opt** `⌘7`, or CLI `leadopt`) starts from a docked reference pose (or Ligand Database compound), analyzes 3D pocket exit vectors, generates medicinal-chemistry analogs across **6 edit families**, filters candidates on ADMET + RDKit PAINS/Brenk/QED/SA Score/Fsp³, **core-constrained mini-docks** them across dominant pH protomers and stereoisomers in the active pocket, and highlights hits that improve upon the reference score while reporting **Core RMSD**.

## 1. Choosing the Reference (`leadopt reference`)
- `leadopt reference [pose=1] [ligand=<name>]`
  - Default (`leadopt reference` or `leadopt reference pose=1`): uses docked pose rank #1 along with its docking score and binding pocket.
  - `ligand=<name>`: optimizes a Ligand Database entry or active ligand directly (without a prior docking score).

## 2. Configuring Generation, Property Direction, ADMET & Hit Criteria
- `leadopt set [option=value…]` — persist parameters for subsequent `leadopt generate` / `leadopt dock` / `leadopt list` calls.
- `leadopt config` — display current reference, edit rules, property vectors, ADMET filters, and hit criteria.
- `leadopt groups` — list every functional group ID accepted by `groups=` and `exclude=`, showing which are currently allowed/excluded.
- `leadopt vectors [view=on|off]` — ray-cast 3D pocket exit vectors on the docked reference pose (clearance in Å, subpocket polarity, nearby protein BUPAs, recommended groups). `view=on|off` toggles 3D exit-vector arrows in the viewport.
- `leadopt defaults` — reset every parameter, filter, and hit criterion to defaults.

### Complete Option Reference
| Category | Option | Values / Range | Default | Description |
|---|---|---|---|---|
| **Generation** | `count=` | `1–500` | `50` | Maximum analogs to generate |
| | `similarity=` | `0–1` | `0.7` | Minimum Morgan Tanimoto similarity to the reference |
| | `keep-scaffold=` | `on\|off` | `on` | Edit R-groups only; never modify core ring atoms |
| | `edits=` | `all` or comma list: `scan,swap,bioisostere,fluorine-scan,escape-flatness,ring-closure` | `all` | `scan`: aromatic/sp³ C–H & N–H; `swap`: replace/remove substituents; `bioisostere`: bioisosteres; `fluorine-scan`: C–H → F/CF₃/OCF₃; `escape-flatness`: sp³/BCP/spiro; `ring-closure`: cyclisation |
| | `groups=` | `default`, `all`, or IDs (`F,Cl,Me,OMe,CF3,H`) | `default` | Functional groups `scan`/`swap` may add (`H` allows substituent removal) |
| | `exclude=` | `none` or IDs (`NO2,Guan`) | `none` | Forbidden groups unless already present in the reference |
| **3D Exit Vectors** | `pocket-guided=` | `on\|off` | `off` | Skip blocked 3D exit vectors and bias substituents by clearance & subpocket polarity |
| | `min-clearance=` | Å | `2.5` | Minimum 3D exit-vector cone clearance when `pocket-guided=on` |
| | `sites=` | `all` or 1-based atom IDs (`4,7`) | `all` | Restrict growth to selected atom indices from `leadopt vectors` (or 2D diagram click) |
| **Direction** | `polarity=` | `-1` … `+1` | `0` | `-1` less polar … `+1` more polar |
| | `rigidity=` | `-1` … `+1` | `0` | `-1` more flexible … `+1` more rigid |
| | `lipophilicity=` | `-1` … `+1` | `0` | `-1` more hydrophilic … `+1` more lipophilic |
| | `size=` | `-1` … `+1` | `0` | `-1` smaller … `+1` larger |
| **ADMET & Med-Chem** | `lipinski=` | `on\|off` | `off` | Reject Lipinski Rule-of-5 violations |
| | `veber=` | `on\|off` | `off` | Reject Veber oral-bioavailability violations |
| | `herg=` | `on\|off` | `off` | Reject predicted hERG cardiotoxicity > 0.5 |
| | `cyp=` | `on\|off` | `off` | Reject predicted CYP2D6 or CYP3A4 inhibition > 0.5 |
| | `max-logp=` | number | `7` | Reject analogs with cLogP above cutoff |
| | `pains=` | `on\|off` | `off` | Reject RDKit PAINS (A/B/C) structural alerts |
| | `brenk=` | `on\|off` | `off` | Reject RDKit Brenk medicinal-chemistry structural alerts |
| | `min-qed=` | `0–1` | `0` | Minimum Bickerton QED quantitative drug-likeness |
| | `max-sa=` | `1–10` | `10` | Maximum Ertl Synthetic Accessibility (SA) score |
| | `min-fsp3=` | `0–1` | `0` | Minimum sp³ carbon fraction |
| | `enumerate-states=` | `on\|off` | `on` | Enumerate dominant pH protomer & unassigned stereoisomers before mini-docking |
| **Core & Hits** | `core-mode=` | `off\|tethered\|hard` | `tethered` | MCS core-constrained mini-docking against reference pose |
| (`leadopt set`) | `core-radius=` | `0–2.5` Å | `0.5` | Flat-bottom free radius before harmonic tether activates |
| | `core-k=` | `1–200` kcal/mol/Å² | `10` | Harmonic tether stiffness on matched core atoms |
| | `min-gain=` | number | `0.5` | Minimum score improvement over reference (kcal/mol or pKi; `0` = any gain) |
| | `limit-growth=` | `on\|off` | `off` | Cap growth vs reference using `max-dmw` and `max-dlogp` |
| | `max-dmw=` | Da | `50` | Max molecular-weight increase ΔMW for a hit |
| | `max-dlogp=` | logP units | `1` | Max cLogP increase ΔlogP for a hit |

## 3. Generating, Mini-Docking, Inspecting & Handing Off Analogs
- `leadopt generate [generation & ADMET options…]` — generates analogs and applies ADMET filters.
- `leadopt dock` — mini-docks passing analogs in the active pocket using the reference's scoring function (reduced budget for rapid SAR triage).
- `leadopt list [status=all|new|3d|docked|filtered|failed] [hits=on|off] [top=N]` — ranks analogs with Δscore, `CoreÅ` (Core RMSD vs reference), QED, SA Score, ΔMW, ΔlogP, and ΔTPSA (`hits=on` shows only hits meeting `min-gain` & growth limits).
- `leadopt show <n>` — full detail card for analog `#n` (SMILES, descriptors & deltas, ADMET, docking score).
- `leadopt stop` · `leadopt clear` (clears analogs, preserves reference & settings).
- `leadopt send database [filtered=on|off]` — promotes analogs into the Ligand Database (deduplicating by canonical SMILES) for full thorough batch docking.
- `leadopt send docking` — promotes to Ligand Database and opens the Docking step (GUI).
- `export analogs <file.csv|.sdf> [status=all|passed|docked]`.

## Complete Worked Lead Optimization Pipeline
```
leadopt reference pose=1
leadopt vectors view=on
leadopt set count=30 similarity=0.65 keep-scaffold=on edits=scan,swap,bioisostere,fluorine-scan,escape-flatness
leadopt set pocket-guided=on min-clearance=2.5 core-mode=tethered core-radius=0.5 core-k=10 enumerate-states=on
leadopt set groups=F,Cl,Me,OMe,CF3,H exclude=NO2,Guan
leadopt set polarity=0.3 lipinski=on veber=on herg=on cyp=on pains=on brenk=on min-qed=0.5 max-sa=4.5 max-logp=4.5
leadopt set min-gain=0.5 limit-growth=on max-dmw=40 max-dlogp=0.8
leadopt generate
leadopt dock
leadopt list hits=on top=10
export analogs lead_hits.csv status=docked
export analogs lead_hits.sdf status=docked
leadopt send database
```
