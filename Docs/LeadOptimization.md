# Lead Optimization

Generating analogs of a docked pose with directed medicinal-chemistry edits, gating them on descriptors and predicted ADMET, mini-docking them in the same pocket, picking the hits that beat the parent and comparing them with it.

Contents: [Reference](#reference) · [Edits](#edits) · [Functional groups](#functional-groups) · [Keep scaffold](#keep-scaffold) · [Similarity and deduplication](#similarity-and-deduplication) · [Property direction](#property-direction) · [ADMET gating](#admet-gating) · [Ligand Database hand-off](#ligand-database-hand-off) · [Mini-docking](#mini-docking) · [Hits](#hits) · [Comparison](#comparison) · [Console commands](#console-commands)

Lead optimization is the last step of the pipeline; it starts from a pose produced by [Docking.md](Docking.md) or a hit from [VirtualScreening.md](VirtualScreening.md), and its analogs flow back into the [Ligand Database](Ligands.md).

![Lead optimization step](../img/lead_optimization.png)

## Reference

Choose **Optimize** in Results to use the top-ranked pose of the parent. Use `leadopt reference pose=N` to choose another rank, or **Optimize** on a screening hit to use its Vina pose. You can also generate analogs from an undocked ligand. Score comparisons require a docked reference.

Druse records the scoring function, receptor and pocket with the reference. Changing the docking picker leaves this comparison on its original scale. After replacing the receptor, dock the parent and select the reference again.

The reference SMILES is resolved in three steps, because every edit is expressed on SMILES tokens and a reference that RDKit cannot read blocks the whole step:

1. the SMILES recorded with the ligand (SMILES input, Ligand Database entry, SDF property), when RDKit can parse it;
2. otherwise canonical SMILES from the heavy-atom graph, with implicit hydrogens — explicit H atoms are dropped, since `[H]` tokens break substituent edits;
3. otherwise the same graph with aromatic N–H hydrogens restored: first the explicit hydrogens the structure carries on aromatic nitrogens, then one synthetic H on each pyrrole-type nitrogen candidate in turn (five-membered rings first, which picks the usual tautomer). Crystal ligands often lack that hydrogen, and without it RDKit cannot kekulise the ring. A repair is reported in the activity log.

If none of the three produces a valid molecule the reference is refused with an explanation — load the ligand from SMILES, or from an SDF/MOL2 with explicit hydrogens and Kekulé bond orders.

## Edits

Analogs come from three kinds of edit, switched on or off in the **Edits** section of the Lead Opt step (`edits=scan,swap,bioisostere`, default all three; at least one must stay on to generate). The engine is `AnalogEditEngine` in `Chemistry/AnalogEditEngine.swift`.

| Edit | What it does | Draws on |
|---|---|---|
| Substituent scan | Adds one group on each aromatic C–H | the allowed groups |
| Substituent swap | Replaces each small substituent by an allowed group, or removes it | the allowed groups; hydrogen enables removal |
| Bioisosteres | Swaps atoms, small groups and ring atoms | a fixed list of 11 edits |

**Substituent scan** takes every plain aromatic carbon with two heavy-atom neighbours — the only ones that still carry a hydrogen — and attaches each allowed group in turn, so a benzene with six free positions and 40 allowed groups offers 240 candidates before filtering.

**Substituent swap** looks at every acyclic single bond that cuts off a substituent of at most **8 heavy atoms**, including a substituent written before its attachment atom at the start of the SMILES. Each such substituent is replaced by each allowed group, or deleted when hydrogen is allowed, so methyl→chloro, methyl→methoxy, N-methyl→N-H and the like all come out of one rule. Three guards keep the output sensible:

- a group is never bonded to a heteroatom through another heteroatom — N–Cl, N–OH, N–NH₂, O–F and so on are skipped; a sulfonyl or sulfinyl sulfur bonded to nitrogen is the exception, which keeps sulfonamides;
- a substituent is never removed from a bracket atom such as `[C@H]` or `[N+]`, because its explicit hydrogen count would be left short;
- stereo bond marks (`/`, `\`) and ring bonds are never cut.

**Bioisosteres** are the fixed edits that do not depend on the group catalogue: O→NH, NH→O, O→S and S→O on non-ring heteroatoms; CO₂→CONH and CONH→CO₂; C=O→SO₂; and four ring edits — aromatic CH→N, N→CH, cyclopentyl→cyclohexyl and cyclohexyl→cyclopentyl. The four ring edits change the scaffold and only run with **Keep scaffold** off.

Edits are applied to **atom tokens**, not raw substrings. `SMILESAtomGraph` parses the reference into atom tokens with their text ranges, heavy-atom adjacency with bond symbols, parents, depths and per-atom ring membership, so an edit can never land inside a ring it should not touch (a raw `CC`→`CCC` once turned imatinib's piperazine into a homopiperazine) nor inside a bracket atom. When a group that contains rings is spliced into a molecule, its ring-closure labels are renumbered away from the labels the molecule already uses; without that a phenyl spliced into `c1ccc(…)cc1` would close the host's ring on the wrong atom and silently build a different molecule.

The pool of candidates is **interleaved round-robin across the edit kinds**, and within scan and swap in diagonal order across sites and groups — site *s* gets group (*round* + *s*) mod *n* — with the small groups first. A list truncated at `count` therefore spreads over kinds, positions and substituents instead of filling up with ten positions of the first group.

Analogs are named `<reference>_<label>`. The label is `+F` for a scan, `Me→OMe` for a swap (`→H` for a removal) and `O→S` for a bioisostere, with the 1-based heavy-atom position of the first edited atom appended whenever the same label occurs at several sites, for example `imatinib_+Cl@21` or `imatinib_Me→H@18`. A substituent that is not in the catalogue is labelled with its own SMILES.

## Functional groups

The scan and swap edits draw on the **71-group catalogue** of `Chemistry/ScaffoldAnalogGenerator.swift` (27 small substituents, 16 functional groups, 18 aromatics and heterocycles, 10 saturated rings and linkers), the same catalogue the Ligands step's scaffold sheet uses. Two choosers in the Lead Opt step steer it; both open a popover with one section per category, All / None per category and a Presets menu.

- **Groups** (`groups=`) lists the groups the edits may add. The default is every group except iodo, nitro, aldehyde and guanidine, which are rarely wanted in a first pass. Hydrogen is in the list too: allowed means a swap may remove a substituent instead of replacing it. `groups=default` and `groups=all` are the presets; otherwise give catalogue ids, for example `groups=F,Cl,Me,OMe,CF3,H`.
- **Exclude** (`exclude=`) lists groups no analog may contain. A candidate that matches an excluded group is dropped — unless the reference already contains that group, because a group the reference carries cannot be told apart from one an edit added. `exclude=none` clears the list.

`leadopt groups` prints the catalogue with every id and whether the group is allowed or excluded. The scaffold sheet keeps its own allow and deny lists; it is a separate generator for scaffold work, which decorates the attachment points of a scaffold drawn in Ketcher or applies **26 whole-molecule transforms** when no attachment point is marked, with its own Lipinski and max-logP filters.

## Keep scaffold

**Keep scaffold** (default **on**, `keep-scaffold=on|off`) restricts generation to R-group edits. A swap never touches a substituent that contains a ring atom, so the parent's ring systems are never removed or replaced, and the four ring-atom bioisosteres are skipped. Scans only ever add to aromatic carbons, so they are unaffected. Turning it off is the way to explore aza-scans, ring resizing and the replacement or removal of whole ring substituents; when no edit site matches at all with it on, the console says so and suggests turning it off.

## Similarity and deduplication

Each candidate passes four gates before becoming an analog, and the counts of what each gate rejects are written to the activity log:

1. **RDKit validation** — descriptors and a fingerprint must compute, which rejects any edit that breaks valence or aromaticity.
2. **Duplicate rejection** — Morgan fingerprints are compared against the reference and every analog kept so far, because symmetry-equivalent sites yield different SMILES strings for the same molecule.
3. **Tanimoto floor** — `similarity` (default **0.70**; GUI slider 0.30–0.95 in steps of 0.05) is the minimum Tanimoto similarity to the reference.
4. **Excluded groups** — a candidate that contains a group of the exclude list is dropped.

Generation stops at `count` analogs: default **50**, GUI picker 10/25/50/100, console range 1–500. When nothing survives, the status line says why: no edit site matched, or how many candidates were invalid, too dissimilar or excluded.

## Property direction

The four **direction sliders** (`polarity=`, `rigidity=`, `lipophilicity=`, `size=`, each −1…+1, default 0, snapped to steps of 0.1) say how the analogs should move the reference's properties:

| Slider | −1 | +1 | Measured as |
|---|---|---|---|
| Polarity | Less polar | More polar | ΔTPSA, scaled by 25 Å² |
| Rigidity | More flexible | More rigid | −ΔRotB, scaled by 2 bonds |
| Lipophilicity | Hydrophilic | Lipophilic | ΔlogP, scaled by 1 |
| Size | Smaller | Larger | ΔMW, scaled by 40 Da |

Every candidate that survives validation is scored by its **measured** change: `alignment = polarity·Δpolarity + rigidity·Δrigidity + lipophilicity·Δlipophilicity + size·Δsize`, each Δ the descriptor change from the reference divided by the scale above and clamped to −1…+1, so no single property dominates. When the sliders are not all at centre (their absolute values sum to more than 0.01), the engine validates up to `max(4 × count, 120)` candidates, sorts them by alignment (equal scores keep the pool's order) and returns the best `count`. The sliders rank what was tried; they do not filter analogs, and leaving all four at centre keeps the pool's own order. The GUI labels an off-centre slider as, for example, "+50% more polar".

## ADMET gating

Filters are applied after generation and mark an analog `filtered` rather than deleting it, so you can see what was rejected and why. All are **off by default**, deliberately: they are too restrictive for a first pass.

| Filter | Option | Criterion |
|---|---|---|
| Lipinski's rule of five | `lipinski=on` | MW ≤ 500, cLogP ≤ 5, HBD ≤ 5, HBA ≤ 10 |
| Veber | `veber=on` | rotatable bonds ≤ 10, TPSA ≤ 140 |
| Max logP | `max-logp=x` | cLogP above the value is rejected; default **7.0**, GUI slider 1–8 |
| hERG | `herg=on` | predicted hERG liability > 0.5 |
| CYP | `cyp=on` | predicted CYP2D6 or CYP3A4 inhibition > 0.5 |

The descriptor filters (Lipinski, Veber, max logP) always run — they come from RDKit descriptors. ADMET **prediction** only runs during generation when the hERG or CYP filter is on; otherwise it is computed lazily the first time an analog's detail view or `leadopt show` asks for it, and then kept on the analog. Without the CoreML ADMET models installed, the hERG and CYP filters cannot reject anything and the console warns about it.

Analogs end up in one of five states: `generated` (new), `prepared` (3D conformer built), `docked`, `filtered` (rejected by a filter) or `failed` (no valid conformer, or docking returned no pose). The Analogs card counts passed / filtered / failed.

## Ligand Database hand-off

At the end of a successful generation, every analog that passed the filters is **added to the Ligand Database automatically**, with its descriptors, skipping duplicates by SMILES. The status line reports both numbers ("32 analogs ready · 29 added to Ligand Database").

`leadopt send database` repeats the hand-off explicitly and can include the filtered analogs (`filtered=on`); `leadopt send docking` adds them and opens the Docking step so they can be run as a full `dock batch` — the route to take when the analogs deserve a full-budget docking run with a scoring function or search method other than the reference's.

## Mini-docking

When analogs are ready, **Lead Opt** collapses **Generation & Filters** and shows the redocking controls above the list. Expand that section to change the settings. **Generate New Set** replaces the current list and its docking results.

- Select a row and click **Dock Selected** or **Redock Selected** at the bottom of the panel to run just that analog.
- **Dock Remaining** and `leadopt dock` run all newly generated analogs that passed the filters.
- **Choose in Ligand Database…** opens the **Lead Opt Analogs** collection. Select several rows and click **Redock Selected**. The collection matches the active SMILES for each form and prefers a prepared copy when there are duplicates.

The search reuses the reference receptor and pocket. Mini-docking limits the population to 150 and uses a single run of up to 150 generations for the genetic algorithm. Replica exchange has its own step count. The live pose display pauses while the engine is busy. **Stop** and `leadopt stop` cancel the run. Completed poses remain available.

A selected prepared entry supplies its own coordinates and bonds. Otherwise RDKit generates ten minimised conformers. Druse accepts the lowest-energy conformer in which all non-bonded heavy atoms are at least 2.0 Å apart. This avoids crediting the release of excessive internal strain to binding.

Each docked analog keeps up to five poses. When docking finishes, the best scores appear first. Use the eye button to overlay the best pose. **Interaction Diagram…** opens a separate window with its own pose picker. Changing this picker leaves the Results selection and its contacts intact. See [2D interaction diagram](Analysis.md#2d-interaction-diagram).

## Hits

Once at least one analog is docked, the **Hits** card appears below the analog list. A hit is a docked analog that beats the reference by a margin you choose and satisfies the growth limits you enable.

| Setting | Console | Default | Meaning |
|---|---|---|---|
| Min gain | `min-gain=` (0–20) | 0.50 | Smallest improvement over the reference score in the scoring method's units. Vina, Drusina, PIGNet2 and DrusML1 use kcal/mol. The slider runs from 0 to 3 in steps of 0.25. At 0, "Any" accepts any improvement. |
| Limit growth | `limit-growth=on` | off | A hit may not grow past the limits below, so a gain bought with a much larger or greasier molecule does not count. |
| Max ΔMW | `max-dmw=` (0–500) | 50 Da | Largest molecular-weight increase over the reference of a hit. |
| Max ΔLogP | `max-dlogp=` (0–10) | 1.0 | Largest logP increase over the reference of a hit. |
| Hits only | `leadopt list hits=on` | off | Shows only the hits in the Analogs list; the selected analog stays visible. |

For energy scores, a gain means the analog's top-ranked pose has a lower energy than the reference pose. DrusML1 uses its predicted interaction energy in kcal/mol. Its unitless pose score only determines the order of the poses. Comparing interaction energies across different net charges requires particular care because the electrostatic term can dominate.

An analog is a hit when its gain is positive and at least the minimum and, with **Limit growth** on, its ΔMW and ΔLogP are within the limits. Hover over the star to see which criteria it meets. The card counts hits among docked analogs. An undocked reference has no score, so Druse cannot compute hits. Changing the criteria updates the list immediately without repeating docking.

`leadopt list` adds a **Hit** column; `leadopt list hits=on` shows only the hits, and `leadopt show` appends "— hit" to a hit's score line.

## Comparison

The Analogs list shows, per row, the status dot, the name, the property deltas versus the parent (`MW +16 · LogP −0.3`), the best score badge and the score delta (tinted as an improvement or a regression in the active scoring convention, neutral within ±0.05). The selected analog gets a 2D depiction, its SMILES, and a reference-versus-analog score pair.

**Compare with Reference…** opens the full comparison sheet:

- **Docking energy / affinity** — reference and analog side by side with a Δ tag in the method's units, tinted by whether the analog ranks better, worse, or indistinguishably (|Δ| ≤ 0.05).
- **Molecular properties** — a six-axis radar chart overlaying reference and analog on MW (scaled to 600), cLogP (6), TPSA (200), HBD (6), HBA (12) and rotatable bonds (15), beside a delta table of the same six descriptors. Property deltas are tinted by direction only, since a larger MW is neither good nor bad on its own.
- **ADMET profile** — Lipinski and Veber pass/fail, plus hERG risk, CYP2D6 and CYP3A4 inhibition, solubility (log S), BBB permeability and the drug-likeness composite, each flagged against its threshold (hERG < 0.5, CYP < 0.5, log S > −4, BBB > 0.5, drug-likeness > 0.5).

`leadopt show <n>` is the console equivalent: SMILES and reference SMILES, score with the reference's score and Δ, a descriptor table with deltas (MW, logP, TPSA, HBD/HBA, rotatable bonds, rings and aromatic rings, heavy atoms, fraction sp³, Lipinski/Veber), and the ADMET table when the models are loaded.

## Console commands

Pick a reference and inspect the settings:

```
leadopt reference pose=1
leadopt reference ligand=imatinib
leadopt config
```

Set generation parameters, edit choices, property directions, hit criteria and filters (they persist for later runs):

```
leadopt set count=25 similarity=0.6 keep-scaffold=on
leadopt set edits=scan,swap,fluorine-scan,escape-flatness,ring-closure groups=F,Cl,Me,OMe,CF3,H exclude=NO2,Guan
leadopt set polarity=0.5 lipophilicity=-0.3 size=0.2
leadopt set lipinski=on veber=on pains=on brenk=on min-qed=0.5 max-sa=4.5 min-fsp3=0.2
leadopt set core-mode=tethered core-k=10 core-radius=0.5 enumerate-states=on
leadopt vectors view=on
leadopt set pocket-guided=on min-clearance=2.5 sites=4,12
leadopt set min-gain=1 limit-growth=on max-dmw=40 max-dlogp=0.5
leadopt groups
leadopt defaults
```

Generate, review, dock:

```
leadopt generate count=30 keep-scaffold=off
leadopt list
leadopt list status=docked top=10
leadopt list hits=on
leadopt show 1
leadopt dock
leadopt stop
```

Hand off and export:

```
leadopt send database
leadopt send database filtered=on
leadopt send docking
export analogs out/analogs.csv
export analogs out/analogs.sdf status=docked
leadopt clear
```

`export analogs` writes name, SMILES, status, score and unit, the four property deltas, the full descriptor set with Lipinski and Veber verdicts, and the ADMET predictions (hERG, CYP2D6, CYP3A4, BBB, metabolic stability, log S, drug-likeness). `status=passed` writes everything not filtered or failed, `status=docked` only the docked analogs. The SDF carries the docked heavy-atom pose when the analog was docked, its prepared conformer otherwise, and a freshly embedded conformer as a last resort; analogs that cannot be embedded in 3D are listed as skipped.

A complete lead-optimization script:

```
dock preset=standard
leadopt reference pose=1
leadopt set count=50 similarity=0.65 polarity=0.4 herg=on max-logp=5 min-gain=0.5
leadopt generate
leadopt dock
leadopt list hits=on top=10
export analogs ~/Desktop/analogs.csv
```

See [Console.md](Console.md) for the terminal and headless mode, and [DruseScript.md](DruseScript.md) for the language and the full command reference.
