# DruseScript Command Cookbook — Ready-to-Run Pipelines for Every Task

Use these verified, copy-pasteable DruseScript recipes whenever a user asks to **run, launch, automate, or chain** actions in Druse (GUI Terminal `⌃\`` or headless `druse --eval`). Every command below matches Druse's real command parser.

## 1. Complete Redocking + Validation + Metal Mini-MD + HTML Report
```
fetch 1HSG
prep waters=remove ph=7.4 charges=gasteiger
pocket detect method=ligand
pocket box fit around=ligand padding=6 grid-spacing=0.375
dock scoring=drusina preset=standard seed=42
results top=10
results clusters
rmsd reference top=5
validity top=5
strain top=10 threshold=6 weight=0.5
stability pose=1 ps=50 temp=300 frames=40 gbsa=on backend=metal
export report 1hsg_report.html pose=1
```

## 2. Blind Docking (Unknown Pocket) with SMILES Ligand
```
fetch 3PTB chains=A waters=remove
prep waters=remove ph=7.4
ligand smiles "NC(=N)c1ccc(OC(=O)c2ccc3cc(C(=N)N)ccc3c2)cc1" name=nafamostat ph=7.4
pocket detect method=auto
pocket list
pocket select 1
dock scoring=drusina preset=standard
results top=5
interactions pose=1
```

## 3. Induced-Fit Docking (Flexible Sidechains + Metal OBC-II GBSA Refinement)
```
flex auto on
dock scoring=drusina preset=standard
refine complex mode=induced-fit top=10 solvation=obc rerank=on update=on
results top=10
validity top=5
stability pose=1 ps=50 gbsa=on backend=metal
```

## 4. Covalent Docking onto a Reactive Residue (CYS / SER / LYS)
```
dock covalent reactions
ligand smiles "C=CC(=O)Nc1ccccc1" name=acrylamide_hit ph=7.4
dock covalent residue=A:CYS145 reaction=auto refine=on
results top=5
interactions pose=1
```

## 5. Core-Constrained Template Docking & Pharmacophore Constraints
```
# Tether analogs to the currently loaded crystal ligand core
dock template current mode=tethered radius=0.5 tether-k=10
# Add a soft H-bond donor constraint on a key hinge or active-site residue
constraint add donor residue=A:ASP189 radius=3.5 strength=soft weight=8
constraint list
dock scoring=drusina preset=standard
```

## 6. Virtual Screening + Enrichment + Consensus + Diverse Hit Export
```
screen library.smi shortlist=0.20 openmm-top=25 top=100
enrichment threshold=6.0
consensus mode=rrf top=20
diverse top=20 per-scaffold=1
export hits top50_hits.sdf top=50
export hits top100_hits.csv top=100
```

## 7. Deep Post-Docking Analysis (Energy Breakdown, BUPA, ΔSASA, PLIF & 2D Diagram)
```
breakdown pose=1 top=15 mode=drusina atoms=on color=on
bupa pose=1
complementarity pose=1
plif compute reference=ligand
plif summary min-freq=0.2
plif filter A:ASP189:ionic match=all
plif export plif_table.csv
interactions diagram pose1_2d.svg pose=1
export breakdown pose1_breakdown.csv pose=1 mode=drusina
export report pose1_full_report.html pose=1
```

## 8. 3D Pocket-Guided Lead Optimization Campaign
```
leadopt reference pose=1
leadopt vectors view=on
leadopt set count=40 similarity=0.6 keep-scaffold=on pocket-guided=on core-mode=tethered
leadopt set edits=scan,swap,bioisostere,fluorine-scan pains=on brenk=on lipinski=on herg=on min-qed=0.45 max-sa=4.5
leadopt generate
leadopt dock
leadopt list hits=on
export analogs leadopt_hits.sdf status=docked
export analogs leadopt_hits.csv status=docked
```

## 9. QSAR Studio — Auto-QSAR, Fast WaveFP & Prediction
```
# Auto-QSAR on MoleculeNet ESOL solubility
qsar fetch moleculenet esol
qsar train model=xgb features=auto boost=ensemble split=scaffold cv=5
qsar predict "CC(=O)Oc1ccccc1C(=O)O"
qsar export esol_eval.json

# Fast WaveFP + Autocorr2D on ChEMBL EGFR bioactivities
qsar fetch chembl CHEMBL203 metric=ic50 max=1000
qsar train model=xgb features=wave+autocorr2d boost=ensemble loss=huber split=scaffold cv=5
qsar predict "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"

# Large local SDF file with GOSS + EFB
qsar load compounds.sdf target=pIC50 max=50000
qsar train model=xgb features=hybrid boost=leafwise goss=on efb=on loss=huber split=scaffold cv=5
```

## 10. Advanced Protein Repair, FASPR Sidechains & Coupled Complex Protonation
```
prep hydrogens remove
prep clean
prep repair
prep pack residues=incomplete
prep protonate ph=7.4
prep states type=his
prep states type=shifted
prep complex-protonate ph=7.4 cutoff=6.5 apply=on
prep charges method=eem
prep minimize steps=150
prep report
```

## 11. Spatial Residue Selection, Named Subset & Custom Allosteric Pocket
```
select within 6 of ligand
selection info residues=on
subset save active_site
selection pocket
pocket box show
```

## 12. Publication 3D Snapshot (Works Headless) & Complex Export
```
view mode=ribbon ligand-mode=ballstick side-chains=interacting scheme=ligand-focus
view surface on color=esp opacity=0.45
view background 0
view snapshot pose1_figure.png width=2400 height=1600 fit=pocket theme=light
export complex 1 pose1_complex.pdb
export poses top5_poses.sdf top=5
```

## 13. Headless CLI One-Liners & Performance Settings
```
# Run a script with variables and capped CPU threads
druse --cores 6 --var pdb=1HSG --var out=/tmp/out my_pipeline.druse

# Inline evaluation from macOS Terminal
druse --eval "fetch 1HSG; prep waters=remove; pocket detect method=ligand; dock scoring=drusina preset=standard; stability pose=1 ps=50 backend=metal; export report /tmp/1hsg.html pose=1"

# Persistent core limit & CLI install inside Druse
settings set cores=6
cli install
```
