# DrusML1

[Frozen results on 100 complexes, comparison with AutoDock Vina and Drusina, and limitations](Results.md)

DrusML1 estimates the receptor–ligand interaction after restrained receptor relaxation, in **kcal/mol**. The target sums only the intermolecular Coulomb and Lennard-Jones terms. The fixed ligand interacts with a heavy-atom receptor whose bonds and positional restraints influence the minimum. The energy excludes the cost of those restraints, solvation and entropy. Unscreened electrostatics can dominate for charged ligands. An energy from this model does not measure experimental binding free energy or potency.

The training code reads structural files and protein identifiers. It never uses activity measurements as targets. The auxiliary output estimates pose quality from geometry. Its score has no unit. The Vina search and its analytic site ranking run independently of the neural network. See [scoring in the application](../../Docs/Scoring.md#drusml1).

## Preparing data

Run from the repository root. Generation uses the macOS Release app and Metal. Python needs NumPy and RDKit. The PDBbind v2020 general index `INDEX_general_PL_name.2020` belongs under `Benchmark/data/refined-set/index`. For each complex, Druse expects the PDBbind directory containing the protein PDB, pocket PDB and ligand SDF. Pass a second directory to `--extra` for structures outside the refined set. The [split audit](../vina_rank/audit.py) also checks the CASF-2016 coreset directory. Keep source data, generated structures and tensors outside version control.

```sh
python3 Benchmark/vina_rank/audit.py
python3 Benchmark/drusml1/prepare.py --app "$APP" --extra "$GENERAL" \
    --output "$RUN/fit" --workers 2
python3 Benchmark/drusml1/prepare.py --app "$APP" --extra "$GENERAL" \
    --ligand-mode dominant --output "$RUN/dominant" --workers 2
python3 Benchmark/drusml1/pack.py "$RUN/fit" "$RUN/data/fit.json"
python3 Benchmark/drusml1/pack.py "$RUN/dominant" "$RUN/data/dominant.json"
```

- A complex must have a valid UniProt accession. The candidate list excludes the earlier pilot, the [100 fixed tests](../redock100.json), CASF-2016 and the 140 development cases by PDB identifier and by UniProt accession. It applies the target exclusions in [prepare.py](prepare.py). The split is independent by exact accession. Homologous proteins and related ligands may occur on both sides.
- The generator accepts readable, connected ligands with 1–64 heavy atoms and at most 32 rotatable bonds. RDKit discards the original conformer, embeds from connectivity and stereochemistry with ETKDGv3 seed 2026, then relaxes with UFF. Druse prepares the receptor during docking at pH 7.4 with Gasteiger charges. Waters and lithium ions are omitted before docking.
- The first run keeps the ligand's input protonation. The second runs the Druse command `ligand load` with `prep=on mode=dominant ph=7.4 pka=gnn conformers=3`, uses the selected ligand and exports its actual prepared structure. The two runs share the same app, Metal library, receptor preparation, box and docking settings. The second recipe records the pKa weight checksum. Count each pair as one complex and two forms.
- Matching the prepared form to the input requires equal heavy-atom graphs after neutralization, including bond orders and stereochemistry. A change of tautomer or an unresolved assignment excludes the prepared form. The tensor stays in docking order. Only evaluation and supervision use the atom correspondence. The outcome files distinguish unmatched forms and preparation failures from missing structures and unsupported chemistry.
- The 24 Å search box uses the mean position of ATOM records in the deposited pocket. The box supplies location information. The calculation does not predict the pocket. Replica exchange uses seed 17, 256 walkers, 8 replicas, 100 steps and 12 local-search steps at each step. Explicit rescoring retains up to 64 clusters and 3 variants per cluster. The analytical site order selects up to 64 poses per ligand across ring conformations.
- `export drusml1` uses the scoring receptor, ligand geometry and interaction parameters of that run. It exports the unrelaxed features first. With `reference=metal`, it additionally minimizes the receptor for each pose and records which poses needed the OpenMM fallback. The per-atom energies must sum to the independently returned interaction energy within tolerance.
- RDKit computes symmetry-aware heavy-atom RMSD in the receptor frame after export. There is no alignment. The local auxiliary target uses distances to equivalent reference atoms. Only the whole-pose measurement uses a one-to-one mapping for the reported success fraction. No reference coordinates, target identifiers or rank index appear in the model inputs.

The run directory records the settings, split, source and binary fingerprints in `recipe.json`. Restart with the same executable and recipe to reuse checked samples. Inspect `outcomes.json` and `errors.json`. Packaging checks input fingerprints, topology, tensor sizes and charge consistency. It rejects unresolved failures. `--partial` enables pilot runs during preparation. The release exporter rejects those runs.

## Training and evaluation

Copy the manifest and its named NPZ files together. For training, only [dataset.py](dataset.py), [train.py](train.py), NumPy and PyTorch are needed on the CUDA machine. All packed inputs are checked by SHA-256. The default trainer keeps the unpadded atom tensors on the GPU and pads individual batches. Use `--device cpu` for small checks.

```sh
python3 Benchmark/drusml1/train.py "$RUN/data/fit.json" --out "$RUN/full" \
    --alternate "$RUN/data/dominant.json" --cuda-graphs --seed 2127 --epochs 72 --batch 24
python3 Benchmark/drusml1/train.py "$RUN/data/fit.json" --out "$RUN/small" \
    --alternate "$RUN/data/dominant.json" --cuda-graphs --seed 2127 --epochs 72 --batch 24 --fit-targets 128
python3 Benchmark/drusml1/evaluate.py "$RUN/full-best.npz" "$RUN/data/fit.json" \
    --compare "$RUN/small-best.npz"
python3 Benchmark/drusml1/evaluate.py "$RUN/full-best.npz" "$RUN/data/dominant.json" \
    --compare "$RUN/small-best.npz"
```

A fixed hash assigns approximately one eighth of UniProt accessions to internal validation. All ligands of a protein stay together. The smaller runs take nested samples of the remaining accessions using a second hash. The validation set stays fixed. Input normalization uses training examples only. Per-complex loss weighting limits the influence of the number of submitted poses. The trainer saves the checkpoint with the lowest validation loss (energy loss plus 0.6 times the ranking loss by default) and the final checkpoint separately. The Metal model uses two hidden layers of 64 units and 10,498 trainable parameters. For offline capacity checks, `--hidden` also accepts 128, 256 and 512.

`--alternate` admits a prepared form only if its original belongs to the selected training subset. The loader checks the source file digests, PDB identifier, accession and heavy-atom count. Checkpoint selection uses the original validation cohort. Evaluate the prepared validation forms separately. To isolate the effect of preparation, repeat training without `--alternate` and compare the two checkpoints on the same dominant manifest.

`--cuda-graphs` captures the optimizer step once per padded batch shape. The pose axis is fixed at 64 and atom counts are rounded up to multiples of eight. Both padding axes are masked. The first three real training steps warm up CUDA. GPU training stores normalized inputs in BF16 and computes energies, labels and losses in FP32. Omit the graph option for CPU training. Padding changes the random dropout sequence compared with variable-length batches.

The 96 input channels encode ligand identity, chemical groups, local contacts and directions, geometry, rigid interactions, forces and a bounded first-order receptor response. A two-layer atom network predicts an energy residual and a local pose score. For initial forces below the minimizer threshold, the model uses the rigid interaction directly. Report errors separately on poses above that threshold. A near-zero overall median can conceal large errors on the poses that require relaxation.

The CPU audit uses double precision. It reports mean absolute error per pose, error averaged within each complex, error quantiles, RMSE and charge subgroups. The uncorrected rigid interaction and first-order estimate are baselines. Within each ligand, the audit measures Spearman correlation with the reference energies and the energy above the reference minimum when selecting the model minimum. Pose success requires a top-ranked RMSD strictly below 2 Å. The first analytical pose, neural ordering, energy ordering and availability of any successful candidate are reported separately. Paired 95% intervals resample proteins 4,000 times and keep their ligands together. The internal validation cohort guides model choice. The 140 development cases have informed search engineering. Reserve the 100 frozen complexes for the final comparison.

```sh
python3 Benchmark/drusml1/prepare.py --app "$APP" --role development --output "$RUN/development" --workers 2
python3 Benchmark/drusml1/pack.py "$RUN/development" "$RUN/data/development.json"
python3 Benchmark/drusml1/evaluate.py "$RUN/full-best.npz" "$RUN/data/development.json" --role development
```

## Building and checking the app

```sh
python3 -m unittest discover -s Benchmark/drusml1
python3 Benchmark/drusml1/export.py "$RUN/full-best.npz" "$RUN/data/fit.json" \
    Models/druse-models/DrusML1.weights --alternate "$RUN/data/dominant.json"
make project
make
python3 Benchmark/drusml1/verify_cli.py "$APP" "$RUN/full-best.npz" --count 10
```

The exporter verifies the training split, manifest and model arrays before packing the Metal weights. Set `APP` to the freshly built application for the final command. The CLI test checks direct docking, rescoring, both orderings and CSV/SDF agreement after a change of scoring method. [DrusML1Tests](../../Tests/DrusML1Tests.swift) also exercise the descriptor and prediction kernels. To compare Metal directly to PyTorch FP64, generate a JSON fixture with [verify.py](verify.py) and pass its path and the corresponding weight file to XCTest as `DRUSE_ML1_FIXTURES` and `DRUSE_ML1_WEIGHTS`.

## End-to-end redocking

Freeze the checkpoint before running this comparison. Use the [paired runner prerequisites](../../Docs/Benchmark.md#autodock-vina-head-to-head-redocking) and a fresh variant name for each build. The primary comparison uses the pose head and the standalone AutoDock Vina executable. Two separate controls keep the Druse search settings fixed and change only how poses are selected. The site control measures what the neural scorer adds to the analytical search. The energy control selects the minimum predicted interaction energy.

```sh
export DRUSE_APP="$APP" SWIFT_DETERMINISTIC_HASHING=1
settings="charges=gasteiger vina-ranking=site pocket-refine=off ls-frequency=1 population=256 remc-steps=100 ls-steps=12 rerank-clusters=64 rerank-variants=3"
set -- --group redock100 --seeds 17,29 --jobs 1 --poses 1 --omit-ions Li
python3 Benchmark/redock_panel.py "$@" --engine paired --variant ml1-pose \
    --vina-cpus 8 --exhaustiveness 8 --dock-set "scoring=drusml1 $settings"
python3 Benchmark/redock_panel.py "$@" --engine druse --variant ml1-site \
    --dock-set "scoring=vina $settings"
env -u SWIFT_DETERMINISTIC_HASHING python3 Benchmark/redock_panel.py "$@" \
    --engine druse --variant ml1-drusina --dock-set "scoring=drusina"
python3 Benchmark/redock_panel.py "$@" --report ml1-pose-druse ml1-site
python3 Benchmark/redock_panel.py "$@" --report ml1-pose-druse ml1-drusina
```

Both engines receive the same reconstructed ligand and binding box. The timer includes process launch, loading, search and single-pose export. Ligand embedding and conversion to PDBQT precede timing. Compare wall time only for the consecutive, alternating pairs. A new model checksum invalidates cached DrusML1 trials. The 95% intervals use 10,000 bootstrap samples of complexes, keeping both seeds together. An energy prediction in kcal/mol and a geometric ranking are evaluated separately. AutoDock Vina's empirical score has a different physical definition.

The Drusina comparison uses its own search and ranking settings, with Swift hashing left at the original process default. To check for a regression, also replay the original 30 complexes in a new directory and compare their exported SDF poses against the archived reference run.

```sh
env -u SWIFT_DETERMINISTIC_HASHING python3 Benchmark/redock_panel.py \
    --engine druse --variant ml1-v14-check --group all --seeds 17,29 --jobs 1 \
    --poses 20 --dock-set "scoring=drusina"
python3 Benchmark/redock_panel.py --report ml1-v14-check drusina-v14-all
```
