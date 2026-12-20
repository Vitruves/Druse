# DrusML1 versus AutoDock Vina

18 December 2026

**Keep Drusina as the reference method and reserve DrusML1 for experiments.** The Druse search with neural pose ranking beat standalone AutoDock Vina in this protocol. Changing only the ranking from analytical to neural yielded four extra successes in 200 trials, a difference compatible with chance. Selecting the lowest predicted interaction energy performed poorly.

## Redocking at a known site

Each seed column counts successful first poses on 100 complexes. All five methods completed the full schedule.

| Method | Seed 17 | Seed 29 | Total below 2 Å | Success | Median RMSD | Median time in paired run |
|---|---:|---:|---:|---:|---:|---:|
| Drusina | 51 | 46 | 97/200 | 48.5% | 2.119 Å | — |
| DrusML1, pose quality | 46 | 44 | 90/200 | 45.0% | 2.256 Å | 0.39 s |
| Druse Vina, analytical site ranking | 42 | 44 | 86/200 | 43.0% | 2.455 Å | — |
| AutoDock Vina v1.2.7-27-g3c65c0b | 30 | 27 | 57/200 | 28.5% | 4.130 Å | 4.40 s |
| DrusML1, minimum predicted energy | 16 | 15 | 31/200 | 15.5% | 4.893 Å | — |

* **Against standalone Vina**, the DrusML1 pose pipeline gained 16.5 percentage points (paired 95% interval +8.0 to +25.0). It succeeded alone in 41 trials and Vina alone in 8. The median paired speedup was **9.37×** (6.98× to 11.66×). The two commands took 94.79 s and 2,277.79 s in total. Long-running Vina trials have a large effect on these totals.
* **Against analytical site ranking**, DrusML1 gained 2.0 points (−6.0 to +10.0). It gained 23 successes and lost 19. The analytical pipeline already beat standalone Vina by 14.5 points (+7.5 to +22.0). The benchmark cannot attribute the overall speedup to the network.
* **Against Drusina**, DrusML1 lost 3.5 points (−12.5 to +5.5). The interval includes zero. The separate Drusina comparison with standalone Vina gave +20.0 points (+12.5 to +28.0).

### Same-candidate check

A separate replay produced **10,106 poses** from 200 analytical Druse Vina searches. For each search we exported up to 64 candidates in site order using `export poses` and `export drusml1` with references off. We ran [the frozen network in PyTorch FP64](verify.py) on those descriptors and ordered each pool by analytical site order, descending pose quality and ascending interaction energy. The resulting 600 first poses matched the corresponding coordinates from the three separate application runs. Predicted energies differed from the rounded application exports by at most 0.000582 kcal/mol.

A pose below 2 Å was available in 149/200 pools. DrusML1 placed it first in 90 trials and in the first five in 124, compared with 86 and 119 for analytical site ranking. The energy ranking reached 31 and 68. Of the 110 DrusML1 misses, 59 had a successful pose further down the list and 51 had none in the pool. With these candidates, even perfect selection would reach **74.5%**. [Per-trial candidate counts and selections](common-candidates.csv) use zero-based input indices. Top-five values are diagnostic and do not enter the primary score.

## What the comparison measures

The [fixed panel](../redock100.json) has 100 complexes with distinct UniProt accessions. [Selection](../select_redock100.py) sampled 12 size and flexibility strata proportionally from 1,350 eligible targets. We excluded its PDB identifiers and UniProt accessions from DrusML1 training and froze the checkpoint before this run. Related ligands and homologous proteins may still occur across splits.

Both tools started from the same receptor and rebuilt ligand. RDKit regenerated the conformer from connectivity and stereochemistry using ETKDGv3 seed 2026 and UFF. We stripped waters and omitted lithium in both inputs because this Vina build rejects Li. The 24 Å cube is centered on the deposited pocket. The experiment measures redocking with a known site. The engines perform their own atom typing and receptor preparation. The Druse Vina search biases grid exploration toward the known pocket center and removes that restraint for explicit scoring. Open Babel warned about aromatic bond assignment in 98 receptors. All 351,761 retained receptor heavy atoms matched by element and coordinates after conversion. That check does not verify protonation or hydrogen-bond typing.

Each method returned one pose per complex and seed (17 and 29). A success requires symmetry-aware heavy-atom RMSD strictly below 2 Å in the receptor frame, without alignment. Paired 95% intervals resample 100 complexes with replacement 10,000 times, keeping both seeds together. The 200 trials represent 100 sampling units.

The timed comparison alternated execution order and ran one process at a time on an Apple M3 with 16 GB of memory. Each time includes launch, loading, search and output. Shared input preparation and Open Babel 3.2.1 conversion to PDBQT preceded timing. Standalone AutoDock Vina v1.2.7-27-g3c65c0b ran its Vina scoring function on eight CPU threads at exhaustiveness 8. The Release app used eight CPU cores and Metal. The reported speedup is the median of the 200 paired Vina-to-DrusML1 time ratios. It measures the entire command, including differences in search strategy. The other three runs provide accuracy controls only.

[Commands and search settings](README.md#end-to-end-redocking) · [Per-trial RMSDs, input hashes and timings](redock100.csv) · [Results by seed, intervals and binary fingerprints](redock100-results.json)

## Training and validation

The final model has 10,498 parameters (96 → 64 → 64 → 2). Training used PyTorch 2.10.0+cu128 on an RTX 3080, batch size 24 and seed 2127. Epoch 72 of 72 minimized the combined internal validation loss. The 803,805 training poses came from 8,424 complexes across 2,552 UniProt accessions. They include 379,171 poses from 7,974 of those complexes after Druse ligand preparation at pH 7.4. The candidate pool also excludes the original 30 cases, the 140 development cases and CASF-2016.

The following checks use seed 17 and compare rankings of the same candidate poses. Each row gives the number of complexes whose first pose met the strict 2 Å criterion. The last column counts complexes with at least one successful candidate anywhere in the set. The two validation cohorts overlap and cannot be added.

| Cohort | Complexes | Druse Vina site | DrusML1 pose | DrusML1 energy | Minimized reference energy | Any candidate |
|---|---:|---:|---:|---:|---:|---:|
| Internal validation, input form | 1,208 | 546 | 573 | 195 | 193 | 879 |
| Internal validation, Druse dominant form | 1,135 | 494 | 526 | 138 | 118 | 805 |
| Development, input form | 140 | 78 | 76 | 28 | 28 | 122 |

The estimated gain over analytical site ranking on the input form was +2.24 points (95% interval −1.65 to +5.87). On the dominant form it was +2.82 points (−0.53 to +5.87). These intervals resample proteins 4,000 times. On the same input validation cases the final model gained 6.37 points over the pilot trained on 128 proteins but only 0.66 points over the pilot trained on 1,864 proteins (−0.90 to +2.28).

### Limits of the energy estimate

The target in kcal/mol is the Coulomb and Lennard-Jones interaction after restrained receptor relaxation with a fixed ligand. It excludes restraint costs, solvation and entropy. These measurements do not establish experimental binding affinity. Even picking the lowest reference interaction energy gave only 193 successes on 1,208 validation complexes.

* On 60,471 input validation poses, mean absolute error was 28.84 kcal/mol versus 48.35 for the first-order approximation. Median absolute error was 3.41. For 34,421 poses requiring receptor motion the mean absolute error rose to 50.67. For anions it reached 88.87.
* Six very large positive labels among 918,407 training and validation poses reproduced on replay. In each, a Metal fallback to OpenMM returned a higher full potential than at the start and an RMS force above 10⁶ kJ/mol/nm. Five labels remain in training. The energy loss uses smooth L1, which bounds the slope of large residuals. The effect on the fitted model is unknown.
* The remaining failure, dominant form 4lmn at zero-based index 36, inflated mean absolute error on 54,131 dominant validation poses to **66,685.22 kcal/mol**. Excluding only this verified failure gives 34.35 over 54,130 poses. Restricting the estimate to 53,898 Metal-only references gives 34.30. Both are sensitivity analyses. The model, the raw metrics and all redocking trials retain the original data.

[Validation metrics, split audit, optimizer diagnostics and regression counts](validation-results.json)

## Regression checks

We regenerated all 100 inputs, checked their fingerprints against the saved trials and recomputed all 1,000 RMSDs from the exported coordinates. All matched. Metal scored all 400 DrusML1 trials in the requested mode. The same Apple Silicon Release build ran all Druse methods.

The Release app reproduced the archived Drusina panel on all 60 trials, with 26/32 development successes, 22/28 validation successes and a median RMSD of 1.094 Å. All 1,154 exported poses retained their coordinates, scores and ranks. Only the auxiliary `Site_Rank_Delta` varied on 293 poses, by at most 0.000002. Repeating six trials with the same executable reproduced this variation. The repeated trials matched exactly with deterministic Swift hashing.

Metal predictions matched PyTorch FP64 on 6,988 development poses to within 0.000148 kcal/mol and 0.0000073 in the unitless pose logit. This checks inference arithmetic. In a separate comparison against direct OpenMM minimization, 413 of 420 development reference energies agreed within 0.01 kcal/mol. The largest difference was 60.74 kcal/mol, with different final receptor geometries. The solvers can reach different minima.
