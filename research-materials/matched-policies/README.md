# Matched policy, execution-slot and publication records

The three Nextflow arms delivered the same twelve convolution requests in each of three controlled conditions. Economic fixed order and CAV-Plan share the prerequisites, prices, permitted early stops and independent certificate-replay rule. Direct recomputation uses the same native command as an audit fallback. The analysis uses previously studied inputs. The original experiment fixed the decision rules and input schedule. The present stratification and amortization calculations are retrospective. [Analysis protocol](protocol.md)

## Rebuild

Run these commands from the extracted Research Materials root with Python 3.11 or later and NumPy (the archived environment used 2.2.6). They read the original receipts, input tar files, stored output arrays, score tables and stage records. Choose a writable output directory.

```sh
python -B matched-policies/analyze.py --out rebuilt-matched
python -B matched-policies/context.py --out rebuilt-matched
```

To regenerate the public record summary, download the two ZIPs named on the version-specific deposit pages and supply their local paths. An exact file checksum and the workflow connections identify the source of each field. [Sapporo deposit](https://doi.org/10.5281/zenodo.10134581) · [Galaxy deposit](https://doi.org/10.5281/zenodo.7785861)

```sh
python -B matched-policies/public_records.py --sapporo sapporo-example.crate.zip --galaxy Galaxy-Invocation-of-collectionworkflow.crate.zip --out rebuilt-matched/public-records.json
```

All scripts accept `--root PATH` for an extracted archive elsewhere.

## Three complete delivery policies

The independent scorer opens the frozen source, delivered array and invocation. For each registered candidate the consume-only arm supplies its original array and invocation for scoring, even when an audit arm delivered a fresh native result. The scorer preserved binding and numerical agreement on all eligible objects. The parameter intervention retained array agreement and failed binding. The numerical intervention retained binding and failed array agreement. Five repetitions gave each of twelve signals the same route and observation sequence in each condition. All 540 delivered arrays in the three policy arms met their requests. Twelve inputs provide the unit for contrasting paths in each condition. The fifteen timing units paired across policies are five twelve-input blocks per condition. A complete batch clock includes Nextflow launch, scheduling and receipt retrieval.

| Candidate | Reused by fixed and adaptive per batch | Checks, fixed / adaptive | Bytes, fixed and adaptive each | Mean batch seconds, direct / fixed / adaptive |
| --- | ---: | ---: | ---: | ---: |
| Eligible | 12 | 84 / 84 | 870,580 | 40.89 / 21.35 / 25.28 |
| Parameter mismatch | 0 | 24 / 24 | 36,212 | 34.58 / 33.61 / 34.21 |
| Numerical mismatch | 0 | 72 / 76 | 870,580 | 26.01 / 32.21 / 36.45 |

Bytes count file reads by audit and replay. Direct recomputation executes zero candidate checks and reads zero candidate-evidence bytes. Its source reads, native writes and downstream consumption remain part of elapsed time. The separate audit and replay byte totals appear in the condition table. [Conditions](data/conditions.tsv) · [All fifteen timing blocks](data/blocks.tsv) · [Paired differences and sensitivity](data/contrasts.tsv)

On the four single-file eligible inputs, the last two checks exchanged places and both policies ran seven. On their numerical mismatches, fixed stopped after the sixth observation, numerical agreement. Adaptive had also checked input identity. That action reuses the source bytes loaded by its prerequisite, and the replay verifier reproduces the same sequence in a fresh context. Across these four inputs the extra identity check averaged 25.72 ms for acquisition and 25.80 ms for replay. The sums of the two timings ranged from 44.10 to 62.24 ms across the four input means, after averaging each input's five repetitions. The numerical check can also use the already parsed arrays, so these are gross times for the recorded identity operation. The files read were identical. On the eight multi-file inputs with numerical mismatches, either policy stopped after six observations. All twelve parameter mismatches stopped after reading and checking the invocation. The complete batch comparison includes scheduling and the other workers, so it cannot attribute its 4.24 s numerical-condition mean difference to that extra check. [Paths by input](data/input-paths.tsv) · [Differences by file count](data/order-work.tsv) · [Technical repetitions and per-action byte increments](data/requests.tsv)

One completed eligible direct batch took 107.35 s. The mean saving relative to direct execution over all five eligible blocks was 19.54 s for fixed and 15.61 s for adaptive. Omitting that complete block gives 5.20 and 2.39 s. For numerical mismatches the fixed and adaptive policies averaged 6.21 and 10.44 s longer than direct execution. [Timing blocks](data/blocks.tsv)

## Setup costs

Two evaluation signals share each of six frozen layout configurations. The six development inputs are distinct from them. Each development input had three serial measurements of evidence acquisition, certificate replay, consumption and the native command. Their non-overlapping component timers sum to 80.239 s across the shared calibration, including 76.786 s in native execution. Setup and bookkeeping outside these timers were unmeasured. Both audited policies used this calibration. Separate formal registrations of twelve candidates took 19.976, 28.892 and 22.060 s for the eligible, parameter and numerical conditions respectively. Each registration ran twelve producers and twelve consumers before the delivery batches. Its timer started before CLI launch and stopped after receipt retrieval. The harness archived copies of the registered objects after timing. The direct policy had no candidate registration or price fitting. [Calibration repetitions](data/calibration-measurements.tsv) · [Charges by policy and condition](data/conditions.tsv)

The historical fixed-order selector evaluated 5,040 priorities per layout, chose the same priority on all six, and spent 1.351 s overall. CAV-Plan selected branches online, with planning time inside the batch clock. Charging the measured selection time once to a deployment that already has those six cost profiles and registered objects gives a descriptive fixed-versus-adaptive crossing of 1, 3 and 1 complete twelve-input batches under the respective mean savings. Each batch in this calculation repeats the entire layout mix at one condition. Across the five leave-one-block-out averages, all eligible and numerical estimates gave one batch. For the parameter condition the estimates extended from one batch to no finite crossing. Taking each individual block as the future timing estimate gave at least one nonpositive saving in every condition. This sensitivity describes the observed host and workloads. [Layout selection times](data/layout-setup.tsv) · [Timing and crossings](data/contrasts.tsv)

`fit-calibration.json.gz` is a lossless compressed copy of the original engine fit record, `runs/active/fgcs-fair-stopping-20261113/engines/freeze.json`. The analysis compares each recorded policy, including its selection receipt, with the copy embedded in each evaluation request archive. Calibration and selection were measured during the earlier fitting run. The break-even calculation combines the recorded fixed-only selection charge with the later matched batch measurements.

## Additional timing boundaries

The one- and four-slot study used five complete randomized blocks of six arms on one WSL2 local executor and twelve eligible signals. `context.py` checks all 30 original batch timers and the consumer intervals in all traces against the supplied independent scores. It reports observed signed differences and their descriptive 95% percentile intervals by enumerating all 3,125 ordered resamples of the five paired blocks. [Local slot pairs](data/slot-pairs.tsv) · [Slot summary](data/slot-summary.tsv)

Pegasus 5.1.3 used its Shell backend on a local shared filesystem. The artifact-publication study staged and registered outputs for twelve eligible requests, with three technical repetitions per policy. The `resume` strategy is native cache reuse with downstream consumption. Native and resume have distinct verification behavior. The table identifies the cost of publishing cached arrays alongside receipts in that deployment. `pegasus-batch-stages.json` preserves the twelve original batch records from `runs/active/fgcs-fair-stopping-20261113/stages/pegasus-stages.json`. The script reconciles each job category with the kickstart records and pairs every exported mean with the deposited stage table. [Pegasus publication times](data/pegasus-publication.tsv)

The separate core audit experiment used common early stopping under the same allowance and independent verifier. On 118 selected rejection cases from 64 entities, adaptive saved one observation and 598 bytes, including replay. Twelve same-path controls from twelve entities cover the four budget/context combinations. Original intervals resample entities within each source and retain request variants and repetitions together. Those audit clocks cover compilation through replay and cleanup. Source production and downstream delivery fall outside them. [Core path comparisons](data/core-audits.tsv)

Public Sapporo and Galaxy request fields, job counts and controlled sequencing results appear alongside their deposit identifiers. The example Sapporo run contains one paired-end request and the archived workflow. The controlled sequencing experiment used separate BioSamples and a local implementation of the same versioned CWL recipe. [Public and local records](data/public-records.json)
