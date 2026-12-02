# Four-file sequencing verification with fixed and adaptive checks

This directory accompanies Supporting Information Section S16.4. Each matched block runs economic fixed order, CAV-Plan and direct native recomputation on the same input, with the same downstream consumer. The two audit arms require exact agreement with all four native trimmed files as well as the original lineage, request and QC checks. Two candidates per input exercise normal delivery and a controlled end-of-file omission. The scheduled workloads are constructed and timings are reported separately by condition.

| Candidate | Economic fixed (s) | Adaptive (s) | Direct native (s) | Adaptive minus fixed, mean and 95% paired interval (s) |
| --- | ---: | ---: | ---: | ---: |
| Eligible | 2.50 | 2.48 | 8.84 | −0.021 [−0.228, +0.247] |
| One pair omitted | 12.99 | 12.96 | 10.43 | −0.022 [−0.429, +0.432] |

Both policies reused the eligible candidate in all 18 matched blocks and delivered native output after each of the 18 omission blocks. All 108 whole-job deliveries passed independent output scoring. The fixed and adaptive policies saved 74.2% and 74.7% respectively on eligible jobs, giving equal weight to each BioSample's saving against its paired native time.

## Rebuild the measurements

From the unpacked research archive root, run

~~~sh
python -B seq-four-file-policies/analyze.py --out four-file-tables
~~~

The script checks the formal schedule, treatment positions, six BioSamples, references, per-job delivery scores, per-check evidence and separate acquisition and replay decisions. It writes the input times and contrasts to **by-input.tsv**, matched job times, routes and check sequences to **paired-blocks.tsv**, and the condition summaries and input-level percentile intervals to **summary.json**. The distributed results are in the **analysis** directory. The six pilot jobs are recorded separately under **results/pilot**.

**results/jobs.jsonl** holds one row for each of the 108 formal jobs. **results/candidates.json** binds both forms of each input to the actual four candidate digests. Native execution receipts, including fallback runs, are in **results/native-invocations.zip**, named by job index. Their SHA-256 values are embedded in the corresponding job rows. The per-delivery native score and consumer use the independent records in **prior-study/sequencing/native-references.json**. The trusted manifest for each input and its previously measured establishment cost are in **seq-completeness/results**. **cold-selection.json** gives the archived priority search result and calibrated prices. Its source is identified by project path and digest.

## Execute the jobs

Use the [sequencing setup](../seq-completeness/README.md) to obtain the versioned native tools and prepare the six eligible candidate bundles with their paired input prefixes. From the archive root, with an unused output directory, run

~~~sh
python -B seq-four-file-policies/run.py --inputs sequencing-inputs --tools seq-tools --out four-file-rerun
python -B seq-four-file-policies/analyze.py --results four-file-rerun --out four-file-rerun-tables
~~~

To run the excluded DRR018436 functional pilot, use the same execution command with **--pilot** and a separate output directory. Keep the original candidates read-only. The driver creates copies for the omission condition, new native output directories and all run records below the requested output path. The published trusted manifests bind the existing input prefixes, output roles, archived runner and tool distribution. Candidate staging and validating the instrumentation precede timing. Recreating the independent reference builds is described in the [reference experiment](../seq-completeness/README.md).

## Design and estimands

The six evaluation inputs are distinct from the two calibration BioSamples. Both policies use the archived cold model, a 0.5 eligibility prior, the same enabled checks, prices, economic stop and choice to recompute. Fixed order takes the feasible check highest in its frozen priority, and adaptive order selects the next feasible check in the original planner. The prior fixed-order search compared 5,040 priorities and took 44.6 ms after calibration. The mandatory four-role comparison runs at the release boundary for both methods. It uses the hashes acquired during the seven checks and then the trusted manifest plus hashes independently recomputed during replay. Four-file comparisons and online planning are included in the job clock. The trusted manifest is already available at the start of each job.

The omission removes the last full FASTQ record from each paired output of a copy. Both unpaired files and QC reports retain their original bytes. A failed release sends the request to the original two-thread FastQC/Trimmomatic recipe. The direct arm uses that producer from the start. All paths end when the same downstream consumer returns. After the clock stops, actual delivered file digests, native invocation and consumer values are checked against the archived native controls. Audit/replay byte counts cover the source and candidate files recorded by the common executor. Separate manifest lookups are included in wall time.

Three balanced blocks within each input and condition put every strategy in each execution position once. Seed 261127 determines the order. Jobs run serially in fresh application contexts with ordinary OS caching. The primary difference is **adaptive minus fixed whole-job seconds** on eligible inputs. First average the three repeats per input. Then weight the six input differences equally. The same pairing describes the omissions separately. Intervals use all 46,656 ordered size-six empirical resamples. Savings against native use the six within-input ratios and exclude initial reference setup. Each paired policy observation and each native run remains identifiable in the raw data.
