# Historical native-engine batches

The 20 November 2026 experiments ran the same 12 lowpass requests in Nextflow 25.10.2, Pegasus 5.1.3 and Galaxy 25.1.2. Each engine registered one candidate per input and condition before timing. Five policies ran under three conditions in three repeats, yielding 135 timed batches and 1,620 consumer receipts. Each policy–condition pair within an engine therefore has three batch times and 36 deliveries from the same 12 inputs.

## Reproduce the tables

From this folder, run the following command with Python 3.11 or later. The default analysis uses the Python standard library and the neighboring archive. Set the output folder to any writable directory.

~~~console
python historical_reanalysis.py analyze --out rebuilt
~~~

To recalculate the archived reference values directly from the original signal shards and window arrays, add the optional NumPy check.

~~~console
python historical_reanalysis.py analyze --check-arrays --out rebuilt
~~~

| File | Contents |
| --- | --- |
| [historical-inputs.zip](historical-inputs.zip) | Frozen input TARs, reference manifest, individual batch JSON files, registrations, the Galaxy replacement manifest and object identifiers, Nextflow traces, Pegasus plan counts, and the earlier summary used for comparison. |
| [historical-receipts.tsv](historical-receipts.tsv) | One row per measured delivery, identified by engine, condition, method, repeat and entity. Includes the path used, three delivered values, fixture eligibility and both scores. |
| [historical-batches.tsv](historical-batches.tsv) | One row per selected batch, including counts, wall time in seconds and the original JSON member path in the archive. |
| [historical-summary.tsv](historical-summary.tsv) | One row per engine, condition and method, including counts, mean and range of elapsed seconds, and the mean of three time ratios paired to direct recomputation by repeat. |
| [historical-main.tex](historical-main.tex) and [historical-supplement.tex](historical-supplement.tex) | Generated LaTeX table fragments. Both use the booktabs package. |

## Conditions and scores

Each source TAR contains the requested signal and convolution window. Six inputs contain 512 signal samples and six contain 2,048. Each size has two inputs at each of one, eight and 32 signal shards. The producer used a single-precision FFT implementation. The consumer retained the physical full-convolution prefix of the result and summarized it by length, root-mean-square magnitude and mean real part.

| Condition in the TSVs | Registered candidate |
| --- | --- |
| valid | Unmodified producer output and invocation. |
| binding | The recorded cutoff in the invocation increased by one. The signal files and output samples retained their original contents. |
| numerical | The value at output index zero increased by one. The invocation retained the requested parameters. |

The five method identifiers are native (direct recomputation), consume (unchecked consumption), audit (fixed audit), fixed (economic fixed order) and adaptive (CAV-Plan). The three audited policies use the same native recomputation route when they decline to release a candidate. A consumer can use a candidate directly, use a candidate after an acceptance certificate, or recompute.

A **summary match** requires the correct physical output length. For both RMS magnitude and mean real part, the absolute difference from the source reference must be at most 10⁻⁵ × max(1, |reference|). The reference uses direct convolution of the requested signal and window. The archived reference manifest also supplies the eligibility decision obtained by checking each candidate fixture against the request. A **correct delivery** requires a summary match and either native recomputation or an eligible fixture. The candidate condition comes from the outer batch. The worker recorded a default variant of valid in the nested receipts.

The delivery records retain three scalar summaries. Per-sample comparisons of the historical delivered arrays cannot be reconstructed from those summaries. The optional source check verifies all 12 *reference* triples. The time unit is the 12-request batch, from CLI launch in Nextflow, catalogue preparation in Pegasus, or first submission to the running Galaxy service, through retrieval of the receipts.

## Selection and verification

The archive preserves 135 original batch files and five replacements. A host standby crossed Galaxy's numerical-condition recomputation in repeat 2. The original experiment repeated all five policies in that block using the same registered objects. The analysis follows its recorded selection manifest and checks those object identifiers before scoring the replacements.

Every selected raw batch supplies 12 distinct receipts. The analysis checks Nextflow producer and consumer statuses against the traces, Pegasus eliminated-task and executed-worker counts against its plans and records, and Galaxy copied producers against the registered job IDs. After scoring, it compares every cell with the archived earlier summary. All counts, unrounded mean/minimum/maximum times and paired time ratios agree. Conditions and repeats retain their original labels in the TSVs.

The portable inputs for the analyses above are already in this archive. The original run directory was `runs/active/fgcs-native-prior-20261120`. The archive retains the original input labels for reproducibility.
