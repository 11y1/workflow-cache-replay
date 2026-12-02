# Research materials for Accounting for Evidence Replay in Scientific Workflow Cache Reuse

This archive contains the source inputs, frozen policies, analysis scripts and run records used in the article and its Supporting Information. Extract it in a fresh directory and run the commands below from the archive root. The two review PDFs and the editable LaTeX files are supplied separately.

The replay-price experiment is in Table 1 and Section S5. To reproduce the all-setting ratios to unconditional recomputation and the measured fraction of job time spent in replay, run `python -B evidence/replay_baselines.py`. The serial Nextflow delivery comparison is in Table 2 and Section S14. For the one- and four-slot local Nextflow comparison in Section S8, run `python -B concurrency/score.py --out slot-scores`. See [the concurrency study](concurrency/README.md) for its raw traces, delivered arrays and execution command. The retained-read sequencing comparison is in Sections S2 and S3 and Figure S7. Figure 2 uses the matched trusted-reference convolution jobs in Section S16.5 and a conditional mixture of the measured four-file sequencing jobs. Each input has a paired time ratio in the convolution and sequencing studies. A timed Nextflow observation is a complete twelve-input batch.

## Reference-assisted verification and paired delivery costs

- [Sequencing completeness](seq-completeness/README.md) gives the measured reference-building and per-delivery costs when all four native trimming outputs must match.
- [Convolution with a trusted numerical reference](conv-reference/README.md) compares complete jobs using direct replay, a stored reference, and native recomputation.
- [Matched policies and deployment costs](matched-policies/README.md) gives the analysis of economic fixed and adaptive checks, with batch and request outcomes reported separately.
- [Fixed and adaptive four-file sequencing verification](seq-four-file-policies/README.md) reports the paired complete-job comparison on eligible and shortened candidates, with direct native reruns in every block and independent scoring after delivery.
- [Matched economic orders with a trusted convolution reference](conv-economic-orders/README.md) provides the policy freeze, complete measured deliveries, array checks, figure source tables, and the script that draws Figure 2.
- [Historical pathology invocations and masks](pathology-invocation/README.md) gives the two published deposits, original tool and workflow action reports, paired report-and-mask deliveries, preregistration costs, and the data and code for Table S46.
- [Natural gaps in electricity load](opsd-gap/README.md) gives the original load sources, measured check paths, first-use registration, and complete times for Table 4 and Table S47.

These directories contain the run or analysis protocol, machine-readable measurements and reproduction instructions for Supporting Information Section S16.

## Rebuild Table 1 from recorded jobs

Run from the root of the extracted research ZIP. The original convolution environment used 64-bit Windows and Python 3.12.13. Install the pinned numerical dependencies once.

```sh
python -m pip install -r convolution/requirements.txt
python -B evidence/replay_price.py --table replay-price-main.tex
```

The script reads 720 archived job records and writes the six rows of Table 1 as LaTeX. For each input it averages three times per policy before dividing zero-price time by either direct recomputation time or the time of the same planner at the frozen price. Each cell gives the four inputs equal weight. To regenerate the S5 decision grid from frozen costs and recorded observations, run the following command. It produces model decisions at the specified multipliers.

```sh
python -B evidence/replay_price_sweep.py --table replay-price-sweep.tex
```

## Generate the inputs and rerun the convolution experiment

With the same dependencies, choose a new output directory and run the following commands.

```sh
python -B convolution/targeted_controls.py --out fresh-convolution
python -B evidence/replay_price.py --records fresh-convolution/mechanism-jobs.jsonl.gz --table fresh-convolution/replay-price-table.tex
```

The runner generates the 12 development and 24 evaluation inputs, verifies the candidates, loads the archived calibration for each layout and context, and times the five policies in the original randomized order. The run writes new measurements and checks routes and ordered observations against the archive. Machine and storage performance affect the new timing ratios. Generation checks each input against its original byte digest. On a numerical stack that produces different bytes, the optional `--archived-inputs` flag loads the shipped source arrays and verifies their digests. [Environment, inputs and validation](convolution/README.md)

## Recalculate the other comparisons

Run these commands from the root of the research materials. The Nextflow sensitivity calculation uses NumPy and SciPy. The published worker versions are in `experiment/requirements.txt`. These commands use archived receipts and inputs.

```text
python -B evidence/historical_reanalysis.py analyze --check-arrays --out evidence
python -B experiment/verify_records.py
python -B analysis/score_deliveries.py
python -B analysis/summarize_nextflow.py
python -B analysis/nextflow_native_price.py
python -B prior-study/sequencing/summarize_times.py
python -B analysis/check_prior_findings.py
```

The historical comparison contains 135 timed batches in Nextflow, Pegasus and Galaxy, with 12 consumer receipts per batch. The retained receipts record the length, root-mean-square magnitude and mean real value. The reported request-specific counts also use the registered intervention for each batch. [Historical data and methods](evidence/historical-README.md)

The new Nextflow experiment contains five paired repeats of each of three conditions and six strategies. Each twelve-request batch has one wall-clock measurement. The analysis reads the actual delivered arrays and invocation records. It verifies the input-file digests and calculates the direct linear convolution independently from the source samples. Scores include binding, layout, elementwise tolerance including padding, downstream statistics and the agreement between the receipt and the retained array. The `binding` condition changes the registered cutoff from 600 to 601. The `numerical` condition adds one to the first output sample. [Runner, environment and data layout](experiment/README.md)

## Results and supporting data

| Files | Interpretation |
| --- | --- |
| `evidence/historical-summary.tsv` and `historical-batches.tsv` | Forty-five historical strategy-condition-engine cells and their batch times. |
| `results/nextflow-deliveries.tsv` and `nextflow-batches.tsv` | Independent scores for each delivery and the elapsed time for each timed batch. |
| `results/nextflow-summary.tsv` | Sixty deliveries per method and condition, with the mean and range of the five batch times. |
| `results/nextflow-paired-batches.tsv` and `nextflow-contrasts.tsv` | Within-repeat method time minus comparator time in seconds. A negative value means the method returned the receipts sooner. |
| `results/nextflow-paired-requests.tsv` | All 180 fixed/adaptive pairs keyed by condition, repeat and input, with execution route, ordered checks and recorded read bytes. |
| `evidence/replay-price-jobs.jsonl.gz` | The 720 original complete convolution jobs underlying Table 1 and the two endpoint prices in S5. |
| `evidence/convolution-rerun-a.jsonl.gz` and `convolution-rerun-b.jsonl.gz` (both in `evidence/`) | Two standalone reruns with generated inputs and the frozen calibration, 720 jobs each. Pass either file to `evidence/replay_price.py --records` to reproduce the timing comparisons in S5.4. |
| `prior-study/sequencing/` | The native execution entry point, expected outputs, omitted-pair control and calculation of savings from the 288 jobs. [Sequencing reproduction instructions](prior-study/sequencing/README.md) |
| `prior-study/supplementary-data.zip` | The author-supplied archive of figure data and supporting records for the sequencing, fixed-budget, robustness and other earlier comparisons. Paths and figure numbers inside this archive follow the earlier submitted version. |
| `results/cloud-original-contract.tsv` | The 90 author-reported task times and billed costs for unperturbed cloud DAGs, transcribed from the original workbook. |

The single-precision cache candidates and the fallback producer use the same frozen input files. Score the retained records with `score_deliveries.py` to reproduce the reported delivery outcomes. To collect new wall times on another machine, use the separate output and runtime directories described in the experiment README. Registration and file archiving are outside the batch timer.
