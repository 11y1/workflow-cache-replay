# One and four local Nextflow execution slots

`records/design.json` gives the five randomized blocks, input identities, software environment and timing definition. In each block, all twelve eligible inputs were delivered at each slot count by unconditional recomputation (`native`), the economic fixed order (`fixed`) and CAV-Plan (`adaptive`). Each completed matrix batch has its original JSON index, the engine trace, twelve receipts, twelve invocations and twelve delivered arrays. For each slot count the archive also includes its generated workflow and executor configuration, first registration index, registered candidate archives and registration trace. Run names and work-directory paths in the captured engine traces identify the original Linux run. The relative paths in the batch index address the portable files.

From the root of the extracted Research Materials archive, score all deliveries from their source arrays and summarize the thirty timed batches with Python and NumPy using

```sh
python -B concurrency/score.py --out slot-scores
```

`batches.tsv` preserves the original seconds and the peak number of overlapping CONSUME intervals in each batch. `deliveries.tsv` gives each request check and route. The report prints arithmetic mean times per policy and slot count, paired four-slot/one-slot time ratios and comparisons between the two verification policies. Each ratio uses the two times within the same block. A unit of analysis for elapsed time is one complete batch.

To collect new measurements on Linux, use Nextflow 25.10.2 with its initialized offline framework, Java 17 and the worker dependencies in `experiment/requirements.txt`. The original host ran WSL2 with a memory filesystem for runtime work. Provide a new empty POSIX working directory that supports symlinks and a separate new output directory. Run the following with the Python environment used by the workers, supplying the locations of the Nextflow launcher and its initialized home.

```sh
python -B concurrency/run.py --runtime /path/to/empty/runtime --out /path/to/new/results --nextflow /path/to/nextflow --nxf-home /path/to/initialized/nxf
python -B concurrency/score.py --records /path/to/new/results --out /path/to/new/scores
```

The runner uses the original scientific workers and cache registration/timing implementation from `experiment/`. It changes both process slot limits and the executor queue size and adds start and completion timestamps to the official trace. Both settings use identical JVM and numerical thread limits. Registration and warm-ups precede the complete randomized matrix. Receipt retrieval is included in the timer. Array archiving and independent numerical scoring follow timing. This repository retains the recorded matrix and its scoring outputs under `scores/`.
