# Replay-price convolution experiment

Run these commands from the root of the extracted research ZIP. Table 1 reports the original complete-job measurements. A fresh execution generates its own times, job receipts and filtered arrays.

## Recalculate Table 1 from the original receipts

```text
python -B evidence/replay_price.py --table replay-price-main.tex
```

The default input is `evidence/replay-price-jobs.jsonl.gz`. The script first averages three repetitions within each input and strategy, then averages the four input-wise ratios in each profile and context.

## Generate inputs and execute all 720 jobs

The original numerical environment used 64-bit CPython 3.12.13 on Windows with NumPy 1.26.4 and SciPy 1.13.1. Use Python 3.12 in a virtual environment with these dependencies. The runner limits numerical libraries to one thread and schedules the jobs serially.

```text
python -m pip install -r convolution/requirements.txt
python -B convolution/targeted_controls.py --out fresh-convolution
python -B evidence/replay_price.py --records fresh-convolution/mechanism-jobs.jsonl.gz
```

Choose a new output directory. Allow about 2 GB of free disk space for the generated sources, candidates, native arrays and receipts. The `--out` path may be outside the extracted directory. Each run resolves its inputs, packages and policies relative to its own location. The original absolute paths retained in the two historical JSON files are provenance fields.

The runner generates the signals, noise and windows from all 36 frozen requests, partitions them into the specified files, and compares every input SHA-256 with the original manifest. It creates FFT/single candidates and direct/double references for all inputs. Before job timing, independent assertions check request binding, source identity, array structure, full-convolution residual and padding for each candidate.

The experiment reuses the 12 frozen costs and fixed priorities estimated on two development seeds per profile with three measurements per context and seed. Its 24 held-out inputs cover six profiles with four seeds each. Every held-out input is run in fresh and input-preloaded contexts with three repeats and five strategies. Both block order and within-block strategy order follow the original randomization. The job timer includes model construction and planning where applicable, actual execution of the selected checks and certificate replay, and the native or reuse path through consumption. Preloading, post-job checks and receipt export occur outside it. The OS page cache is left in its prevailing state.

On numerical stacks that evaluate the input formulas with different rounding, newly generated array bytes may have a different SHA-256. The default command stops on that mismatch. To run the jobs on the original arrays with another numerical stack, explicitly select the stored input files in a new directory.

```text
python -B convolution/targeted_controls.py --archived-inputs --out fresh-from-original-arrays
```

This option reads the 630 requested arrays from `frozen-source-arrays.zip`, where 597 distinct NPY files are stored under their SHA-256. It verifies every file and still executes both producers, independent assertions and all 720 jobs. The validation report records the selected input source.

## Inspect the results

- `prepared-cases.json` contains the local paths, parameters, source hashes and independent assertion results for all 36 generated candidates.
- `mechanism-jobs.jsonl` and its compressed copy contain one receipt per job. Each receipt records the case, context, strategy, complete-job time, audit observations, replay result, native output path when applicable and consumer value. Native paths are relative to the output directory.
- `validation.json` reports the number of matched historical job keys, routes and check sequences. Each reuse must complete certificate replay. Each native result must match the full direct/double reference array from input preparation. A successful reproduction of this freeze has 72 certified reuses and 648 native executions.

`mechanism-cases.json` and `mechanism-freeze.json` are byte copies of the original experiment files, including the 72 development calibration observations (six profiles × two contexts × two seeds × three repeats). `targeted_controls.py` adapts the mechanism-only path of the original `paper/scripts/targeted_controls.py` and its driver. The numerical adapter, planner, verifier and independent assertions are supplied under `experiment/code`.
