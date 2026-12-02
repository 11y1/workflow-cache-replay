# Matched Nextflow delivery experiment

The six policies run on the same 12 lowpass requests. Each request includes a signal (512 or 2,048 samples in 1, 8 or 32 files), a 256-sample window, SHA-256 input digests and a frozen cost policy. Two distinct seeds populate each size and file-count combination. The 12 input archives are byte copies of the frozen requests. The component adaptation and its third-party notice are in `code/external/lowpass`.

`code/main.nf` and `run_matrix.py` adapt the producer, consumer and receipt-retrieval boundary of the original `native_engine_matrix.py` Nextflow class. The registration worker follows `native_cache_worker.py`. The native subprocess comes from `mainstream_worker.py`, and `engine_economic_worker.py` supplies the original audit and economic decisions. The experiment adds the direct assertion branch and preserves the task-local delivery files. The required `sciready_cf` model, planner, cost, lowpass and replay modules are included in `code/src`.

## Study design

For each request Nextflow registers three producer outputs before the timed runs. The valid output uses the single-precision FFT adaptation. The binding intervention changes the recorded cutoff by one and preserves the array bytes. The numerical intervention adds one to the first complex value and preserves the invocation. Nextflow caches the producer with deep hashing and executes each consumer afresh. Native recomputation takes the direct source-input branch. All other arms resume the same per-condition producer session.

| Mode | How the consumer selects its delivery |
| --- | --- |
| `native` | Run the native producer on the request, then consume its output. |
| `consume` | Consume the object obtained through native cache resolution. |
| `assertion` | Run the existing independent Python predicates from the nf-test fixture against the staged files. Accept a complete passing result. On a known violation, stop checking. On rejection or deferral, run the common native command. |
| `audit` | Use the reference full-audit policy. A replayed acceptance releases the candidate. A rejection with successful replay or a deferral selects native recomputation. |
| `fixed` | Use the frozen fixed-order economic policy. A replayed acceptance releases the candidate. A rejection with successful replay, a deferral or the economic rerun decision selects native recomputation. |
| `adaptive` | Use the frozen adaptive economic policy with the same replay, release and recomputation rules as the fixed-order arm. |

The assertion worker checks request binding, source identity, output structure and numerical tolerance in that order. The original `inspect(row)` still evaluates all clauses. The timed assertion path calls `inspect(row, stop_on_violation=True)` directly. Its only inputs to the predicates are the staged source files, candidate files and request. The nf-test test-launcher JVM is outside this comparison. The request is read from the original input archive. Fixture conditions are supplied only to the registering producer. The consumer receives a source archive, a resolved candidate when applicable, its policy name and a receipt path.

For the audit, fixed-order and adaptive policies, a failed certificate replay raises an error and terminates the attempt. The ordinary native fallback follows a rejection with successful replay, a deferral or an economic decision to recompute.

Within each condition and repeat, each of the six CLI invocations starts its own Nextflow JVM and runs 12 fresh consumer tasks in series. Those 12 deliveries share one batch timer. The 15 blocks and their within-block orders are randomized from seed 20261125. Five independently timed batches per arm and condition yield 90 timing units and 1,080 deliveries. Registration and the one-input pilot have separate records. All calls use one local process slot, 100 ms executor polling and one thread per numerical library. The local WSL runner stages code, inputs, the initialized framework and workfiles on a 1 GiB project-mounted memory filesystem. It sets the Nextflow JVM to two active processors and tier-one compilation. Time includes engine startup, cache resolution when applicable, scheduling, the worker, native fallback, downstream consumption and retrieval of every JSON receipt from the trace work directories. The only declared consumer output is its receipt. The harness then copies the actual delivered array and invocation from that task's retained work directory, after the clock stops.

The Windows host was also used for manuscript editing and brief typesetting jobs during the study. Nextflow executed one local task at a time.

## Inspect the recorded deliveries

Each formal batch in `runs/formal/batches` contains the variant, repeat (0–4), mode, wall time in seconds, cache hits, process counts, timestamps and trace path. Each of its 12 delivery entries maps the input key and entity to a route, a receipt, a NumPy array and its invocation. The three artifact paths resolve relative to `runs/formal`. The native route refers to the files from the fresh producer subprocess. The consume, assertion and reuse routes refer to files from the resolved registered object. The raw receipt contains the downstream length, RMS and mean real part, along with applicable policy decisions, certificate and native subprocess details. A machine-specific work directory in a raw trace or receipt records where the operation originally ran. Use the relative delivery paths to inspect the persistent copies.

The original per-call Nextflow trace, standard streams, log and command are under `runs/formal/calls`. `runs/formal/registrations` records the three separate initialization calls, session identifiers and paths to the registered candidate tar files. `runs/formal/design.json` freezes the schedule, source identities, software versions, and timer boundary. `runs/pilot/assertion_checks.json` provides the short-circuit, missing-evidence and one-input intervention checks. Scientific scoring is performed separately on the archived arrays and invocations.

The elapsed-time source is Python's monotonic `time.perf_counter()`. UTC timestamps identify the original activity. The largest absolute difference between the monotonic duration and the UTC interval was 6.137 s in valid repeat 3, native. One UTC start stamp preceded the prior end stamp by 1.420 s in valid repeat 0. The ordered official Nextflow history confirms all 90 calls followed the declared serial schedule. `verify_records.py` also traces all 900 producer cache hits to their original task hashes and work directories, checks permitted delivery routes and compares every released cached object with the registered bytes.

`runs/formal/registration_cache` contains post-run field listings from the official `nextflow log` command. Each query selects an original registration by its native run name and extracts the task hash, name, status, exit code and work directory. The index connects these listings to the three session UUIDs. Use `export_cache.py` while the replay runtime is still available to reproduce the listings.

One additional audit invocation in numerical repeat 0 exited with 11 completed consumers and one aborted consumer. The kernel recorded the remaining worker blocked in the WSL 9P filesystem while retrieving metadata for `/mnt/d`. The experiment terminated this invocation and restarted the complete six-arm block against its original registered objects. The incomplete trace, logs, 11 partial deliveries, unfinished task files and diagnostic record are in `runs/formal/incidents/numerical_0_audit_p9`. The 90 formal indexes refer to completed twelve-consumer invocations.

The valid-condition native batch in repeat 3 took 107.355 s. Its trace records 12 completed consumers, each with exit status zero in the engine log. The analysis includes this batch. Its original time is available in `runs/formal/batches/valid_3_native.json`.

From the research archive root, run `python -B analysis/score_deliveries.py` and then `python -B analysis/summarize_nextflow.py` to reproduce the scored deliveries, request pairs and paired batch comparisons. For another run, pass `--run path/to/formal --output path/to/results` to the scorer and `--results path/to/results` to the summary script. Use `--inputs` to select its frozen input archives if they differ.

`results/nextflow-paired-requests.tsv` pairs the economic fixed and adaptive receipts by variant, repeat and input key. Each row preserves both routes, verdicts and action sequences. The audit bytes sum the reads recorded for each observation. Replay bytes come from the independent certificate verifier. Their sum is checked against the receipt's `bytes_read` counter. The delivery, batch and summary tables count each successful rejection replay followed by native execution in `replayed_rejection`. The paired batch table reports the signed elapsed-time difference (method minus comparator) and its mean over the other four complete repeats in `mean_delta_other_repeats_s`. For the eligible native sensitivity comparison, select `valid`, `adaptive`, `native` and repeat 3 from this table.

## Replay on Linux

Use Python 3.12 with the two packages in `requirements.txt`, Java 17 and the official Nextflow 25.10.2 launcher. Provide a writable Nextflow home containing `framework/25.10.2/nextflow-25.10.2-one.jar`. The harness uses the initialized framework offline. Run from this directory and give each new experiment a fresh output root. Use a POSIX runtime filesystem that supports working symlinks.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B run_matrix.py \
  --nextflow /absolute/path/to/nextflow \
  --nxf-home /absolute/path/to/initialized/nxf \
  --runtime "$PWD/.runtime/replay" \
  --output-root "$PWD/runs/replay"
python -B check_pilot.py --output-root "$PWD/runs/replay"
python -B verify_records.py --formal "$PWD/runs/replay/formal"
python -B export_cache.py --formal "$PWD/runs/replay/formal" \
  --runtime "$PWD/.runtime/replay" --nextflow /absolute/path/to/nextflow \
  --nxf-home /absolute/path/to/initialized/nxf
```

From this directory, the following PowerShell command replays the study on the original WSL distribution.

```powershell
wsl -d FGCS-Study-20261120 -- bash ./run_local_wsl.sh --output-root ./runs/replay
```

The WSL wrapper uses the previously installed pinned worker and launcher, creates a memory filesystem inside the experiment directory and copies only the cached framework JAR. To recover an interrupted run, use the same command, runtime and output root. The harness verifies complete randomized blocks from their inventories and receipts. It preserves partial block indexes in `excluded_partial_blocks` and executes all arms in that block again. If a volatile runtime disappears, it registers new producer sessions before the remaining blocks. The batch integrity check is independent of the scientific outcome.
