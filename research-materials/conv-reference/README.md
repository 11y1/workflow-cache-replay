# Trusted-reference convolution replay

This experiment compares independent direct-convolution replay, replay against a stored direct reference, and direct recomputation on the six frozen lowpass layouts. Each layout has two development seeds and four separate evaluation seeds. The timed candidates are all admissible single-precision FFT outputs. Each evaluation input runs in two application contexts with three technical repetitions.

## Reproduce

Use the original research package with the sibling `convolution/` and `experiment/code/` directories. Python 3.12 with the versions in `convolution/requirements.txt` reproduces the numerical environment. From the extracted package root, use a new writable output directory for each execution.

```text
python -m pip install -r convolution/requirements.txt
python -B conv-reference/run.py --package-root . --out fresh-reference
python -B conv-reference/summarize.py --records fresh-reference/records --out fresh-reference/summary
```

The stored measurements can be summarized without rerunning the experiment.

```text
python -B conv-reference/summarize.py --records conv-reference/records --out recalculated-reference
```

The optional `--smoke` switch on the first command exercises only two small development seeds. The full-matrix summarizer expects the formal 792-job run. The runner authenticates the archived input bytes and regenerates the FFT candidates. Its working directory holds the materialized sources, references and native outputs. These can be regenerated from the package.

## What is held constant

The original packaged acquisition executes the FFT-based numerical check and binds evidence to the bytes it actually used. Both verifiers then replay the same observations in a separate fresh context, checking outcomes, file digests and supporting details through the same finite model. They preserve the existing invocation method and precision checks, exact parameter and input map, actual source digests and lengths, finite one-dimensional array requirements, method-dependent output length and zero padding. Accepted arrays are consumed by the packaged function that returns full-convolution length, RMS magnitude and mean real value.

Both numerical predicates inspect every valid position and every FFT padding position. Let the largest residual be the maximum of the complex absolute difference from the direct reference over the full convolution and the magnitude over the padded tail. Its limit is the precision-specific tolerance times the larger of one and the peak direct-reference magnitude. The original double and single tolerances are 1e-10 and 1e-5. The alternative changes how the independent verifier obtains that reference. The acquisition still runs its own FFT calculation.

## Building and trusting a reference

For each request, the driver launches a separate Python process with only a frozen request, its public source directory and a new registry. It invokes this process before creating the candidate. The worker reads and hashes the original ordered signal shards and window, confirms their type and lengths, computes a full float64 direct convolution using NumPy, saves the NPY array, rereads it to obtain its hash, writes a receipt and publishes its digest to a separately trusted local pin directory. The binding covers the entire request, ordered filenames, original source digests, parameters, tolerances, output name, algorithm, NumPy/Python versions, compiled NumPy core digest and builder source digest.

The reader independently derives the lookup key from the live request and rechecks the actual source digests. For each numerical replay it reads the trusted pin, receipt and array, verifies both hashes, matches the request and implementation, and checks the parsed reference's length, dtype and finite values. No reference bytes or candidate bytes are preloaded. In deployment, a trusted builder and an integrity-protected pin registry must be supplied independently of the candidate and array store. This single-account experiment simulates that administrative separation using separate directories. Independent here describes separation from the candidate. The reference uses the same direct numerical primitive as the original independent verifier.

The reported per-input build time spans child launch to exit, including interpreter/library startup, request and source I/O, the kernel, NPY write and reread, receipt and pin publication. It assumes the requested source files already exist locally. Normal filesystem close completes the write. The procedure does not include remote transfer, signed identity provisioning or a durable-storage flush.

## Selection and measurement

The complete service timer starts after creating the acquisition context and any declared preloading, and ends after the consumer returns. The fresh context has no source bytes. The preloaded context starts with only raw immutable source bytes. Parsing, hashing, output reads, reference lookup and independent replay are charged when used. OS page cache is left in its prevailing state. These are application-cache conditions. Service uses one long-lived Python process, one numerical thread and serial jobs.

The five common arms are fixed-order replay with each verifier, economic CAV-Plan with each verifier, and direct recomputation. Both fixed arms run the same public check order with prerequisite and verdict stopping. Every acceptable candidate must complete its independent certificate. The native arm computes direct/double, writes its NPY array and invocation, reopens the array and consumes it. In the preloaded context it can decode the resident input bytes. A sixth preloaded arm uses the original packaged producer that reopens all source paths. With 72 fresh and 72 preloaded input–repeat blocks, this gives 792 observed complete jobs. Block order and arm order use seed 20261126. Formatting receipts and auditing accuracy occur outside online service time.

Both economic policies use the original adaptive planner and its prior valid probability of 0.5. Development measurements establish per-action acquisition costs with shared reads, consumed reuse cost, native cost, and a base plus action-specific replay prices. Each estimate is the median of six fit observations per layout/context (two fit seeds, three repetitions). The two calibrated policies share all prices except their verifier's replay prices. At each state the planner compares immediate recomputation against expected further acquisition and certified delivery, using its original zero forecast for future planning overhead. Actual model construction and planning time are charged in service. The fit-cost file is written before any evaluation reference is built or evaluation job is timed.

All forced arms, planned arms and the native arms run on the same input/context/repetition. Every delivered statistic is checked after the timed matrix. Every native full output array must equal the independent direct reference. Additional controls check normal and within-tolerance candidates, wrong values, wrong padding, wrong invocation parameters and changed sources on the first evaluation seed of each layout. Missing, corrupted, incorrectly pinned, request-swapped and obsolete-implementation references on the first layout must deny reuse and fall back to verified native output.

## Files and estimands

* `records/jobs.jsonl.gz` holds all 792 per-job times, methods, routes, observations, independent replay and consumer measurements. `records/fit.jsonl.gz` and `records/cost-freeze.json` contain the 72 development blocks and resulting policies.
* `records/builds.jsonl.gz` contains one external process and internal worker timing per reference. `records/controls.json`, `records/validation.json` and `records/environment.json` contain the checks and numerical environment.
* `summary/paired-inputs.csv` gives all 48 matched input/context results. Each service time is the mean of three actual repetitions in seconds. `summary/profile-contexts.csv` gives layout-specific means and ratios across the four independent inputs. `summary/totals.json` gives the balanced overall input ratios, workload sums and component statistics.
* Ratios are computed within input/context before averaging, with a supplementary ratio of summed wall times. Cell intervals use 10,000 bootstrap draws across the four inputs. The overall interval resamples the four seeds within each of six fixed layouts and keeps both contexts of each sampled seed together. These are technical cost comparisons on this matrix.
* For each input/context, the break-even count is the first integer number of deliveries for which the accumulated recurring saving covers the measured per-input build cost. A blank count denotes a nonpositive recurring saving. The planned-route column also leaves unused references blank. A reference can serve the same input in both contexts. The worker-only sensitivity uses the separately measured inner build time with Python and numerical libraries already running. The primary estimate charges the full separate process.

## Measured results

The stored-reference planner selected reuse in 60 of 144 jobs, across five of the twelve layout/context combinations. It reused every 131,072-sample candidate and the 32,768-sample, single-file candidate in the preloaded context. Direct-replay pricing led to immediate native execution on all 144 jobs. The online policy with stored references averaged 0.976 times native time across the 24 paired inputs with both contexts retained (stratified input bootstrap interval 0.899–1.059). It was faster in 22 of 48 input/context pairs. Within the four 131,072-sample combinations its input-average ratios were 0.15 and 0.17 for one file, and 0.51 and 0.66 for 32 files, fresh and preloaded respectively. The 32,768-sample preloaded, single-file condition averaged 1.07, with two of four inputs faster.

Across the fixed forced-replay arms, mean complete service time was 136.95 ms using the file and 266.80 ms using direct numerical replay. The mean paired file/direct ratio was 0.727 (0.669–0.785), with 33 of 48 input/context pairs faster. Mean native time was 142.98 ms. Each complete forced file certificate averaged 67.44 ms, including 3.214 ms to read the reference, receipt and pin, 0.814 ms to validate the reference store data, and 0.610 ms to compare values and padding. Other certificate actions, including existing source and witness checks, make up the rest. Consumption after certification averaged 1.032 ms. Each reference took a mean 638.88 ms from process launch to exit (range 340.73–1,484.14 ms). The worker body averaged 292.83 ms and the numerical kernel 132.25 ms.

| Over all 144 repetitions | Measured service time | Plus one build of all 24 references |
| --- | ---: | ---: |
| Direct native | 20.589 s | — |
| Always replay against the file | 19.721 s | 35.054 s |
| Economic planner with the file | 9.936 s | 25.269 s |
| Economic planner with direct replay | 21.085 s | — |

The service-time sum gives more weight to longer jobs. For the file planner this yields a summed ratio of 0.483 versus native. The input-balanced mean of ratios above gives every input/context equal weight. The complete matrix builds cost 15.333 s and the 24 reference arrays occupied 11,946,816 bytes. Independent development cost 9.715 s for its twelve reference builds plus 31.849 s for 72 calibration blocks and fitting.

The file planner actually used references in 20 of 48 input/context pairs. Eighteen saved time versus native; charging the full individual build to each condition gives 3–277 repeated deliveries to break even (median 4). Two of the 20 had no positive recurring saving. Forced file replay had finite break-even against native in 22 of 48 conditions (3–380 deliveries) and against forced direct replay in 33 of 48 (2–159).

For a complete pass comprising one fresh and one preloaded request for each of 24 inputs, the measured means imply 3.312 s per pass for the file planner and 6.863 s for native. Charging all 24 references once gives the first projected break-even at pass 5; the three measured repetitions still cost 25.269 s with building against 20.589 s for native. If references are provisioned only for the twelve distinct inputs that actually reached numerical replay, their measured builds total 8.626 s and the corresponding projection is pass 3. This selective accounting conditions on the realized routes. Always replaying against the file takes 6.574 s per pass, with projected break-even at pass 54 against native and pass 3 against forced direct replay. These projections repeat the same mix and the observed service times. Only three technical repetitions were timed.
