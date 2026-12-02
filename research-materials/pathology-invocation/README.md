# Delivering a historical tool invocation and its pathology mask

This study accompanies the article's historical invocation experiment and Supporting Information Section S16.6, Table S46. The source request is motivated by the use of runcrate reports to inspect actions, times, parameters, inputs and outputs in Section 4.1 and Listing 1 of [Leo et al.](https://doi.org/10.1371/journal.pone.0309210). The source executions are the [cwltool deposit](https://doi.org/10.5281/zenodo.7774351) and the [StreamFlow deposit](https://doi.org/10.5281/zenodo.7911906). These are executions of one published workflow on the same slide.

Each tissue or tumour output is referenced by its producing tool action and by the enclosing workflow action. A request specifies the tool report and complete mask. Both offered reports come from the original upstream reporter; both carry the same unmodified target mask file. The four target actions, two offer conditions, eight repeats and four methods give 64 matched blocks and 256 delivered pairs of files. Reuse, evidence-based rejection and initial economic regeneration are recorded separately. The measured service regenerates a historical report from a deposited action graph. A new inference would describe a new event.

## Rebuild the published table

From the root of the extracted research archive, use ordinary Python 3.

    python -B pathology-invocation/analyze.py --out reconstructed-pathology

The command checks pairing, treatment positions, full-mask identities, returned action identities, successful independent delivery scoring and policy reasons. It writes pairs.tsv (64 blocks), by-action.tsv (eight action/condition rows) and summary.json. The published copies are in analysis/. The complete source slide archives are unnecessary for this calculation.

## Repeat the actual delivery jobs

Use Python 3.12 in an isolated environment. The recorded packages are in requirements.lock. Provide the reference-study companion and the primary research archive when working from the journal supplements. Both contain reusable code needed by the runner.

    python -m pip install -r pathology-invocation/requirements.lock
    python -B pathology-invocation/prepare.py --out original-pathology
    python -B pathology-invocation/measure.py --archives original-pathology --out pathology-pilot --pilot
    python -B pathology-invocation/measure.py --archives original-pathology --out pathology-formal
    python -B pathology-invocation/analyze.py --records pathology-formal/records --out repeat-results

The downloader verifies the published MD5 for each complete ZIP. A local copy of the original cwltool ZIP can be supplied with --cwltool-archive. The benchmark uses the published action formatter in process, checks its result against the complete upstream report, authenticates the archive metadata and reads the full target masks. The native arm uses the targeted formatter after opening the authoritative crate. During registration the same job generates a record bound to the target and mask hash. The indexed arm checks the stored record and mask and delivers them directly. It is a separate comparator and its registration cost is reported.

The two policy arms load the original Model and Planner from experiment/code and the exhaustive priority selector from conv-economic-orders. They share eligibility priors, size-dependent input/output costs, independent replay, economic stopping and a common client. The five checks inspect action identity, actual times, actual input and output bindings and mask bytes. The service writes invocation.json and mask.zip. The consumer reads both in full. After timing, the runner independently reads each output and compares the parsed report to the original JSON-LD graph and the full mask to the archived object. Each run requires a fresh job directory. Timing will vary with the filesystem and host.

## Records

* protocol.md gives the design fixed before formal timing. records/requests.json gives the target and parent identifiers, source graph and mask digests and exact output sizes.
* records/runcrate-cwltool.txt and records/runcrate-streamflow.txt are the original CLI report outputs. Their structured fields agree with records/official-reports.json for all eight actions. The files fit.json, freeze.json, registration.json and environment.json in records/ give the calibration data, priorities, economic parameters, registration cost and software environment.
* records/jobs.jsonl gives all formal service clocks, observed checks, bound file hashes, replay verdicts, policy reason and consumer outputs. records/validation.jsonl gives the independent output scores. The distinct low-resolution calibration and pilot targets are excluded from the formal comparison.
* pilot/ preserves the 64 development jobs and their independent scores. The paired target conditions were scheduled experimentally. These releases provide no denominator for routine cache-offer rates.
