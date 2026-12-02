# Matched economic orders with a trusted convolution reference

Supporting Information Section S16.5 and Table S45 use 192 paired blocks, 24 evaluation inputs and 768 complete deliveries. Figure 2a uses the setting-level ratios below. Figure 2b applies a stated sequencing workload mix to the independently measured eligible, omitted-pair and reference-build times from Sections S16.1 and S16.4.

## Rebuild the estimates and Figure 2

Extract the Research Materials ZIP or restore the journal supplements into one directory. Run these commands from the root of the extracted materials with Python, NumPy and Matplotlib.

    python -B conv-economic-orders/analyze.py --out reproduced-orders
    python -B conv-economic-orders/figure.py --data reproduced-orders --out reproduced-orders/Figure2.pdf

The analysis writes paired-blocks.tsv (192 complete blocks), by-input.tsv (48 input/context means), by-setting.tsv (12 settings), summary.json (including paired bootstrap intervals), sequencing-input-effects.tsv (six measured inputs per method) and sequencing-mix.tsv (two assumed setup scenarios per method). In by-setting.tsv, fixed_to_native is the mean of four within-input ratios. Dividing the setting's fixed_ms by native_ms gives a different weighted estimate. In sequencing-mix.tsv, deliveries_per_build equal to zero denotes an already available reference with zero new setup charge. The figure shows the fixed sequencing policy, with both policies' crossings reported in the supplement. The two measured sequencing conditions are eligible and one omitted pair.

## Repeat the timing experiment

Restore the original convolution source-array archive first. For journal downloads, extract both convolution input companion ZIPs and run unpack_materials.py as instructed in START-HERE.txt. The recorded service environment was Windows, CPython 3.12.13, NumPy 1.26.4, SciPy 1.13.1 and threadpoolctl 3.8.0. Use the same numerical environment to reproduce the original candidate/reference bytes. Run from the root of the research archive, one command at a time. Each output directory must be new.

    python -B conv-economic-orders/paired_run.py --pilot --out development-pilot
    python -B conv-economic-orders/paired_run.py --out matched-timing-run
    python -B conv-economic-orders/analyze.py --records matched-timing-run/records --out new-estimates

The runner uses convolution/mechanism-cases.json, the archived source arrays, the existing experimental adapters and conv-reference/records/cost-freeze.json. protocol.md fixes the contrasts, pairing, timing boundaries and exclusions before the run. economic_order.py carries the original select_economic_order function with its imports adjusted to the archived cost model. The run makes its own verified references and eligible FFT/single candidates. Service times depend on the host and filesystem. Reference delivery authenticates current sources and the stored builder output, writes the native-format artifact and its own delivery receipt, then invokes the same consumer. This fourth arm applies to a caller that accepts the trusted builder as producer. It is a separate comparator throughout.

## Archived evidence

* records/order-freeze.json records all twelve priorities, objective values, selection time, twelve development IDs and the digests of the input manifest and shared calibrated costs. records/environment.json identifies the numerical environment and builder.
* records/builds.jsonl.gz records the 24 independently launched reference builds. records/jobs.jsonl.gz records every timed arm, position, real route, acquisition, replay and native fallback. records/validation.jsonl.gz contains an output hash, residual, padding residual and consumer check per delivery. Timed native and reference-delivery outputs are complex128 and unpadded. Certified FFT/single outputs retain their allowed padding and precision.
* pilot/ contains the separate two-development-input run (64 jobs). development-controls.json records four additional out-of-timing controls with a corrupted value or an invalid reference pin. Each observation is paired with its full-array score.
* analysis/ holds the tables and statistical estimates regenerated from the recorded jobs. Software for the published figure was Matplotlib 3.10.6. Its preparation also used the scientific-visualization skill described by Kassis et al. in [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).
