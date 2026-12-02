# Reproduce the sequencing comparison

Run the commands below from the root of the extracted research archive. The timing calculation reads the archived jobs. The native runner retrieves the public reads, executes the three original Java commands locally and compares the resulting artifacts with the study's records.

## Recalculate the time savings

```text
python -m pip install numpy==2.2.6
python -B prior-study/sequencing/summarize_times.py
```

The script reads `paper/supplementary-data/sapporo-jobs.tsv` inside `prior-study/supplementary-data.zip`. To supply an extracted copy, pass `--jobs path/to/sapporo-jobs.tsv`. The 288 completed jobs cover six evaluation BioSamples, two candidate conditions, two application contexts, four methods and three repeats. For each eligible candidate and context, the script averages the three times within each BioSample and method. It then calculates the percentage saved against that BioSample's mean native time. The table reports the equal-weight mean across the six BioSamples and the percentile interval from 10,000 paired input resamples with seed 20261030.

| Application context | CAV-Plan saving (95% interval) | Cost-aware fixed-order saving (95% interval) |
| --- | --- | --- |
| Fresh | 66.1% (55.0–77.3%) | 67.1% (56.0–78.3%) |
| Inputs preloaded | 67.8% (55.7–79.3%) | 67.0% (55.7–78.1%) |

## Run the native recipe on public reads

The recorded environment used 64-bit Windows, CPython 3.13.9, Java 17.0.7, Trimmomatic 0.38 and FastQC 0.11.9. Put Java on `PATH` and check its version with `java -version`. The native runner uses Python's standard library. The original prefix digests were obtained with gzip level 9, zero modification time and zlib 1.3.1. The native recipe invokes FastQC on mate 1, paired-end Trimmomatic, then FastQC on mate 2. The source and receipt identify the commands and their two-thread settings.

Download the two versioned binary distributions into a tool directory and unpack them alongside each other. PowerShell commands are shown below. The archives can also be unpacked with any ZIP utility. [FastQC 0.11.9 binary](https://www.bioinformatics.babraham.ac.uk/projects/fastqc/fastqc_v0.11.9.zip) · [Trimmomatic 0.38 binary](https://github.com/usadellab/Trimmomatic/files/5854850/Trimmomatic-0.38.zip)

```powershell
New-Item -ItemType Directory -Force seq-tools | Out-Null
Invoke-WebRequest 'https://www.bioinformatics.babraham.ac.uk/projects/fastqc/fastqc_v0.11.9.zip' -OutFile seq-tools/fastqc_v0.11.9.zip
Invoke-WebRequest 'https://github.com/usadellab/Trimmomatic/files/5854850/Trimmomatic-0.38.zip' -OutFile seq-tools/Trimmomatic-0.38.zip
Get-FileHash -Algorithm SHA256 seq-tools/*.zip
Expand-Archive seq-tools/fastqc_v0.11.9.zip -DestinationPath seq-tools
Expand-Archive seq-tools/Trimmomatic-0.38.zip -DestinationPath seq-tools
```

| Distribution | SHA-256 of the ZIP used in the study |
| --- | --- |
| FastQC 0.11.9 | `15510a176ef798e40325b717cac556509fb218268cfdb9a35ea6776498321369` |
| Trimmomatic 0.38 | `dbef403d339b7767531159c01faa2d89d1bcf2ddd07e57b51df50e8787f16159` |

```text
python -B prior-study/sequencing/run_native.py --accession DRR018436 --tools seq-tools --out seq-check/DRR018436 --omitted-pair
```

The runner takes the first 20,000 paired records for DRR018436 from the URLs in the archived `input-files.tsv`. It verifies each reconstructed prefix against the SHA-256 in the request. The same command supports DRR018440, DRR021772, DRR021784, DRR031243 and DRR031246 at their respective recorded prefix lengths. For those accessions, change `--accession` and `--out` and omit `--omitted-pair`. Each run needs a fresh output directory. To reuse a previously verified pair of input prefixes, pass `--prefix-dir` pointing to the directory containing the two accession-named FASTQ gzip files. The runner verifies their digests again.

The run writes the four trimmed FASTQ files, FastQC reports, per-step logs and `native/invocation.json` below the output directory. The receipt identifies the command, exit code and elapsed time for each step. The runner checks the four FASTQ digests, evaluates the retained-read contract and compares retained read counts, base counts and both QC input counts with the archived consumer. It writes the results to `comparison.json`.

`validation-results.tsv` records one new native execution per evaluation accession. It identifies the prefix source, the three Java exit codes, the four output digest comparisons, paired counts, QC counts and verification outcomes. Only DRR018436 underwent the omitted-pair intervention.

With `--omitted-pair`, the runner also removes the final paired record from both paired outputs in a copy. For DRR018436 it reproduces 18,803 native pairs, 18,802 pairs after omission, and QC input counts of 20,000 per mate in both cases. Replay of the original acceptance fails on the modified files. A fresh audit under the archived cold CAV-Plan policy accepts them, and its certificate passes replay. The timings above cover the checks on retained reads. Requiring every pair that native trimming would retain calls for a separate completeness check.

## Source and reference records

`experiment/code/src/sciready_cf/active/external_replay.py` is the native recipe from the historical sciready-cf 0.4.0 checkout (SHA-256 `3181e09b015e0af04f7a75d4a7041bc2d70f10dfb02b9b945afb7b02f5064bd8`). Its sibling `external_workflows.py` implements the historical adapter, consumer and verifier. The Java commands implement the published CWL recipe locally. [Versioned CWL](https://github.com/sapporo-wes/yevis-cli/blob/6411de7d3a823d717d61d29591f59c681e8705be/tests/CWL/wf/trimming_and_qc.cwl)

`native-references.json` carries the six evaluation requests and expected consumer values from the study's `sapporo-cases.json`, the four per-input trimmed-file digests from `sapporo-jobs.jsonl`, and the cold policy's costs and order from `sapporo-freeze.json`. All 30 archived native executions for each accession recorded the same four digests. The omitted-pair comparison uses the separately archived `paper/supplementary-data/sapporo-omitted-pair.json`.

The six native invocation receipts and their comparison records from the validation run are included in `native-validation-receipts.zip`, organized by accession.
