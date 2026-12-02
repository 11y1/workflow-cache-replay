# Checking proposed loads against natural gaps

This directory supplies the records for Table 4 and Supporting Information Section S16.7 of *Accounting for Evidence Replay in Scientific Workflow Cache Reuse*. The published Open Power System Data workflow fills an internal gap of at most two hours by linear interpolation. A local delivery service applies that rule to proposed loads. Its candidate is an unrestricted interpolant constructed from original readings. The gap, surrounding readings and reference load come from the release. [OPSD dataset](https://doi.org/10.25832/time_series/2020-10-06) · [release and resource downloads](https://data.open-power-system-data.org/time_series/2020-10-06/) · [original imputation implementation](https://github.com/Open-Power-System-Data/time_series/blob/2020-10-06/timeseries_scripts/imputation.py) · [release notebook](https://github.com/Open-Power-System-Data/time_series/blob/2020-10-06/processing.ipynb)

## Rebuild the tables

From the root of the extracted Research Materials, run this standard-library analysis.

```
python -B opsd-gap/analyze.py --out rebuilt-gap
```

`delivery-times.tsv` contains the first call, mean of calls two to four, measured four-call total and the registration portion of the first call, in milliseconds. The final six rows give Table 4. The resolution-specific rows supply Table S47. Results average repetitions within target, targets within month, available months within resolution, and finally the three resolutions equally. `paired-effects.tsv` gives adaptive minus fixed within each resolution and month. `per-target.tsv` contains the actual sequence of reads. `policy-setup.tsv` lists reusable, offline policy compilation costs. `summary.json` includes instances in which different observations from the same check led to different next checks. `targets.tsv` gives the natural gap length and the native and published values.

## Repeat the deliveries

Run each command with a fresh output directory. The runner restores the shared immutable area-month sources, uses the supplied policy freeze, and writes every complete client response, registry entry, timing and score. The standard-library runner and analysis were exercised with CPython 3.13.9. Wall times depend on the host and file system.

```
python -B opsd-gap/measure.py --minutes 15 --freeze opsd-gap/records/15/freeze.json --out repeat-15
python -B opsd-gap/measure.py --minutes 30 --freeze opsd-gap/records/30/freeze.json --out repeat-30
python -B opsd-gap/measure.py --minutes 60 --freeze opsd-gap/records/60/freeze.json --out repeat-60
```

Each runner writes its job and validation logs to its output directory under `records/`. To recompute tables from new times, put these three record directories under a common directory named, for example, `new-records`, as `new-records/15`, `new-records/30` and `new-records/60`. Run `python -B opsd-gap/analyze.py --records new-records --out new-tables`. Omitting the freeze in a measurement command fits a new policy from the 2016 source patterns and read prices. The analysis reports the paths actually taken with those prices.

All six service variants deliver an area, UTC timestamp, source digest, proposed load, accept/correct decision and authorized load or missing value. They use identical sources and write the same receipt for a given request. Segment indices 0, 1, 2 and 3 are outer left, inner left, inner right and outer right. Each spans one hour. A direct read covers all four hours around the target. The registration service independently reads and replays the source on its first call, writes a verified entry and publishes the result. It reopens and authenticates the entry on the next three calls. Every timer includes publication and a full client reread, parse and hash. The registry setup timer is nested inside the first client delivery. Each target received three four-call repetitions under each service. Across the three resolutions this gives 10,440 deliveries for 145 targets.

## Recover the source partitions

The packaged source partitions suffice to run the study offline. To reconstruct them from the release, use NumPy 2.2.6 and pandas 2.3.3. Download the single-index load tables for [15 minutes](https://data.open-power-system-data.org/time_series/2020-10-06/time_series_15min_singleindex.csv), [30 minutes](https://data.open-power-system-data.org/time_series/2020-10-06/time_series_30min_singleindex.csv) and [60 minutes](https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv). The preparation program downloads the twelve original monthly ENTSO-E files listed in `sources.json` into the specified raw directory and checks their SHA-256 digests. For example, with the three published tables in the current directory, run

```
python -B opsd-gap/prepare.py --minutes 15 --raw original-input --published time_series_15min_singleindex.csv --out recovered/15
python -B opsd-gap/prepare.py --minutes 30 --raw original-input --published time_series_30min_singleindex.csv --out recovered/30
python -B opsd-gap/prepare.py --minutes 60 --raw original-input --published time_series_60min_singleindex.csv --out recovered/60
```

`upstream/` contains OPSD's tagged area mapping, imputation code and licence. The program calls the original `choose_fill_method` on the source readings. It compares the selected native answers with the publisher's independently distributed final time series. Each resolution directory holds source partitions, the candidate requests, a full inventory of qualifying gap episodes before the sampling cap and the 2016 probe locations for pricing. The 2016 sample had no natural 15-minute gaps, so that policy used the prespecified uniform prior and measured read prices. The 2017--2018 sample yielded 32, 49 and 64 targets respectively. See [protocol.md](protocol.md) for selection and cost fitting.
