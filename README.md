# Accounting for Evidence Replay in Scientific Workflow Cache Reuse

This repository contains the cache-verification implementation, experiment protocols, and run records used in the study. The experiments measure the time to deliver a result that satisfies a workflow request, including the cost of checking a cached candidate or recomputing the result.

## Reproduce Table 1

From a fresh checkout, use Python 3.12 with the numerical dependencies pinned for the convolution study. The commands read 720 recorded jobs and write the six rows of Table 1 to `replay-price-main.tex`.

```sh
cd research-materials
python -m pip install -r convolution/requirements.txt
python -B evidence/replay_price.py --table replay-price-main.tex
```

## Find an experiment

| Comparison | Records and reproduction commands |
| --- | --- |
| Replay pricing and serial Nextflow cache deliveries | [Research materials guide](research-materials/README.md) |
| Concurrent Nextflow deliveries with one and four slots | [Concurrency study](research-materials/concurrency/README.md) |
| Fixed and adaptive policies with a trusted convolution reference, including Figure 2 | [Convolution policy comparison](research-materials/conv-economic-orders/README.md) |
| Fixed and adaptive checks under the same four-file sequencing requirement | [Sequencing policy comparison](research-materials/seq-four-file-policies/README.md) |
| Reuse decisions using historical pathology invocation records | [Pathology workflows](research-materials/pathology-invocation/README.md) |
| Check order and first-use registration costs for gaps in electricity load | [Electricity workflow](research-materials/opsd-gap/README.md) |

Run each guide's commands from `research-materials/`. The guides distinguish rebuilding tables from existing measurements and collecting new times on your own machine. They identify public upstream inputs, the workflow engines used for fresh runs, and their versions.

## Implementation

The [Python package](src/sciready_cf) implements the planner, fixed-order selection, and certificate checks. To install the package and run its included tests, use the following commands from the repository root.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

The [original experiment scripts](paper/scripts) retain the paths used during data collection. For reproducing a published comparison, use the corresponding guide above and its packaged inputs. The [convolution source notice](external/lowpass/SOURCE.md) and [electricity source inventory](research-materials/opsd-gap/sources.json) identify the upstream work.
