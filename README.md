# Mosaic

Synthetic rows by recombination of real rows along a map of the columns. Every synthetic value has one known ancestor, the real row that provides the value or its deviation from a prediction, and a cap sets the largest share of a synthetic row from one ancestor.

This repository contains the code of the experiments. Data and results are not included.

## Files in `src`

| File | Content |
|---|---|
| `mosaic.py`, `trees.py` | Mosaic and the decision trees of the predictions |
| `generators.py`, `tabularargn.py` | The 14 other generators |
| `metrics.py` | The seven scores and the four membership attacks |
| `download_datasets.py`, `public_datasets.py` | Download of the 32 public datasets from OpenML and their random division into training, unseen and reference rows |
| `generate_comparison.py`, `score_comparison.py` | Synthetic datasets of the other generators, scores of all generators |
| `evaluate_mosaic.py` | Generations and caps, components, size of the release, number of training rows, shared ancestry |
| `ancestor_reuse_and_time.py` | Shared ancestry when an ancestor may be selected again, computing time |
| `bandwidth_and_isolated_rows.py`, `matched_membership.py` | Bandwidth, isolated rows, recovery of unknown values, comparison at equal membership AUC |
| `attacks_and_additional_scores.py`, `additional_data_attack.py` | Attacks with the map and with additional synthetic datasets, additional datasets, classifiers and regression coefficients |
| `predict_exposure.py` | Prediction of exposure from the map |
| `analysis.py`, `score_weights.py`, `contributions.py` | Ranks, statistical tests, weights of the scores, contributions of single training rows |
| `test_mosaic.py` | Tests of the properties of Mosaic, which use the results of `evaluate_mosaic.py` |

## Installation

Python 3.11 or later and a C compiler (`gcc`) are required.

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python src/download_datasets.py
```

Some generators of the comparison require further software. Mosaic and its evaluation do not.

| Generator | Source |
|---|---|
| synthpop | R package synthpop 1.9-3. The variable `MOSAIC_RSCRIPT` contains the path of `Rscript` |
| TabularARGN | Python package mostlyai-engine 2.8.2 in a separate environment `venv_argn` |
| TabDDPM | https://github.com/yandex-research/tab-ddpm (b476257d) in `third_party/tab-ddpm` |
| TabSyn | https://github.com/amazon-science/tabsyn (cb5ac0f7) in `third_party/tabsyn` |
| TabDiff | https://github.com/MinkaiXu/TabDiff (5ecdb335) in `third_party/TabDiff` |

The variable `MOSAIC_DEVICE` selects the device of the neural networks (`cpu` or `cuda`). The package of UnmaskingTrees does not use the random seed in all steps, and its synthetic rows differ between runs.

## Example

```python
import sys; sys.path.insert(0, "src")
from public_datasets import load
from mosaic import Mosaic

training, unseen, reference, categorical, names = load(45547, 10)      # Cardiovascular dataset
model = Mosaic(g=1.0, cap=0.25, seed=0).fit(training, categorical)
synthetic = model.sample(1000)                                         # synthetic rows
ancestry = model.ancestry                                              # ancestor of every synthetic value
shares = model.simulate_shares(g=0.5)                                  # largest share of a row, simulated from the map
```

## Experiments

```bash
python src/evaluate_mosaic.py
python src/generate_comparison.py 10 all all
python src/generate_comparison.py 11,12 synthpop,ARF,SMOTE,"Gaussian copula","Bayesian network" all
python src/generate_comparison.py 10 all 44973,44964,45012,1471,44980,44971,43672,44963
python src/score_comparison.py
python src/ancestor_reuse_and_time.py shared_ancestry
python src/ancestor_reuse_and_time.py timing
for a in bandwidth unknown_values isolated; do python src/bandwidth_and_isolated_rows.py $a; done
for a in linked_groups additional_data equalsize stored real more; do python src/attacks_and_additional_scores.py $a; done
for s in matched_membership additional_data_attack predict_exposure score_weights contributions; do python src/$s.py; done
python src/test_mosaic.py
```

The scripts write the synthetic datasets to `samples/` and the scores to `results/`. A script skips values that are already present in these folders. Numbers in the commands are the identifiers of the datasets on OpenML and the numbers 10, 11 and 12 of the three random divisions.
