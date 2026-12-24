# Lab #5 - System Selection

## 1. Student details

| Item | Value |
|---|---|
| Name | Kadambari Suresh |
| GitHub handle | [kadambari25](https://github.com/kadambari25) |
| Working mode | Individual (non-attending) |

## 2. Shortlist and comparison

### First shortlist, using only the catalogue

| Candidate | Reason | Concern to check |
|---|---|---|
| River (#9) | Machine learning on data that arrives one record at a time, with a recommendation module | Listed as "Alternative": needs a defined dataset and evaluation protocol for Lab #8 |
| implicit (#3) | Core recommender library with clear scope and existing tests | Compiled code, and held-out interactions must be prepared |
| LensKit (#2) | Core research toolkit with ranking evaluation | Needs Rust and a recent Python version |

### Findings for C1-C10

Y = Yes, P = Partial, N = No, U = Unknown. Checked versions: River 0.27.0, implicit 0.7.3, LensKit 2026.6.0.

| Criterion | River | implicit | LensKit |
|---|---|---|---|
| C1 Access and licence | Y - [BSD-3-Clause](https://github.com/online-ml/river/blob/0.27.0/LICENSE) | Y - [MIT](https://github.com/benfred/implicit/blob/v0.7.3/LICENSE) | Y - [MIT, separate terms for data](https://github.com/lenskit/lkpy/blob/v2026.6.0/LICENSE.md) |
| C2 Reproducibility | Y - release tags and [lock file](https://github.com/online-ml/river/blob/0.27.0/uv.lock). Source build done | P - release tags, no lock file. Only the published package was installed | Y - release tags and lock file. Only the published package was installed |
| C3 Source-code quality | Y - about 66,700 lines of Python outside the test files. 6 functions with cyclomatic complexity above 20 | P - about 8,000 lines of Python and Cython in total, less to investigate | Y - about 62,000 lines of Python in total |
| C4 Testing | Y - 127 test files, plus tested examples in the documentation of functions | P - [8 test files](https://github.com/benfred/implicit/tree/v0.7.3/tests) | Y - 173 test files |
| C5 AI ground truth | Y - labelled [Phishing data](https://github.com/online-ml/river/blob/0.27.0/river/datasets/phishing.csv.gz) included. MovieLens ratings must be downloaded | P - MovieLens and others must be downloaded | Y - MovieLens data in the repository, no further redistribution of ml-100k |
| C6 Evaluation methods | Y - MAE, RMSE, ROC AUC and [progressive validation](https://github.com/online-ml/river/blob/0.27.0/river/evaluate/progressive_validation.py) | Y - [ranking metrics](https://github.com/benfred/implicit/blob/v0.7.3/implicit/evaluation.pyx) | Y - ranking metrics |
| C7 Repository history | Y - 806 merged PRs, 692 issues, 362 commits in 2026 | P - 211 merged PRs, 506 issues, 18 commits in 2026 | Y - 805 merged PRs, 421 issues, 1,420 commits in 2026 |
| C8 DevOps | Y - [7 workflows](https://github.com/online-ml/river/tree/0.27.0/.github/workflows) for quality, tests, benchmarks and releases | Y - 2 workflows | Y - 7 workflows |
| C9 Setup feasibility | Y - 187 MB installed, no GPU | Y - 188 MB installed, no GPU | P - 5.9 GB installed by default, because it depends on PyTorch |
| C10 Future investigation | Y - see section 6 | P - smaller code base and lower activity | P - suitable, but heavy for a laptop |

### Functional oracles and AI ground truth

- **Functional test oracles:** River's tests check, for example, that a model accepts a new record or can be copied. Passing them does not show that predictions are good.
- **AI evaluation ground truth:** the true class of each website in the Phishing data, and the ratings that people gave to movies in MovieLens 100K. They allow predictions to be compared with real outcomes.

## 3. Final selection

- **Chosen system:** [River](https://github.com/online-ml/river) 0.27.0
- **Backup:** implicit 0.7.3. I would switch if Lab #8 cannot be done with a credible recommendation or prediction benchmark.

**Why River:** it combines a large and active code base, many tests, existing CI workflows and a labelled dataset that works offline, and it still runs on an ordinary laptop. implicit is easy to install but offers less code and history to investigate. LensKit is equally active, but its default installation is about 30 times larger.

**Known limitations**

- The recommendation module is small (`Baseline`, `FunkMF`, `BiasedMF`) and predicts ratings. It is not a complete recommender system.
- Part of the code is written in Rust, so Python tools will not analyse all of it.
- Several datasets are downloaded from external sites, and some tests depend on them.

## 4. Repository information

| Item | Value |
|---|---|
| Original repository | https://github.com/online-ml/river |
| My fork | https://github.com/kadambari25/river |
| Working branch | `semester-investigation` |
| Pinned version | tag `0.27.0` (13 November 2026) |
| Pinned commit | `b608493ca1f6cb5462b09817c78021ff74d16b81` |

## 5. Software exploration

### Setup

Environment: Linux, 2 CPU cores, 8 GB memory, no GPU, Python 3.13.3, Rust 1.97.0, uv. Followed the [contribution guide](https://github.com/online-ml/river/blob/0.27.0/CONTRIBUTING.md).

```sh
git switch -c semester-investigation 0.27.0
uv sync --no-group docs
```

The build succeeded in under one minute. `river.__file__` points to the source folder, so later changes to the code will be used directly.

| Check | Result |
|---|---|
| `ruff check river tests` | All checks passed |
| `pytest -n 2` | 7,720 passed, 79 failed, 52 skipped, 20 expected failures, 1 error |

The failures come mainly from the environment. Those I examined tried to download datasets, which the network of the test machine blocked. The error is a missing documentation package (`numpydoc`) that I had not installed. One failure is different: `check_transform_many_matches_transform_one` raises an `IndexError` for `compose.Select` when no columns are selected. In that case `transform_many` returns a table without rows, while the check reads its first row. This special case does not affect the functionalities below.

### Functionality 1 - Classify websites as phishing or not

- **Documentation:** [Binary classification](https://github.com/online-ml/river/blob/0.27.0/docs/introduction/getting-started/binary-classification.ipynb)
- **Input:** included Phishing dataset, 1,250 labelled websites

```python
model = preprocessing.StandardScaler() | linear_model.LogisticRegression()
evaluate.progressive_val_score(datasets.Phishing(), model, metrics.ROCAUC())
```

- **Result:** ROC AUC 95.07%, the same value as in the documentation
- **What it shows:** the model predicts each record before learning from it, so every prediction is tested on unseen data

### Functionality 2 - Predict movie ratings

- **Documentation:** [Matrix factorization, part 1](https://github.com/online-ml/river/blob/0.27.0/docs/examples/matrix-factorization-for-recommender-systems/part-1.ipynb)
- **Input:** MovieLens 100K, 100,000 ratings in time order. River's own download was blocked, so I used the copy in the LensKit repository locally. It is not stored in my fork, because its terms do not allow redistribution.

| Model | MAE (mine) | MAE (documentation) | RMSE (mine) | RMSE (documentation) |
|---|---|---|---|---|
| Mean rating | 0.9422 | 0.9422 | 1.1258 | 1.1258 |
| `reco.BiasedMF` | 0.7489 | 0.7486 | 0.9481 | 0.9479 |

- **What it shows:** the recommender model predicts ratings better than the average rating. The very small difference is probably due to the order of ratings with the same time stamp.

## 6. Future-lab feasibility

I used Claude for a first assessment and then checked its claims in the repository.

| Future lab | Suitable? | Possible investigation / tools | Main concern |
|---|---|---|---|
| #6 - Static analysis / refactoring | Yes | Radon and Ruff. Candidate: [`_progressive_validation`](https://github.com/online-ml/river/blob/0.27.0/river/evaluate/progressive_validation.py), cyclomatic complexity 36, with tests to protect a refactoring | Ruff already passes, so other tools are needed to find debt |
| #7 - DevOps / CI/CD | Yes | Study the existing workflows and add a small one for my branch with tests, coverage and run time | The original workflows run for `main`, pull requests or tags, and some publish documentation or packages. They must be reviewed before being enabled |
| #8 - AI quality | Partial | Compare `BiasedMF` with simpler models on MovieLens 100K, using MAE, RMSE and progressive validation | Rating error does not measure the quality of a recommendation list. A ranking protocol would have to be defined |
| #9 - Empirical study | Yes | Compare models over repeated runs, or study the PR history as in Lab #4 | One project only, and results depend on random seeds and data order |

**LLM statement that I corrected:** it first counted 139 test files in River. Counting only files named `test_*.py` gives 127.

**Final decision:** I am confident that River can support Labs #6, #7 and #9. Lab #8 is possible, but needs a clearly defined evaluation. The remaining risks are the external dataset downloads and the Rust build on Windows, which I have not tested.

**Instructor approval:** the instructor has been informed of this selection.
