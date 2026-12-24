# Lab #8 — AI Output Quality Investigation

## 1. Team and evaluation goal

| Field | Details |
|---|---|
| Student and GitHub handle | Kadambari Suresh, `kadambari25` (individual, non-attending) |
| Fork / `semester-investigation` branch | [github.com/kadambari25/river, `semester-investigation`](https://github.com/kadambari25/river/tree/semester-investigation) |
| Evaluated system, source component link | River 0.27.0, rating prediction with [`reco.BiasedMF`](https://github.com/kadambari25/river/blob/3319508c095f5f2b69b83c4ee46c0231e30e0b4d/river/reco/biased_mf.py#L17), the model behind the Lab #7 recommendations |
| Source revision (commit SHA) | [`3319508c095f5f2b69b83c4ee46c0231e30e0b4d`](https://github.com/kadambari25/river/commit/3319508c095f5f2b69b83c4ee46c0231e30e0b4d) |
| Stakeholder concern | Maya, AI Quality Lead: the Lab #7 checks are green, but do the predicted ratings match what people really think of a film? If they do not, users receive poor suggestions. |
| GQM goal | Analyze **the rating predictions of River's BiasedMF model** for the purpose of **evaluating them**, with respect to **prediction accuracy**, from the viewpoint of **Maya, the AI Quality Lead**, in the context of **real film ratings from MovieLens 100K, evaluated on a GitHub-hosted Ubuntu machine**. |

| ID | Focused question | Metric(s) and why appropriate |
|---|---|---|
| **Q1** | How close are BiasedMF's predictions to the ratings that users really gave, for ratings the model has not seen? | **MAE** (mean absolute error), the average distance between predicted and real rating, in stars. Lower is better and 0 is perfect. It is easy to explain to a stakeholder. |
| **Q2** | Is BiasedMF more accurate than River's simpler Baseline model on the same ratings? | **MAE** for both models, with **RMSE** (root mean squared error) as a second view. RMSE is also in stars and lower is better, but large mistakes count more. |

## 2. Evaluation data and procedure

| Item | Your investigation |
|---|---|
| Dataset and official source link | [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) by GroupLens, described in [Harper and Konstan (2015)](https://doi.org/10.1145/2827872). It is downloaded during each run through River's [`MovieLens100K`](https://github.com/kadambari25/river/blob/3319508c095f5f2b69b83c4ee46c0231e30e0b4d/river/datasets/movielens100k.py#L8) dataset and is not stored in the fork, because its terms do not allow redistribution. |
| Reference outcome / ground truth and its limitations | The rating from 1 to 5 stars that a user really gave to a film. Ratings are personal opinions, and they exist only for films that users chose to rate. A missing rating does not mean that the user dislikes the film. |
| Size evaluated | 100,000 ratings by 943 users for 1,682 films. The evaluation covers 20,000 of these ratings, given by 941 users to 1,406 films. |
| Train/validation/test split; leakage safeguards | A [random split](https://github.com/kadambari25/river/blob/3319508c095f5f2b69b83c4ee46c0231e30e0b4d/lab8/evaluate.py#L43) with a fixed seed: 80,000 ratings for learning and 20,000 held out. Both models learn only from the first part and do not learn while they are tested. The script stops if the same user and film appear in both parts. No validation set was needed, because no settings were tuned. |
| Model, software version, metric settings | River 0.27.0. [Settings of both models](https://github.com/kadambari25/river/blob/3319508c095f5f2b69b83c4ee46c0231e30e0b4d/lab8/evaluate.py#L53) come from River's [matrix factorization example](https://github.com/kadambari25/river/blob/3319508c095f5f2b69b83c4ee46c0231e30e0b4d/docs/examples/matrix-factorization-for-recommender-systems/part-1.ipynb). Every model reads the training ratings once. Predictions are limited to 1–5 stars. MAE and RMSE use all 20,000 held-out ratings, each counted once, including 40 for films that do not appear in the training part. |
| Baseline and comparison configuration | **Average rating:** always predicts the average of all training ratings, as a minimum to beat. **Baseline:** also considers how generous each user is and how popular each film is. **BiasedMF:** additionally learns 10 hidden factors per user and film to capture personal taste. |

**In simple terms:** the models study 80,000 ratings and then guess 20,000 that were kept hidden. All models are scored on the same hidden ratings.

## 3. GitHub execution and measured results

**Evaluation script/source URL:** [lab8/evaluate.py](https://github.com/kadambari25/river/blob/3319508c095f5f2b69b83c4ee46c0231e30e0b4d/lab8/evaluate.py), with [checks of the split and the calculations](https://github.com/kadambari25/river/blob/3319508c095f5f2b69b83c4ee46c0231e30e0b4d/lab8/test_evaluate.py) and the [workflow](https://github.com/kadambari25/river/blob/3319508c095f5f2b69b83c4ee46c0231e30e0b4d/.github/workflows/lab8-quality.yml)  
**GitHub Actions run URL:** https://github.com/kadambari25/river/actions/runs/51621571801  
**Runner / runtime / relevant versions:** Ubuntu 24.04, CPU only, Python 3.13.18, NumPy 2.4.3. River was built from the commit above and loaded from the checkout folder. The evaluation step took 8 seconds.  
**Result artifact or report URL:** `lab8-report` at the bottom of the [run page](https://github.com/kadambari25/river/actions/runs/51621571801). It expires after 30 days, so all its essential numbers are copied here.

| Evaluation | Cases evaluated | Primary metric: MAE (stars) | Complementary metric: RMSE (stars) |
|---|---:|---:|---:|
| Average rating (minimum to beat) | 20,000 | 0.9419 | 1.1219 |
| Baseline | 20,000 | 0.7852 | 0.9924 |
| BiasedMF | 20,000 | **0.7730** | **0.9804** |

**Is the result stable?** BiasedMF starts from random values. The table above uses the first of five fixed starting seeds. With all five, MAE is between 0.7730 and 0.7754 and RMSE between 0.9804 and 0.9819. The first seed happened to give the best result, but all five are better than Baseline.

**One meaningful difference or observed failure:** both models are weak for films that people strongly like or dislike.

| Real rating | Cases | BiasedMF: average prediction | BiasedMF: MAE | Baseline: MAE |
|---:|---:|---:|---:|---:|
| 1 | 1,196 | 2.63 | 1.6330 | 1.6610 |
| 2 | 2,277 | 2.97 | 1.0123 | 1.0326 |
| 3 | 5,442 | 3.26 | 0.5146 | 0.5090 |
| 4 | 6,853 | 3.59 | 0.5517 | 0.5553 |
| 5 | 4,232 | 3.91 | 1.0917 | 1.1320 |

Films that users rated with 1 star received an average prediction of 2.63. The predictions stay too close to the middle of the scale.

## 4. Interpretation and engineering decision

**Answer to Q1:** On average, BiasedMF is 0.77 stars away from the real rating. This is 18% less error than always predicting the average (0.94), so the model has learned something useful. Its accuracy is uneven: the error is about 0.5 stars for films rated 3 or 4, but 1.6 stars for films rated 1.

**Answer to Q2:** Yes, but only slightly. BiasedMF reduces the MAE of Baseline by 0.012 stars (1.6%) and the RMSE by 0.012 (1.2%). It was closer to the real rating in 10,591 of 20,000 cases (53.0%). Most of the improvement over the average already comes from knowing how generous a user is and how popular a film is. The hidden factors add little here.

**Main limitation / validity concern:** The random split mixes older and newer ratings, so the models can learn from ratings given after the ones they predict. This is not possible in real use, and the results may therefore look too good. The settings of both models were also published by River in an example that uses this same dataset, so they may suit it better than new data. Finally, rating accuracy does not show whether the first three films in a recommendation list are good choices.

**Engineering decision and next useful investigation:** **Keep BiasedMF, but do not approve it yet as the only basis for recommendations.** It was better than Baseline with every starting seed and needs only seconds to run, but the gain is small and it often misses films that a user strongly dislikes. The next step is to repeat the comparison with a split by time, where the models learn from older ratings and predict newer ones, to see whether BiasedMF keeps its advantage.

## 5. Final GitHub evidence and contributions

| Item | Link / contribution |
|---|---|
| Final `LAB8_ANALYSIS.md` URL | https://github.com/kadambari25/river/blob/semester-investigation/LAB8_ANALYSIS.md |
| Pull request URL | https://github.com/kadambari25/river/pull/2 |
| Merged-commit URL | https://github.com/kadambari25/river/commit/a4dce146fef2efdbbf3d79a7943dcf0a00333213 |
| Kadambari Suresh — evaluation script, checks and workflow | https://github.com/kadambari25/river/commit/3319508c095f5f2b69b83c4ee46c0231e30e0b4d |
