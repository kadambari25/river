# Lab #7 — From Code to Operation: Investigation Record

**Student / GitHub handle:** Kadambari Suresh — `kadambari25` (individual, non-attending)  
**Fork / working branch:** [`semester-investigation`](https://github.com/kadambari25/river/tree/semester-investigation), with the Lab #7 work developed on [`lab7-kadambari25`](https://github.com/kadambari25/river/tree/lab7-kadambari25)  
**Upstream project and pinned version:** [online-ml/river](https://github.com/online-ml/river), version 0.27.0, `b608493ca1f6cb5462b09817c78021ff74d16b81`

## 1. Stakeholder, goal and selected functionality

**Stakeholder concern:** Sam, the release engineer, needs to trust that River's recommendation feature can be built and used on a clean machine, and that a change in what users are recommended becomes visible before release.

**GQM goal:** Analyze **the film recommendation function built on River** for the purpose of **evaluating its delivery**, with respect to **reliable installation and detection of behavior changes**, from the viewpoint of **Sam, the release engineer**, in the context of **the River fork and a temporary Ubuntu machine provided by GitHub Actions**.

| Question | Question | Evidence / measurement and why it helps |
|---|---|---|
| Q1 | Can River be built from this fork and produce recommendations on a clean Ubuntu machine? | Commit SHA and folder of the executed code, build result and build time, observed recommendations. They show that the fork's code was used, not a published package. |
| Q2 | Do the automated checks notice when the recommendation rule changes, while confirming that everything else stays the same? | Number of behavior checks and unchanged checks that pass or fail for each version. They separate an intended change from an accidental one. |

**Selected function/component:** [`recommend`](https://github.com/kadambari25/river/blob/1725373cdf282defb7573f2e8f5a3094c876a3d3/lab7/recommend.py#L31-L33), a small function in this fork. It calls River's [`Ranker.rank`](https://github.com/kadambari25/river/blob/1725373cdf282defb7573f2e8f5a3094c876a3d3/river/reco/base.py#L74-L90), which orders items by the ratings predicted by River's [`BiasedMF`](https://github.com/kadambari25/river/blob/1725373cdf282defb7573f2e8f5a3094c876a3d3/river/reco/biased_mf.py#L17-L17) model.  
**Why this represents the software's purpose:** River provides machine-learning models that learn from one record at a time. Learning from user ratings and suggesting items is the purpose of its recommendation module.  
**Representative input and baseline expectation:** [20 invented ratings](https://github.com/kadambari25/river/blob/1725373cdf282defb7573f2e8f5a3094c876a3d3/lab7/ratings.csv) given by 5 users to 7 films. Bob has rated 4 of them. The baseline ranks **all** films, so his top 3 should be Terminator, Superman and Star Wars, the films he already rated highly.  
**Planned small behavior change:** films that the user has already rated are no longer recommended. A person looking for something to watch gains little from films they already know.  
**What must still work unchanged?** The predicted ratings, the ordering by predicted rating, the limit of 3 films without repetitions, and the result for a new user who has rated nothing.

## 2. Baseline: deploy and execute on GitHub

| Evidence | Baseline |
|---|---|
| Baseline commit SHA and link | [`1725373cdf282defb7573f2e8f5a3094c876a3d3`](https://github.com/kadambari25/river/commit/1725373cdf282defb7573f2e8f5a3094c876a3d3) |
| Actions workflow file link | [lab7-recommend.yml](https://github.com/kadambari25/river/blob/1725373cdf282defb7573f2e8f5a3094c876a3d3/.github/workflows/lab7-recommend.yml) |
| Ubuntu/runtime and relevant dependency versions | Ubuntu 24.04, Python 3.13.18, NumPy 2.4.3, pytest 9.0.3 |
| How the fork's code is installed/built and verified as the executed code | `uv sync --locked` builds River, including its Rust part, from the checked-out commit. The workflow then stops with an error unless the checked-out SHA is the pushed SHA and River is loaded from the checkout folder. Observed: River 0.27.0 from `/home/runner/work/river/river/river`. |
| Functional case executed | `python -m lab7.run_case` trains the model and prints the top 3 films for Bob and for a new user, Frank |
| Expected vs observed behavior | Expected and observed for Bob: Terminator (8.99), Superman (8.00), Star Wars (7.00) |
| Check result and meaningful measurement(s) | 1 behavior check and 12 unchanged checks passed. Building and installing River took 45 seconds. |
| Exact GitHub Actions run URL | https://github.com/kadambari25/river/actions/runs/51617132965 |

**What does this establish, and what does it not establish?** The fork can be built on a clean machine, and its own code produced the expected recommendations. It does not show that the recommendations are good, because the ratings are invented and few. It also does not cover other operating systems or Python versions.

## 3. Controlled change and verification

**Source/function changed:** [`recommend` after the change](https://github.com/kadambari25/river/blob/3d9dce4a27ed718de4b220c2f8ae99fcc7d2d7ed/lab7/recommend.py#L31-L34)  
**Reason for change:** A streaming or shop service usually wants to show something new instead of repeating what the user already knows.  
**Code-change commit(s):** https://github.com/kadambari25/river/commit/e1f60b1ad82c81d03b6bf37c02f77bc8af769a30

The change adds one line and edits another:

```diff
     items = {item for _, item, _ in ratings}
-    return model.rank(user, items)[:k]
+    already_rated = {item for rater, item, _ in ratings if rater == user}
+    return model.rank(user, items - already_rated)[:k]
```

| Item | Before change | After change |
|---|---|---|
| Same input/case | Top 3 films for Bob, same ratings file, same model settings | Identical |
| Expected behavior under each version's stated contract | The 3 films with the highest predicted ratings | The 3 films with the highest predicted ratings **among films Bob has not rated** |
| Observed behavior on GitHub runner | Terminator, Superman, Star Wars | Alien, Harry Potter, Love Actually |
| Automated case check/result | 1 passed | 7 passed |
| Unchanged regression/invariant check | 12 passed | The same 12 passed, [file not modified](https://github.com/kadambari25/river/blob/3d9dce4a27ed718de4b220c2f8ae99fcc7d2d7ed/lab7/test_unchanged.py) |
| Exact Actions run URL | https://github.com/kadambari25/river/actions/runs/51617132965 | https://github.com/kadambari25/river/actions/runs/51617505300 |
| Commit SHA | `1725373cdf282defb7573f2e8f5a3094c876a3d3` | `3d9dce4a27ed718de4b220c2f8ae99fcc7d2d7ed` |

**How do your checks distinguish the two versions?** The change was pushed in two steps to see whether the pipeline would react:

| Step | Commit | Behavior checks | Unchanged checks | Run |
|---|---|---|---|---|
| 1. Baseline | [`1725373`](https://github.com/kadambari25/river/commit/1725373cdf282defb7573f2e8f5a3094c876a3d3) | 1 passed | 12 passed | [Passed](https://github.com/kadambari25/river/actions/runs/51617132965) |
| 2. New rule, old check | [`e1f60b1`](https://github.com/kadambari25/river/commit/e1f60b1ad82c81d03b6bf37c02f77bc8af769a30) | **1 failed** | 12 passed | [Failed](https://github.com/kadambari25/river/actions/runs/51617348789) |
| 3. New rule, new checks | [`3d9dce4`](https://github.com/kadambari25/river/commit/3d9dce4a27ed718de4b220c2f8ae99fcc7d2d7ed) | 7 passed | 12 passed | [Passed](https://github.com/kadambari25/river/actions/runs/51617505300) |

In step 2, the old check expected Terminator, Superman and Star Wars but received Alien, Harry Potter and Love Actually. The failure therefore described exactly the intended change, and the 12 unchanged checks showed that the model itself still behaved the same. In step 3, the [behavior checks](https://github.com/kadambari25/river/blob/3d9dce4a27ed718de4b220c2f8ae99fcc7d2d7ed/lab7/test_behavior.py) were replaced by the new expectation for Bob, a check for each of the 5 users that no rated film is recommended, and a check that a user who has rated every film receives an empty list.

**Did anything fail unexpectedly? What did you learn or fix?** Nothing failed unexpectedly. The failure in step 2 was planned and is not part of the final version.

## 4. Engineering judgment and submission

**Answer Q1:** Yes. River was built from the fork and produced recommendations on a clean Ubuntu machine in all three runs. The build took between 34 and 45 seconds. The recorded SHA and folder show that the executed code came from the intended commit.  
**Answer Q2:** Yes, for this rule. The old check failed as soon as the rule changed, and the 12 unchanged checks kept passing. This shows that the recommended films changed while the predicted ratings and the result for a new user did not.

**Release decision:** **Accept the changed version.** The new rule works for all five users in the data, the special case of a user who has rated everything is handled, and no unchanged check failed. Sam should tell users of the function about one consequence: it can now return fewer than 3 films. Alice, for example, has rated 5 of the 7 films, so only 2 remain.  
**One important limitation or missing check:** The checks confirm that the rule is applied, not that the suggestions are good. Bob's third suggestion, Love Actually, has a predicted rating of only 4.24 out of 10. The experiment has no minimum rating and no real user data, so it cannot show whether people would like the new lists.

| GitHub evidence | Link |
|---|---|
| Lab #7 pull request (within the fork) | https://github.com/kadambari25/river/pull/1 |
| **Merged commit** on `semester-investigation` | [`7241888b513187ba030ebf62845a9f2d6a608a57`](https://github.com/kadambari25/river/commit/7241888b513187ba030ebf62845a9f2d6a608a57) |
| Final `LAB7_ANALYSIS.md` on merged branch | https://github.com/kadambari25/river/blob/semester-investigation/LAB7_ANALYSIS.md |
| Kadambari Suresh: baseline case, checks and workflow | https://github.com/kadambari25/river/commit/1725373cdf282defb7573f2e8f5a3094c876a3d3 |
| Kadambari Suresh: behavior change | https://github.com/kadambari25/river/commit/e1f60b1ad82c81d03b6bf37c02f77bc8af769a30 |
| Kadambari Suresh: checks for the new rule | https://github.com/kadambari25/river/commit/3d9dce4a27ed718de4b220c2f8ae99fcc7d2d7ed |
