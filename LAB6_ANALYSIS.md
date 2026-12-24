# Lab #6 - Investigation Record

**Student:** Kadambari Suresh (`kadambari25`)  
**Mode:** Individual (non-attending)  
**Upstream project:** [online-ml/river](https://github.com/online-ml/river)  
**Fork / working branch:** [`semester-investigation`](https://github.com/kadambari25/river/tree/semester-investigation)  
**Original Lab #5 version:** `b608493ca1f6cb5462b09817c78021ff74d16b81` (River 0.27.0)  
**Lab #6 pre-refactoring baseline:** [`fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335`](https://github.com/kadambari25/river/commit/fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335)

The baseline contains the River 0.27.0 source code unchanged. It only adds the Lab #5 record and the three Lab #6 workflows.

## Task 1 - Stakeholder, GQM, and Code Smell Selection

**Selected stakeholder:** Alex, Software Maintainer

> "Our software keeps evolving. Future contributors need to understand and modify its components, but certain design choices might make that work unnecessarily difficult. Please investigate possible code smells, identify maintainability concerns worth addressing, and demonstrate a focused improvement without changing the software's intended behavior."

**GQM goal:** Analyze **the Python source code of River** for the purpose of **identifying and improving code that is hard to change**, with respect to **maintainability (how easily code can be understood and modified)**, from the viewpoint of **Alex, the software maintainer**, in the context of **an open-source machine-learning library that is changed by many contributors**.

| Initial question | Question wording | Relevant metric(s) / observation(s) | Why useful? |
|---|---|---|---|
| **Q1** | Which functions in River are hardest to understand and modify? | Cyclomatic complexity (number of independent paths through a function), number of branches, statements and parameters | Shows **where** a contributor would struggle |
| **Q2** | Does the flagged code make contributors repeat the same change in several places, and is that code still evolving? | Duplicated blocks, repeated logic seen in the source, number of recent commits to the file | Shows **why** an improvement would pay off, or why it would not |

**Code-smell types chosen from the lecture:**

| Smell type | Lecture slide(s) | Why relevant to the GQM? | How it is investigated |
|---|---|---|---|
| 1. Long Method | 32 (catalogue), 34-37 | A contributor must understand the whole function before changing any part of it (Q1) | Automatic indication: Ruff rules C901 (complexity above 10), PLR0912 (more than 12 branches), PLR0915 (more than 50 statements), then source inspection |
| 2. Duplicated Code | 32 (catalogue), 72-77 | The same fix may be needed in several places and one can be forgotten (Q2) | Automatic detection with jscpd, then source inspection |
| 3. Long Parameter List | 32 (catalogue), 43-44 | Many inputs make a function harder to call and change correctly (Q1) | Automatic detection: Ruff rule PLR0913 (more than 5 parameters), then source inspection |

**Primary GitHub-integrated tool:** [Ruff](https://docs.astral.sh/ruff/) 0.14.4, run in GitHub Actions  
**Complementary tool:** [jscpd](https://github.com/kucherenko/jscpd) 5.3.2, run in GitHub Actions  
**Why these tools:** Ruff measures size, complexity and parameters of Python functions, which covers smells 1 and 3. It does not detect copied blocks, so jscpd is added for smell 2.

## Task 2 - Detect and Investigate Code Smells

**Analysis configuration:**

- Fork branch and **baseline SHA**: `semester-investigation`, `fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335`
- Source directory analyzed: `river` (420 Python files). Tests, benchmarks and documentation folders are outside this scope.
- Not covered: the Rust source code and compiled modules, because neither tool configuration reads them.
- Ruff: rules C901, PLR0912, PLR0913 and PLR0915 with default limits. The option `--isolated` ignores River's own Ruff settings, so the limits are the ones stated above.
- jscpd: Python only, default limits (at least 5 lines and 50 tokens per copied block)
- Workflows: [Ruff](https://github.com/kadambari25/river/blob/fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335/.github/workflows/lab6-python-ruff.yml), [duplication](https://github.com/kadambari25/river/blob/fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335/.github/workflows/lab6-duplication.yml), [tests](https://github.com/kadambari25/river/blob/fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335/.github/workflows/lab6-tests.yml)
- **Baseline runs:** [Ruff](https://github.com/kadambari25/river/actions/runs/51611907611), [jscpd](https://github.com/kadambari25/river/actions/runs/51611907783), [tests](https://github.com/kadambari25/river/actions/runs/51611907677)

| Selected smell type | Found? | Tool result | Interpretation / limitations |
|---|---|---|---|
| Long Method | Found | [Ruff](https://github.com/kadambari25/river/actions/runs/51611907611): 36 functions too complex, 21 with too many branches, 8 with too many statements | One function can trigger all three rules, so these numbers must not be added up as separate problems |
| Duplicated Code | Found | [jscpd](https://github.com/kadambari25/river/actions/runs/51611907783): 624 copied blocks, 8,437 lines (12.62%) | The count includes documentation text inside the code, so it overstates duplicated logic |
| Long Parameter List | Found | [Ruff](https://github.com/kadambari25/river/actions/runs/51611907611): 100 functions | Many are model constructors whose parameters are the model's settings |

**Candidate issues inspected in source:**

| Candidate ID | File/entity permalink | What was actually observed? | Why it might matter / why uncertain |
|---|---|---|---|
| C1 | [`iter_arff`](https://github.com/kadambari25/river/blob/fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335/river/stream/iter_arff.py#L95-L340) (reads ARFF data files) | Complexity 30, 34 branches, 91 statements. [One loop](https://github.com/kadambari25/river/blob/fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335/river/stream/iter_arff.py#L268-L340) reads two different file formats, sparse and dense. Skipping blank and comment lines, and checking for unquoted delimiters, are each written twice. | **Plausible maintainability concern.** To change one format, a contributor must read and avoid breaking the other. jscpd did not report the repeated checks because they are too short. |
| C2 | [`_progressive_validation`](https://github.com/kadambari25/river/blob/fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335/river/evaluate/progressive_validation.py#L15-L166) (tests a model on a data stream) | Complexity 30, 27 branches, 92 statements. The [fast path and the general path](https://github.com/kadambari25/river/blob/fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335/river/evaluate/progressive_validation.py#L104-L166) repeat the predict, update and learn steps. | **Uncertain.** The size is real, but the source comments explain that the fast path exists to avoid extra work in the most common case. |
| C3 | [`OnlineExtraTreesRegressor.__init__`](https://github.com/kadambari25/river/blob/fa3a2d11771d3fd9587e2a54064a0f9bdd6a6335/river/forest/online_extra_trees.py#L625-L654) | 27 parameters, the longest list found | **Possibly misleading warning**, see below. |

**One warning challenged:** C3 is a real rule violation but a weak sign of a design problem. The 27 parameters are settings of the model, and every one has a default value, so users only name the ones they want to change. Grouping them would break existing user code without making the algorithm easier to understand. The opposite limitation also appeared: in C1, jscpd missed repeated logic that was visible when reading the source.

## Task 3 - Prioritize Technical Debt and Plan Refactoring

| Candidate | Expected future impact / relevance | Estimated effort and behavior risk | Prioritize now or defer? Why? |
|---|---|---|---|
| C1 | **High.** The file was changed by 5 commits between versions 0.25.0 and 0.27.0, including fixes to both formats. More changes are likely. | **Small effort, low risk.** One file, clear boundary between the formats, and existing tests cover both. | **Now.** The code is hard to change and it does change. |
| C2 | **Medium to high.** It is central to model evaluation, but its file was changed by only 3 commits in the same period. | **Medium effort, higher risk.** Merging the two paths could slow down every evaluation. | **Defer.** It needs a performance study first. |
| C3 | **Low.** The list is long but simple. | **High risk.** It would change the public interface. | **Do not change.** |

Effort and impact are judgments based on the source and its history, not measured costs.

**Selected documented issue and ownership:**

| Contributor / GitHub handle | Candidate ID | Planned refactoring | Expected benefit | GitHub regression check planned |
|---|---|---|---|---|
| Kadambari Suresh / `kadambari25` | C1 | **Extract Method** (in Python: extract function), with the repeated skip check moved to one place | Each format can be understood and changed separately | All tests in `tests/stream`, the documentation examples in `iter_arff.py`, and a type check of that file |

## Task 4 - Refactor, Verify, and Commit

**Baseline test run:** [640 passed, type check passed](https://github.com/kadambari25/river/actions/runs/51611907677)  
**After-refactoring SHA:** `218d109dc1c47c4764d399f2c5694972e11f40c5`  
**After-refactoring scans:** [Ruff](https://github.com/kadambari25/river/actions/runs/51611913758), [jscpd](https://github.com/kadambari25/river/actions/runs/51611913678)  
**After-refactoring test run:** [640 passed, type check passed](https://github.com/kadambari25/river/actions/runs/51611913714)  
**Same checks after merging into `semester-investigation`** (`12e1396593ae9a3b1ac3173f3c5ab807417d001f`): [Ruff](https://github.com/kadambari25/river/actions/runs/51612141701), [jscpd](https://github.com/kadambari25/river/actions/runs/51612141748), [tests](https://github.com/kadambari25/river/actions/runs/51612141760), all successful

**What was changed:** [Four functions](https://github.com/kadambari25/river/blob/218d109dc1c47c4764d399f2c5694972e11f40c5/river/stream/iter_arff.py#L98-L166) were extracted from `iter_arff`: one reads a sparse row, one reads a dense row, and two handle a single sparse value. [The main loop](https://github.com/kadambari25/river/blob/218d109dc1c47c4764d399f2c5694972e11f40c5/river/stream/iter_arff.py#L343-L355) now skips blank and comment lines once and then calls the function for the chosen format.

| Issue / contributor | Before | After | Test / verification result | What does this actually establish? |
|---|---|---|---|---|
| C1 / `kadambari25`: complexity of `iter_arff` | 30 | 8 | 640 tests passed before and after | The function is below Ruff's limit of 10. The highest complexity among the four new functions is 7. |
| C1: Ruff warnings for `iter_arff` | 3 | 0 | Same rules, version and folder | The warnings were not moved into the new functions. |
| Whole `river` folder: Ruff warnings | 165 | 162 | Same rules, version and folder | Only the selected issue changed. |
| Whole `river` folder: copied blocks | 624 (8,437 lines) | 624 (8,437 lines) | Same jscpd settings | **No change.** The repeated checks removed from C1 were too short for jscpd to count. |

**Answers to the original GQM questions:**

- **Q1:** Among the inspected functions, `iter_arff` and `_progressive_validation` are the hardest to understand: both have complexity 30, three times the limit. Long parameter lists are more frequent (100), but the inspected example is easier to understand than its warning suggests. After the refactoring, `iter_arff` has complexity 8 and each file format can be read separately.
- **Q2:** Yes for `iter_arff`. The same skip check existed once per format, and the file was changed 5 times between 0.25.0 and 0.27.0. The skip check now exists once. The delimiter check is still used in two places, but both use one shared definition of the delimiters. For `_progressive_validation`, the repetition is real but intentional, so removing it is not clearly an improvement.

**Conclusion and limits:**

- **Improved:** the two formats are separated, so a contributor who changes one no longer has to work inside the code of the other.
- **Unchanged:** duplication across River (12.62%) and the number of long parameter lists (100).
- **Slightly worse:** the file is 13 lines longer. In an additional local measurement, reading sparse files was about 9% slower because of the extra function calls, while dense files showed no clear difference. This timing was not run on GitHub and varies by machine.
- **Cannot be claimed:** passing tests do not prove identical behavior for every possible file. Lower complexity suggests easier maintenance, but no contributor's time or effort was measured.

### Individual implementation commits - permanent GitHub links

| Contributor / GitHub account | Documented issue | What was refactored? | **Permanent commit link** | PR or GitHub Actions push-run link |
|---|---|---|---|---|
| Kadambari Suresh / `kadambari25` | C1 | `iter_arff` split by Extract Method | https://github.com/kadambari25/river/commit/218d109dc1c47c4764d399f2c5694972e11f40c5 | [Test run for this commit](https://github.com/kadambari25/river/actions/runs/51611913714) |

**Completed template location:** [LAB6_ANALYSIS.md on `semester-investigation`](https://github.com/kadambari25/river/blob/semester-investigation/LAB6_ANALYSIS.md)  
**Template/report commit link:** [history of LAB6_ANALYSIS.md](https://github.com/kadambari25/river/commits/semester-investigation/LAB6_ANALYSIS.md)

**Evidence preservation note:** The downloadable reports in GitHub Actions expire after 30 days. Their essential figures are therefore recorded in the tables above.
