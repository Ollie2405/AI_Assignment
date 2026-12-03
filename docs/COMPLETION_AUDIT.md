# Completion audit – CMP-7058A, Group D07

Audit by: 100541060 (with AI assistance). Audit date: 02/12/2026.
Audited code: `origin/main` at commit `e5d2dc4` ("Added/amended file headers", 02/12/2026), fetched 02/12/2026 20:55.
Specification: `Coursework_Specification_{001}.pdf` in the repository (Part 1 Tasks 1–3, Part 2 Tasks 4–9, deliverables, marking scheme).

Method: every status below was decided by **running** the code in a separate scratch copy of `origin/main` (Python 3.12.16, NumPy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1, MediaPipe 1.2.3), not by reading commit messages. Nothing in the original working folder was edited during the audit.

## 0. Task numbering

The group chat and the hand-over notes number the ASL tasks one higher than the brief. This audit uses the **brief's** numbers:

| Group-chat name | Brief task | Content |
|---|---|---|
| "Task 7 – clean.py → preprocess.py → feature_engineering.py" | **Task 6** | cleaning, pre-processing, feature engineering |
| "Task 8 – model training, models/random_forest.pkl" | **Task 7** | training and optimising the classifiers |
| "Task 9" | **Task 8** (HCI deployment, `a3_advGame.py`) and **Task 9** (A1 poster) | the brief's Task 9 is the poster; the remaining code task is Task 8 |

## 1. Requirement table

Statuses: COMPLETE AND VERIFIED · IMPLEMENTED BUT NOT VERIFIED · PARTIALLY COMPLETE · NOT STARTED · BLOCKED BY MISSING REQUIREMENT/DEPENDENCY

### Part 1 – Hinger game

| Requirement | Current status | Evidence found | Missing work | Files involved | Test required |
|---|---|---|---|---|---|
| 1 `State` class, `grid` instance variable, initialiser (1.1) | IMPLEMENTED BUT NOT VERIFIED | `State(grid)` used by every tester; testers exit 0 on Python 3.10 and 3.12 | method-level regression tests | `a1_state.py` | unit tests on s1/s2/s3 of Figure 1.1 |
| 1.2 `__str__` (matrix without borders) | IMPLEMENTED BUT NOT VERIFIED | tester prints s1 as five rows of digits | test of exact output | `a1_state.py` | compare `str(s1)` with Figure 1.1 |
| 1.3 `move(letter)` only when legal | IMPLEMENTED BUT NOT VERIFIED | branch tester: move on empty cell / 'Z' returns False, legal move True | regression test | `a1_state.py` | legal, empty-cell and 'Z' moves |
| 1.4 `successors()` generator | IMPLEMENTED BUT NOT VERIFIED | 11 legal moves found for s1 (11 active cells) | regression test | `a1_state.py` | count + original state unchanged |
| 1.5 `numRegions()` / 1.6 `numHingers()` | IMPLEMENTED BUT NOT VERIFIED | probe: hingers of s1 are G (1,1) and M (2,2), consistent with Figure 1.1 | regression test | `a1_state.py` | s1 → 2 regions; M is a hinger in s2 |
| 1.7 utility methods | COMPLETE AND VERIFIED | `neighbours`, `move_cost`, `move_bonus`, `is_hinger`, `successors_with_moves` used by agent and game | – | `a1_state.py` | covered by game tests |
| 1.8 `tester()` runs only when executed directly, creates `sa` = s1 | IMPLEMENTED BUT NOT VERIFIED | `if __name__ == "__main__": tester()` present | check the instance is named `sa` as the brief asks | `a1_state.py` | run `python a1_state.py` |
| 2 `Agent` instance variables `name` and **`modes` list** containing 'minimax' and 'alphabeta' | PARTIALLY COMPLETE | `Agent` has `name` and a single `mode` (enum `Mode`); **no `modes` list** | add `modes` list without breaking `Agent(name, mode)` calls | `a2_agent.py` | `'minimax'`, `'alphabeta'` in `agent.modes` |
| 2.1 initialiser with **optional** `name`, default = group name | PARTIALLY COMPLETE | `__init__(self, name, mode)` – both required | default `name="D07"` (and default mode) | `a2_agent.py` | `Agent()` works, `Agent().name == "D07"` |
| 2.2 `__str__` | COMPLETE AND VERIFIED | prints "D07 is on mode Mode.MCTS" | – | `a2_agent.py` | – |
| 2.3 `next_move(state, mode)` → legal letter, `None` if no move, **best strategy as default mode** | PARTIALLY COMPLETE | returns legal letters; `None` when no move; **no default value** for mode; parameter named `Mode` shadows the enum | default mode; accept the strings in `modes` | `a2_agent.py`, `a3_game.py` | legal move for every mode; `None` on empty board |
| 2.4 supporting methods | COMPLETE AND VERIFIED | `minimax`, `alphabeta` (+ helper), `evaluate`; alpha-beta picks the hinger M on s1 | – | `a2_agent.py` | – |
| 2.5 `tester()` | COMPLETE AND VERIFIED | `python a2_agent.py` exit 0 (3.10, 3.12) | – | `a2_agent.py` | – |
| **2.6\* advanced strategy (e.g. MCTS)** | PARTIALLY COMPLETE (implemented with defects) | `Mode.MCTS`, `MonteCarloSearch`, `MonteNode` added 02/12 by gmj26zzu. **Probe:** on s1, s2 and a 5-cell line MCTS chose the **first legal move in 60/60 searches**; root had **1 child after 1,000 iterations**; `next_move` runs only **4** iterations; rewards ignore the scores of the moves inside the tree | fix selection (only descend into fully expanded nodes), score the tree moves, normalise the reward (win/draw/loss), use enough iterations in `next_move` | `a2_agent.py` | legal moves; prefers hinger/winning moves; repeated simulations; runtime |
| 3 `play(state, agentA, agentB)`, `None` = human | COMPLETE AND VERIFIED | tester: AI v AI, human via `input()` | – | `a3_game.py` | regression |
| 3.1 alternate turns · 3.2 win → (name, score), draw → `None` · 3.3 illegal move → opponent wins | COMPLETE AND VERIFIED | tester tests 1–3 produce the expected results | – | `a3_game.py` | regression incl. draw |
| 3.a `tester()` | COMPLETE AND VERIFIED | `python a3_game.py` exit 0 (3.10, 3.12) | – | `a3_game.py` | – |
| **3.b\* extra features** (time limit, time used, move count, history file/replay, GUI) | NOT STARTED | `play()` has none of the listed features | implement time tracking + optional per-turn limit, move counter, move-history file and replay | `a3_game.py` | regression + feature tests |

### Part 2 – ASL recognition

| Requirement | Current status | Evidence found | Missing work | Files involved | Test required |
|---|---|---|---|---|---|
| 4 own dataset: 10 images × 26 letters × 4 members, 256×256, `{ID}_{letter}_{n}.jpg`, one folder per letter | IMPLEMENTED BUT NOT VERIFIED | `ASL_photos/dataset/A..Z/` holds **1,043** images (4 × 260 + 3 extra, reported in the group chat for D, H, Z) | confirm image size/naming automatically; decide about the 3 extras | `ASL_photos/dataset/`, `ASL_photos/prepare_images.py` | size + name check over all files |
| 5 MediaPipe 21 landmarks → 63 values; failed detection → 63 zeros | COMPLETE AND VERIFIED | `asl_landmarks.csv`: 1,043 rows, 6 `failed` rows | – | `landmark_extraction.py`, `data/landmarks/asl_landmarks.csv` | – |
| 6 data analysis (class distribution, feature ranges) | COMPLETE AND VERIFIED | `clean.py` prints both; `class_distribution.png` | – | `supervised_learning_model/clean.py` | – |
| 6 cleaning: noise, duplicates, outliers | COMPLETE AND VERIFIED | re-run: 6 failed removed → 1,037; 0 duplicates; 3 extreme outliers removed, 5 kept after manual review → 1,034 | – | `clean.py`, `preprocess.py` | re-run reproduces files |
| 6 position/size normalisation, label encoding | COMPLETE AND VERIFIED | wrist = (0,0,0) and hand size = 1 for every row; `label_id` A=0…Z=25 consistent | – | `preprocess.py` | – |
| 6 feature engineering (12 distances, Fisher score, wrist dropped after use) | COMPLETE AND VERIFIED | 72 features = 60 coordinates + 12 distances; `prepare_features()` matches the table; `feature_importance.png` | – | `feature_engineering.py` | `prepare_features` = table row for all rows |
| 6 pipeline reproducibility (run order clean → preprocess → feature_engineering) | COMPLETE AND VERIFIED | **re-running the three scripts reproduces `asl_landmarks_step1.csv`, `asl_landmarks_preprocessed.csv` and `asl_landmarks_clean.csv` exactly** (1,034 × 76 columns, 72 features, 0 NaN, 0 duplicate rows) | – | 3 scripts + 3 CSVs | re-run in test |
| 7 `knn.py` from scratch, standard library only | COMPLETE AND VERIFIED | imports: math, collections, csv, random, time, pathlib | – | `supervised_learning_model/knn.py` | import check |
| 7 kNN accepts the same data / same metrics as other classifiers | COMPLETE AND VERIFIED | `fit/predict/score` on the same arrays; all classifiers scored by the same `evaluate()` | – | `training_and_optimisation.py` | – |
| 7 split + justification | COMPLETE AND VERIFIED | stratified 80/20, seed 42, explained in comments; 827/207, no overlap | – | `training_and_optimisation.py` | – |
| 7(a) metrics + justification | COMPLETE AND VERIFIED | accuracy + macro F1, justified in `evaluate()` docstring | – | same | – |
| 7(b) ≥ 2 hyperparameters, 5-fold CV | COMPLETE AND VERIFIED | kNN k × metric; DT max_depth × min_samples_leaf; RF n_estimators × max_depth | – | same | – |
| 7(c) default baseline vs best (CV) | COMPLETE AND VERIFIED (console only) | printed, not saved | save the numbers (see 7(g)) | same | – |
| 7(d) retrain on whole training set, report | COMPLETE AND VERIFIED (console only) | printed | – | same | – |
| 7(e) save best configuration | COMPLETE AND VERIFIED | `models/random_forest.pkl` (RF, 100 trees, max_depth 20), `decision_tree.pkl`, `knn.pkl`; load in scikit-learn 1.9.1 without version warning; 72 features; classes 'A'…'Z'; stored kNN training set = the 827 training rows (no leakage) | – | `models/` | reload + predict |
| 7(f) test-set evaluation | COMPLETE AND VERIFIED | **reproduced**: RF accuracy 0.9469, **macro F1 0.9454**; kNN 0.8986 / 0.8968; DT 0.8647 / 0.8626 | – | – | reproduce in test |
| **7(g) visuals** (tables, plots, confusion matrices: class distribution, default vs tuned, settings tested, train vs test) | NOT STARTED | `training_and_optimisation.py` produces no figures or tables | add plots + saved tables to `training_and_optimisation.py` | same | outputs exist |
| **7(h) report optimisation approach, compare, justify best** | PARTIALLY COMPLETE | best (RF) stated only in a commit message; RF is the best of the three on the test set (macro F1 0.945); CV comparison printed but not saved | save CV comparison; justify RF from CV, not test | same, README/docs | – |
| **8 HCI deployment: `a3_advGame.py`, model kept in memory, `get_move()` from stored image or camera, same preprocessing, letter → Hinger move, integrated in game loop** | NOT STARTED | no `a3_advGame.py` on any branch | implement and test | new `a3_advGame.py`; reuses `landmark_extraction.py`, `feature_engineering.prepare_features`, `models/random_forest.pkl`, `a3_game.py` | image-mode game, letter mapping, errors |
| **9 A1 poster, PowerPoint, PDF named `D07.pdf`, ≤ 10 MB, ≤ 450 body words** | PARTIALLY COMPLETE | `D07 Academic Poster.pptx` (84.1 × 59.4 cm): title/authors, Overview, Method, two figure groups done; **Results and Conclusions = "Sample text"**; Method contains "evaluated by ___", says the classifier was **kNN** (best is RF) and has the typo "Americal" | complete Results, Conclusions (+ references); correct Method; export `D07.pdf` | `D07 Academic Poster.pptx` | word count, file size, every number traced to output |

### Constraints and deliverables

| Requirement | Current status | Evidence found | Missing work | Files involved | Test required |
|---|---|---|---|---|---|
| Header (group + all IDs) in every `.py` | IMPLEMENTED BUT NOT VERIFIED | present in a1/a2/a3 and the 5 `supervised_learning_model` scripts (several say "for Task 2"/"Task 1" although they belong to Tasks 6/7) | check `landmark_extraction.py`, `ASL_photos/prepare_images.py`; correct task labels | all `.py` | automated header check |
| Part 1 libraries: standard library (+ Matplotlib, Pygame) | COMPLETE AND VERIFIED | a1/a2/a3 import only `enum`, `math`, `random` and each other | – | – | import check |
| Python 3.12 | COMPLETE AND VERIFIED | all testers run on 3.12.16 | – | – | – |
| `README.md` with instructions to run the code | PARTIALLY COMPLETE | README describes Hinger rules only | set-up, pipeline, training, game, Task 8, tests | `README.md` | follow it from a fresh environment |
| `D07_code.zip` (all `.py` + extracted feature data) | NOT STARTED | – | build at submission time (`*.zip` is git-ignored) | – | zip contents check |
| Presentation slides | PARTIALLY COMPLETE | `DO7 Presentation.pptx`: 13 slides, mostly headings/placeholders; slides 8–9 describe the **old image-pixel** pre-processing that was removed | complete with current pipeline and results (filename uses letter "O") | `DO7 Presentation.pptx` | – |
| Poster PDF ≤ 10 MB | NOT STARTED | – | export after completion | `D07.pdf` | size check |

## 2. Other findings

* **Hand-over note vs repository:** the note says `landmark_preprocessing.py` "was retained as a backup"; commit `0c7f91c` ("remove old landmark_preprocessing.py") deleted it from `main` (it remains in Git history).
* **Import paths:** `feature_engineering.prepare_features()` does `from preprocess import ...` and `models/knn.pkl` pickles the class `knn.KNN`; both need `supervised_learning_model/` on `sys.path` (Task 8 must add it).
* **Model compatibility:** the pickles load without warnings in scikit-learn 1.9.1; other versions may warn or fail – re-run `training_and_optimisation.py` in that case.
* **Duplicate local work:** an earlier local Task 7 by 100541060 (`knn.py`, `training_and_optimisation.py`, `test_task7.py`, `models/*.pkl`, `data/training_results/` in the original folder) was never committed. Doaa's Task 7 on `main` is the group's version; the local copy is not part of the completion branch. Its untracked `models/*.pkl` share names with `main`'s models, which is why a separate worktree is used.
* **Independent cross-check of Task 7:** the earlier local run (same split, seed 42) also obtained RF test macro F1 0.9454 and found an RBF-SVM with higher CV and test scores (CV macro F1 0.959, test 0.970). Not required by the brief (3 classifiers already present); recorded as an optional improvement.
* **3 extra images** (D, H, Z have 41–42) and 2 images with two detected hands (`Z/100423557_Z_10.jpg`, `_12.jpg`) were flagged in the group chat; they passed the Task 6 cleaning (largest hand used).

## 3. Priority order for the remaining work

1. Brief Task 8 – `a3_advGame.py` (required, not started).
2. Agent requirements 2–2.3 (`modes` list, default name, default mode) – required, small.
3. Task 7(g)/(h) evidence – required plots, tables and justification.
4. 2.6\* MCTS defects (starred; implemented but not working).
5. 3.b\* extra game features (starred; not started).
6. Poster Results/Conclusions + Method correction, PDF export (Task 9).
7. Tests, `docs/FINAL_TEST_REPORT.md`, README instructions, submission checklist.

---

# Update after the completion work (03/12/2026)

Work done on branch `completion-100541060` (separate worktree `AI_Assignment_completion`, based on `origin/main` `e5d2dc4`). Evidence: `docs/FINAL_TEST_REPORT.md` (60 automated tests + scripted checks).

## Final status

| Requirement | Status now | What was done / evidence |
|---|---|---|
| Task 1 State (1.1–1.8) | COMPLETE AND VERIFIED | regression tests on Figure 1.1 (regions, hinger, costs, bonuses, moves, successors); tester now names the s1 instance `sa` (1.8a) |
| Task 2 Agent (2–2.5) | COMPLETE AND VERIFIED | `modes` list, `Agent()` defaults to `D07` + alpha-beta, `next_move(state, mode='alphabeta')` accepts names or `Mode`; tested |
| Task 2.6\* MCTS | COMPLETE AND VERIFIED | selection only through fully expanded nodes, scores carried in the tree, win/draw/loss reward, 1,000 iterations in `next_move`; 9 tests; v random 60/60, v alpha-beta 13–17 |
| Task 3 game (3.1–3.3, tester) | COMPLETE AND VERIFIED | unchanged behaviour confirmed by tests |
| Task 3b\* extra features | COMPLETE AND VERIFIED | move counter, time used per player, optional time limit, JSON move history + `replay()` |
| Task 4 dataset | COMPLETE AND VERIFIED | 1,043 images, all 256 × 256, valid names, correct folders (D 41, H 41, Q 39, Z 42, others 40) |
| Task 5 landmarks | COMPLETE AND VERIFIED | re-extraction reproduces detections (1,037/1,043) and landmarks (≤ 6.3 × 10⁻⁴) |
| Task 6 | COMPLETE AND VERIFIED | pipeline re-run reproduces all values; 4 tests |
| Task 7 (a)–(f) | COMPLETE AND VERIFIED | saved models reproduce RF 0.9469 / 0.9454; no leakage |
| Task 7 (g) visuals | COMPLETE AND VERIFIED | `training_and_optimisation.py` now saves 9 figures + 9 tables in `data/training_results/` |
| Task 7 (h) comparison | COMPLETE AND VERIFIED | best chosen by CV (RF 0.939 ± 0.012), written to `data/training_results/summary.md` |
| Task 8 `a3_advGame.py` | COMPLETE AND VERIFIED (live camera not tested) | model loaded once, `get_move()` from image file or camera snapshot, same MediaPipe + `prepare_features()`, letter → move, integrated with `a3_game.play()`; 17 tests; 196/207 held-out photos correct end to end |
| Task 9 poster | PARTIALLY COMPLETE | content complete (Method corrected, Results, Conclusions, References, Figures 2–3, stock image removed, 363 words); **PDF export `D07.pdf` to be done in PowerPoint** |
| Presentation slides | IMPLEMENTED BUT NOT VERIFIED | all 13 slides filled with the current pipeline and results (old pixel-preprocessing slides replaced); to be rehearsed by the group |
| README | COMPLETE AND VERIFIED | set-up, run order, demo, tests; commands checked |
| Headers in every `.py` | COMPLETE AND VERIFIED | 15/15 files; headers added to `landmark_extraction.py` and `ASL_photos/prepare_images.py`; wrong task labels corrected |
| `D07_code.zip` | NOT STARTED | build at submission (see checklist) |

## Who did what

From the Git history of `origin/main` (Git user names) and this branch:

* Tasks 1–5, the Task 6 pipeline, the Task 7 classifiers and models, the MCTS agent and the poster's Overview/Method: group members (`Ollie2405` repository; commits by Doaa Abulatifa, gmj26zzu, Retro468, Mohd Atif). Task 6 was split into `clean.py` / `preprocess.py` / `feature_engineering.py` by gmj26zzu and corrected by Doaa Abulatifa; Task 7 (`supervised_learning_model/knn.py`, `training_and_optimisation.py`, `models/`) is by Doaa Abulatifa; MCTS by gmj26zzu.
* Completion work on this branch (100541060, with AI assistance): the audit; `a3_advGame.py` (Task 8); the Agent API changes; the MCTS fixes; the Task 3b features; the Task 7(g)/(h) outputs added to the existing training script; the headers; the tests; the poster Results/Conclusions/figures and Method correction; the slide content; the README instructions; this report.

## Submission checklist (brief: Deliverables)

- [ ] Export the poster from PowerPoint as **`D07.pdf`** (File > Save As > PDF) and check it is ≤ 10 MB and readable at A1.
- [ ] Check the live camera on the demo PC: `python a3_advGame.py` → RETURN → sign → SPACE.
- [ ] Build **`D07_code.zip`** with all `.py` files, `README.md` and the extracted feature data. First delete any `__pycache__` folders (Git ignores them, a zip would not), then in PowerShell from the project folder:
      `Compress-Archive -Path *.py, README.md, hand_landmarker.task, supervised_learning_model, tests, models, ASL_photos\prepare_images.py, docs\poster\make_poster_figure.py, data\landmarks\asl_landmarks.csv, data\landmarks\asl_landmarks_clean.csv -DestinationPath D07_code.zip`
- [ ] Submit the collected data (`ASL_photos/dataset`), the presentation slides (`DO7 Presentation.pptx` – the file name uses the letter O) and the poster PDF on Blackboard; GitHub link optional.
- [ ] Every group member can explain their part at the inspection (week 12).
