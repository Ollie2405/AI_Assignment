# Final test report – CMP-7058A, Group D07

Branch `completion-100541060` (based on `origin/main` `e5d2dc4`), tested 03/12/2026 by 100541060 with AI assistance.
Re-tested after the Task 7 study (100541060, `task7_100541060/`, cherry-picked from `6eb728d`) was integrated: **113 automated tests, all passing** (60 in `tests/` + 53 in `task7_100541060/`).
Every result below was produced by running the command shown; nothing is copied from commit messages.

## Environments

| Where | Python | Libraries | Used for |
|---|---|---|---|
| A. Sandbox on the project PC (Linux VM, files in `AI_Assignment_completion`) | 3.12.16 and 3.10.12 | NumPy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2, MediaPipe 0.10.21, OpenCV 4.11 (headless) | all tests and scripts, except the two long runs below |
| C. Windows 11 project PC, final integrated branch | 3.12.10 | NumPy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2, MediaPipe 0.10.21, OpenCV 4.11.0 (headless), Pillow 13.0.0 | final run of both suites (tests 1a–1c), module testers and the poster PDF export (test 30) |
| B. Cloud workspace (same library versions) | 3.12.3 | NumPy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2 | the full Task 7 training run (≈ 4–5 min) and the MCTS tournament, which exceed the 3-minute limit per command in A |

## Results

| # | Test | What was tested | Command | Expected | Actual | Result |
|---|---|---|---|---|---|---|
| 1 | Full automated suite | all 60 tests in `tests/` (Part 1, Tasks 6–7, Task 8) | `python -m unittest discover -s tests -v` (A, 3.12) | all pass | `Ran 60 tests in 82.8s – OK` | PASS |
| 1a | Integration suite, final branch | the same 60 tests after the Task 7 study was added: Hinger/Agent/MCTS 31, Tasks 6–7 pipeline 12, Task 8 17 | `python -m unittest discover -s tests -v` (C) | all pass | `Ran 60 tests in 213.3s – OK`, none skipped | PASS |
| 1b | Task 7 study suite | 53 tests of `task7_100541060/`: kNN from scratch (standard library only), metrics, tuning, saving/loading, SVM/RF/DT/kNN pipeline, Task 6 `prepare_features()` feeds the saved model | `python -m unittest discover -s task7_100541060 -v` (C) | all pass | `Ran 53 tests in 51.2s – OK`, none skipped | PASS |
| 1c | **Total** | 1a + 1b, run as two commands (both folders contain a `knn.py`, so they are run in separate processes) | – | 113 pass | **113 / 113 passed** | PASS |
| 2 | Part 1 suite on Python 3.10 | State, Agent, MCTS, game, extra features | `python -m unittest discover -s tests -p "test_hinger*.py"` (A, 3.10) | all pass | `Ran 31 tests – OK` | PASS |
| 3 | Module testers | `tester()` of a1/a2/a3 run only when executed | `python a1_state.py`, `python a2_agent.py`, `python a3_game.py` (A, 3.10 and 3.12) | exit 0 | exit 0 for all six runs | PASS |
| 4 | Task 1 rules | Figure 1.1: `str(s1)`, s1 = 2 regions, s3 = 3 regions, M hinger in s2, costs/bonuses of moves Y (2, 0) and M (3, 100), legal/illegal `move()`, successors leave the state unchanged | suite #1 (`TestState`) | as in the brief | as expected | PASS |
| 5 | Agent API (2–2.3) | `Agent()` name `D07`; `modes` contains `'minimax'`, `'alphabeta'` (and `'mcts'`); default mode alpha-beta; legal move or `None` for every mode on 5 boards; board unchanged | suite #1 (`TestAgentAPI`) | as in the brief | as expected | PASS |
| 6 | MCTS before the fix | first-move bias | probe script (A) | – | root had **1 child after 1,000 iterations**; chose the first legal move in **60/60** searches | defect found |
| 7 | MCTS after the fix (2.6\*) | every root move explored; visits add up; child scores follow the cost/bonus rules; terminal and single-move boards; win/draw/loss = 1/0.5/0; reproducible with a seed; runtime; beats a random player; complete games v alpha-beta and minimax | suite #1 (`TestMCTS`) | all pass | all pass; chooses the hinger on s1, s2 and a 5-cell line in 30/30 searches; 0.01–0.92 s per move (1,000 iterations) | PASS |
| 8 | MCTS strength | games on s1, a full board and a ring, both sides | tournament script (B) | MCTS beats random | MCTS v random **60/60**, alpha-beta v random **59/60**, alpha-beta v MCTS **17–13** (30 games) → alpha-beta stays the default "best" strategy | PASS |
| 9 | Task 3 rules | original tester results unchanged (191 / 100 / 100), illegal letters (`?`, `AA`, `''`, `None`, 7), draw → `None`, human via `input()` | suite #1 (`TestGame`) | as before | as before | PASS |
| 10 | Task 3b extra features | move counter, time used, time limit (slow player loses, limit 0 rejected), JSON history (players, start board, moves, result), `replay()` re-checks every move and detects a tampered file | suite #1 + `python a3_game.py --replay game.json` | as designed | as designed | PASS |
| 11 | Task 4 dataset | size, naming, folders | dataset check script (A) | 256 × 256, `{ID}_{letter}_{n}.jpg`, one folder per letter | 1,043 images, all 256 × 256, all names valid and in the right folder; D 41, H 41, Q 39, Z 42, others 40 | PASS (note counts) |
| 12 | Task 5 extraction reproducible | re-extract all 1,043 photos into a temporary folder | `python landmark_extraction.py --input ASL_photos/dataset --output <temp> --no-visualisations` (A) | same detections, same landmarks | 1,037/1,043 detected, same 6 failures; max landmark difference 6.3 × 10⁻⁴ (MediaPipe 0.10.21 v 1.2.3) | PASS |
| 13 | Task 6 pipeline reproducible | `clean.py` → `preprocess.py` → `feature_engineering.py`, twice, in a temporary copy | suite #1 (`TestTask6Pipeline`) | same three CSV files | identical values (tolerance 10⁻¹²) on both runs | PASS |
| 14 | Task 6 data contract | 1,034 rows, 72 features in the order of `prepare_features()`, no missing values or duplicates, 6 failed detections removed, `label_id` consistent; `prepare_features()` reproduces **all** 1,034 rows from the raw landmarks | suite #1 | as stated | as stated | PASS |
| 15 | Task 7 kNN restriction | `knn.py` imports only standard-library modules | suite #1 | standard library only | `math, collections, csv, random, time, pathlib` | PASS |
| 16 | Task 7 saved models | load; 72 features; classes A–Z; no test rows in training (kNN stores exactly the 827 training rows) | suite #1 | as stated | as stated | PASS |
| 17 | Task 7 reported scores | test accuracy / macro F1 of the saved models | suite #1 | RF 0.945 macro F1 (claimed) | **RF 0.9469 / 0.9454**, kNN 0.8986 / 0.8968, DT 0.8647 / 0.8626 | PASS |
| 18 | Task 7 full run, (g)/(h) outputs | baseline CV, grid CV, retrain, test, figures, tables, `summary.md` | `python supervised_learning_model/training_and_optimisation.py` (B) | runs; RF best by CV | best CV macro F1: RF 0.939 ± 0.012, kNN 0.897 ± 0.022 (k = 1), DT 0.849 ± 0.017; 19 files in `data/training_results/` | PASS |
| 19 | Task 7 retraining = saved models | regenerated v committed models on the 207 test images | comparison script (B) | identical | RF and kNN: **207/207 identical**; DT: 202/207 identical, same accuracy 0.8647, macro F1 0.8620 v 0.8626 (tie-breaking differs between scikit-learn builds/OS) | PASS (DT note) |
| 20 | Task 8 tester | two scripted games from held-out test photos | `python a3_advGame.py --tester` (A) | M (hinger) then Z → D07 wins; C (empty) → illegal | M 0.92, Z 0.96, C 0.93 recognised; results `('D07', 100)` twice | PASS |
| 21 | Task 8 end to end | photo → MediaPipe → `prepare_features()` → classifier, all 207 held-out test photos | suite #1 + `python a3_advGame.py --model models/<name>.pkl --recognise <207 photos>` | same as Task 7 | RF **196/207 = 0.947**, kNN 186/207 = 0.899, DT 179/207 = 0.865; agreement with the stored-feature predictions 207/207; no photo without a hand; ≈ 35 ms per photo | PASS |
| 22 | Task 8 model in memory | classifier loaded once per game | suite #1 (`test_model_loaded_once_per_game`) | 1 load | 1 load for a 3-move game | PASS |
| 23 | Task 8 interaction | camera unavailable → retry; missing file → retry; `r` → read again; RETURN → play; scripted images; human second | scripted input to `python a3_advGame.py` + suite #1 | game continues, correct moves | as expected | PASS |
| 24 | Task 8 camera code | snapshot, BGR→RGB, mirror option, camera not opened / frame not read | suite #1 with a simulated camera | recognised / clear error | as expected | PASS |
| 25 | Task 8 errors | missing model; a file that is not a model; wrong feature count; blank image; non-image file | CLI + suite #1 | clear message, no crash | `ERROR: Classifier not found …` (exit 1), `ValueError`, `RecognitionError` | PASS |
| 26 | Headers | group number and all four IDs in every `.py` file | header check script (A) | all files | 18/18 tracked `.py` files on the final branch (headers added to `landmark_extraction.py` and `ASL_photos/prepare_images.py`) | PASS |
| 27 | Poster | file validity, placeholders, word count, layout | `validate.py --original`, text extraction, LibreOffice render | valid, ≤ 450 words, no overflow | validation passed; no placeholder text; 363 words in total (271 in the four sections); render checked | PASS |
| 28 | Presentation | file validity, layout | `validate.py --original`, render | valid, no overflow | validation passed; 13 slides rendered | PASS |
| 29 | Live camera | real webcam, window, SPACE/ENTER | `python a3_advGame.py` on the PC | – | **not tested**: the sandbox has no camera or display | NOT TESTED |
| 30 | Poster PDF | `D07.pdf`, ≤ 10 MB | PowerPoint 16 (Save As PDF, poster opened read-only) (C) | 1 page, A1, ≤ 10 MB | 1 page, 84.1 × 59.4 cm, 0.28 MB, both figures embedded, render checked; 271 body words | PASS |

## Remaining limitations

* **Poster PDF font (test 30):** the poster's font is not installed on PC C, so PowerPoint substituted a sans-serif font in `D07.pdf`. Layout and text are unchanged; re-export on a PC with the font if the exact typeface matters.

* **Live camera (test 29)** must be checked on the PC before the demonstration: `python a3_advGame.py`, press RETURN, show a sign, press SPACE. Use `--camera-index 1` or `--flip-camera` if needed.
* **Task 6 byte-for-byte:** with pandas 3.0.6 the CSVs are written with the shortest float format (e.g. `0.4941569566726684` instead of `0.49415695667266846`); the values are identical, but the files differ as text. The committed files were left unchanged.
* **Decision Tree retraining (test 19)** differs on 5 of 207 test predictions across scikit-learn builds; the Random Forest used by Task 8 is identical.
* **Long runs** (test 18, test 8) were run in environment B because environment A stops a command after 3 minutes; on the PC they run normally.
* **PNG files** written into the project by the file-transfer tool carry an extra metadata chunk (`caBX`, content credentials); the pixels are identical to the generated images. Re-running the scripts writes them without it.
* **Small test set:** about 8 test images per letter, so one mistake changes a letter's recall by 12.5 %.
