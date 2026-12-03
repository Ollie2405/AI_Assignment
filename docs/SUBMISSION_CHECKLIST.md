# Submission checklist – CMP-7058A, Group D07

Deadline: **7 December 2026, 15:00**, on Blackboard. Branch `completion-100541060`, checked 03/12/2026.

## What the brief asks for, and where it is

| # | Deliverable (brief) | File(s) in the project | Status |
|---|---|---|---|
| 1 | Source code, every `.py` with a header (group, IDs) | Part 1: `a1_state.py`, `a2_agent.py`, `a3_game.py`; Part 2: `ASL_photos/prepare_images.py` (Task 4), `landmark_extraction.py` (Task 5), `supervised_learning_model/clean.py`, `preprocess.py`, `feature_engineering.py` (Task 6), `supervised_learning_model/knn.py`, `training_and_optimisation.py` (Task 7), `a3_advGame.py` (Task 8); additional Task 7 study `task7_100541060/knn.py`, `training_and_optimisation.py`; `docs/poster/make_poster_figure.py` | Ready: 18/18 `.py` files have the header |
| 2 | Collected data (Task 4) | `ASL_photos/dataset/A..Z/` – 1,043 images, 256 × 256, `{ID}_{letter}_{n}.jpg` (14 MB) | Ready. Note: D 41, H 41, Z 42, Q 39 images (others 40) |
| 3 | Extracted feature data (Task 5–6) | `data/landmarks/asl_landmarks.csv` (raw, 1,043 rows) and `data/landmarks/asl_landmarks_clean.csv` (1,034 × 72 features); intermediate `asl_landmarks_step1.csv`, `asl_landmarks_preprocessed.csv` | Ready |
| 4 | Trained models (Task 7 → Task 8) | `models/random_forest.pkl` (used by Task 8), `models/knn.pkl`, `models/decision_tree.pkl`; study models in `models/task7_100541060/` (SVM best) | Ready; load with scikit-learn 1.9.1 |
| 5 | Evaluation results (Task 7 g/h) | `data/training_results/` (group Task 7, `summary.md`: RF best) and `data/training_results/task7_100541060/` (study, `summary.md`: SVM best) | Ready |
| 6 | Poster, PowerPoint | `D07 Academic Poster.pptx` – A1 landscape (84.1 × 59.4 cm), 271 body words (≤ 450), title 100 pt, body 35 pt, captions 20 pt | Ready |
| 7 | Poster PDF `D07.pdf`, ≤ 10 MB | `D07.pdf` – 1 page, A1, 0.28 MB, both figures embedded | Ready (font substituted on this PC, see below) |
| 8 | Presentation slides | `DO7 Presentation.pptx` (13 slides; the file name uses the letter O) | Ready; claims checked against the code |
| 9 | `README.md` with run instructions | `README.md` – set-up, run order (Tasks 1–8), Task 8 demo, tests, documents, Task 7 study | Ready; every command checked to exist |
| 10 | Documentation | `LANDMARK_EXTRACTION.md`, `task7_100541060/TRAINING_AND_OPTIMISATION.md`, `docs/COMPLETION_AUDIT.md` | Ready |
| 11 | Test report | `docs/FINAL_TEST_REPORT.md` – 113 automated tests pass (60 in `tests/` + 53 in `task7_100541060/`) | Ready |
| 12 | `D07_code.zip` (code + README + extracted features) | built from Git, see below | **To do at submission** |
| 13 | GitHub link | `Ollie2405/AI_Assignment` | Optional |

## Steps left before submitting

- [ ] **Merge and push** this branch (after the group has reviewed it), so the submitted code matches the repository.
- [ ] **Build `D07_code.zip`** from the committed files only (no `__pycache__`, no untracked files), from the project folder:

  ```powershell
  git archive --format=zip -o D07_code.zip HEAD -- README.md "*.py" supervised_learning_model task7_100541060 tests models hand_landmarker.task ASL_photos/prepare_images.py docs data/landmarks/asl_landmarks.csv data/landmarks/asl_landmarks_clean.csv
  ```

- [ ] **Upload on Blackboard:** `D07_code.zip`, `ASL_photos/dataset` (zipped), `DO7 Presentation.pptx`, `D07.pdf`.
- [ ] **Declare AI use.** The brief's AI policy is AMBER: AI may help with coding skills and debugging, any use must be declared, and failing to declare it counts as misconduct. `docs/COMPLETION_AUDIT.md` ("Who did what") lists the work done with AI assistance; check with the group that this is complete and accurate, and confirm with the module organiser if any of it goes beyond what the policy allows.
- [ ] **Live camera check** on the demo PC (not testable here): `python a3_advGame.py` → RETURN → show a sign → SPACE. Use `--camera-index 1` or `--flip-camera` if needed.
- [ ] **Poster font:** `D07.pdf` was exported on a PC without the poster's font, so PowerPoint used a similar sans-serif font. Re-export (File > Save As > PDF) on a PC that has the font if the exact typeface matters.
- [ ] **Poster wording:** the Method says each member photographed every letter "ten times (1,043 images)"; 4 × 260 = 1,040, and the 3 extra images come from the uneven letters above. Adjust if you want the numbers to add up exactly.
- [ ] **Rehearse the presentation:** AI tools cannot be used in the presentation, and every member must be able to explain their part.
