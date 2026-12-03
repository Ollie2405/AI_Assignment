# Hinger

## Board State and Legal Moves
- 5x5 board
- Top left (0,0)
- Each cell is empty or active
- Actives contains one counter
- Cells are defined as adjacent if max | (0,1) (0,2) => max{|0-0|,|1-2|}=1
- Any direction including diagonal

## The Omega Region

- Active region is a connected set of active cells
- Denoted by omega region
connected by active cells
- All active cells adjacent to any cell are included


## The Hinger Cell

Hinger is a counter that when removed breaks up an omega region
- hinger is a special active cell
only one counter and when a move is made the cell becomes empty and number of active regions increase by one or more

## Rules

- In Hinger, a single legitimate move consists of removing one counter from an active cell. Each board position is associated with a unique letter from ‘A’ to ‘Y’, representing the corresponding move.
- The game is played by two players who take turns removing one counter from the board until a player declare the end of the game or all counters are removed.
- The cost of a move is the number of active cells adjacent to (i,j).
he bonus awarded for a move on cell (i,j) is 100 points if the cell (i,j) is a hinger at the time the move is made; otherwise, the bonus is 0
points.
- Each player is assigned 100 points at the start, every move deducts points
a player's final score is calculated as: Final Score = 100 + (total bonuses)−(total costs).
- The player who plays ‘Z’ loses the game immediately. Otherwise, once all counters have been removed from the board, the game ends and the player with the higher score wins the game. 
- If both players have the same score, the game is declared a draw.
- Z is forfeit => not a move on the board

---

# How to run the project (CMP-7058A, Group D07)

Run every command from the project folder (the folder that contains this README). All paths in the code are relative to the project folder.

## 1. Set up the environment (Python 3.12)

```
python -m venv .venv
.venv\Scripts\activate                     (Windows; on macOS/Linux: source .venv/bin/activate)
python -m pip install "numpy<2" pandas scikit-learn matplotlib pillow mediapipe opencv-python
```

On the lab PCs, use the `AI-CW` conda environment from Appendix A of the brief (MediaPipe with NumPy 1) and add `python -m pip install pandas scikit-learn pillow`.
Tested with Python 3.12.16, NumPy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2, MediaPipe 0.10.21 and OpenCV 4.11 (the landmarks were extracted with MediaPipe 1.2.3 on Windows). The saved models in `models/` load with scikit-learn 1.9.1; with another version, re-run step 6 of Part 2 (and section 7 for `models/task7_100541060/`).

## 2. Part 1 – Hinger game (Tasks 1–3)

```
python a1_state.py                 # Task 1 tester (State)
python a2_agent.py                 # Task 2 tester (minimax, alpha-beta, Monte Carlo Tree Search)
python a3_game.py                  # Task 3 tester, incl. the extra features (3b)
python a3_game.py --replay game.json   # replay a saved game move by move
```

`Agent()` defaults to the name `D07` and the best strategy (alpha-beta); `agent.modes` is `['minimax', 'alphabeta', 'mcts']`.
`play(state, agentA, agentB, time_limit=None, history_file=None)`: a player given as `None` is a human. The optional `time_limit` (seconds per move) and `history_file` (JSON) are the Task 3b extra features; the move count and the time used by each player are always shown.

## 3. Part 2 – ASL recognition (Tasks 4–8), in this order

| Step | Task | Command | Output |
|---|---|---|---|
| 1 | 4 | photos already in `ASL_photos/dataset/A..Z/` (1,043 images, 256 × 256) | – |
| 2 | 5 | `python landmark_extraction.py --input ASL_photos/dataset` | `data/landmarks/asl_landmarks.csv` |
| 3 | 6 | `python supervised_learning_model/clean.py` | `asl_landmarks_step1.csv` |
| 4 | 6 | `python supervised_learning_model/preprocess.py` | `asl_landmarks_preprocessed.csv` |
| 5 | 6 | `python supervised_learning_model/feature_engineering.py` | `asl_landmarks_clean.csv` (1,034 × 72 features) |
| 6 | 7 | `python supervised_learning_model/training_and_optimisation.py` | `models/*.pkl`, `data/training_results/` (about 4–5 minutes) |
| 7 | 8 | `python a3_advGame.py` | the hand-sign game |

Step 6 with `--no-save-models` re-creates the tables and figures in `data/training_results/` without overwriting the saved models. `data/training_results/summary.md` explains the optimisation and why the Random Forest is the best classifier.

## 4. Task 8 – playing with hand signs (demonstration)

```
python a3_advGame.py                                   # you (hand signs) v the D07 agent
python a3_advGame.py --images ASL_photos/dataset/M/100423557_M_1.jpg ASL_photos/dataset/Z/100429050_Z_5.jpg
python a3_advGame.py --recognise ASL_photos/dataset/M  # recognise images only
python a3_advGame.py --tester                          # two short scripted games
python a3_advGame.py --help                            # opponent, camera, time limit, history, model ...
```

On your turn, type the file name of a photo, or press RETURN to open the camera: show the sign and press SPACE or ENTER to take the photo (ESC cancels). The recognised letter and its effect are shown before you confirm. Letters A–Y are board cells, Z ends the game (the player who plays Z loses). Use `--camera-index 1` for a second camera, `--no-preview` to take the photo by pressing RETURN in the console, and `--flip-camera` if your camera mirrors the image.

## 5. Tests

```
python -m unittest discover -s tests -v
```

`tests/test_hinger_game.py` (Part 1, standard library only), `tests/test_pipeline_task6_task7.py` (Tasks 6–7) and `tests/test_task8_advgame.py` (Task 8). Results: `docs/FINAL_TEST_REPORT.md`.

The additional Task 7 study (section 7) has its own 53 tests in its folder; run them as a separate command:

```
python -m unittest discover -s task7_100541060 -v
```

## 6. Documents

* `docs/COMPLETION_AUDIT.md` – requirement-by-requirement status against the brief
* `docs/FINAL_TEST_REPORT.md` – what was tested, how, and the results (113 automated tests)
* `docs/SUBMISSION_CHECKLIST.md` – what to submit on Blackboard and the steps left before submitting
* `D07 Academic Poster.pptx` – poster; `D07.pdf` – the poster exported from PowerPoint for submission
* `DO7 Presentation.pptx` – presentation slides

## 7. Additional Task 7 study: four classifiers including SVM (100541060)

`task7_100541060/knn.py` (k-NN from scratch, Python standard library only) and `task7_100541060/training_and_optimisation.py` train, tune (stratified 5-fold cross-validation on the same folds), compare and save k-NN, Decision Tree, Random Forest and SVM on the same Task 6 features (`data/landmarks/asl_landmarks_clean.csv`), and add a leave-one-signer-out check. Method, results and limitations: [task7_100541060/TRAINING_AND_OPTIMISATION.md](task7_100541060/TRAINING_AND_OPTIMISATION.md). It is kept in its own folder because the brief's file names `knn.py` and `training_and_optimisation.py` are also used by the group's Task 7 in `supervised_learning_model/`.

```
python task7_100541060/training_and_optimisation.py     # writes data/training_results/task7_100541060/ and models/task7_100541060/
python -m unittest discover -s task7_100541060 -v       # its 53 tests
```

Its outputs are kept in their own folders so they never overwrite `models/*.pkl` or `data/training_results/` from step 6. In this study the tuned SVM (C = 1000, gamma = 0.001) has the highest CV macro F1 (0.959; test macro F1 0.970), ahead of the Random Forest (0.939; test 0.945). Task 8 (`a3_advGame.py`) uses `models/random_forest.pkl` by default.
