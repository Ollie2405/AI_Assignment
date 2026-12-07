# Hinger with Sign Language – Group D07

CMP-7058A Artificial Intelligence, University of East Anglia
Doaa Abulatifa, Oliver Crisp, Matthew Chittock, Arif Mohammed (student IDs 100440269, 100429050, 100423557, 100541060)

* **Part 1** – the Hinger board game and an AI agent (Minimax, Alpha-beta and, as an extension, Monte Carlo Tree Search).
* **Part 2** – recognising the 26 American Sign Language (ASL) letters from hand photos with MediaPipe and supervised learning, and using them to play Hinger.

Run every command from this folder. All paths in the code are relative to it.

---

## Project structure

| Path | What it is | Task |
|---|---|---|
| `a1_state.py` | `State`: board, neighbours, regions (BFS), hingers, moves, successors, cost and bonus | 1 |
| `a2_agent.py` | `Agent`: Minimax, Alpha-beta, Monte Carlo Tree Search | 2 |
| `a3_game.py` | `play()`: game loop, scores, winner/draw, illegal moves, Z; time limit, move history, human player | 3 |
| `compare_search.py` | Experiment: Minimax vs Alpha-beta vs MCTS (states searched, time, matches) | 2–3 |
| `ASL_photos/dataset/A..Z/` | **Collected data**: 1,043 photos, 256 × 256, `{ID}_{letter}_{n}.jpg` | 4 |
| `ASL_photos/prepare_images.py` | Pads and resizes our photos to 256 × 256 | 4 |
| `ASL_photos/unseen_test_photos/` | Extra webcam photos (not in the dataset) to try the game | 8 |
| `landmark_extraction.py` | MediaPipe Hand Landmarker: 21 landmarks (x, y, z) per photo | 5 |
| `hand_landmarker.task` | MediaPipe model file used by Tasks 5 and 8 | 5, 8 |
| `supervised_learning_model/clean.py` | Removes photos with no hand detected | 6 |
| `supervised_learning_model/preprocess.py` | Normalisation (wrist + hand size) and outlier removal | 6 |
| `supervised_learning_model/feature_engineering.py` | 12 fingertip distances → final 72 features | 6 |
| `supervised_learning_model/knn.py` | k-NN written from scratch (standard library only) | 7 |
| `supervised_learning_model/training_and_optimisation.py` | Trains, tunes and compares k-NN, Decision Tree, Random Forest | 7 |
| `data/landmarks/` | `asl_landmarks.csv` (raw landmarks) → … → `asl_landmarks_clean.csv` (**final features**), plus visualisations | 5–6 |
| `data/preprocessing_figures/`, `data/training_results/` | Figures and result tables | 6–7 |
| `models/` | Saved classifiers (`random_forest.pkl` is used by the game) | 7 |
| `a3_advGame.py` | Play Hinger with hand signs (photo or camera) | 8 |
| `gui.py` | Optional desktop interface for the game (Tkinter) | 8 |
| `tests/` | Automated tests for Parts 1 and 2 | – |
| `docs/LANDMARK_EXTRACTION.md` | How the landmark extraction (Task 5) works and how to run it | 5 |
| `D07 Presentation.pptx`, `D07 Academic Poster.pptx`, `D07.pdf` | Slides, poster (PowerPoint) and poster PDF | 9 |
| `AI_Documentation.md` | How we used AI tools | – |

---

## 1. Set up (Python 3.12)

```
python -m venv .venv
.venv\Scripts\activate                     (Windows; on macOS/Linux: source .venv/bin/activate)
python -m pip install "numpy<2" pandas scikit-learn matplotlib pillow mediapipe opencv-python
```

On the lab PCs, use the `AI-CW` conda environment from Appendix A of the brief and add `python -m pip install pandas scikit-learn pillow`.
The saved models in `models/` were made with scikit-learn 1.9.1. With another version, re-run step 6 of Part 2.

## 2. Part 1 – Hinger (Tasks 1–3)

```
python a1_state.py        # Task 1 tester: regions, hingers, moves, successors on State s1
python a2_agent.py        # Task 2 tester: move chosen by Alpha-beta, Minimax and MCTS
python a3_game.py         # type "tester" (AI v AI, illegal move, Z) or "game" (you v the AI)
python compare_search.py  # experiment: Minimax v Alpha-beta v MCTS
```

* `Agent(name, mode)` with `mode` = `Mode.MINIMAX`, `Mode.ALPHABETA` or `Mode.MCTS`. Minimax and Alpha-beta search 4 moves ahead; MCTS runs 1,000 iterations.
* `play(state, agentA, agentB, time_limit=60, human_name=None, history_file=None)` – a player given as `None` is a human. `time_limit=None` removes the time limit. Each game's moves are saved in `match_history/` (or in `history_file`).

## 3. Part 2 – ASL recognition (Tasks 4–7), in this order

| Step | Task | Command | Output |
|---|---|---|---|
| 1 | 4 | photos already in `ASL_photos/dataset/A..Z/` | – |
| 2 | 5 | `python landmark_extraction.py` | `data/landmarks/asl_landmarks.csv` (1,043 rows) |
| 3 | 6 | `python supervised_learning_model/clean.py` | `asl_landmarks_step1.csv` (1,037) |
| 4 | 6 | `python supervised_learning_model/preprocess.py` | `asl_landmarks_preprocessed.csv` (1,034) |
| 5 | 6 | `python supervised_learning_model/feature_engineering.py` | `asl_landmarks_clean.csv` (1,034 × 72 features) |
| 6 | 7 | `python supervised_learning_model/training_and_optimisation.py` | `models/*.pkl`, `data/training_results/` (about 4–5 minutes) |

`data/training_results/summary.md` explains the tuning and why the Random Forest is the best classifier (CV macro F1 0.939, test accuracy 0.947).
Step 6 with `--no-save-models` re-creates the tables and figures without overwriting the saved models.

## 4. Task 8 – playing with hand signs

```
python a3_advGame.py                                   # you (hand signs) v the D07 agent
python a3_advGame.py --images ASL_photos/dataset/M/100423557_M_1.jpg ASL_photos/dataset/Y/100423557_Y_1.jpg --no-confirm --no-preview
python a3_advGame.py --recognise ASL_photos/unseen_test_photos   # recognise photos only
python a3_advGame.py --tester                          # two short scripted games
python a3_advGame.py --help                            # opponent, board, camera, time limit, history ...
python gui.py                                          # optional desktop interface
```

On your turn, type the file name of a photo, or press RETURN to open the camera: show the sign and press SPACE or ENTER (ESC cancels). Letters A–Y are board cells; Z ends the game (the player who plays Z loses).
Camera tips: `--camera-index 1` chooses another camera (on a Mac, an iPhone can take camera 0 through Continuity Camera); `--flip-camera` mirrors the image.

## 5. Tests

```
python -m unittest discover -s tests              # Part 1, Tasks 6–7 and Task 8 (about 1 minute)
```

The Task 8 tests include an end-to-end check: the 207 raw test photos go through the game's own pipeline and give the same accuracy as in training (0.947), with the features matching for all 207 images.

## 6. Libreries Used

 - NumPy
 - MediaPipe
 - Sckit-Learn
 - OpenCV
 - Pillow
 - Pickle
 - TKinter
 - Path

## 7. How to Run the game

Main Game - to run the game you will run the `gui.py` in order to interact with a graphical interface
Terminal Based Game - run `a3_advGame.py` to interact with a terminal style version of the game 

## 8. Use of AI tools

See `AI_Documentation.md`.

