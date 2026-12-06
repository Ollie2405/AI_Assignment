# AI Usage Documentation

Each group member lists the AI tools they used, what for, and what they did with the output.

| Prompt | Date used | Summary response | Action taken by user |
|---|---|---|---|
| How can I access the model file path in `a3_advGame.py`? | 2026-12-02 | Provided code to build the model path relative to the script using `Path`. | Used AI-generated code to access the model file path in `a3_advGame.py`. |
| Is there a way to flip the image in opencv ? | 2026-12-03 | Suggested using cv2.flip to mirror the input of the camera. | Implemented suggestion.|
## Doaa Abulatifa (100423557)

| Tool | What AI was used for | What I did with it |
|---|---|---|
| Claude (Anthropic) | Explaining concepts while I revised: BFS and regions, hingers, Minimax, Alpha-beta, MCTS, MediaPipe, normalisation, feature engineering, cross-validation | Used the explanations to understand and present the code |
| Claude | Finding and fixing bugs: MCTS (root expanded only one child, 4 iterations in the game, tree moves' cost/bonus ignored), `a3_game.py` (move numbering, `match_history` path, letter map, `history_file`, `save_history`) | Reviewed each change, ran the testers and the game |
| Claude | Writing `compare_search.py` and updating `tests/test_hinger_game.py` to the current code | Ran them on my computer and checked the results |
| Claude | Figures for the slides, the second version of the poster, and tidying the repository and README | Checked every number against our own results |

All AI output was reviewed, tested and understood by me before submission.

## Mohammed Atif (100541060)

Claude Code (Anthropic) was used for the work on the `completion-100541060` branch, merged into `main` on 4 December (these commits listed Claude as co-author). As recorded in the group's completion audit: "the audit; `a3_advGame.py` (Task 8); the Agent API changes; the MCTS fixes; the Task 3b features; the Task 7(g)/(h) outputs added to the existing training script; the headers; the tests; the poster Results/Conclusions/figures and Method correction; the slide content; the README instructions". Parts of this work were later replaced or changed by the group (for example `a2_agent.py`, `a3_game.py`, the poster and the README).
