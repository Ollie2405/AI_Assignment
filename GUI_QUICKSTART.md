# HINGER desktop GUI — Nocturne redesign

This update replaces the previous evergreen theme with a dark premium palette:
ink/navy surfaces, electric jade primary actions, warm brass Hinger highlights,
and slate cleared cells. The layout uses compact labels and a responsive board
so labels stay within their cards at laptop-sized 1366 × 768 displays.

## Install the updated GUI

From PowerShell in the project root:

```powershell
Copy-Item .\gui.py .\gui_backup_before_nocturne.py
```

Download the updated `gui.py` from the chat and replace the existing file at:

```text
C:\Users\BEAST\Desktop\AI_Assignment_completion\gui.py
```

Then run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m py_compile .\gui.py
python .\gui.py
```

## ASL move flow

1. Click **START CAMERA**.
2. Show one ASL sign clearly in the camera preview.
3. Click **CAPTURE SIGN** (or **OPEN IMAGE** to select an image).
4. The recognised letter, confidence and move details appear in **MOVE PREVIEW**.
5. If the letter maps to an active cell, click the green **CONFIRM MOVE [letter]** button immediately beside the recognised letter.
6. The move is applied and D07 responds. **RECOGNISE AGAIN** discards the prediction without making a move.

A prediction for an already-cleared cell is shown as unavailable and cannot be
confirmed. A recognised `Z` requires a second confirmation because it forfeits
the match. A low-confidence prediction also asks for confirmation before play.

Manual board clicks remain available. `Ctrl+N` starts a new match, `Ctrl+S`
saves history, `Ctrl+Enter` confirms a valid pending ASL move, and `Esc` stops
the camera.

## Verification

- `python -m py_compile gui.py` passed.
- GUI rendered at a 1366 × 768 laptop viewport without the previous panel overflow.
- Synthetic ASL flow test passed: a valid active-cell prediction enables the
  adjacent confirm button and dispatches the move; a cleared-cell prediction
  disables confirmation and leaves retry available.
- Physical webcam and hand-sign recognition still need to be checked on the
  target Windows laptop.
