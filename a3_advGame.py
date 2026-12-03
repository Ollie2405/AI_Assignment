#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes the hand-sign (ASL) version of the Hinger game for Task 8

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   03/12/2026
"""

"""
Task 8: deploying the trained classifier in a human-computer interface.

The best Task 7 classifier (models/random_forest.pkl) and the MediaPipe Hand
Landmarker are loaded ONCE, when the game starts, and stay in memory for the
whole game. On the human player's turn, get_move():

  1. reads a hand sign from a stored image file, or takes a snapshot from the
     camera (the player types a file name, or presses RETURN for the camera);
  2. extracts the 21 hand landmarks with MediaPipe, with exactly the same
     settings as landmark_extraction.py (Task 5);
  3. turns them into the same 72 features as the training data with
     prepare_features() from supervised_learning_model/feature_engineering.py
     (Task 6: wrist-centred, size-normalised coordinates + 12 distances);
  4. asks the classifier in memory for the letter.

Letters A-Y are the board cells of Figure 1.2 and Z is the special action that
ends the game. The move is then played by a3_game.play() (Task 3), so all the
game rules (costs, hinger bonus, illegal moves, Z, draws) stay in one place.

Run from the project folder:
    python a3_advGame.py                               # you (hand signs) v the D07 agent
    python a3_advGame.py --images img1.jpg img2.jpg    # your moves come from stored images
    python a3_advGame.py --recognise ASL_photos/dataset/M   # only recognise images
    python a3_advGame.py --help
"""

import argparse
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import numpy as np
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
ML_DIR = BASE / "supervised_learning_model"
if str(ML_DIR) not in sys.path:
    # Task 6/7 modules: prepare_features() and the KNN class used by models/knn.pkl
    sys.path.insert(0, str(ML_DIR))

import a3_game                                                     # noqa: E402
from a1_state import State                                         # noqa: E402
from a2_agent import Agent, Mode                                   # noqa: E402
from feature_engineering import prepare_features                   # noqa: E402
from landmark_extraction import (IMAGE_EXTENSIONS, MODEL_FILENAME,  # noqa: E402
                                 LandmarkExtractor)

CLASSIFIER_PATH = BASE / "models" / "random_forest.pkl"   # best Task 7 classifier
LANDMARKER_PATH = BASE / MODEL_FILENAME                    # MediaPipe hand_landmarker.task
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
END_GAME = "Z"                                             # special action, not a board cell
N_FEATURES = 72                                            # 60 coordinates + 12 distances


class RecognitionError(Exception):
    """A hand sign could not be read (no hand found, unreadable file, no camera)."""


@dataclass
class Recognition:
    """The result of reading one hand sign."""
    letter: str                     # 'A'-'Z'
    confidence: Optional[float]     # classifier probability of that letter (None if not available)
    hands_found: int                # hands MediaPipe found (the largest one is used)
    source: str                     # file name or "camera"


# ----------------------------------------------------------------------------
# Classifier and letters
# ----------------------------------------------------------------------------

def load_classifier(path=CLASSIFIER_PATH):
    """Load a classifier saved by Task 7 (supervised_learning_model/training_and_optimisation.py)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Classifier not found: {path}. Run "
                                "supervised_learning_model/training_and_optimisation.py (Task 7) first.")
    try:
        with open(path, "rb") as handle:
            model = pickle.load(handle)    # only load model files you trust
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, IndexError) as error:
        raise ValueError(f"{path} is not a readable saved classifier ({error})") from None
    if not hasattr(model, "predict"):
        raise ValueError(f"{path} does not contain a classifier")
    n_features = getattr(model, "n_features_in_", None)
    if n_features is None and getattr(model, "X_train", None):          # from-scratch kNN
        n_features = len(model.X_train[0])
    if n_features is not None and n_features != N_FEATURES:
        raise ValueError(f"{path} expects {n_features} features, but Task 6 produces {N_FEATURES}")
    return model


def label_to_letter(label):
    """Classifier output -> letter. Accepts letters ('A') or encoded labels (0-25)."""
    if isinstance(label, str) and len(label) == 1 and label.upper() in LETTERS:
        return label.upper()
    try:
        number = int(label)
    except (TypeError, ValueError):
        raise ValueError(f"Unexpected classifier output {label!r}") from None
    if number != label or not 0 <= number < len(LETTERS):
        raise ValueError(f"Unexpected classifier output {label!r}")
    return LETTERS[number]


def describe_move(letter, state):
    """Explain what a recognised letter does on the current board."""
    if letter == END_GAME:
        return "Z = end the game now (the player who plays Z loses)"
    cell = a3_game.find_cell(state, letter)
    if cell is None:
        return f"{letter} is not a board cell (illegal move)"
    row, column = cell
    if state.grid[row][column] == 0:
        return f"{letter} = cell ({row}, {column}), which is EMPTY: an illegal move loses the game"
    bonus = state.move_bonus(row, column)
    return (f"{letter} = cell ({row}, {column}): cost {state.move_cost(row, column)}"
            + (", hinger bonus 100" if bonus else ""))


# ----------------------------------------------------------------------------
# Recogniser: classifier + MediaPipe, loaded once
# ----------------------------------------------------------------------------

class ASLRecogniser:
    """Reads ASL letters from images or camera frames.

    The classifier and the MediaPipe landmarker are loaded in __init__ and
    kept in memory, so every turn only runs detection + prediction (tens of
    milliseconds). Use it as a context manager or call close() at the end.
    """

    def __init__(self, classifier_path=CLASSIFIER_PATH, landmarker_path=LANDMARKER_PATH,
                 min_confidence=0.5, detection_border=0.5, camera_index=0,
                 flip_camera=False, preview=True, camera_factory=None):
        self.classifier = load_classifier(classifier_path)
        landmarker_path = Path(landmarker_path)
        if not landmarker_path.is_file():
            raise FileNotFoundError(f"MediaPipe model not found: {landmarker_path}")
        # Same detector settings as landmark_extraction.py (Task 5): confidence 0.5,
        # detection border 0.5, largest hand used if more than one is found.
        self.extractor = LandmarkExtractor(landmarker_path, min_confidence, detection_border)
        self.camera_index = camera_index
        self.flip_camera = flip_camera      # mirror the captured frame (if your camera mirrors)
        self.preview = preview              # show a live window; False = snapshot on RETURN
        self._camera_factory = camera_factory
        self._camera = None
        self._cv2 = None

    # ---- recognition ----------------------------------------------------

    def recognise_rgb(self, rgb, source="image"):
        """Recognise the letter in one RGB image (height x width x 3, uint8)."""
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 2 or rgb.shape[1] < 2:
            raise RecognitionError(f"Expected an RGB image, got an array of shape {rgb.shape}")
        detection = self.extractor.detect(np.ascontiguousarray(rgb, dtype=np.uint8))
        if detection.points is None:
            raise RecognitionError("MediaPipe found no hand in the image")
        features = prepare_features(detection.points).reshape(1, -1)
        if features.shape[1] != N_FEATURES or not np.all(np.isfinite(features)):
            raise RecognitionError("The hand landmarks could not be turned into features")
        label = self.classifier.predict(features)[0]
        letter = label_to_letter(label)
        confidence = None
        if hasattr(self.classifier, "predict_proba"):
            probabilities = self.classifier.predict_proba(features)[0]
            confidence = float(probabilities[list(self.classifier.classes_).index(label)])
        return Recognition(letter, confidence, detection.hands_found, source)

    def recognise_file(self, path):
        """Recognise the letter in a stored image file (jpg, png, ...)."""
        path = Path(str(path).strip().strip('"')).expanduser()
        if not path.is_file():
            raise RecognitionError(f"Image file not found: {path}")
        try:
            # Loaded exactly like landmark_extraction.py: EXIF orientation, then RGB
            with Image.open(path) as raw:
                rgb = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"), dtype=np.uint8)
        except Exception as error:
            raise RecognitionError(f"Could not read image {path}: {error}") from error
        return self.recognise_rgb(rgb, source=str(path))

    def recognise_camera(self, input_fn=None):
        """Take one photo with the camera and recognise its letter."""
        return self.recognise_rgb(self.capture_frame(input_fn), source=f"camera {self.camera_index}")

    # ---- camera -----------------------------------------------------------

    def _open_camera(self):
        if self._camera is not None:
            return self._camera
        try:
            import cv2
        except ImportError:
            raise RecognitionError("OpenCV is not installed: python -m pip install opencv-python") from None
        self._cv2 = cv2
        factory = self._camera_factory or cv2.VideoCapture
        camera = factory(self.camera_index)
        if not camera.isOpened():
            camera.release()
            raise RecognitionError(f"Could not open camera {self.camera_index} "
                                   "(try --camera-index 1, or use an image file)")
        self._camera = camera
        return camera

    def capture_frame(self, input_fn=None):
        """Return one camera frame as RGB.

        With preview: a live window opens; SPACE or ENTER takes the photo, ESC
        cancels. Without preview: press RETURN in the console to take it.
        """
        camera = self._open_camera()
        cv2 = self._cv2
        if self.preview:
            window = "Hinger - show your sign: SPACE/ENTER = photo, ESC = cancel"
            print("  Camera window open: hold your sign, then press SPACE or ENTER (ESC cancels).")
            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise RecognitionError("Could not read a frame from the camera")
                cv2.imshow(window, cv2.flip(frame, 1))       # mirrored preview feels natural
                key = cv2.waitKey(1) & 0xFF
                if key in (13, 32):
                    break
                if key == 27:
                    cv2.destroyWindow(window)
                    raise RecognitionError("Camera photo cancelled")
            cv2.destroyWindow(window)
        else:
            for _ in range(5):                                 # let exposure settle
                camera.read()
            (input_fn or input)("  Hold your sign in front of the camera and press RETURN to take the photo... ")
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RecognitionError("Could not read a frame from the camera")
        if self.flip_camera:
            frame = cv2.flip(frame, 1)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)          # OpenCV gives BGR

    # ---- clean-up ---------------------------------------------------------

    def close(self):
        if self._camera is not None:
            self._camera.release()
            self._camera = None
        if self._cv2 is not None and self.preview:
            try:
                self._cv2.destroyAllWindows()
            except Exception:
                pass
        self.extractor.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ----------------------------------------------------------------------------
# Human player who moves with hand signs
# ----------------------------------------------------------------------------

class HandSignPlayer:
    """A human player whose moves are read from ASL hand signs.

    It has the same next_move(state, mode) method as Agent, so a3_game.play()
    uses it unchanged. With images=[...] the moves come from those stored image
    files in order (non-interactive demo); otherwise the player is asked each
    turn for an image file name or RETURN for a camera photo.
    """

    def __init__(self, recogniser, name="Human (ASL)", images=None, confirm=True,
                 input_fn: Optional[Callable[[str], str]] = None):
        self.name = name
        self.mode = None
        self.recogniser = recogniser
        self.images = list(images) if images is not None else None
        self.confirm = confirm and images is None
        self.input = input_fn if input_fn is not None else input
        self.recognitions: List[Recognition] = []

    def get_move(self, state):
        """Task 8 get_move(): read one hand sign and return its move letter 'A'-'Z'."""
        legal = [state.ref[row][column] for _, row, column in state.successors_with_moves()]
        print(f"{self.name}'s turn. Active cells: {' '.join(legal) or '(none)'}   (Z = end the game)")
        if self.images is not None:
            return self._scripted_move(state)
        while True:
            answer = self.input(f"{self.name}: image file name, or RETURN for a camera photo > ").strip()
            try:
                result = (self.recogniser.recognise_camera(self.input) if answer == ""
                          else self.recogniser.recognise_file(answer))
            except RecognitionError as error:
                print(f"  {error}. Please try again.")
                continue
            self._report(result, state)
            if self.confirm:
                reply = self.input("  Play this move? RETURN = yes, r = read another sign > ").strip().lower()
                if reply in ("r", "retry", "n", "no"):
                    continue
            self.recognitions.append(result)
            return result.letter

    def _scripted_move(self, state):
        while self.images:
            path = self.images.pop(0)
            try:
                result = self.recogniser.recognise_file(path)
            except RecognitionError as error:
                print(f"  {error}; skipping this image.")
                continue
            self._report(result, state)
            self.recognitions.append(result)
            return result.letter
        print("  No images left: playing Z to end the game.")
        return END_GAME

    @staticmethod
    def _report(result, state):
        confidence = "" if result.confidence is None else f" (confidence {result.confidence:.2f})"
        print(f"  Recognised sign '{result.letter}'{confidence} from {Path(result.source).name}: "
              f"{describe_move(result.letter, state)}")

    def next_move(self, state, mode=None):
        """Agent-style entry point used by a3_game.play()."""
        return self.get_move(state)


# ----------------------------------------------------------------------------
# Game loop
# ----------------------------------------------------------------------------

def play(state, agentA, agentB, recogniser=None, **game_options):
    """a3_game.play() with hand signs: a player given as None is a human who
    moves with ASL signs (camera or image files). Returns what a3_game.play()
    returns: (winner name, score), or None for a draw."""
    own_recogniser = recogniser is None and (agentA is None or agentB is None)
    if own_recogniser:
        recogniser = ASLRecogniser()
    try:
        names = ["Human A (ASL)", "Human B (ASL)"]
        players = [HandSignPlayer(recogniser, name) if player is None else player
                   for player, name in zip((agentA, agentB), names)]
        return a3_game.play(state, players[0], players[1], **game_options)
    finally:
        if own_recogniser:
            recogniser.close()


def image_files(paths: Iterable[str]):
    """Expand folders into their image files (sorted); keep files as given."""
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        else:
            files.append(path)
    return files


def recognise_images(recogniser, paths):
    """Print the recognised letter for each image. If an image sits in a folder
    named after a letter (as in ASL_photos/dataset/M/...), report accuracy."""
    correct = known = 0
    results = []
    for path in image_files(paths):
        try:
            result = recogniser.recognise_file(path)
        except RecognitionError as error:
            print(f"{path}: {error}")
            results.append((path, None))
            continue
        results.append((path, result))
        expected = path.parent.name.upper()
        mark = ""
        if len(expected) == 1 and expected in LETTERS:
            known += 1
            correct += result.letter == expected
            mark = "  correct" if result.letter == expected else f"  WRONG (folder {expected})"
        confidence = "" if result.confidence is None else f" {result.confidence:.2f}"
        print(f"{path}: {result.letter}{confidence}{mark}")
    if known:
        print(f"Accuracy on {known} labelled images: {correct}/{known} = {correct / known:.3f}")
    return results


def start_board(name):
    """Starting boards: s1 from Figure 1.1, or a full 5x5 board."""
    if name == "full":
        return State([[1] * 5 for _ in range(5)])
    return a3_game.s1_board()


# ----------------------------------------------------------------------------
# Tester and command line
# ----------------------------------------------------------------------------

# Images from the Task 7 held-out TEST set (never used to train the classifier)
TESTER_IMAGES = {"M": "ASL_photos/dataset/M/100423557_M_1.jpg",
                 "Z": "ASL_photos/dataset/Z/100429050_Z_5.jpg",
                 "C": "ASL_photos/dataset/C/100429050_C_1.jpg"}


def tester():
    """Two short games on board s1, human moves read from stored test images."""
    with ASLRecogniser() as recogniser:
        print("=== Test 1: hand sign M (a hinger in s1), then Z ends the game ===")
        human = HandSignPlayer(recogniser, "Human (ASL)",
                               images=[BASE / TESTER_IMAGES["M"], BASE / TESTER_IMAGES["Z"]])
        print("Result:", play(a3_game.s1_board(), human, Agent("D07", Mode.ALPHABETA), recogniser))
        print("Signs read:", [r.letter for r in human.recognitions])

        print("\n=== Test 2: hand sign C, an empty cell in s1 = illegal move ===")
        human = HandSignPlayer(recogniser, "Human (ASL)", images=[BASE / TESTER_IMAGES["C"]])
        print("Result:", play(a3_game.s1_board(), human, Agent("D07", Mode.ALPHABETA), recogniser))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Task 8: play Hinger with ASL hand signs.")
    parser.add_argument("--model", default=str(CLASSIFIER_PATH),
                        help="trained classifier (default: models/random_forest.pkl)")
    parser.add_argument("--landmarker", default=str(LANDMARKER_PATH), help="MediaPipe hand_landmarker.task")
    parser.add_argument("--opponent", choices=["alphabeta", "minimax", "mcts", "human"], default="alphabeta",
                        help="the other player (default: the D07 agent with alpha-beta)")
    parser.add_argument("--second", action="store_true", help="the hand-sign player moves second")
    parser.add_argument("--board", choices=["s1", "full"], default="s1", help="starting board")
    parser.add_argument("--images", nargs="+", help="read your moves from these image files, in order")
    parser.add_argument("--recognise", nargs="+", metavar="PATH",
                        help="only recognise these images/folders and print the letters")
    parser.add_argument("--camera-index", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--flip-camera", action="store_true", help="mirror the camera photo before reading it")
    parser.add_argument("--no-preview", action="store_true",
                        help="no camera window: press RETURN in the console to take the photo")
    parser.add_argument("--no-confirm", action="store_true", help="play a recognised sign without asking")
    parser.add_argument("--time-limit", type=float, help="seconds allowed per move (Task 3b; default: none)")
    parser.add_argument("--history", help="save the game to this JSON file (replay: python a3_game.py --replay FILE)")
    parser.add_argument("--tester", action="store_true", help="run the built-in tester and exit")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.tester:
        tester()
        return 0
    with ASLRecogniser(args.model, args.landmarker, camera_index=args.camera_index,
                       flip_camera=args.flip_camera, preview=not args.no_preview) as recogniser:
        print(f"Classifier loaded: {Path(args.model).name} ({type(recogniser.classifier).__name__})")
        if args.recognise:
            recognise_images(recogniser, args.recognise)
            return 0
        human = HandSignPlayer(recogniser, "You (ASL)", images=args.images, confirm=not args.no_confirm)
        if args.opponent == "human":
            opponent = HandSignPlayer(recogniser, "Opponent (ASL)", confirm=not args.no_confirm)
        else:
            mode = {"alphabeta": Mode.ALPHABETA, "minimax": Mode.MINIMAX, "mcts": Mode.MCTS}[args.opponent]
            opponent = Agent("D07", mode)
        players = (opponent, human) if args.second else (human, opponent)
        result = play(start_board(args.board), players[0], players[1], recogniser,
                      time_limit=args.time_limit, history_file=args.history)
        print("Result:", result if result else "draw")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nGame stopped.")
        sys.exit(130)
