#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Tests for Task 8 (a3_advGame.py): hand-sign recognition and game integration

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   03/12/2026
"""

"""
Run from the project folder:  python -m unittest discover -s tests -v
Needs MediaPipe, OpenCV, NumPy, pandas, scikit-learn and the saved models.
"""

import contextlib
import importlib.util
import io
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

NEEDED = ("mediapipe", "cv2", "numpy", "pandas", "sklearn", "PIL")
HAVE_LIBS = all(importlib.util.find_spec(m) is not None for m in NEEDED)
if HAVE_LIBS:
    import numpy as np
    import pandas as pd
    import a3_advGame as adv
    from a1_state import State
    from a2_agent import Agent, Mode
    import a3_game

IMG = {"M": BASE / "ASL_photos/dataset/M/100423557_M_1.jpg",
       "Z": BASE / "ASL_photos/dataset/Z/100429050_Z_5.jpg",
       "C": BASE / "ASL_photos/dataset/C/100429050_C_1.jpg"}


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class FakeCamera:
    """Stands in for cv2.VideoCapture: returns the same BGR frame every time."""

    def __init__(self, rgb=None, opened=True, readable=True):
        self.frame = None if rgb is None else rgb[:, :, ::-1].copy()     # RGB -> BGR like a camera
        self.opened, self.readable, self.released = opened, readable, False

    def isOpened(self):
        return self.opened

    def read(self):
        return (True, self.frame.copy()) if self.readable else (False, None)

    def release(self):
        self.released = True


@unittest.skipUnless(HAVE_LIBS, "needs " + ", ".join(NEEDED))
class TestTask8(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.recogniser = adv.ASLRecogniser()

    @classmethod
    def tearDownClass(cls):
        cls.recogniser.close()

    def rgb(self, letter):
        from PIL import Image
        with Image.open(IMG[letter]) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)

    # ---- classifier and letters ------------------------------------------

    def test_default_classifier_is_the_task7_random_forest(self):
        self.assertEqual(type(self.recogniser.classifier).__name__, "RandomForestClassifier")
        self.assertEqual(self.recogniser.classifier.n_features_in_, 72)

    def test_label_to_letter(self):
        self.assertEqual(adv.label_to_letter("m"), "M")
        self.assertEqual(adv.label_to_letter(0), "A")
        self.assertEqual(adv.label_to_letter(np.int64(25)), "Z")
        for bad in (26, -1, 2.5, "AB", "7", None, "?"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                adv.label_to_letter(bad)

    def test_describe_move(self):
        s1 = a3_game.s1_board()
        self.assertIn("end the game", adv.describe_move("Z", s1))
        self.assertIn("EMPTY", adv.describe_move("C", s1))
        self.assertIn("hinger bonus 100", adv.describe_move("M", s1))

    def test_load_classifier_errors(self):
        with self.assertRaises(FileNotFoundError):
            adv.load_classifier(BASE / "models" / "does_not_exist.pkl")
        with self.assertRaises(ValueError):
            adv.load_classifier(BASE / "data" / "landmarks" / "asl_landmarks_clean.csv")
        from sklearn.tree import DecisionTreeClassifier
        with tempfile.TemporaryDirectory() as tmp:
            wrong = Path(tmp) / "five_features.pkl"
            wrong.write_bytes(pickle.dumps(DecisionTreeClassifier().fit([[0] * 5, [1] * 5], ["A", "B"])))
            with self.assertRaises(ValueError):
                adv.load_classifier(wrong)

    # ---- recognition -------------------------------------------------------

    def test_recognises_held_out_test_images(self):
        for letter, path in IMG.items():
            result = self.recogniser.recognise_file(path)
            self.assertEqual(result.letter, letter)
            self.assertGreater(result.confidence, 0.5)
            self.assertEqual(result.hands_found, 1)

    def test_same_prediction_as_the_task6_feature_table(self):
        # Whole held-out test set: image -> MediaPipe -> prepare_features -> classifier
        # must agree with the classifier applied to the stored Task 6 features.
        from sklearn.model_selection import train_test_split
        table = pd.read_csv(BASE / "data/landmarks/asl_landmarks_clean.csv")
        features = [c for c in table.columns if c not in ("filename", "student_id", "label", "label_id")]
        _, test = train_test_split(table, test_size=0.2, stratify=table["label"], random_state=42)
        stored = self.recogniser.classifier.predict(test[features].to_numpy())
        agree = correct = 0
        for (_, row), expected in zip(test.iterrows(), stored):
            letter = self.recogniser.recognise_file(
                BASE / "ASL_photos/dataset" / row["label"] / row["filename"]).letter
            agree += letter == expected
            correct += letter == row["label"]
        print(f"\n    end-to-end on {len(test)} test images: accuracy {correct / len(test):.4f}, "
              f"agreement with stored features {agree}/{len(test)}")
        self.assertEqual(len(test), 207)
        self.assertGreaterEqual(agree / len(test), 0.98)
        self.assertGreaterEqual(correct / len(test), 0.93)

    def test_no_hand_and_bad_input(self):
        blank = np.full((256, 256, 3), 255, dtype=np.uint8)
        with self.assertRaises(adv.RecognitionError):
            self.recogniser.recognise_rgb(blank)
        for bad in (np.zeros((10, 10)), np.zeros((10, 10, 4), dtype=np.uint8)):
            with self.assertRaises(adv.RecognitionError):
                self.recogniser.recognise_rgb(bad)
        with self.assertRaises(adv.RecognitionError):
            self.recogniser.recognise_file(BASE / "no_such_image.jpg")
        with self.assertRaises(adv.RecognitionError):
            self.recogniser.recognise_file(BASE / "README.md")            # not an image

    # ---- camera (simulated) -------------------------------------------------

    def test_camera_snapshot(self):
        recogniser = adv.ASLRecogniser(preview=False, camera_factory=lambda index: FakeCamera(self.rgb("M")))
        try:
            result = recogniser.recognise_camera(input_fn=lambda prompt: "")
            self.assertEqual(result.letter, "M")
            self.assertTrue(result.source.startswith("camera"))
            camera = recogniser._camera
        finally:
            recogniser.close()
        self.assertTrue(camera.released)

    def test_camera_frame_is_converted_and_flipped(self):
        rgb = self.rgb("M")
        recogniser = adv.ASLRecogniser(preview=False, flip_camera=True,
                                       camera_factory=lambda index: FakeCamera(rgb))
        try:
            frame = recogniser.capture_frame(input_fn=lambda prompt: "")
        finally:
            recogniser.close()
        np.testing.assert_array_equal(frame, rgb[:, ::-1])                # BGR->RGB, then mirrored

    def test_camera_failures(self):
        for camera in (FakeCamera(opened=False), FakeCamera(self.rgb("M"), readable=False)):
            recogniser = adv.ASLRecogniser(preview=False, camera_factory=lambda index, c=camera: c)
            try:
                with self.assertRaises(adv.RecognitionError):
                    recogniser.recognise_camera(input_fn=lambda prompt: "")
            finally:
                recogniser.close()

    # ---- players and game integration ------------------------------------------

    def test_interactive_player_retries_and_confirms(self):
        answers = iter(["missing.jpg", str(IMG["C"]), "r", str(IMG["M"]), ""])
        player = adv.HandSignPlayer(self.recogniser, input_fn=lambda prompt: next(answers))
        self.assertEqual(quiet(player.get_move, a3_game.s1_board()), "M")
        self.assertEqual([r.letter for r in player.recognitions], ["M"])

    def test_scripted_player_skips_bad_images_then_plays_z(self):
        player = adv.HandSignPlayer(self.recogniser, images=[BASE / "missing.jpg", IMG["M"]])
        self.assertEqual(quiet(player.get_move, a3_game.s1_board()), "M")
        self.assertEqual(quiet(player.get_move, a3_game.s1_board()), "Z")          # no images left

    def test_game_with_hand_signs(self):
        human = adv.HandSignPlayer(self.recogniser, images=[IMG["M"], IMG["Z"]])
        result = quiet(adv.play, a3_game.s1_board(), human, Agent("D07", Mode.ALPHABETA), self.recogniser)
        self.assertEqual(result, ("D07", 100))                       # human played M, then Z (forfeit)
        self.assertEqual([r.letter for r in human.recognitions], ["M", "Z"])

    def test_illegal_sign_loses(self):
        human = adv.HandSignPlayer(self.recogniser, images=[IMG["C"]])
        result = quiet(adv.play, a3_game.s1_board(), human, Agent("D07", Mode.ALPHABETA), self.recogniser)
        self.assertEqual(result, ("D07", 100))

    def test_hand_sign_player_second(self):
        human = adv.HandSignPlayer(self.recogniser, images=[IMG["Z"]])
        result = quiet(adv.play, a3_game.s1_board(), Agent("D07", Mode.ALPHABETA), human, self.recogniser)
        self.assertEqual(result[0], "D07")

    def test_model_loaded_once_per_game(self):
        calls = []
        original = adv.load_classifier

        def counting(path=adv.CLASSIFIER_PATH):
            calls.append(path)
            return original(path)
        answers = iter([str(IMG["M"]), "", str(IMG["Z"]), ""])  # two turns: image + confirm each
        with mock.patch.object(adv, "load_classifier", counting), \
                mock.patch("builtins.input", lambda prompt="": next(answers)):
            result = quiet(adv.play, a3_game.s1_board(), None, Agent("D07", Mode.ALPHABETA))
        self.assertEqual(result, ("D07", 100))
        self.assertEqual(len(calls), 1, "the classifier must be loaded once and kept in memory")

    def test_other_task7_models_work(self):
        for name in ("knn", "decision_tree"):
            recogniser = adv.ASLRecogniser(BASE / "models" / f"{name}.pkl")
            try:
                result = recogniser.recognise_file(IMG["M"])
            finally:
                recogniser.close()
            self.assertEqual(result.letter, "M", name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
