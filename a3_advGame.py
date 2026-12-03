#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Uses model from supervised_learning_model to detect ASL hand signs 
in images and using the interperted output to interact with the hinger game (a3_game.py) for Task 2

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   21/10/2026
"""
#import libaries
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

#File path for the model's directory from this one
BASE = Path(__file__).resolve().parent
sys.path.append(str(BASE / "supervised_learning_model"))  

#import classes from files
from a1_state import State
from a2_agent import Agent, Mode
from a3_game import play
from feature_engineering import prepare_features
from landmark_extraction import LandmarkExtractor, find_model

#Model file path
MODEL_PATH = BASE / "models" / "random_forest.pkl"

# The training photos were labelled "Right" by MediaPipe (1,022 of 1,037 hands).
# A webcam frame should give the same label. If a camera snapshot prints
# "handedness: Left" for your right hand, set this to False.
MIRROR_CAMERA_FOR_MODEL = True

#Threshold to reject images below this confidence
MIN_CONFIDENCE = 0.40

#Window name
WINDOW = "ASL Hinger - camera"


class ASLRecognizer:
    #loads the trained photos and mediapipe to idnetify the letter

    def __init__(self):
        with open(MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)
        # Same MediaPipe Hand Landmarker and settings as the training data
        self.extractor = LandmarkExtractor(find_model(None, BASE), min_confidence=0.5, detection_border=0.5)

    def recognise(self, bgr_image):
        #convert to rgb image
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        #recognise hand landmarks
        detection = self.extractor.detect(np.ascontiguousarray(rgb))
        if detection.points is None:
            return None, 0.0, ""
        features = prepare_features(detection.points).reshape(1, -1)   # same 72 features as training
        letter = str(self.model.predict(features)[0]).upper()
        #store the confidence percentage
        confidence = float(np.max(self.model.predict_proba(features)[0]))
        return letter, confidence, detection.handedness

    def close(self):
        self.extractor.close()


def cell_of(state, letter):
    #returns row and column of the given letter
    for row in range(5):
        for column in range(5):
            if state.ref[row][column] == letter:
                return row, column
    return None


def read_image(text):
    #Loads an image based off the path given (working example: photos/webcam-toy-photo1.jpg)
    path = Path(text.strip().strip('"').strip("'")).expanduser()
    for candidate in (path, BASE / path):
        if candidate.is_file():
            image = cv2.imread(str(candidate))
            if image is not None:
                return image
    print(f"Could not read an image from: {text}")
    return None


def camera_snapshot():
    #Uses webcam stream to capture a photo
    camera = cv2.VideoCapture(0)

    #Error handleing for camera input
    if not camera.isOpened():
        print("Could not open the camera. Type an image file path instead.")
        return None
    
    print("Camera window: press Enter to take the snapshot, Q to cancel.")
    snapshot = None
    try:
        while True:
            is_retrieved, frame = camera.read()
            if not is_retrieved:
                break
            preview = cv2.flip(frame, 1)
            #mirrors input for the player
            cv2.putText(preview, "Enter: recognise   Q: cancel", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(WINDOW, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (13, 10):
                #For when "Enter" is pressed
                snapshot = frame
                break
            if key in (ord("q"), ord("Q")):
                #Webcam view closes when q is pressed
                break
    finally:
        #safely close camera
        camera.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    if snapshot is None:
        return None
    #flip back for model
    return cv2.flip(snapshot, 1) if MIRROR_CAMERA_FOR_MODEL else snapshot


class ASLPlayer:
    #Playing the game with the ASL recognizer

    def __init__(self, name, recognizer):
        self.name = name
        self.mode = None
        self.recognizer = recognizer

    #Determines the next move based off the model's confindence to recognise the data
    def next_move(self, state, mode):
        while True:
            #Gets the image through the two inputs (webcam or photo file path)
            source = input(f"\n{self.name}: type an image file path, or press Enter to use the camera: ")
            image = read_image(source) if source.strip() else camera_snapshot()
            if image is None:
                continue

            letter, confidence, handedness = self.recognizer.recognise(image)
            if letter is None:
                print("No hand detected. Please try again.")
                continue
            print(f"Recognised {letter} (confidence {confidence:.0%}, MediaPipe handedness: {handedness})")

            #Display if unsure if letter is correctly interpreted (low confidence)
            if confidence < MIN_CONFIDENCE:
                print("Not sure enough about this sign. Please try again.")
                continue

            # Z ends the game and the player who plays it loses, so a misread Z must not end it by accident
            if letter == "Z":
                answer = input("Z ends the game and you lose. Type Y to confirm, anything else to sign again: ")
                if answer.strip().upper() == "Y":
                    return "Z"
                continue

            # A recognition mistake should not lose the game: reject letters that are not a legal move
            cell = cell_of(state, letter)
            if cell is None or state.grid[cell[0]][cell[1]] == 0:
                print(f"{letter} is not a counter you can take. Please sign another letter.")
                continue

            #Confirmation process, so that player can decide if that if definitaly the move they want to make
            answer = input(f"Play {letter}? Press Enter to confirm, or type N to sign again: ")
            if answer.strip().upper() != "N":
                return letter


def s1_board():
    #Board starting state
    return State([[1, 1, 0, 0, 1],
                  [1, 1, 0, 0, 0],
                  [0, 0, 1, 1, 1],
                  [0, 0, 0, 1, 1],
                  [0, 0, 0, 0, 1]])


def test_images(paths):
    #Recognise stored images without playing, e.g. to check the model on unseen photos.
    recognizer = ASLRecognizer()
    try:
        for text in paths:
            image = read_image(text)
            if image is None:
                continue
            letter, confidence, handedness = recognizer.recognise(image)
            if letter is None:
                print(f"{text}: no hand detected")
            else:
                print(f"{text}: {letter} (confidence {confidence:.0%}, handedness {handedness})")
    finally:
        recognizer.close()


def main():
    #regoniser is intialised
    recognizer = ASLRecognizer()            
    try:
        #human player initialised
        human = ASLPlayer("Human (ASL)", recognizer)
        #AI player initialised with selected algorithm
        ai = Agent("D07", Mode.ALPHABETA)

        #Game Start text
        print("------- Hinger with ASL hand signs -------")
        print("Sign a letter A-Y to take the counter in that cell. Z ends the game (the player who plays Z loses).")

        #gives the final outcome of the game onece complete
        result = play(s1_board(), human, ai)
        print("\nFinal result:", result)
    finally:
        #safely close the recogniser
        recognizer.close()

#Run game when executed
if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_images(sys.argv[1:])
    else:
        main()