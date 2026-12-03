
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import time
from pathlib import Path

from a1_state import State
from a2_agent import Agent, Mode
from supervised_learning_model.feature_engineering import prepare_features

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "./models/random_forest.pkl"

class ASLRecognizer:

    def __init__(self, model_path):
        self.model = joblib.load(model_path)

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.mp_draw = mp.solutions.drawing_utils

    def predict(self, frame):

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = self.hands.process(rgb_frame)

        if not results.multi_hand_landmarks:
            return None, 0, frame

        hand_landmarks = results.multi_hand_landmarks[0]

        # Extract 21 landmarks (X, Y, Z)
        landmarks = []

        for landmark in hand_landmarks.landmark:
            landmarks.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        # Match the 72 features used to train the landmark model
        raw_landmarks = np.array(landmarks).reshape(21, 3)
        features = prepare_features(raw_landmarks)
        if hasattr(self.model, "feature_names_in_"):
            model_input = pd.DataFrame(
                [features],
                columns=self.model.feature_names_in_
            )
        else:
            model_input = features.reshape(1, -1)

        # Predict letter
        prediction = self.model.predict(model_input)[0]

        confidence = 1.0

        # Get prediction confidence if supported
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(model_input)[0]
            confidence = float(np.max(probabilities))

        self.mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            self.mp_hands.HAND_CONNECTIONS
        )

        return str(prediction).upper(), confidence, frame

    def close(self):
        self.hands.close()


def find_cell(state, letter):

    for r in range(5):
        for c in range(5):

            if state.ref[r][c] == letter:
                return r, c

    return None


def is_valid_move(state, letter):

    cell = find_cell(state, letter)

    if cell is None:
        return False

    r, c = cell

    return state.grid[r][c] > 0


class ASLPlayer:

    def __init__(self, name, recognizer):
        self.name = name
        self.mode = None
        self.recognizer = recognizer

    def next_move(self, state, mode):

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            raise RuntimeError("Could not open webcam")

        selected_letter = None

        print(f"\n{name_or_player(self.name)}, show an ASL letter.")
        print("Show Z to end the game.")
        print("Press Enter to send the frame to the model.")
        print("Press Q to quit the program.")

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)

            cv2.putText(
                frame,
                "Press Enter to recognize",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            cv2.imshow("ASL Game Controller", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (13, 10):
                letter, confidence, predicted_frame = self.recognizer.predict(frame)

                if letter is None:
                    cv2.putText(
                        predicted_frame,
                        "No hand detected",
                        (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2
                    )
                    cv2.imshow("ASL Game Controller", predicted_frame)
                    cv2.waitKey(500)
                    continue

                print(f"ASL recognised: {letter} (confidence: {confidence:.2f})")

                if letter == "Z":
                    selected_letter = "Z"
                    break

                if is_valid_move(state, letter):
                    selected_letter = letter
                    break

                cv2.putText(
                    predicted_frame,
                    f"{letter} is invalid or the cell is empty",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )
                cv2.imshow("ASL Game Controller", predicted_frame)
                cv2.waitKey(500)

            elif key == ord('q'):
                selected_letter = "Z"
                break

        cap.release()
        cv2.destroyAllWindows()

        if selected_letter is None:
            return "Z"

        print(f"ASL recognised: {selected_letter}")

        return selected_letter


def name_or_player(name):
    return name


def get_move(state, player, name):

    if player is None:
        return input(
            f"{name}, enter your move A-Y OR Z to end: "
        ).strip().upper()

    return player.next_move(state, player.mode)


def play(state, agentA, agentB):

    players = [agentA, agentB]

    names = [
        agentA.name if agentA else "Human A",
        agentB.name if agentB else "Human B"
    ]

    if names[0] == names[1]:
        names = [
            names[0] + " (A)",
            names[1] + " (B)"
        ]

    scores = [100, 100]
    turn = 0

    print(state)

    while any(cell > 0 for row in state.grid for cell in row):

        other = 1 - turn

        move = get_move(
            state,
            players[turn],
            names[turn]
        )

        print(f"{names[turn]} plays {move}")

        # Z ends the game
        if move == "Z":

            print(
                f"{names[turn]} declared the end of the game "
                f"and loses. {names[other]} wins!"
            )

            return names[other], scores[other]

        # Check whether move is legal
        cell = find_cell(state, move) if isinstance(move, str) else None

        if cell is None or state.grid[cell[0]][cell[1]] == 0:

            print(
                f"Illegal move by {names[turn]}. "
                f"{names[other]} wins!"
            )

            return names[other], scores[other]

        r, c = cell

        cost = state.move_cost(r, c)
        bonus = state.move_bonus(r, c)

        state.move(move)

        scores[turn] = scores[turn] - cost + bonus

        print(state)

        print(
            f"Cost {cost}, bonus {bonus} | "
            f"{names[0]}: {scores[0]} "
            f"{names[1]}: {scores[1]}\n"
        )

        turn = other

    # Determine winner
    if scores[0] == scores[1]:

        print(f"Draw! Both players have {scores[0]}.")

        return None

    winner = 0 if scores[0] > scores[1] else 1

    print(
        f"{names[winner]} wins with "
        f"{scores[winner]} points!"
    )

    return names[winner], scores[winner]


def s1_board():

    return State([
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1]
    ])


def main():

    recognizer = ASLRecognizer(MODEL_PATH)

    try:

        # Human A uses ASL
        human = ASLPlayer("Human", recognizer)

        # AI opponent
        ai = Agent("D07", Mode.ALPHABETA)

        print("-------Hinger Game-------")

        result = play(
            s1_board(),
            human,
            ai
        )

        print("\nFinal result:", result)

    finally:
        recognizer.close()


if __name__ == "__main__":
    main()
