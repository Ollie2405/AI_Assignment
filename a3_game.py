#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a Game class for Task 1

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   06/12/2026
"""

from a1_state import State
from a2_agent import Agent, Mode

import json
import time
from pathlib import Path

# Get cell
def find_cell(state, letter):
    grid_size = 5
    # Iterate through grid
    for row in range(grid_size):
        for column in range(grid_size):
            # If cell has letter return the row and the column
            if state.ref[row][column] == letter:
                return row, column

    # Otherwise return none
    return None

# Show the letter of each non-empty cell, so a human knows what to type
def print_letters(state):
    grid_size = 5
    for row in range(grid_size):
        line = []
        for column in range(grid_size):
            # Empty cell -> show "." because it cannot be played
            if state.grid[row][column] == 0:
                line.append(".")
            else:
                line.append(state.ref[row][column])
        print(" ".join(line))

# Get move
def get_move(state, player, name):
    # If player is human
    if player is None:
        return input(f"{name}, enter your move from A to Y OR Z to forfeit: ").strip().upper()
    # Otherwise player is AI
    return player.next_move(state, player.mode)

# Helper function to get the next match file
def get_next_match_file(folder_name="match_history"):
    # Always create the folder next to this .py file,
    # no matter where the terminal is
    folder = Path(__file__).parent / folder_name
    folder.mkdir(parents=True, exist_ok=True)

    # Count existing files in the folder
    # Sum of files for file in folder if it is a file
    match_count = sum(1 for file in folder.iterdir() if file.is_file())

    # Always returns a valid Path, starting at match_1.txt
    return folder / f"match_{match_count + 1}.txt"


# Runs the game, returns the names and scores
# time_limit: seconds allowed per move (None = no limit, e.g. for the ASL player)
# human_name: name shown for a human player (player given as None)
def play(state, agentA, agentB, time_limit=60, human_name=None, history_file=None):
    # List of players
    players = [agentA, agentB]

    # Fetch names or sample strings if there are no names
    names = [agentA.name if agentA else (human_name or "Human A"),
             agentB.name if agentB else (human_name or "Human B")]

    # If names are the same then append (A) or (B) to end of name
    if names[0] == names[1]:
        names = [names[0] + " (A)", names[1] + " (B)"]

    # Initialise scores in a list, and the turn number
    scores = [100, 100]
    turn = 0

    print(state)

    # Total time taken per player
    player_total_time = 0
    opponent_total_time = 0
    # Total move count per player
    player_move_count = 0
    opponent_move_count = 0

    
    # history_file: save this game to a chosen file 
    file_path = Path(history_file) if history_file else get_next_match_file()
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Counts all moves in this game (both players)
    game_move = 0

    # Alternate turns while there are counters on the board
    while any(cell > 0 for row in state.grid for cell in row):
        # The opponent
        other = 1 - turn

        # If this player is human, show which letters can be played
        if players[turn] is None:
            print_letters(state)

        # Record time at beginning of move
        start_time = time.time()
        move = get_move(state, players[turn], names[turn])
        # Get time of when player finishes move
        # Records in seconds
        end_time = time.time()

        # Calculate total time
        wait_time = end_time - start_time
        # When player enters move if it exceeds the time limit then the player forfeits
        if time_limit is not None and wait_time >= time_limit:
            print(f"{names[turn]} waited too long and forfeited the match. {names[other]} wins!")
            return names[other], scores[other]

        print(f"{names[turn]} plays {move}")

        # Playing 'Z' ends the game: that player loses
        if move == 'Z':
            print(f"{names[turn]} declared the end of the game and loses. {names[other]} wins!")
            return names[other], scores[other]

        # Illegal move: not a board letter, or an empty cell -> opponent wins
        # Assign cell the result of find_cell(state, move) if move is a text string;
        # otherwise, assign cell the value None.
        cell = find_cell(state, move) if isinstance(move, str) else None
        if cell is None or state.grid[cell[0]][cell[1]] == 0:
            print(f"Illegal move by {names[turn]}. {names[other]} wins!")
            return names[other], scores[other]

        # Get cell
        row, column = cell

        # Calculate Cost and bonus of cells
        cost = state.move_cost(row, column)
        bonus = state.move_bonus(row, column)

        # Play move
        state.move(move)

        # Calculate Score
        scores[turn] = scores[turn] - cost + bonus

        print(state)
        print(f"cost {cost}, bonus {bonus} | {names[0]}: {scores[0]}  {names[1]}: {scores[1]}\n")
        print(f"time taken: {wait_time:.2f}")

        move_time = wait_time

        # Detect which player's turn it is
        # Increments move count and adds move time to total time
        if turn == 0:
            player_total_time += move_time
            player_move_count += 1
            print(f"total player time: {player_total_time:.2f}")
            print(f"total player moves: {player_move_count}")
        else:
            opponent_total_time += move_time
            opponent_move_count += 1
            print(f"opponent total time: {opponent_total_time:.2f}")
            print(f"opponent total moves: {opponent_move_count}")

        # Write player data to file including
        # Their turn, their move, its cost and bonus points and total time taken.
        game_move += 1
        writeToFile(file_path, state, move, move_time, cost, bonus, names[turn], game_move)

        # Switch player
        turn = other

    # Board is empty: higher score wins, equal scores is a draw
    if scores[0] == scores[1]:
        print(f"Draw! Both players have {scores[0]}.")
        return None
    # Set winner
    winner = 0 if scores[0] > scores[1] else 1

    print(f"{names[winner]} wins with {scores[winner]} points!")
    return names[winner], scores[winner]

# Helper function to write each move to the match history file
# game_move is the move number, counted inside play()
def writeToFile(file_path, state, move, timeTaken, cost, bonus_points, player, game_move):
    # Open the file in append mode ("a") so earlier moves are kept
    with file_path.open(mode="a", encoding="utf-8") as file:
        # Write player statistics
        file.write(f"\nPlayer: {player}")
        file.write(f"\nMove: {game_move}")
        file.write(f"\nboard after move: \n{state}\nMade move: {move} for a cost of {cost} with a bonus of {bonus_points}, and took {timeTaken:.2f}")
        # Empty line between moves
        file.write("\n")

# Helper used by gui.py: save a match history (a dictionary) as a JSON file
def save_history(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2, default=str)
    return path

# Fixed player class
class FixedPlayer:
    # Initialise name, mode and letter.
    def __init__(self, name, letter):
        self.name = name
        self.mode = None
        self.letter = letter

    # Returns next move.
    def next_move(self, state, mode):
        return self.letter

# Define board/state
def s1_board():
    return State([[1, 1, 0, 0, 1],
                  [1, 1, 0, 0, 0],
                  [0, 0, 1, 1, 1],
                  [0, 0, 0, 1, 1],
                  [0, 0, 0, 0, 1]])

# Tester method to test game
def tester():
    print("=== Test 1: AI vs AI on State s1 (3.1 + 3.2) ===")
    result = play(s1_board(), Agent("D07", Mode.ALPHABETA), Agent("D07", Mode.ALPHABETA))
    print("Result:", result)
    print("\n=== Test 2: illegal move, C is empty in s1 (3.3) ===")
    result = play(s1_board(), FixedPlayer("Bad player", 'C'), Agent("D07", Mode.ALPHABETA))
    print("Result:", result)
    print("\n=== Test 3: playing Z ===")
    result = play(s1_board(), FixedPlayer("Quitter", 'Z'), Agent("D07", Mode.ALPHABETA))
    print("Result:", result)

# Function for a human player to play the game
def playGame():
    print("=== Welcome to Hinger! ===")

    # Get the human player's name
    name = input("Enter your name: ").strip()

    if not name:
        name = "Human"

    # Choose who plays first
    while True:
        choice = input("Would you like to play first? (Y/N): ").strip().upper()

        if choice in ["Y", "N"]:
            break

        print("Invalid choice. Please enter Y or N.")

    # Create the AI player
    ai = Agent("AI", Mode.ALPHABETA)

    # Assign players depending on who goes first (None = human)
    if choice == "Y":
        agentA = None
        agentB = ai
        print(f"\n{name} plays first!")
    else:
        agentA = ai
        agentB = None
        print("\nAI plays first!")

    # Display the instructions
    print("\n=== How to play ===")
    print("The board contains cells A-Y.")
    print("Before each of your moves, the letters you can play are shown.")
    print("Enter the letter of a cell to make your move.")
    print("You cannot select an empty cell.")
    print("Enter Z to forfeit the game.")
    print("The player with the highest score wins.")

    # Start the game
    result = play(s1_board(), agentA, agentB, human_name=name)

    # Display the final result
    print("\n=== Game Over ===")

    if result is None:
        print("The game ended in a draw!")
    else:
        winner, score = result

        if winner == name:
            print(f"Congratulations, {name}! You win!")
        else:
            print("The AI wins!")

        print(f"Winning score: {score}")

# Run methods
# Game runs game with a human player
# Tester runs the test methods to ensure the game is playable.
if __name__ == "__main__":
    mode = input("Type 'game' to play or 'tester' to run the tests: ").strip().lower()
    if mode == "game":
        playGame()
    else:
        tester()