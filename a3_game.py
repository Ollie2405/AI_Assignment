#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes the game loop for Task 3 (with the extra features of Task 3b)

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   21/10/2026
"""

import json
import tempfile
import time
from pathlib import Path

from a1_state import State
from a2_agent import Agent, Mode

# Get cell
def find_cell(state, letter):
    grid_size=5
    # Iterate through grid
    for row in range(grid_size):
        for column in range(grid_size):
            # If cell has letter return the row and the column
            if state.ref[row][column] == letter:
                return row , column
    
    # Otherwise return none  
    return None

# Get move
def get_move(state, player, name):
    # If player is human
    if player is None:
        return input(f"{name}, enter your move from A to Y OR Z to forfeit.").strip().upper()
    # Otherwise player is AI
    return player.next_move(state, player.mode)

# Runs the game, returns the names and scores
# Extra features (Task 3b): every move is numbered, the time each player uses
# is tracked, an optional time limit per move (time_limit, in seconds) makes a
# player who is too slow lose, and the whole game can be saved to a JSON file
# (history_file) and replayed with replay(). Without these options the game
# plays exactly as before.
def play(state, agentA, agentB, time_limit=None, history_file=None):
    # List of players
    players = [agentA ,agentB]

    # Fetch names or sample strings if there are no names
    names = [agentA.name if agentA else "Human A",
             agentB.name if agentB else "Human B"]

    # If names are the same then append (A) or (B) to end of name
    if names[0] == names[1]:
        names = [names[0] + " (A)", names[1] + " (B)"]

    # Initialise scores in a list, and the turn number
    scores = [100, 100]
    turn = 0

    # Task 3b: move counter, time used by each player and move history
    if time_limit is not None and time_limit <= 0:
        raise ValueError("time_limit must be a positive number of seconds")
    move_count = 0
    time_used = [0.0, 0.0]
    history = {"players": names, "start_board": [row.copy() for row in state.grid],
               "time_limit": time_limit, "turns": []}

    # Print the statistics, save the history and return the result
    def finish(result, reason):
        print(f"Moves played: {move_count} | time used: {names[0]} {time_used[0]:.1f}s, "
              f"{names[1]} {time_used[1]:.1f}s")
        if history_file is not None:
            history.update({
                "moves": "".join(t["move"] for t in history["turns"] if t["legal"]),
                "total_moves": move_count,
                "time_used": dict(zip(names, (round(t, 3) for t in time_used))),
                "final_scores": dict(zip(names, scores)),
                "result": {"winner": result[0] if result else None,
                           "score": result[1] if result else None, "reason": reason},
            })
            save_history(history, history_file)
            print(f"Move history saved to {history_file}")
        return result

    print(state)

    #Alternate turns while there are counters on the board
    while any(cell > 0 for row in state.grid for cell in row):
        # The opponent
        # Get move and initiate it, timing how long the player takes
        other = 1 - turn
        start = time.perf_counter()
        move = get_move(state, players[turn], names[turn])
        elapsed = time.perf_counter() - start
        time_used[turn] += elapsed
        move_count += 1
        print(f"Move {move_count}: {names[turn]} plays {move} ({elapsed:.1f}s)")
        turn_record = {"number": move_count, "player": names[turn], "move": move,
                       "seconds": round(elapsed, 3), "legal": False}
        history["turns"].append(turn_record)

        # Too slow: a player who goes over the time limit loses
        if time_limit is not None and elapsed > time_limit:
            print(f"{names[turn]} took longer than the {time_limit}s limit and loses. {names[other]} wins!")
            return finish((names[other], scores[other]), "time limit")

        # Playing 'Z' ends the game: that player loses
        if move == 'Z':
            turn_record["legal"] = True
            print(f"{names[turn]} declared the end of the game and loses. {names[other]} wins!")
            return finish((names[other], scores[other]), "Z")

        # Illegal move: not a board letter, or an empty cell -> opponent wins
        # Assign cell the result of find_cell(state, move) if move is a text string;
        # otherwise, assign cell the value of move as it is.
        cell = find_cell(state, move) if isinstance(move, str) else None
        if cell is None or state.grid[cell[0]][cell[1]] == 0:
            print(f"Illegal move by {names[turn]}. {names[other]} wins!")
            return finish((names[other], scores[other]), "illegal move")

        # Get cell
        row, column = cell

        # Calculate Cost and bonus of cells
        cost = state.move_cost(row, column)
        bonus = state.move_bonus(row, column)

        # Play move
        state.move(move)

        # Calculate Score
        scores[turn] = scores[turn] - cost + bonus
        turn_record.update({"legal": True, "cost": cost, "bonus": bonus, "scores": list(scores)})

        print(state)
        print(f"cost {cost}, bonus {bonus} | {names[0]}: {scores[0]}  {names[1]}: {scores[1]}\n")

        # Switch player
        turn = other

    # Board is empty: higher score wins, equal scores is a draw
    if scores[0] == scores[1]:
        print(f"Draw! Both players have {scores[0]}.")
        return finish(None, "draw")
    # Set winner
    winner = 0 if scores[0] > scores[1] else 1

    print(f"{names[winner]} wins with {scores[winner]} points!")
    return finish((names[winner], scores[winner]), "board empty")

# Task 3b: save the move history of a game as a JSON file
def save_history(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return path

# Task 3b: replay a saved game move by move, checking every move and score
# Returns the final scores, or raises ValueError if the history is inconsistent
def replay(path, show=True):
    with open(path, encoding="utf-8") as handle:
        history = json.load(handle)
    names = history["players"]
    state = State([row.copy() for row in history["start_board"]])
    scores = [100, 100]
    turn = 0
    if show:
        print(f"Replay of {names[0]} v {names[1]} ({history['total_moves']} moves)")
        print(state)
    for number, move in enumerate(history["moves"], start=1):
        if move == 'Z':
            if show:
                print(f"Move {number}: {names[turn]} plays Z and ends the game")
            break
        cell = find_cell(state, move)
        if cell is None or state.grid[cell[0]][cell[1]] == 0:
            raise ValueError(f"Move {number} ({move}) is not legal in the saved game")
        cost = state.move_cost(*cell)
        bonus = state.move_bonus(*cell)
        state.move(move)
        scores[turn] = scores[turn] - cost + bonus
        if show:
            print(f"Move {number}: {names[turn]} plays {move} (cost {cost}, bonus {bonus}) "
                  f"| {names[0]}: {scores[0]}  {names[1]}: {scores[1]}")
            print(state)
        turn = 1 - turn
    if scores != [history["final_scores"][name] for name in names]:
        raise ValueError("Replayed scores do not match the saved scores")
    if show:
        print("Result:", history["result"])
    return scores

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

# Fixed player that takes `delay` seconds to move (to test the time limit)
class SlowPlayer(FixedPlayer):
    def __init__(self, name, letter, delay):
        super().__init__(name, letter)
        self.delay = delay

    def next_move(self, state, mode):
        time.sleep(self.delay)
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

    # Task 3b extra features
    print("\n=== Test 4: draw (two isolated counters, equal scores) ===")
    result = play(State([[1, 0, 0, 0, 0], [0] * 5, [0] * 5, [0] * 5, [0, 0, 0, 0, 1]]),
                  Agent("D07", Mode.ALPHABETA), Agent("D07", Mode.ALPHABETA))
    print("Result:", result)
    print("\n=== Test 5: time limit (a player taking 0.2 s with a 0.1 s limit loses) ===")
    result = play(s1_board(), SlowPlayer("Slow player", 'M', 0.2), Agent("D07", Mode.ALPHABETA),
                  time_limit=0.1)
    print("Result:", result)
    print("\n=== Test 6: alpha-beta v MCTS, history saved to a file and replayed ===")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "game.json"
        result = play(s1_board(), Agent("Alpha-beta", Mode.ALPHABETA), Agent("MCTS", Mode.MCTS),
                      history_file=path)
        print("Result:", result)
        print("Replayed scores:", replay(path, show=False))

# Run tester method (or replay a saved game: python a3_game.py --replay game.json)
if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--replay":
        replay(sys.argv[2])
    else:
        tester()

