#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a Game class for Task 1

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   21/10/2026
"""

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
def play(state, agentA, agentB):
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
    
    print(state)
    
    #Alternate turns while there are counters on the board
    while any(cell > 0 for row in state.grid for cell in row):
        # The opponent
        # Get move and initiate it
        other = 1 - turn
        move = get_move(state, players[turn], names[turn])
        print(f"{names[turn]} plays {move}")

        # Playing 'Z' ends the game: that player loses
        if move == 'Z':
            print(f"{names[turn]} declared the end of the game and loses. {names[other]} wins!")
            return names[other], scores[other]

        # Illegal move: not a board letter, or an empty cell -> opponent wins
        # Assign cell the result of find_cell(state, move) if move is a text string;
        # otherwise, assign cell the value of move as it is.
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

# Run tester method
if __name__ == "__main__":
    tester()

