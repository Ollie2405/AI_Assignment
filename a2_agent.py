#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes an Agent class for Task 1

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   21/10/2026
"""

from enum import Enum
import math
import a1_state

# Agent grid search setting
class Mode(Enum):
	MINIMAX='Minimax'
	ALPHABETA='Alpha-beta'

# Agent class
class Agent:
    # Parameters
    name = "D07"
    mode = Mode.ALPHABETA
    points = 100

    # Initialisation
    def __init__(self, name, mode):
        self.name = name
        self.mode = mode

    # String method to return agent name and mode
    def __str__(self):
        return f'{self.name} is on mode {self.mode}'

    # Min Max algorithm: Assumes maximising player and minimising player
    # Algorithm looks ahead and makes the most optimal move assuming both players play optimally
    def minimax(self, state, depth, isMaximizing, maxScore = 100, minScore = 0):
        
        # Get successors
        successors = list(state.successors_with_moves())
        # When depth hits limit or no successors left, evaluates score
        if depth == 0 or not successors:
            return self.evaluate(maxScore, minScore), None

        # Initialise base move
        best_move = None

        # If maximising player
        if isMaximizing:
            # set base value to minus infinite
            bestValue = -math.inf
            # Iterate through row and column in sucessor states
            for new_state, row, column in successors:
                # Calculate cost and bonus of move
                cost = state.move_cost(row, column)
                bonus = state.move_bonus(row, column)
                # Get the successor score
                successorScore = maxScore - cost + bonus

                # Recursively call minimax algorithm
                value, _ = self.minimax(new_state, depth - 1, False, successorScore, minScore)

                # If value is greater than best value then set best value to new value
                if value > bestValue:
                    bestValue = value
                    # Get the move
                    best_move = state.ref[row][column]
                # Returns best value and best move
            return bestValue, best_move

        else:
            # Perform Minimax but for the minimising player
            # Uses math infinity instead of minus infinity
            bestValue = math.inf
            for new_state, row, column in successors:
                cost = state.move_cost(row, column)
                bonus = state.move_bonus(row, column)
                successorScore = minScore - cost + bonus
                value, _ = self.minimax(new_state, depth - 1, True, maxScore, successorScore)
                
                if value < bestValue:
                    bestValue = value
                    best_move = state.ref[row][column]
            return bestValue, best_move
    
    '''
        Helper function to evaluate scores
        Calculates the difference between max score and min score
        Returns the difference
    '''
    def evaluate(self, maxScore, minScore):
        difference = maxScore - minScore
        return difference

    '''
    Alpha Beta algorithm: optimisation of minimax algorithm
    Alphabeta prunes off branches that do not need to be 
    explore as a better move has already been found 
    returns the best move as dictated by algorithm
    '''
    def alphabeta(self, state, depth, alpha, beta, minScore):
        # Initialise best value
        bestValue = -math.inf
        # Initialise best move and score
        maxScore = 100
        best_move = None
        
        # Get all possible states/moves
        moves = list(state.successors_with_moves())
        
        # Iterate through row and column in new state
        for new_state, row, column in moves:
            # Get move bonuse and cost
            cost = state.move_cost(row, column)
            bonus = state.move_bonus(row, column)
            
            # Calculate score of move
            successorScore = maxScore - cost + bonus
            # Recursively call Alpha Beta helper function to get best value
            value = self.alphabeta_helper(new_state,
                                  depth-1,
                                  alpha,
                                  beta,
                                  False,
                                  successorScore,
                                  minScore
                                )
            
            # If current value is greater than best value
            # Set best value to the new value and record best move 
            if value > bestValue:
                bestValue = value
                best_move = state.ref[row][column]
            
            # Update alpha with highest score
            alpha = max(alpha, bestValue)
        
        return best_move

    # Helper function for alpha beta
    def alphabeta_helper(self,
                  state,
                  depth,
                  alpha,
                  beta,
                  maximisingPlayer,
                  maxScore,
                  minScore):
        # Get move successors
        sucessors = list(state.successors_with_moves())
        
        # If reached depth or successors is empty evaluate score
        if depth == 0 or not sucessors:
            return self.evaluate(maxScore, minScore)
        
        # When maxisming player
        if maximisingPlayer:
            # Set best value to negative infinity
            bestVal = -math.inf
            
            # Iterate through row and column in new states
            for new_state, row, column in sucessors:
                # Get cost, bonus and get score of successor
                cost = state.move_cost(row, column)
                bonus = state.move_bonus(row, column)
                
                successorScore = maxScore - cost + bonus
                # Recursively call itself
                value = self.alphabeta_helper(new_state,
                               depth-1,
                               alpha,
                               beta,
                               False,
                               successorScore,
                               minScore
                            )
                
                # If best value is less than current value
                # Set best value to current
                if bestVal < value:
                    bestVal = value
                
                # If best value is greater than alpha
                # Set alpha to best value
                if bestVal > alpha:
                    alpha = bestVal
                
                # If alpha is greater than or equal to beta
                # break
                if alpha >= beta:
                    break
                
            return bestVal
        
        # Else minimising player
        else:
            # Best value is positve infinity
            bestVal = math.inf
            
            for new_state, row, column in sucessors:
                cost = state.move_cost(row, column)
                bonus = state.move_bonus(row, column)
                
                successorScore = minScore - cost + bonus
                
                value = self.alphabeta_helper(new_state,
                                       depth-1,
                                       alpha,
                                       beta,
                                       True,
                                       maxScore,
                                       successorScore
                                    )
                
                if bestVal > value:
                    bestVal = value
                
                if bestVal < beta:
                    beta = bestVal
                
                if alpha >= beta:
                    break
            
            return bestVal
    
    '''
    Function to return agents best next move
    Parameters are itself, the current state/board and the mode (algorithm)
    Uses the enum to decide the algorithm, defaults to alphabeta 
    '''
    def next_move(self, state, Mode):
        if Mode == Mode.MINIMAX:
            minimax_move = self.minimax(state, depth=4, isMaximizing=True)
            return minimax_move[1]
            
        elif Mode == Mode.ALPHABETA:
            alphabeta_move = self.alphabeta(state, depth=4, alpha=-math.inf, beta=math.inf, minScore=100)
            return alphabeta_move[1]
        
        else:
            alphabeta_move = self.alphabeta(state, depth=4, alpha=-math.inf, beta=math.inf, minScore=100)
            return alphabeta_move[1]
        
    # Tester method to test the agent
    def tester(self):
        # Initialise grid
        grid = [
            [1, 1, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1]
        ]

        # Create board
        state = a1_state.State(grid)

        print("Initial board:")
        print(state)

        # Get available moves
        print("Available moves:")
        print([state.ref[row][column] for new_state, row, column in state.successors_with_moves()])

        # Get move from alphabeta algorithm
        move = self.alphabeta(
            state,
            depth=4,
            alpha=-math.inf,
            beta=math.inf,
            minScore=100
        )

        print("Alpha Beta selected:", move)
        
        # Get Move from minimax algorithm
        move = self.minimax(
            state,
            depth=4,
            isMaximizing=True,
        )
        
        print("Minimax selected:", move[1])

        if move[1] is not None:
            print("Is legal:", move[1] in [
                state.ref[row][column]
                for new_state, row, column in state.successors_with_moves()
            ])

        return move

# Run tester method
if __name__ == "__main__":
    groupAgent = Agent("D07", Mode.MINIMAX)
    print(groupAgent)
    groupAgent.tester()
