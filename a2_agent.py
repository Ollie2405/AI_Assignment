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
import random

# Agent grid search setting
class Mode(Enum):
    MINIMAX='Minimax'
    ALPHABETA='Alpha-beta'
    MCTS = 'Monte Carlo Tree Search'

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
    def alphabeta(self, state, depth, alpha, beta):
        # Initialise best value
        bestValue = -math.inf
        # Initialise best move and score
        maxScore = 100
        minScore = 100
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
    
    # Helper method to select children
    def select_children(self, node):  
        # Initialise score and best child   
        highest_utc_score = -math.inf
        best_child = None

        # Iterate through nodes children
        for child in node.children:
            # Set score to infinite if childs or nodes visit is zero
            if child.visits == 0 or node.visits == 0:
                uct_score = math.inf

            # Else calculate UTC score
            else:
                # Calculate exploitation using the child's average reward
                exploitation = child.reward / child.visits

                # Reverse exploitation if the current player is minimising
                if not node.maximising_player:
                    exploitation = -exploitation

                # Calculate the UCT score using exploitation and exploration
                uct_score = exploitation + 1.414 * math.sqrt(math.log(node.visits) / child.visits)

            # If score is greater or equal to the highest score
            # Set highest score to current score and set best child to current child
            if uct_score >= highest_utc_score:
                highest_utc_score = uct_score
                best_child = child

        # Return the child with the highest UCT score
        return best_child


    # Helper function to expand nodes
    # Creates ONE new child for a move that has not been tried yet
    def expand_node(self, node):
        for new_state, row, column in node.state.successors_with_moves():
            new_move = (row, column)

            # Skip moves that already have a child node
            if any(child.move == new_move for child in node.children):
                continue

            # Add the cost and bonus of this move to the player who makes it
            cost = node.state.move_cost(row, column)
            bonus = node.state.move_bonus(row, column)
            max_score = node.max_score
            min_score = node.min_score
            if node.maximising_player:
                max_score = max_score - cost + bonus
            else:
                min_score = min_score - cost + bonus

            # Create the child; the other player moves next
            child = MonteNode(new_state, node, new_move,
                              not node.maximising_player, max_score, min_score)
            node.children.append(child)
            return child

        # Every move already has a child (or there are no moves)
        return None


    # Helper function to simulate a random game
    # Starts from the scores already reached in the tree, not from 100 and 0
    def simulate(self, state, maximising_player, max_score, min_score):
        # Continue simulating until a terminal state is reached
        while True:
            # Get all possible successors from the current state
            successors = list(state.successors_with_moves())

            # If successors is empty, evaluate the final scores
            if not successors:
                return self.evaluate(max_score, min_score)

            # Randomly select one of the available successors
            new_state, row, column = random.choice(successors)

            # Get the cost and bonus associated with the selected move
            cost = state.move_cost(row, column)
            bonus = state.move_bonus(row, column)

            # Update the score of the player who moved, then switch player
            if maximising_player:
                max_score = max_score - cost + bonus
            else:
                min_score = min_score - cost + bonus
            maximising_player = not maximising_player

            # Move to the new state
            state = new_state


    # Helper method to backpropagate the simulation reward
    def backPropogate(self, node, reward):
        # Continue until the root node is reached
        while node is not None:
            node.visits += 1
            node.reward += reward
            node = node.parent


    # Main method to perform Monte Carlo Tree Search
    # iterations = how many times we run select -> expand -> simulate -> backpropagate
    def MonteCarloSearch(self, state, iterations):
        # Root node: our agent (maximising player) moves first
        root = MonteNode(state, None, None, True)

        for _ in range(iterations):
            current_node = root

            # Go down only while the node is fully expanded
            # (every legal move already has a child)
            while True:
                number_of_moves = len(list(current_node.state.successors_with_moves()))
                if number_of_moves == 0 or len(current_node.children) < number_of_moves:
                    break
                current_node = self.select_children(current_node)

            # Expansion: add one new child
            next_node = self.expand_node(current_node)

            if next_node is not None:
                # Simulation: random game from the new child
                result = self.simulate(next_node.state, next_node.maximising_player,
                                       next_node.max_score, next_node.min_score)
                # 4. Backpropagate
                self.backPropogate(next_node, result)
            else:
                # Game over at this node: use its final scores
                result = self.evaluate(current_node.max_score, current_node.min_score)
                self.backPropogate(current_node, result)

        # If the root has no children, there is no legal move
        if not root.children:
            return None

        # Choose the most visited child (the move MCTS trusted most)
        best_child = max(root.children, key=lambda child: child.visits)
        return state.ref[best_child.move[0]][best_child.move[1]]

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
            alphabeta_move = self.alphabeta(state, depth=4, alpha=-math.inf, beta=math.inf)
            return alphabeta_move
        
        elif Mode == Mode.MCTS:
            MonteCarloSearch_move = self.MonteCarloSearch(state, iterations=1000)
            return MonteCarloSearch_move
        
        else:
            alphabeta_move = self.alphabeta(state, depth=4, alpha=-math.inf, beta=math.inf)
            return alphabeta_move
        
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
            beta=math.inf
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

        # Get move from Monte Carlo Tree Search
        mcts_move = self.MonteCarloSearch(state, iterations=1000)

        print("Monte Carlo Tree Search selected:", mcts_move)

        if mcts_move is not None:
            print("Is legal:", mcts_move in [
                state.ref[row][column]
                for new_state, row, column in state.successors_with_moves()
            ])

        return move

# Helper class for Monte Carlo Nodes
# Tracks a nodes (grid state letter) attributes
# State, its parent, potential move, and the player playing the move.
class MonteNode:
    def __init__(self, state, parent, move, maximising_player, max_score=100, min_score=100):
        self.state = state
        self.parent = parent
        self.visits = 0
        self.reward = 0
        self.children = []
        self.move = move
        self.maximising_player = maximising_player
        # Scores of both players after reaching this node
        self.max_score = max_score
        self.min_score = min_score

# Run tester method
if __name__ == "__main__":
    groupAgent = Agent("D07", Mode.MCTS)
    print(groupAgent)
    groupAgent.tester()
