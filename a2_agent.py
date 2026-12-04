#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes an Agent class for Task 2 (minimax, alpha-beta and Monte Carlo Tree Search)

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

# Names of the strategies in the agent's `modes` list (Task 2) and the Mode they select
MODE_NAMES = {'minimax': Mode.MINIMAX, 'alphabeta': Mode.ALPHABETA, 'mcts': Mode.MCTS}

# Best strategy implemented: the default for next_move() (Task 2.3)
DEFAULT_MODE = 'alphabeta'

# Number of Monte Carlo Tree Search iterations (playouts) per move
MCTS_ITERATIONS = 1000

# Convert a strategy given as a Mode or as a name ('minimax', 'alphabeta', 'mcts') to a Mode
def to_mode(mode):
    if isinstance(mode, Mode):
        return mode
    if isinstance(mode, str):
        key = mode.strip().lower().replace('-', '').replace('_', '').replace(' ', '')
        if key in MODE_NAMES:
            return MODE_NAMES[key]
        if key in ('montecarlotreesearch', 'montecarlo'):
            return Mode.MCTS
    raise ValueError(f"Unknown mode {mode!r}; choose one of {list(MODE_NAMES)}")

# Agent class
class Agent:
    # Parameters
    name = "D07"
    mode = Mode.ALPHABETA
    points = 100

    # Initialisation: name is optional and defaults to the group name (Task 2.1)
    # modes is the list of strategies this agent can play (Task 2)
    def __init__(self, name="D07", mode=DEFAULT_MODE):
        self.name = name
        self.modes = list(MODE_NAMES)
        self.mode = to_mode(mode)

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
    # Adds ONE child for a move that has not been tried from this node yet
    # (chosen at random) and returns it; returns None when every move has
    # been tried or the game is over at this node.
    def expand_node(self, node):
        # The first time a node is expanded, list all of its legal moves
        if node.untried is None:
            node.untried = list(node.state.successors_with_moves())

        # If successors is empty return
        if not node.untried:
            return None

        # Take one untried move at random
        new_state, row, column = node.untried.pop(random.randrange(len(node.untried)))

        # Score the move for the player who makes it (cost and bonus are
        # measured on the board BEFORE the move, as in the game)
        cost = node.state.move_cost(row, column)
        bonus = node.state.move_bonus(row, column)
        max_score, min_score = node.max_score, node.min_score
        if node.maximising_player:
            max_score = max_score - cost + bonus
        else:
            min_score = min_score - cost + bonus

        # Alternate the player for the newly created node
        nextNode = MonteNode(new_state, node, (row, column), not node.maximising_player,
                             max_score, min_score)
        node.children.append(nextNode)

        # Return the newly created node
        return nextNode


    # Helper function to simulate a random game
    # Plays random moves from `state` until no counters are left and returns
    # the result for the maximising player (the agent choosing the move):
    # 1 = win, 0.5 = draw, 0 = loss (the game is won on the higher score).
    # max_score and min_score are the scores already reached in the tree.
    def simulate(self, state, maximising_player, max_score=100, min_score=100):
        # Work on a copy so the tree's state is not changed
        board = a1_state.State([row.copy() for row in state.grid])

        # Continue simulating until a terminal state is reached
        while True:
            # Active cells are the legal moves
            active = [(row, column) for row in range(5) for column in range(5)
                      if board.grid[row][column] > 0]

            # If successors is empty, evaluate the final scores
            if not active:
                if max_score > min_score:
                    return 1.0
                if max_score == min_score:
                    return 0.5
                return 0.0

            # Randomly select one of the available moves
            row, column = random.choice(active)

            # Get the cost and bonus associated with the selected move
            cost = board.move_cost(row, column)
            bonus = board.move_bonus(row, column)

            # Play the move
            board.grid[row][column] -= 1

            # Update temporary scores depending on which player's turn it is
            if maximising_player == True:
                # Calculate and update the maximising player's score
                max_score = max_score - cost + bonus

                # Switch to the minimising player
                maximising_player = False
            else:
                # Calculate and update the minimising player's score
                min_score = min_score - cost + bonus

                # Switch to the maximising player
                maximising_player = True


    # Helper method to backpropagate the simulation reward
    def backPropogate(self, node, reward):
        # Continue until the root node is reached
        while node is not None:
            # Increase the visit count for the current node
            node.visits += 1

            # Add the simulation reward to the current node's total reward
            node.reward += reward

            # Move to the parent node
            node = node.parent


    # Main method to perform Monte Carlo Tree Search
    # depth = number of iterations (playouts). Each iteration:
    #   1. selection   - from the root, follow the child with the best UCT score
    #                    while the node is FULLY expanded (every move tried);
    #   2. expansion   - add one untried move as a new child;
    #   3. simulation  - random playout to the end of the game (win/draw/loss);
    #   4. backpropagation - add the result to every node on the path.
    # The move whose child was visited most is returned.
    def MonteCarloSearch(self, state, depth):
        # Create the root node using the initial state
        new_node = MonteNode(state, None, None, True)

        # Repeat the MCTS process for the requested number of iterations
        while depth > 0:
            # Start selection from the root node
            current_node = new_node

            # Selection: descend only through nodes whose moves have ALL been tried
            while (current_node.untried is not None and not current_node.untried
                   and current_node.children):
                # Select the child with the highest UCT score
                current_node = self.select_children(current_node)

            # Expansion: create a new child (None at the end of the game)
            next_node = self.expand_node(current_node)
            if next_node is None:
                next_node = current_node

            # Simulation: random playout, scored from the agent's point of view
            result = self.simulate(next_node.state, next_node.maximising_player,
                                   next_node.max_score, next_node.min_score)

            # Backpropagate the simulation result through the tree
            self.backPropogate(next_node, result)

            # Decrease the remaining number of iterations
            depth -= 1

        # If the root has no children, return None
        if not new_node.children:
            return None

        # Choose the most visited move (ties: higher average result)
        largest_node = max(new_node.children,
                           key=lambda child: (child.visits, child.reward / max(child.visits, 1)))

        # Convert the selected move coordinates into the corresponding move label
        best_move = state.ref[largest_node.move[0]][largest_node.move[1]]

        # Return the best move found by the search
        return best_move

    '''
    Function to return agents best next move
    Parameters are itself, the current state/board and the mode (algorithm):
    a Mode or one of the names in self.modes ('minimax', 'alphabeta', 'mcts').
    The default is the best strategy implemented (alpha-beta).
    Returns a move letter, or None if no move is possible.
    '''
    def next_move(self, state, mode=DEFAULT_MODE):
        mode = to_mode(mode)
        if mode == Mode.MINIMAX:
            minimax_move = self.minimax(state, depth=4, isMaximizing=True)
            return minimax_move[1]

        elif mode == Mode.MCTS:
            MonteCarloSearch_move = self.MonteCarloSearch(state, MCTS_ITERATIONS)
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
        mcts_move = self.MonteCarloSearch(state, depth=1000)

        print("Monte Carlo Tree Search selected:", mcts_move)

        if mcts_move is not None:
            print("Is legal:", mcts_move in [
                state.ref[row][column]
                for new_state, row, column in state.successors_with_moves()
            ])

        # Task 2 requirements: modes list, default name and default mode
        print("Modes:", self.modes)
        print("Default agent:", Agent())
        print("next_move with the default mode:", self.next_move(state))
        empty = a1_state.State([[0] * 5 for _ in range(5)])
        print("next_move on an empty board:", self.next_move(empty))

        return move

# Helper class for Monte Carlo Nodes
# Tracks a nodes (grid state letter) attributes
# State, its parent, potential move, and the player playing the move.
# maximising_player is True when the agent (the root player) moves next;
# max_score / min_score are the agent's and the opponent's scores so far;
# untried holds the moves not yet expanded (None until first expanded).
class MonteNode:
    def __init__(self, state, parent, move, maximising_player, max_score=100, min_score=100):
        self.state = state
        self.parent = parent
        self.visits = 0
        self.reward = 0
        self.children = []
        self.move = move
        self.maximising_player = maximising_player
        self.max_score = max_score
        self.min_score = min_score
        self.untried = None

# Run tester method
if __name__ == "__main__":
    groupAgent = Agent("D07", Mode.MCTS)
    print(groupAgent)
    groupAgent.tester()
