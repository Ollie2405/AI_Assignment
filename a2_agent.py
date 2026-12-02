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
    def expand_node(self, node):
        # Get move successors
        sucessors = list(node.state.successors_with_moves())

        # If successors is empty return
        if not sucessors:
            return

        # Iterate through row and column in new states
        for new_state, row, column in sucessors:
            # Set the new move as a tuple (row, column)
            new_move = row, column

            # If childs move is equivilant to new move in children list then continue
            if any(child.move == new_move for child in node.children):
                continue

            # Else create next node and append it to children
            else:
                # Alternate the player for the newly created node
                nextNode = MonteNode(new_state, node, new_move, not node.maximising_player)
                node.children.append(nextNode)

            # Return the newly created node
            return nextNode

        # Return None if no new child node was created
        return None


    # Helper function to simulate a random game
    def simulate(self, state, maximising_player):
        # Initialise temporary scores for both players
        max_score = 100
        min_score = 0

        # Continue simulating until a terminal state is reached
        while True:
            # Get all possible successors from the current state
            sucessors = list(state.successors_with_moves())

            # If successors is empty, evaluate the final scores
            if not sucessors:
                return self.evaluate(max_score, min_score)

            # Randomly select one of the available successors
            sucessor = random.choice(sucessors)

            # Get the new state and the coordinates of the selected move
            new_state = sucessor[0]
            row, column = sucessor[1], sucessor[2]

            # Get the cost and bonus associated with the selected move
            cost = state.move_cost(row, column)
            bonus = state.move_bonus(row, column)

            # Update the current state to the selected successor
            state = new_state

            # Update temporary scores depending on which player's turn it is
            if maximising_player == True:
                # Calculate and update the maximising player's score
                sucessor_score = max_score - cost + bonus
                max_score = sucessor_score

                # Switch to the minimising player
                maximising_player = False
            else:
                # Calculate and update the minimising player's score
                sucessor_score = min_score - cost + bonus
                min_score = sucessor_score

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
    def MonteCarloSearch(self, state, depth):
        # Create the root node using the initial state
        new_node = MonteNode(state, None, None, True)

        # Repeat the MCTS process until the search depth is reached
        while depth > 0:
            # Start selection from the root node
            current_node = new_node

            # Continue selecting children while the current node has children
            # and all existing children represent legal moves
            while current_node.children and all(
                child.move in [ (row, column) for _, row, column in current_node.state.successors_with_moves() ]
                for child in current_node.children
            ):
                # Select the child with the highest UCT score
                child = self.select_children(current_node)

                # Move down the tree to the selected child
                current_node = child

            # Expand the current node by creating a new child
            next_node = self.expand_node(current_node)

            # If a new child node was created, simulate from its state
            if next_node != None:
                # Perform a random simulation from the expanded node
                result = self.simulate(next_node.state, next_node.maximising_player)

                # Backpropagate the simulation result through the tree
                self.backPropogate(next_node, result)

            # Decrease the remaining search depth
            depth -= 1  

        # If the root has no children, return None
        if not new_node.children:
            return None

        # Initialise the node with the largest visit count
        largest_node = None
        largest_number = 0

        # Iterate through all children of the root node
        for child in new_node.children:
            # If the child has more visits than the current largest
            if largest_number < child.visits:
                # Update the largest visit count and selected node
                largest_number = child.visits
                largest_node = child
            else:
                # Randomly select a child when the visit count is not larger
                random.choice(new_node.children)

        # Convert the selected move coordinates into the corresponding move label
        best_move = state.ref[largest_node.move[0]][largest_node.move[1]]

        # Return the best move found by the search
        return best_move
    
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
            return alphabeta_move[1]
        
        elif Mode == Mode.MCTS:
            MonteCarloSearch_move = self.MonteCarloSearch(state, 4)
            return MonteCarloSearch_move
        
        else:
            alphabeta_move = self.alphabeta(state, depth=4, alpha=-math.inf, beta=math.inf)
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

        return move

# Helper class for Monte Carlo Nodes
# Tracks a nodes (grid state letter) attributes
# State, its parent, potential move, and the player playing the move.
class MonteNode:
    def __init__(self, state, parent, move, maximising_player):
        self.state = state
        self.parent = parent
        self.visits = 0
        self.reward = 0
        self.children = []
        self.move = move
        self.maximising_player = maximising_player

# Run tester method
if __name__ == "__main__":
    groupAgent = Agent("D07", Mode.MCTS)
    print(groupAgent)
    groupAgent.tester()
