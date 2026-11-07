from enum import Enum
import math
import a1_state

class Mode(Enum):
	MINIMAX='Minimax'
	ALPHABETA='Alpha-beta'

class Agent:
    name = "D07"
    mode = Mode.ALPHABETA
    points = 100
    
    def __init__(self, name, mode):
        self.name = name
        self.mode = mode

    def __str__(self):
        return f'{self.name} is on mode {self.mode}'
    
    def minimax(self):
        # Algorithm
        return None
    
    def evaluate(self, maxScore, minScore):
        difference = maxScore - minScore
        return difference

    def alphabeta(self, state, depth, alpha, beta, minScore):
        maxScore = 100
        bestValue = -math.inf
        best_move = None
        
        moves = list(state.successors_with_moves())
        
        for new_state, r, c in moves:
            cost = state.move_cost(r,c)
            bonus = state.move_bonus(r,c)
            
            successorScore = maxScore - cost + bonus
            
            value = self.alphabeta_helper(new_state,
                                  depth-1,
                                  alpha,
                                  beta,
                                  False,
                                  successorScore,
                                  minScore
                                )
            
            if value > bestValue:
                bestValue = value
                best_move = state.ref[r][c]
            alpha = max(alpha, bestValue)    # update what is guaranteed for me, so pruning works
        return best_move

    def alphabeta_helper(self,
                  state,
                  depth,
                  alpha,
                  beta,
                  maximisingPlayer,
                  maxScore,
                  minScore):
        if depth == 0:
            return self.evaluate(maxScore, minScore)
        
        sucessors = list(state.successors_with_moves())
        
        if not sucessors :
            return self.evaluate(maxScore, minScore)
        
        if maximisingPlayer:
            
            bestVal = -math.inf
            
            for new_state, r,c in sucessors:
                
                cost = state.move_cost(r,c)
                bonus = state.move_bonus(r,c)
                
                successorScore = maxScore - cost + bonus
                
                value = self.alphabeta_helper(new_state,
                               depth-1,
                               alpha,
                               beta,
                               False,
                               successorScore,
                               minScore
                            )
                
                if bestVal < value:
                    bestVal = value
                
                if bestVal > alpha:
                    alpha = bestVal
                
                if alpha >= beta:
                    break
            return bestVal
        
        else:
            bestVal = math.inf
            
            for new_state, r, c in sucessors:
                cost = state.move_cost(r,c)
                bonus = state.move_bonus(r,c)
                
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
	
    def next_move(self, state, Mode):
        if Mode == Mode.MINIMAX:
            # Check board state
            # check possible moves
            # Make best possible choice depending on mode
            return None
            
        elif Mode == Mode.ALPHABETA:
            return None
        
        else:
            return None
    def tester(self):
        grid = [
            [1, 1, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1]
        ]

        state = a1_state.State(grid)

        print("Initial board:")
        print(state)

        print("Available moves:")
        print([state.ref[r][c] for new_state, r, c in state.successors_with_moves()])

        move = self.alphabeta(
            state,
            depth=4,
            alpha=-math.inf,
            beta=math.inf,
            minScore=100
        )

        print("Agent selected:", move)

        if move is not None:
            print("Is legal:", move in [
                state.ref[r][c]
                for new_state, r, c in state.successors_with_moves()
            ])

        return move

if __name__ == "__main__":
    groupAgent = Agent("D07", Mode.MINIMAX)
    print(groupAgent)
    groupAgent.tester()
