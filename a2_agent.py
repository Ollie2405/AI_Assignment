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
    
    def minimax(self, state, depth, isMaximizing, maxScore = 100, minScore = 0):

        successors = list(state.successors_with_moves())
        if depth == 0 or not successors:
            return self.evaluate(maxScore, minScore), None

        best_move = None

        if isMaximizing:
            bestValue = -math.inf
            for new_state, r, c in successors:
                cost = state.move_cost(r, c)
                bonus = state.move_bonus(r, c)
                successorScore = maxScore - cost + bonus
                value, _ = self.minimax(new_state, depth - 1, False, successorScore, minScore)
                
                if value > bestValue:
                    bestValue = value
                    best_move = state.ref[r][c]
            return bestValue, best_move

        else:
            bestValue = math.inf
            for new_state, r, c in successors:
                cost = state.move_cost(r, c)
                bonus = state.move_bonus(r, c)
                successorScore = minScore - cost + bonus
                value, _ = self.minimax(new_state, depth - 1, True, maxScore, successorScore)
                
                if value < bestValue:
                    bestValue = value
                    best_move = state.ref[r][c]
            return bestValue, best_move
    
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

            minimax_move = self.minimax(state, depth=4, isMaximizing=True)
            return minimax_move[1]
            
        elif Mode == Mode.ALPHABETA:
                        return self.alphabeta(state, depth=4, alpha=-math.inf, beta=math.inf, minScore=100)
        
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

        print("Alpha Beta selected:", move)
        
        move = self.minimax(
            state,
            depth=4,
            isMaximizing=True,
        )
        
        print("Minimax selected:", move[1])

        if move[1] is not None:
            print("Is legal:", move[1] in [
                state.ref[r][c]
                for new_state, r, c in state.successors_with_moves()
            ])

        return move

if __name__ == "__main__":
    groupAgent = Agent("D07", Mode.MINIMAX)
    print(groupAgent)
    groupAgent.tester()
