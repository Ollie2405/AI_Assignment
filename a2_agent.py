from enum import Enum
import a1_state

class Mode(Enum):
	MINIMAX='Minimax'
	ALPHABETA='Alpha-beta'

class Agent:
    name = "D07"

    def __init__(self, mode):
        self.Mode = mode

    def __str__(self):
        return f'{self.name} is on mode {self.Mode}'
    
    def minimax(self):
        # Algorithm
        return None

    def alphabeta(self):
        return None
	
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
        return None

if __name__ == "__main__":
    groupAgent = Agent(Mode.MINIMAX)
    print(groupAgent)
