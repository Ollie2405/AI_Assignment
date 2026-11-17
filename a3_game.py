from a1_state import State
from a2_agent import Agent, Mode


def find_cell(state, letter):
    for r in range(5):
        for c in range(5):
            if state.ref[r][c] == letter:
                return r , c
            
    return None

def get_move(state, player, name):
    if player is None:    #if it's human player
        return input(f"{name}, enter your move from A to Y OR Z to end").strip().upper()
    return player.next_move(state, player.mode) #AI player


def play(state, agentA, agentB):
    players = [agentA ,agentB]
    names = [agentA.name if agentA else "Human A", 
             agentB.name if agentB else "Human B"]
    if names[0] == names[1]:
        names = [names[0] + " (A)", names[1] + " (B)"]
    scores = [100, 100]
    turn = 0
    print(state)
    #Alternate turns while there are counters on the board
    while any(cell > 0 for row in state.grid for cell in row):
        other = 1 - turn                           # the opponent
        move = get_move(state, players[turn], names[turn])
        print(f"{names[turn]} plays {move}")

        # Playing 'Z' ends the game: that player loses
        if move == 'Z':
            print(f"{names[turn]} declared the end of the game and loses. {names[other]} wins!")
            return names[other], scores[other]

        #Illegal move: not a board letter, or an empty cell -> opponent wins
        cell = find_cell(state, move) if isinstance(move, str) else None
        if cell is None or state.grid[cell[0]][cell[1]] == 0:
            print(f"Illegal move by {names[turn]}. {names[other]} wins!")
            return names[other], scores[other]
        
        r, c = cell
        cost = state.move_cost(r, c)
        bonus = state.move_bonus(r, c) 
        state.move(move)
        scores[turn] = scores[turn] - cost + bonus

        print(state)
        print(f"cost {cost}, bonus {bonus} | {names[0]}: {scores[0]}  {names[1]}: {scores[1]}\n")
        turn = other                               # switch player
        #Board is empty: higher score wins, equal scores is a draw
    if scores[0] == scores[1]:
         print(f"Draw! Both players have {scores[0]}.")
         return None
    winner = 0 if scores[0] > scores[1] else 1
    print(f"{names[winner]} wins with {scores[winner]} points!")
    return names[winner], scores[winner]
class FixedPlayer:
    def __init__(self, name, letter):
        self.name = name
        self.mode = None
        self.letter = letter

    def next_move(self, state, mode):
        return self.letter
def s1_board():
    return State([[1, 1, 0, 0, 1],
                  [1, 1, 0, 0, 0],
                  [0, 0, 1, 1, 1],
                  [0, 0, 0, 1, 1],
                  [0, 0, 0, 0, 1]])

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





if __name__ == "__main__":
    tester()

