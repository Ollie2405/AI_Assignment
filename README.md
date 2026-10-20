# Hinger

## Board State and Legal Moves
- 5x5 board
- Top left (0,0)
- Each cell is empty or active
- Actives contains one counter
- Cells are defined as adjacent if max | (0,1) (0,2) => max{|0-0|,|1-2|}=1
- Any direction including diagonal

## The Omega Region

- Active region is a connected set of active cells
- Denoted by omega region
connected by active cells
- All active cells adjacent to any cell are included


## The Hinger Cell

Hinger is a counter that when removed breaks up an omega region
- hinger is a special active cell
only one counter and when a move is made the cell becomes empty and number of active regions increase by one or more

## Rules

- In Hinger, a single legitimate move consists of removing one counter from an active cell. Each board position is associated with a unique letter from ‘A’ to ‘Y’, representing the corresponding move.
- The game is played by two players who take turns removing one counter from the board until a player declare the end of the game or all counters are removed.
- The cost of a move is the number of active cells adjacent to (i,j).
he bonus awarded for a move on cell (i,j) is 100 points if the cell (i,j) is a hinger at the time the move is made; otherwise, the bonus is 0
points.
- Each player is assigned 100 points at the start, every move deducts points
a player's final score is calculated as: Final Score = 100 + (total bonuses)−(total costs).
- The player who plays ‘Z’ loses the game immediately. Otherwise, once all counters have been removed from the board, the game ends and the player with the higher score wins the game. 
- If both players have the same score, the game is declared a draw.
- Z is forfeit => not a move on the board
