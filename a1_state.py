#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a State class for Task 1

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   21/10/2026
"""

# Tasks 1.1 to 1.8
# The 8 directions around the cell
Directions = [(-1,-1),(-1,0),(-1,1),
               (0,-1) ,       (0,1),
               (1,-1) , (1,0),(1,1)]

class State:

     grid = None

     ref = [
          ['A','B','C','D','E'],
          ['F','G','H','I','J'],
          ['K','L','M','N','O'],
          ['P','Q','R','S','T'],
          ['U','V','W','X','Y'],
     ]

     def __init__(self, grid):
          self.grid = grid

     # Return the board as text: one row per line, cells separated by spaces witout borders
     def __str__(self):
          rows = []
          # Iterate through rows in a configurable sized grid
          for row in self.grid:
               # Append row to string
               rows.append(" ".join(str(column) for column in row))
          return "\n".join(rows)

     # Return neighbouring cells
     def neighbours(self, row, column):
          result = []
          # Iterate through potential directions
          for delta_row, delta_column in Directions:
               # Calculate Neighboruing cells 
               new_row = delta_row + row
               new_column = delta_column + column
               # Validate against grid bounds
               if 0 <= new_row < 5 and 0<= new_column < 5:
                    # Append valid move
                    result.append ((new_row,new_column))
          return result

     # BFS: each unvisited active cell starts a new region, and BFS marks all connected cells as visited, so each region is counted once.
     def spread(self,row, column, visited):
          visited.add((row,column))
          to_visit = [(row, column)]
          # Loop while list is not empty
          while to_visit:
               # Take next cell
               current_row, current_column = to_visit.pop(0)
               # Check adjacent neighbours
               for new_row , new_column in self.neighbours(current_row , current_column):
                    if self.grid[new_row][new_column] > 0 and (new_row, new_column) not in visited:
                         # If region greater than zero (valid) 
                         # Adds to visited appends to to_visit queue so its neighbours will be checked
                         visited.add((new_row, new_column))
                         to_visit.append((new_row, new_column))

     # Counts and returns the number of unique regions (greater than 0) in a connected group of cells
     def numRegions(self) -> int:
          visited = set()
          count = 0
          # Iterate through the grid
          for row in range(5):
               for column in range(5):
                    # Check if it is in vistied and is greater than zero
                    if self.grid[row][column]>0 and (row, column) not in visited:
                         count +=1
                         # Calls BFS to check further cells
                         self.spread(row, column, visited)
          return count 

     # to prevent illegal moves: if the cell is empty (0) or the letter is not on the board
     # Returns true if the move is valid otherwise it returns false
     def move(self, tile):
          # Iterate through Grid
          for row in range(0,5):
               for column in range(0,5):
                    # When it gets to the tile input
                    if self.ref[row][column] == tile:
                         # If it is valid return true
                         if self.grid[row][column] > 0:
                              # Set the tile to 0 / played tile
                              self.grid[row][column] -= 1
                              return True
                         return False
          return False
      
     # Successors function to make a copy of the original board then find all the possible changes after each move without changing the original board
     # Later the agent (minimax / alpha-beta) uses these states to compare moves and choose the optimal move
     def successors_with_moves(self):
          # Iterate through board 
          for row in range(5):
               for column in range(5):
                    # If cell is active
                    if self.grid[row][column] > 0 : 
                         # Copy the board
                         new_grid =[row.copy() for row in self.grid]
                         # Apply the move on the new board
                         new_grid[row][column] -= 1  
                         # Make a generator with yield to save memory and it will give back the new state
                         yield (State(new_grid), row, column) 

    # Similar function, which does not return the additional row and column on the board
     def successors(self):
          for row in range(5):
               for column in range(5):
                    if self.grid[row][column] > 0:
                         new_grid = [row.copy() for row in self.grid]
                         new_grid[row][column] -= 1
                         yield State(new_grid)
                   
     # A hinger is a cell that when removed, increases the number of regions
     def is_hinger(self, row, column):
          # If it is empty then it is not a hinger
          if self.grid[row][column] != 1: 
               return False

          # The number of regions before move
          new_row_before = self.numRegions()
          self.grid[row][column] = 0 # Temprorily empty it 

          # To count the number of regions after move
          new_row_after = self.numRegions()
          self.grid[row][column] = 1 # Return the cell back 

          # If the number of regions increase after move then its hinger
          return new_row_after > new_row_before
    
     # To count the number of hingers
     def numHingers(self):
          count = 0
          # Iterate through grid
          for row in range(5):
               for column in range (5):
                    # Check if it is hinger
                    if self.is_hinger(row, column):
                         count += 1
          return count

    # Calculate Move cost.
    # Returns cost
     def move_cost(self, row, column):
          # Get neighbours
          neighbours = self.neighbours(row, column)
          cost = 0
          # For new row and column in neighbour cells
          for new_row, new_column in neighbours:
               # If move is valid
               if self.grid[new_row][new_column] > 0:
                    # Increment cost
                    cost = cost + 1
          
          return cost

     # Calculate move bonus
     def move_bonus(self, row, column):
          # If the cell is a hinger return bonus
          if self.is_hinger(row, column):
               return 100
          else:
               return 0
     
# Tester function to test State
def tester():
     # Initialise sa, the State s1 of Figure 1.1 (Task 1.8a)
     sa = State([[1, 1, 0, 0, 1],
                    [1, 1, 0, 0, 0],
                    [0, 0, 1, 1, 1],
                    [0, 0, 0, 1, 1],
                    [0, 0, 0, 0, 1]])
     print(sa)

     print("neighbours for (0,0) are :", sa.neighbours(0, 0))
     print("neighbours for (4,3) are :", sa.neighbours(4, 3))
     print("regions in s1:", sa.numRegions())
     print("the number of hingers in s1 is :", sa.numHingers())
     print("successors of s1 :", len(list(sa.successors())))
     print(sa)   # must be unchanged after successors

     # To test move on a separate copy, so board is not changed
     s3 = State([[1, 1, 0, 0, 1],
                    [1, 1, 0, 0, 0],
                    [0, 0, 1, 1, 1],
                    [0, 0, 0, 1, 1],
                    [0, 0, 0, 0, 1]])
     print("move C (empty cell):", s3.move('C'))
     print("move Z (not a cell):", s3.move('Z'))
     print("move M (has counter):", s3.move('M'))
     print("cell M after move:", s3.grid[2][2])
     print("move M again:", s3.move('M'))

     # To test on full and empty states
     full = State([[1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1]])
     print("regions in full state :", full.numRegions())
     print("the number of hingers in full state is :", full.numHingers())
     print("successors of full state :", len(list(full.successors())))
     emp = State([[0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]])
     print("successors of empty state :", len(list(emp.successors())))

# Call tester
if __name__ == "__main__":
     tester()