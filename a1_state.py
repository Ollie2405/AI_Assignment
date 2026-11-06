# Tasks 1.1 to 1.8
#The 8 directions around the cell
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

    """def __str__(self) -> str:
        rows = []
        for i in range(0,5):
                rows.append(str(self.grid[i]))
        return "\n".join(map(str,rows))"""
    def __str__(self) -> str:
        # Return the board as text: one row per line, cells separated by spaces witout borders
        rows = []
        for row in self.grid: #instead of (range(0,5)) so we can reuse the code for any other board
            rows.append(" ".join(str(c) for c in row))#no need for map
        return "\n".join(rows)
    def neighbours(self,r,c):
         result = []
         for dr,dc in Directions:
              nr = dr + r
              nc = dc + c
              if 0 <= nr < 5 and 0<= nc < 5:
                   result.append ((nr,nc))
         return result
    #I use BFS: each unvisited active cell starts a new region, and BFS marks all connected cells as visited, so each region is counted once.
    def spread(self,r,c,visited):
         visited.add((r,c))
         to_visit = [(r,c)]
         while to_visit:
              cr,cc = to_visit.pop(0)
              for nr , nc in self.neighbours(cr , cc):
                   if self.grid[nr][nc] > 0 and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        to_visit.append((nr, nc))
    def numRegions(self) -> int:
         visited = set()
         count = 0
         for r in range(5):
              for c in range(5):
                   if self.grid[r][c]>0 and (r,c) not in visited:
                        count +=1
                        self.spread(r,c,visited)
         return count 

# to prevent illegal moves: if the cell empty (0 ) or the letter not in the board
    def move(self, tile):
         for i in range(0,5):
              for j in range(0,5):
                   if self.ref[i][j] == tile:
                      if  self.grid[i][j] > 0:
                          self.grid[i][j] -= 1
                          return True
                      return False
         return False 
# successors function to make a copy of the original board then find all the possible changes after each  move without change the origin board
 # later the agent (minimax / alpha-beta) uses these states to compare moves and choose the best
    def successors(self):
        for r in range(5):
             for c in range(5):
                  if self.grid[r][c] > 0 :#to check if its an active cell so we can make a move 
                       new_grid =[row.copy() for row in self.grid] #will make a copy of the board
                       new_grid[r][c] -= 1 #will apply the move on the copy borad 
                    #    pos = self.ref[r][c]
                       yield (State(new_grid), r, c) #make a generator with yield to save memory and it will give back the new state
    
    
                   
 #A hinger is that cell when we romove it will increase the numbers of regions
    def is_hinger(self,r,c):
         if self.grid[r][c] != 1: # if its empty so its not hinger
              return False
         nrBefore = self.numRegions() # the number of regions before move
         self.grid[r][c] = 0 # temprory empty it 
         nrAfter = self.numRegions() # to count the number of regions after move
         self.grid[r][c] = 1 # return the cell back 
         return nrAfter > nrBefore # if the number of regions increase after move then its hinger
    # to count the number of hingers
    def numHingers(self):
         count = 0
         for r in range(5):
              for c in range (5):
                   if self.is_hinger(r,c):
                        count += 1
         return count
    
    def move_cost(self, r, c):
          nbrs = self.neighbours(r, c)
          cost = 0
          
          for nr, nc in nbrs:
               if self.grid[nr][nc] > 0:
                    cost = cost+1
          
          return cost
    def move_bonus(self, r, c):
          if self.is_hinger(r, c):
               return 100
          else:
               return 0
     


    def tester(self):
        print(self)
        print(self.numRegions())
        self.move('M')
        print('\n')
        print(self)
        print(self.numRegions())
              
                    

if __name__ == "__main__":
    sa = State([[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1]])
    s1 = State([[1, 1, 0, 0, 1],
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1],
                [0, 0, 0, 0, 1]])
    print("neighbours for (0,0,)are :",sa.neighbours(0,0))
    print("neighbours for (4,3)are :",sa.neighbours(4,3))
    print("regions in sa:", sa.numRegions()) 
    print("regions in sa:", sa.numRegions()) 
    print("the number of hingers  in sa is :", sa.numHingers())
    print("neighbours for (0,0,)are :",s1.neighbours(0,0))
    print("neighbours for (4,3)are :",s1.neighbours(4,3))
    print("move cost for (4,3)are :",s1.move_cost(4,3))
    print("regions in s1:", s1.numRegions()) 
    print("the number of hingers  in s1 is :", s1.numHingers())
    print("successors of s1 :",len(list(s1.successors())))
    print(s1)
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
    #to test the successors method on full and empty state
    full = State([[1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1]])
    print("successors of full state :",len(list(full.successors())))
    emp= State([[0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0]])
    print("successors of empty state :",len(list(emp.successors())))
           
    sa.tester()
    s1.tester() 