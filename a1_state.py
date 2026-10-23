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
    def move(self, tile):
         for i in range(0,5):
              for j in range(0,5):
                   if(self.ref[i][j] == tile):
                        self.grid[i][j] = 0
                        return self.grid

    def numRegions(self):
         count = 0
         for i in range(5):
                       for j in range(5):
                            if self.grid[i][j] == 1:
                                 count+=1
         return count

    def tester(self):
        print(self)
        print(self.numRegions())
        self.move('M')
        print('\n')
        print(self)
        print(self.numRegions())
                  

if __name__ == "__main__":
    sa = State([[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1]])
    print("neighbours for (0,0,)are :",sa.neighbours(0,0))
    print("neighbours for (4,3)are :",sa.neighbours(4,3))
    sa.tester()