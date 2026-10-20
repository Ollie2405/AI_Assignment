# Tasks 1.1 to 1.8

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

    def __str__(self) -> str:
        rows = []
        for i in range(0,5):
                rows.append(str(self.grid[i]))
        return "\n".join(map(str,rows))


if __name__ == "__main__":
    s1 = State([[1,2,3,4,5],[1,2,3,4,5],[1,2,3,4,5],[1,2,3,4,5],[1,2,3,4,5]])
    print(s1)