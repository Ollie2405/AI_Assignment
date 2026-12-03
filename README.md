# Hinger

## EXECUTION
Each file can be ran individually as each have tester functions.
a3_game or a3_advgame is the entry point.
advanced game contains the main game, while game runs either runs tester or a small sample terminal game.
For the ML pipeline the order is clean.py -> preprocess.py -> feature_engineering.py -> knn.py -> training_and_optimsation.py

## a1__state
- Contains the state class, this defines the 5x5 board as a list of lists of letters, Top left starts at (0,0)
- Each cell is considered empty or active, Active cells contains one counter
- __str__ returns the board
- Neighbours, iterates through potential direction, calculate neighboouring cells by the direction, validating against the grid min and max bounds and appends the neighbour to return it.

- Spread uses BFS, each unvisited active cell starts a new region and marks all connected cells as visited so each region is counted once. 

- Num regions returns the number of unique regions regions (greater than zero) in a connected group of cells. It iteratres through the grid checks if its unique, calls BFS.

- successors(_with_moves). function to make a copy of the original board and find all possible moves that could be made. The function with moves returns the row and column of the potential move that an algorithm could make.

- Various helper functions to caluclate point bonuses and costs, detect hingers and to make a move

## a2_agent
- This contains the agent logic where an AI will make a decision on how to move on the board.
- The main method is nextMove where it will run the chosen algorithm depending on its mode and return the best possible move.
- There are three implemented algorithms which are Alpha-beta pruning, MiniMax, and Monte Carlo Tree Search.
    - Minimax works by assuming one player is attempting to maximise and one is attempting to minimise, it looks ahead and makes the most optimal move assuming the players play most optimally.
        - It gets the list of successors and returns and evaluates the score if depth is reached or there are no move
        - it initially sets the best value to negative infinity then iterates through the next potential moves and recursively calls until it finds the move with the best value by comparing it to the current value
        - Returns the best possible value with the best move
    - Alpha beta works similarly to Minimax algorithm, but this prunes sub optimal branches. Alpha represents the best score for maximising, Beta is the best score for minimising. If alpha becomes greater than or equal to beta, a threshold has been crossed, therefore score is better than the minimising. This stops the algorithm from evaluating all subsequent child states under that branch, saving computational time and power.
    Monte Carlo Tree Search works, Instead of exhaustively searching every possible branch like Minimax or Alpha-Beta, MCTS builds a partial tree probabilistically by running random simulations.
        - select_children starts from the root node, the algorithm traverses down the tree by choosing the best child at each step. It uses Upper Confidence Bound applied to Trees formula. 
            - Exploitation: Favors children that have historically high average rewards (child.reward / child.visits).
            - Exploration: Favors less-visited nodes so the algorithm doesn’t get stuck ignoring potentially good, unexplored paths.
            - If a node or child has zero visits, its UCT score is set to infinity (math.inf) to force exploration.
        - expand_node looks at all possible successors from node.state. If a legal move hasn't been added to node.children yet, it creates a new MonteNode representing that state, adds it to the children list, and returns it.
        - simulate method runs a while loop, picking completely random legal successors (random.choice(sucessors)) until it hits a terminal state (no more successors). It tallies up the scores based on move costs and bonuses and returns the final score difference.
        - backPropogate loop travels upward from the new node to its parents all the way to the root: incrementing node visits and adds simulated reward to the node reward.
        - MonteCarloSearch iterates through children from the root it selects the child with the highest visit count and returns the move associated with that heavily-visited node as the agent's best next move
    - Running this file has a tester method to ensure each algorithm selects a best possible next move.  
    
## a3_game
- This contains the actual game logic
- helper function find_cell iterates through the grid to find a particular cell based of comparison to a letter. It then returns the row and column of that cell, and returns nothing if it cannot search through the grid.
- helper function get_move detects if a player is human and returns an input to allow the user to type in their move, otherwise it is an AI and just returns the next move of the AI
- Final helper function get_next_match_file creates the directory of the match if it does not exist, then creats a file path from how many previous matches have been played, incrementing from one.

- Main game logic is in play
    - Takes the board state, and two agents or players.
    - Retrives names, initialises scores, player turn, total times and move counts, and the file_path for history.
    - It alternates between turns while counters exist on the board.
    - Defines opponent (player=[1] opponent=[0])
    - Calculates time to make decisions
    - Sets a time limit
    - Detects and restricts ilegal moves as well as the forfeit move (z)
    - Fetches row and column from cell, calculates its cost and bonus points for move made, plays the move from the state, calculates the score dependent on whos turn it is.
    - Then depending on turn it calculates statistics (move count, total time taken)
    - It then writes to the match file, the state of the board, what move was made, how long the move took to make, the cost of the move, the bonus points made and whose turn it was.
    - It then switches the turn by changing the index
    - It then determines the outcome of the game by comparing scores of each player, then returning the winner and the scores.

- Running the file has a tester and game function, tester ensures the related methods work, while game returns a playable game for to simulate a real game with an AI 

## clean
- This contains the code relating to cleaning the dataset, the dataset is the landmarks file generated from photo data of ASL images, ten per person for a total of 26 letters.
- This takes an initial directory, cleans it, and outputs two directories, one for the cleaned dataset, and one for figures generated such as graphs,
    - First it loads the dataset using pands, if mediapipe did not detect a hand then it is removed.
    - It then describes class balance and landmark ranges by iterating through the columns which also validates real coordinates. this is then visualised by tallying the number coordinates.
    - It then performs class analysis of the data frame, by tallying the images per letter, listing the smallest and largest classes
    - This is then visualised in a bar chart.
    - The range of landmarks is calculated by fetching the min and max coord values
    - Duplicates are then removed as identical landmarks represent identical photos.

## preprocess
- This contains code relating to normalising hand positions and sizes, removing extreme within-letter outliers, encodes labels and saves the preprocessed landmark table to a file.
    - Establishes input and output directories (`asl_landmarks_step1.csv` and `asl_landmarks_preprocessed.csv`)
    - Sets up a `KEEP_AFTER_REVIEW` list for specific samples flagged by the interquartile range rule that were manually checked and kept
    - Helper function `normalise_landmarks` takes points (coordinates), converts them into an array of floats, inspects the dimensions, and centres the hand by subtracting the wrist coordinates. It then calculates hand size (the maximum Euclidean distance from the wrist), sets any zero values to one to prevent dividing by zero, scales all coordinates by hand size, and returns the coords matching the original shape
    - The main function loads the dataset, validates the coordinates, and converts the dataset into an array of floats in a 3D environment. It calculates the shortest palms and prints the 5 smallest hands to the console, finds the min/max hand sizes, and passes the raw dataset into `normalise_landmarks`
    - Reshapes the normalised points back into rows of 63 values and checks that the wrist is at `(0, 0, 0)` and hand size equals 1
    - Uses the IQR rule to measure each hand's distance from its letter's mean, flagging mild outliers for review and removing extreme outliers (unless they are in the `KEEP_AFTER_REVIEW` list)
    - Encodes letter labels (`A-Z`) into numeric `label_id`s (`0-25`), drops the `detection_status` column if present, and exports the final preprocessed table to a CSV file

## feature_engineering
- This contains code relating to creating fingertip and wrist distance features, calculating Fisher scores to evaluate feature importance, and saving the final feature table.
    - Establishes input, output, and figure export directories (`asl_landmarks_preprocessed.csv`, `asl_landmarks_clean.csv`, and preprocessing figures folder)
    - Defines a dictionary of `FEATURE_PAIRS` mapping specific landmark index pairs (such as fingertips and the wrist) to calculate 12 distinct distance features
    - Helper function `add_features` accepts points (coordinates), validates dimensions for single or multi-hand arrays, and computes the 2D Euclidean distance for each specified landmark pair
    - Function `prepare_features` integrates with normalization (`normalise_landmarks`), drops the wrist coordinates (`x0`, `y0`, `z0`), concatenates the remaining flattened coordinates with the 12 engineered distances to produce the 72 model inputs used for live inference
    - The main function loads the preprocessed dataset, reshapes coordinate columns into a 3D environment, and appends the 12 engineered distance features as new columns in the DataFrame
    - Compares index-middle finger spacing for letters `U` and `V` to demonstrate structural feature differences between open and closed hand shapes
    - Calculates Fisher scores (between-letter spread divided by within-letter spread) for all features, prints the top 10 most useful and bottom 5 least useful features to the console, and generates a bar chart (`feature_importance.png`) highlighting engineered distance features in orange and raw coordinates in blue
    - Validates that live output from `prepare_features` closely matches the table row values for a sample image
    - Drops the wrist coordinate columns, drops `detection_status` if present, and exports the finalized clean feature table to CSV

## knn
- This contains code relating to implementing a K-Nearest Neighbours (KNN) classifier from scratch for Task 2, supporting both Euclidean and Manhattan distance metrics.
    - Implements distance calculation helper functions (`euclidean_distance` and `manhattan_distance`) and registers them in a `DISTANCES` dictionary
    - Defines a custom `KNN` class containing:
        - `__init__`: Sets up the number of neighbours `k` (default 5) and distance metric, with validation checks
        - `fit`: Stores the training data (`X_train` and `y_train`) as converted float values
        - `predict_one`: Calculates the distance from a new hand to every training hand, sorts them from nearest to furthest, selects the `k` nearest labels, and uses `Counter` to determine the most common letter (with ties breaking toward the nearest neighbour)
        - `predict`: Applies `predict_one` across a dataset of multiple hands
        - `score`: Calculates prediction accuracy as the fraction of correctly predicted hands compared to true labels
    - Includes an execution block (`if __name__ == "__main__":`) that performs sanity checks using 2D points and a tiny dummy dataset of `V` and `U` hands
    - Loads the clean ASL landmark dataset (`asl_landmarks_clean.csv`), separates metadata columns from numerical features, and runs a quick 80/20 train-test split demonstration with timing and accuracy readouts

## training_and_optimisation
- This contains code relating to training, hyperparameter tuning, evaluating, and comparing multiple classifiers (kNN, Decision Tree, and Random Forest) using the 72 ASL landmark features.
    - Establishes project directories (`models/` for saved classifiers and `data/training_figures/` for report charts) and defines configuration constants such as `RANDOM_STATE` for reproducibility
    - `load_data`: Loads the cleaned landmark table, separates the 72 features (`X`), character labels (`y`), and student ID groups (`groups`)
    - `evaluate`: Computes classification performance using both accuracy and macro F1 score to ensure balanced metrics across letter categories
    - `cross_validate`: Performs stratified 5-fold cross-validation on training subsets using a fresh model instance per fold, returning mean and standard deviation for performance metrics
    - `tune`: Executes a grid search over hyperparameter combinations using 5-fold cross-validation to identify optimal model settings based on macro F1 score
    - The main execution block (`main`):
        - Splits the dataset into an 80% stratified training set and a 20% untouched test set
        - Establishes baseline performance scores for kNN, Decision Tree, and Random Forest models using default parameters
        - Performs hyperparameter grid searches (tuning `k` and distance metrics for kNN, depth and leaf sizes for Decision Trees, and tree counts and depths for Random Forests)
        - Retrains all three classifiers on the full training set with their optimal parameters and saves the resulting model files as pickles (`.pkl`) into the `models/` directory
        - Evaluates retrained models on the 20% test set, generating and saving confusion matrix plots and a mistake breakdown for the top-performing model
        - Generates and saves tuning curve visualizations and an overall comparative bar chart summarizing baseline, tuned, training, and test performance
        - Runs a "new-person" evaluation using `LeaveOneGroupOut` cross-validation across different student participants to simulate generalisation performance on unseen users

## a3_advGame
- This contains code relating to live ASL hand sign recognition using MediaPipe and trained machine learning models, along with the interactive game controller logic for the Hinger project.
    - `ASLRecognizer`: Loads a saved classification model (e.g., Random Forest), initializes MediaPipe Hands for real-time landmark detection, extracts 21 3D hand coordinates from video frames, and feeds prepared features into the model to predict ASL letters with confidence scores
    - `find_cell` & `is_valid_move`: Helper functions that locate letters on the game board and verify whether a target move or selected cell is legal and active
    - `ASLPlayer`: Manages the webcam capture loop, prompts the user to present an ASL letter, handles key presses (Enter to capture and predict, `Q` to quit), displays visual feedback or error messages on screen, and returns the selected letter move
    - `get_move`: Decides whether a player input comes from a human keyboard entry or an automated AI agent via the ASL webcam player
    - `play`: Manages the overall game loop between two players (Human vs. AI), handles score tracking, move costs, bonuses, illegal moves, and determines the final winner or draw
    - `main`: Initializes the ASL recognizer with the trained model path, sets up the human ASL player and the AI opponent (`Agent` with alpha-beta pruning), and kicks off the Hinger game match
