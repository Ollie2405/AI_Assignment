#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Tests for Part 1: State (Task 1), Agent incl. MCTS (Task 2) and the game with its extra features (Task 3)

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   06/12/2026
"""

"""
Standard library only. Run from the project folder:
    python -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import math
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import a1_state                                       # noqa: E402
import a2_agent                                       # noqa: E402
import a3_game                                        # noqa: E402
from a1_state import State                            # noqa: E402
from a2_agent import Agent, Mode, MonteNode           # noqa: E402

S1 = [[1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1], [0, 0, 0, 1, 1], [0, 0, 0, 0, 1]]
S2 = [[1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1], [0, 0, 0, 1, 1], [0, 0, 0, 0, 0]]
S3 = [[1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [0, 0, 0, 1, 1], [0, 0, 0, 1, 1], [0, 0, 0, 0, 0]]
EMPTY = [[0] * 5 for _ in range(5)]
FULL = [[1] * 5 for _ in range(5)]
LINE = [[0] * 5, [0] * 5, [1] * 5, [0] * 5, [0] * 5]


def board(grid):
    return State([row.copy() for row in grid])


def legal_letters(state):
    return [state.ref[r][c] for _, r, c in state.successors_with_moves()]


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class SlowPlayer:
    """Waits before answering, to test the time limit."""
    def __init__(self, name, letter, delay):
        self.name, self.mode, self.letter, self.delay = name, None, letter, delay

    def next_move(self, state, mode=None):
        time.sleep(self.delay)
        return self.letter


class RandomPlayer:
    def __init__(self, name, seed):
        self.name, self.mode, self.random = name, None, random.Random(seed)

    def next_move(self, state, mode=None):
        moves = legal_letters(state)
        return self.random.choice(moves) if moves else None


# ============================================================================
# Task 1: State
# ============================================================================

class TestState(unittest.TestCase):

    def test_str_matches_figure_1_1(self):
        self.assertEqual(str(board(S1)), "1 1 0 0 1\n1 1 0 0 0\n0 0 1 1 1\n0 0 0 1 1\n0 0 0 0 1")

    def test_regions_and_hingers_of_figure_1_1(self):
        self.assertEqual(board(S1).numRegions(), 2)            # (0,4) + the rest
        self.assertEqual(board(S3).numRegions(), 3)            # s3 has three regions
        s2 = board(S2)
        self.assertTrue(s2.is_hinger(2, 2))                    # bold cell of s2
        self.assertGreaterEqual(s2.numHingers(), 1)
        self.assertEqual(board(EMPTY).numRegions(), 0)
        self.assertEqual(board(FULL).numHingers(), 0)

    def test_move_cost_and_bonus_of_figure_1_1(self):
        s1, s2 = board(S1), board(S2)
        self.assertEqual((s1.move_cost(4, 4), s1.move_bonus(4, 4)), (2, 0))     # Alice's move Y
        self.assertEqual((s2.move_cost(2, 2), s2.move_bonus(2, 2)), (3, 100))   # Bob's move M

    def test_move_only_when_legal(self):
        s = board(S1)
        self.assertFalse(s.move('C'))                          # empty cell
        self.assertFalse(s.move('Z'))                          # not a cell
        self.assertTrue(s.move('M'))
        self.assertEqual(s.grid[2][2], 0)
        self.assertFalse(s.move('M'))

    def test_successors_leave_state_unchanged(self):
        s = board(S1)
        successors = list(s.successors())
        self.assertEqual(len(successors), 11)
        self.assertEqual(s.grid, S1)
        self.assertEqual(len(list(board(EMPTY).successors())), 0)

    def test_tester_runs(self):
        quiet(a1_state.tester)


# ============================================================================
# Task 2: Agent API
# ============================================================================

class TestAgentAPI(unittest.TestCase):

    def test_name_and_mode_are_stored(self):
        agent = Agent("D07", Mode.ALPHABETA)
        self.assertEqual(agent.name, "D07")
        self.assertEqual(agent.mode, Mode.ALPHABETA)
        self.assertEqual(Agent("Other", Mode.MCTS).name, "Other")

    def test_three_modes(self):
        self.assertEqual({Mode.MINIMAX, Mode.ALPHABETA, Mode.MCTS}, set(Mode))

    def test_alphabeta_mode_uses_alphabeta(self):
        s = board(S1)
        agent = Agent("D07", Mode.ALPHABETA)
        expected = agent.alphabeta(board(S1), depth=4, alpha=-math.inf, beta=math.inf)
        self.assertEqual(agent.next_move(s, Mode.ALPHABETA), expected)

    def test_minimax_and_alphabeta_choose_the_same_move(self):
        # Alpha-beta only prunes branches that cannot change the result
        for grid in (S1, S2, LINE):
            agent = Agent("D07", Mode.ALPHABETA)
            self.assertEqual(agent.next_move(board(grid), Mode.MINIMAX),
                             agent.next_move(board(grid), Mode.ALPHABETA), grid)

    def test_str(self):
        text = str(Agent("D07", Mode.ALPHABETA))
        self.assertIn("D07", text)
        self.assertIn("ALPHABETA", text)

    def test_every_mode_returns_a_legal_move_or_none(self):
        random.seed(0)
        for grid in (S1, S2, LINE, FULL, [[0] * 5, [0] * 5, [0, 0, 1, 0, 0], [0] * 5, [0] * 5]):
            for mode in Mode:
                move = Agent("D07", mode).next_move(board(grid), mode)
                self.assertIn(move, legal_letters(board(grid)), (grid, mode))
        for mode in Mode:
            self.assertIsNone(Agent("D07", mode).next_move(board(EMPTY), mode))

    def test_next_move_does_not_change_the_board(self):
        for mode in Mode:
            s = board(S1)
            Agent("D07", mode).next_move(s, mode)
            self.assertEqual(s.grid, S1, mode)

    def test_tester_runs(self):
        quiet(Agent("D07", Mode.MCTS).tester)


# ============================================================================
# Task 2.6*: Monte Carlo Tree Search
# ============================================================================

class TestMCTS(unittest.TestCase):

    def setUp(self):
        random.seed(1234)
        self.agent = Agent("D07", Mode.MCTS)

    def search_root(self, grid, iterations):
        roots = []
        original = MonteNode.__init__

        def spy(node, *args, **kwargs):
            original(node, *args, **kwargs)
            if args[1] is None:
                roots.append(node)
        MonteNode.__init__ = spy
        try:
            move = self.agent.MonteCarloSearch(board(grid), iterations)
        finally:
            MonteNode.__init__ = original
        return move, roots[0]

    def test_all_root_moves_are_explored(self):
        for grid in (S1, LINE, FULL):
            move, root = self.search_root(grid, 300)
            self.assertEqual(len(root.children), len(legal_letters(board(grid))))
            self.assertEqual(root.visits, 300)
            self.assertEqual(sum(child.visits for child in root.children), 300)

    def test_prefers_hinger_moves(self):
        # The 100-point hinger bonus decides these positions
        for grid, good in ((S1, {"G", "M"}), (S2, {"G", "M"}), (LINE, {"L", "M", "N"})):
            picks = [self.agent.MonteCarloSearch(board(grid), 1000) for _ in range(5)]
            self.assertTrue(set(picks) <= good, (grid, picks))

    def test_child_scores_follow_the_game_rules(self):
        _, root = self.search_root(S2, 50)
        for child in root.children:
            row, column = child.move
            s2 = board(S2)
            expected = 100 - s2.move_cost(row, column) + s2.move_bonus(row, column)
            self.assertEqual(child.max_score, expected)        # the agent moved
            self.assertEqual(child.min_score, 100)
            self.assertFalse(child.maximising_player)          # opponent moves next
            self.assertEqual(sum(map(sum, child.state.grid)), sum(map(sum, S2)) - 1)

    def test_terminal_and_single_move_positions(self):
        self.assertIsNone(self.agent.MonteCarloSearch(board(EMPTY), 100))
        single = [[0] * 5, [0] * 5, [0, 0, 1, 0, 0], [0] * 5, [0] * 5]
        self.assertEqual(self.agent.MonteCarloSearch(board(single), 50), "M")

    def test_simulation_outcomes(self):
        # On a finished board the reward is the score difference (agent - opponent)
        empty = board(EMPTY)
        self.assertEqual(self.agent.simulate(empty, True, 150, 100), 50)      # agent ahead
        self.assertEqual(self.agent.simulate(empty, True, 100, 100), 0)       # draw
        self.assertEqual(self.agent.simulate(empty, True, 90, 100), -10)      # agent behind
        for _ in range(200):                                                  # random playouts
            self.assertIsInstance(self.agent.simulate(board(S1), True, 100, 100), int)
        s = board(S1)
        self.agent.simulate(s, True, 100, 100)
        self.assertEqual(s.grid, S1)                                          # playout works on copies

    def test_repeated_searches_are_reproducible_with_a_seed(self):
        random.seed(7)
        first = [self.agent.MonteCarloSearch(board(FULL), 300) for _ in range(3)]
        random.seed(7)
        second = [self.agent.MonteCarloSearch(board(FULL), 300) for _ in range(3)]
        self.assertEqual(first, second)

    def test_runtime(self):
        start = time.perf_counter()
        self.agent.next_move(board(FULL), Mode.MCTS)                          # 1,000 iterations
        self.assertLess(time.perf_counter() - start, 10.0)

    def test_beats_a_random_player(self):
        wins = 0
        for seed in range(6):
            random.seed(seed)
            result = quiet(a3_game.play, board(S1), Agent("MCTS", Mode.MCTS), RandomPlayer("Random", seed))
            wins += result is not None and result[0] == "MCTS"
        self.assertGreaterEqual(wins, 5)

    def test_plays_complete_games_against_other_agents(self):
        for opponent in (Mode.ALPHABETA, Mode.MINIMAX):
            result = quiet(a3_game.play, board(S1), Agent("MCTS", Mode.MCTS), Agent("Other", opponent))
            self.assertTrue(result is None or result[0] in ("MCTS", "Other"))


# ============================================================================
# Task 3: game rules and Task 3b extra features
# ============================================================================

class TestGame(unittest.TestCase):

    def test_original_tester_results_unchanged(self):
        self.assertEqual(quiet(a3_game.play, a3_game.s1_board(), Agent("D07", Mode.ALPHABETA),
                               Agent("D07", Mode.ALPHABETA)), ("D07 (A)", 191))
        self.assertEqual(quiet(a3_game.play, a3_game.s1_board(), a3_game.FixedPlayer("Bad", 'C'),
                               Agent("D07", Mode.ALPHABETA)), ("D07", 100))
        self.assertEqual(quiet(a3_game.play, a3_game.s1_board(), a3_game.FixedPlayer("Quitter", 'Z'),
                               Agent("D07", Mode.ALPHABETA)), ("D07", 100))

    def test_not_a_letter_is_illegal(self):
        for bad in ('?', 'AA', '', None, 7):
            result = quiet(a3_game.play, a3_game.s1_board(), a3_game.FixedPlayer("Bad", bad),
                           Agent("D07", Mode.ALPHABETA))
            self.assertEqual(result, ("D07", 100), repr(bad))

    def test_draw_returns_none(self):
        grid = [[1, 0, 0, 0, 0], [0] * 5, [0] * 5, [0] * 5, [0, 0, 0, 0, 1]]
        self.assertIsNone(quiet(a3_game.play, board(grid), Agent("A", Mode.ALPHABETA),
                                Agent("B", Mode.ALPHABETA)))

    def test_human_player_through_input(self):
        moves = iter(["m", "z"])
        original = a3_game.input if hasattr(a3_game, "input") else None
        a3_game.input = lambda prompt="": next(moves)
        try:
            result = quiet(a3_game.play, a3_game.s1_board(), None, Agent("D07", Mode.ALPHABETA))
        finally:
            if original is None:
                del a3_game.input
        self.assertEqual(result, ("D07", 100))                 # human: M, then Z

    def test_time_limit(self):
        # Too slow: the player forfeits and the opponent wins
        result = quiet(a3_game.play, a3_game.s1_board(), SlowPlayer("Slow", 'M', 0.3),
                       Agent("D07", Mode.ALPHABETA), time_limit=0.1)
        self.assertEqual(result, ("D07", 100))
        # Fast enough: a normal game
        result = quiet(a3_game.play, a3_game.s1_board(), Agent("A", Mode.ALPHABETA),
                       Agent("B", Mode.ALPHABETA), time_limit=30)
        self.assertEqual(result, ("A", 191))
        # No limit (used by the ASL player in a3_advGame.py)
        result = quiet(a3_game.play, a3_game.s1_board(), SlowPlayer("Slow", 'Z', 0.2),
                       Agent("D07", Mode.ALPHABETA), time_limit=None)
        self.assertEqual(result, ("D07", 100))                 # lost by playing Z, not by time

    def test_move_count_and_time_are_reported(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            a3_game.play(a3_game.s1_board(), Agent("A", Mode.ALPHABETA), Agent("B", Mode.ALPHABETA))
        text = output.getvalue()
        self.assertEqual(text.count(" plays "), 11)            # every counter on s1 is played
        self.assertIn("time taken:", text)
        self.assertIn("total player moves: 6", text)
        self.assertIn("opponent total moves: 5", text)

    def test_history_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "game.txt"
            quiet(a3_game.play, a3_game.s1_board(), Agent("A", Mode.ALPHABETA),
                  Agent("B", Mode.MINIMAX), history_file=path)
            text = path.read_text(encoding="utf-8")
            for number in range(1, 12):                        # moves are numbered 1..11
                self.assertIn(f"Move: {number}\n", text)
            self.assertNotIn("Move: 12\n", text)
            self.assertIn("Player: A", text)
            self.assertIn("Player: B", text)
            self.assertIn("Made move: M for a cost of 3 with a bonus of 100", text)

    def test_human_letter_map_shows_only_playable_cells(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            a3_game.print_letters(a3_game.s1_board())
        self.assertEqual(output.getvalue().split("\n")[:5],
                         ["A B . . E", "F G . . .", ". . M N O", ". . . S T", ". . . . Y"])

    def test_tester_runs(self):
        quiet(a3_game.tester)


if __name__ == "__main__":
    unittest.main(verbosity=2)