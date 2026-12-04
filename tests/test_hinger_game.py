#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Tests for Part 1: State (Task 1), Agent incl. MCTS (Task 2) and the game with its extra features (Task 3)

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   03/12/2026
"""

"""
Standard library only. Run from the project folder:
    python -m unittest discover -s tests -v
"""

import contextlib
import io
import json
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

    def test_name_is_optional_with_group_default(self):
        self.assertEqual(Agent().name, "D07")
        self.assertEqual(Agent("Other").name, "Other")

    def test_modes_list(self):
        agent = Agent()
        self.assertIsInstance(agent.modes, list)
        for mode in ("minimax", "alphabeta"):
            self.assertIn(mode, agent.modes)

    def test_default_mode_is_the_best_strategy(self):
        self.assertEqual(Agent().mode, Mode.ALPHABETA)
        self.assertEqual(a2_agent.DEFAULT_MODE, "alphabeta")
        s = board(S1)
        self.assertEqual(Agent().next_move(s), Agent().next_move(s, "alphabeta"))

    def test_modes_by_name_or_enum(self):
        for name, mode in (("minimax", Mode.MINIMAX), ("alphabeta", Mode.ALPHABETA), ("mcts", Mode.MCTS),
                           ("Alpha-beta", Mode.ALPHABETA), (Mode.MCTS, Mode.MCTS)):
            self.assertEqual(a2_agent.to_mode(name), mode)
            self.assertEqual(Agent("X", name).mode, mode)
        with self.assertRaises(ValueError):
            Agent("X", "greedy")
        with self.assertRaises(ValueError):
            Agent().next_move(board(S1), "greedy")

    def test_str(self):
        self.assertIn("D07", str(Agent()))

    def test_every_mode_returns_a_legal_move_or_none(self):
        random.seed(0)
        for grid in (S1, S2, LINE, FULL, [[0] * 5, [0] * 5, [0, 0, 1, 0, 0], [0] * 5, [0] * 5]):
            for mode in Agent().modes:
                move = Agent().next_move(board(grid), mode)
                self.assertIn(move, legal_letters(board(grid)), (grid, mode))
        for mode in Agent().modes:
            self.assertIsNone(Agent().next_move(board(EMPTY), mode))

    def test_next_move_does_not_change_the_board(self):
        for mode in Agent().modes:
            s = board(S1)
            Agent().next_move(s, mode)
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
        empty = board(EMPTY)
        self.assertEqual(self.agent.simulate(empty, True, 150, 100), 1.0)     # win
        self.assertEqual(self.agent.simulate(empty, True, 100, 100), 0.5)     # draw
        self.assertEqual(self.agent.simulate(empty, True, 90, 100), 0.0)      # loss
        for _ in range(200):                                                  # random playouts
            self.assertIn(self.agent.simulate(board(S1), True), (0.0, 0.5, 1.0))
        s = board(S1)
        self.agent.simulate(s, True)
        self.assertEqual(s.grid, S1)                                          # playout works on a copy

    def test_repeated_searches_are_reproducible_with_a_seed(self):
        random.seed(7)
        first = [self.agent.MonteCarloSearch(board(FULL), 300) for _ in range(3)]
        random.seed(7)
        second = [self.agent.MonteCarloSearch(board(FULL), 300) for _ in range(3)]
        self.assertEqual(first, second)

    def test_runtime(self):
        start = time.perf_counter()
        self.agent.next_move(board(FULL), "mcts")                             # 1,000 iterations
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
        self.assertIsNone(quiet(a3_game.play, board(grid), Agent("A"), Agent("B")))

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
        result = quiet(a3_game.play, a3_game.s1_board(), a3_game.SlowPlayer("Slow", 'M', 0.3),
                       Agent("D07", Mode.ALPHABETA), time_limit=0.1)
        self.assertEqual(result, ("D07", 100))
        result = quiet(a3_game.play, a3_game.s1_board(), Agent("A", Mode.ALPHABETA),
                       Agent("B", Mode.ALPHABETA), time_limit=30)
        self.assertEqual(result, ("A", 191))                   # fast enough: normal game
        with self.assertRaises(ValueError):
            a3_game.play(a3_game.s1_board(), Agent(), Agent(), time_limit=0)

    def test_move_count_and_time_are_reported(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            a3_game.play(a3_game.s1_board(), Agent("A"), Agent("B"))
        text = output.getvalue()
        self.assertIn("Move 1: A plays", text)
        self.assertIn("Moves played: 11", text)
        self.assertIn("time used: A", text)

    def test_history_file_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "game.json"
            result = quiet(a3_game.play, a3_game.s1_board(), Agent("A"), Agent("B", Mode.MINIMAX),
                           history_file=path)
            history = json.loads(path.read_text())
            self.assertEqual(history["players"], ["A", "B"])
            self.assertEqual(history["start_board"], S1)
            self.assertEqual(len(history["moves"]), history["total_moves"])
            self.assertEqual((history["result"]["winner"], history["result"]["score"]), result)
            self.assertEqual(quiet(a3_game.replay, path), list(history["final_scores"].values()))

            # A forfeit is saved with its reason and can be replayed
            path2 = Path(folder) / "z.json"
            quiet(a3_game.play, a3_game.s1_board(), a3_game.FixedPlayer("Q", 'Z'), Agent("D07"),
                  history_file=path2)
            saved = json.loads(path2.read_text())
            self.assertEqual((saved["moves"], saved["result"]["reason"]), ("Z", "Z"))
            quiet(a3_game.replay, path2)

            # A tampered history is detected
            history["moves"] = "C" + history["moves"][1:]
            path.write_text(json.dumps(history))
            with self.assertRaises(ValueError):
                quiet(a3_game.replay, path)

    def test_tester_runs(self):
        quiet(a3_game.tester)


if __name__ == "__main__":
    unittest.main(verbosity=2)
