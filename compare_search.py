#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Experiment: compares Minimax, Alpha-beta and MCTS
  Part 1 - Minimax vs Alpha-beta: states searched and time at each depth
  Part 2 - MCTS: time and chosen move for different numbers of iterations
  Part 3 - Matches between the agents (and a random player) on several boards

Run from the project folder:  python compare_search.py

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   06/12/2026
"""

import math
import random
import time

from a1_state import State
from a2_agent import Agent, Mode

MAX_DEPTH = 4          # depth 5 is possible but Minimax becomes slow
MCTS_ITERATIONS = [4, 100, 500, 1000]
NUMBER_OF_RANDOM_BOARDS = 4

# ---------------------------------------------------------------
# Count how many states a search looks at.
# Every time a search visits a state it asks for its successors,
# so we wrap successors_with_moves() with a counter.
# This does not change the agent code.
# ---------------------------------------------------------------
counter = {"states": 0}
original_successors = State.successors_with_moves

def counted_successors(self):
    counter["states"] += 1
    return original_successors(self)

State.successors_with_moves = counted_successors


def s1_board():
    return State([[1, 1, 0, 0, 1],
                  [1, 1, 0, 0, 0],
                  [0, 0, 1, 1, 1],
                  [0, 0, 0, 1, 1],
                  [0, 0, 0, 0, 1]])


def random_board(seed):
    # About half of the cells hold a counter
    rng = random.Random(seed)
    return State([[rng.choice([0, 1]) for _ in range(5)] for _ in range(5)])


def find_cell(state, letter):
    for row in range(5):
        for column in range(5):
            if state.ref[row][column] == letter:
                return row, column
    return None


class RandomPlayer:
    """Baseline: plays a random legal move."""
    def __init__(self, name="Random"):
        self.name = name
        self.mode = None

    def next_move(self, state, mode):
        moves = [state.ref[r][c] for _, r, c in state.successors_with_moves()]
        return random.choice(moves) if moves else None


def silent_game(state, playerA, playerB):
    """Same rules as play() in a3_game.py, but prints nothing and
    writes no files. Returns (winner index or None, scores, total times)."""
    players = [playerA, playerB]
    scores = [100, 100]
    times = [0.0, 0.0]
    turn = 0
    while any(cell > 0 for row in state.grid for cell in row):
        start = time.perf_counter()
        move = players[turn].next_move(state, players[turn].mode)
        times[turn] += time.perf_counter() - start

        cell = find_cell(state, move) if isinstance(move, str) else None
        if cell is None or state.grid[cell[0]][cell[1]] == 0:
            return 1 - turn, scores, times          # illegal move -> other player wins
        row, column = cell
        cost = state.move_cost(row, column)
        bonus = state.move_bonus(row, column)
        state.move(move)
        scores[turn] = scores[turn] - cost + bonus
        turn = 1 - turn

    if scores[0] == scores[1]:
        return None, scores, times
    return (0 if scores[0] > scores[1] else 1), scores, times


def part1_depth():
    print("\n=== Part 1: Minimax vs Alpha-beta on State s1 ===")
    print(f"{'depth':>5} | {'Minimax states':>14} {'time (s)':>9} {'move':>4} | "
          f"{'Alpha-beta states':>17} {'time (s)':>9} {'move':>4} | {'states saved':>12}")
    agent = Agent("D07", Mode.ALPHABETA)
    for depth in range(1, MAX_DEPTH + 1):
        counter["states"] = 0
        start = time.perf_counter()
        _, minimax_move = agent.minimax(s1_board(), depth=depth, isMaximizing=True)
        minimax_time = time.perf_counter() - start
        minimax_states = counter["states"]

        counter["states"] = 0
        start = time.perf_counter()
        alphabeta_move = agent.alphabeta(s1_board(), depth=depth, alpha=-math.inf, beta=math.inf)
        alphabeta_time = time.perf_counter() - start
        alphabeta_states = counter["states"]

        saved = 100 * (1 - alphabeta_states / minimax_states)
        print(f"{depth:>5} | {minimax_states:>14} {minimax_time:>9.3f} {minimax_move:>4} | "
              f"{alphabeta_states:>17} {alphabeta_time:>9.3f} {alphabeta_move:>4} | {saved:>11.1f}%", flush=True)


def part2_mcts():
    print("\n=== Part 2: MCTS on State s1 (5 runs each, MCTS is random) ===")
    print(f"{'iterations':>10} | {'avg time (s)':>12} | moves chosen in 5 runs")
    agent = Agent("D07", Mode.MCTS)
    for iterations in MCTS_ITERATIONS:
        moves, total = [], 0.0
        for _ in range(5):
            start = time.perf_counter()
            moves.append(agent.MonteCarloSearch(s1_board(), iterations))
            total += time.perf_counter() - start
        print(f"{iterations:>10} | {total / 5:>12.3f} | {' '.join(str(m) for m in moves)}", flush=True)


def part3_matches():
    print("\n=== Part 3: matches (each pair plays every board twice, swapping who starts) ===")
    boards = [("s1", s1_board)] + [(f"random{i}", (lambda i=i: random_board(i)))
                                   for i in range(1, NUMBER_OF_RANDOM_BOARDS + 1)]
    pairs = [
        (Agent("Alpha-beta", Mode.ALPHABETA), RandomPlayer()),
        (Agent("Minimax", Mode.MINIMAX), RandomPlayer()),
        (Agent("MCTS", Mode.MCTS), RandomPlayer()),
        (Agent("Alpha-beta", Mode.ALPHABETA), Agent("MCTS", Mode.MCTS)),
        (Agent("Alpha-beta", Mode.ALPHABETA), Agent("Minimax", Mode.MINIMAX)),
    ]
    for first, second in pairs:
        wins = {first.name: 0, second.name: 0, "draw": 0}
        think = {first.name: [0.0, 0], second.name: [0.0, 0]}
        for _, make_board in boards:
            for a, b in [(first, second), (second, first)]:
                winner, _, times = silent_game(make_board(), a, b)
                wins["draw" if winner is None else [a, b][winner].name] += 1
                think[a.name][0] += times[0]; think[a.name][1] += 1
                think[b.name][0] += times[1]; think[b.name][1] += 1
        games = 2 * len(boards)
        print(f"{first.name:>10} vs {second.name:<10} | {games} games | "
              f"{first.name} wins {wins[first.name]}, {second.name} wins {wins[second.name]}, "
              f"draws {wins['draw']} | thinking time per game: "
              f"{first.name} {think[first.name][0] / think[first.name][1]:.2f}s, "
              f"{second.name} {think[second.name][0] / think[second.name][1]:.2f}s", flush=True)


if __name__ == "__main__":
    random.seed(7058)   # same results every run
    part1_depth()
    part2_mcts()
    part3_matches()