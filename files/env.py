"""Minimal tic-tac-toe env for mesocosm files/ layout submission test."""

from __future__ import annotations

import random
from typing import Any

from bench_common.env_sdk.base import BaseEnv, StepResult

WINS = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


def _winner(board: list[str]) -> str | None:
    for a, b, c in WINS:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    return None


def _empty_cells(board: list[str]) -> list[int]:
    return [i for i, cell in enumerate(board) if cell == ""]


class MyEnv(BaseEnv):
    """Agent plays X; environment plays random O after each valid move."""

    def __init__(self) -> None:
        self._board: list[str] = []
        self._rng = random.Random()
        self._steps = 0

    def reset(self, seed: int | None = None, **params: Any) -> dict[str, Any]:
        self._rng.seed(seed)
        self._board = [""] * 9
        self._steps = 0
        return {"board": self._board.copy(), "player": "X", "message": "Pick a cell 0-8"}

    def parse_action(self, action: Any) -> int:
        if isinstance(action, int):
            cell = action
        else:
            cell = int(str(action).strip())
        if cell < 0 or cell > 8:
            raise ValueError("Cell must be between 0 and 8")
        return cell

    def step(self, action: Any) -> StepResult:
        cell = self.parse_action(action)
        if self._board[cell]:
            return StepResult(
                observation={"board": self._board.copy(), "error": "cell occupied"},
                reward=0.0,
                terminated=True,
                truncated=False,
                info={"result": "invalid_move"},
            )

        self._board[cell] = "X"
        self._steps += 1
        winner = _winner(self._board)
        if winner == "X":
            return StepResult(
                observation={"board": self._board.copy(), "result": "win"},
                reward=1.0,
                terminated=True,
                truncated=False,
                info={"result": "win"},
            )

        empties = _empty_cells(self._board)
        if not empties:
            return StepResult(
                observation={"board": self._board.copy(), "result": "draw"},
                reward=0.0,
                terminated=True,
                truncated=False,
                info={"result": "draw"},
            )

        opp = self._rng.choice(empties)
        self._board[opp] = "O"
        self._steps += 1
        winner = _winner(self._board)
        if winner == "O":
            return StepResult(
                observation={"board": self._board.copy(), "result": "loss"},
                reward=0.0,
                terminated=True,
                truncated=False,
                info={"result": "loss"},
            )
        if not _empty_cells(self._board):
            return StepResult(
                observation={"board": self._board.copy(), "result": "draw"},
                reward=0.0,
                terminated=True,
                truncated=False,
                info={"result": "draw"},
            )

        return StepResult(
            observation={
                "board": self._board.copy(),
                "player": "X",
                "message": "Your move (0-8)",
            },
            reward=0.0,
            terminated=False,
            truncated=False,
            info={"step": str(self._steps)},
        )
