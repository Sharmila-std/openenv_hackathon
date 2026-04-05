"""
BaseTask — Abstract base class for all CognitiveOps-RL tasks.
Every task must subclass this and implement:
  - initialize()
  - execute_action(action, step)
  - get_observation()
  - grade()
"""

from __future__ import annotations
from typing import Any, Dict, List


class BaseTask:
    """
    Abstract base class for CognitiveOps-RL tasks.
    Provides shared scaffolding: seed management, progress tracking,
    action history, and the get_state() helper.
    """

    max_steps: int = 20  # Override in subclasses

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._progress: float = 0.0
        self._actions_taken: List[Dict[str, Any]] = []

    # ── Must-implement interface ───────────────

    def initialize(self) -> None:
        """Set up / reset internal task state. Called by CognitiveOpsEnv.reset()."""
        raise NotImplementedError

    def execute_action(self, action: Any, step: int) -> Dict[str, Any]:
        """
        Execute one action and return a result dict with keys:
          correctness      float  [-1, 1]
          progress_delta   float  [0, 1]
          done             bool
          outcome          str
          attention_cost   int
          remaining_attention int
          repeated_action  bool
          irrelevant_action bool
        """
        raise NotImplementedError

    def get_observation(self) -> Dict[str, Any]:
        """
        Return a dict with:
          context          Dict   — task-specific observation
          available_actions List[str]
          attention_budget int
          metadata         Dict   — optional extra info
        """
        raise NotImplementedError

    def grade(self) -> float:
        """
        Deterministic final score in [0.0, 1.0].
        Called at episode end by CognitiveOpsEnv.compute_final_score().
        """
        raise NotImplementedError

    # ── Shared helpers ─────────────────────────

    def get_state(self) -> Dict[str, Any]:
        """Return serialisable snapshot of base task state."""
        return {
            "seed": self.seed,
            "progress": round(self._progress, 4),
            "actions_taken": len(self._actions_taken),
        }
