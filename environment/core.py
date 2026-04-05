"""
CognitiveOps-RL: Core Environment
OpenEnv-compliant environment for enterprise cognitive workflow simulation.
"""

from __future__ import annotations
import uuid
import time
from typing import Any, Dict, List, Optional, Tuple
from enum import Enum

from pydantic import BaseModel, Field
from .tasks.email_triage import EmailTriageTask
from .tasks.scheduling import SchedulingTask
from .tasks.support_resolution import SupportResolutionTask
from .reward import RewardEngine


# ─────────────────────────────────────────────
# Typed Models (OpenEnv Spec)
# ─────────────────────────────────────────────

class ActionType(str, Enum):
    # Email Triage
    CLASSIFY_EMAIL     = "classify_email"
    REPLY_EMAIL        = "reply_email"
    ESCALATE_EMAIL     = "escalate_email"
    ARCHIVE_EMAIL      = "archive_email"
    REQUEST_INFO       = "request_info"

    # Scheduling
    SCHEDULE_MEETING   = "schedule_meeting"
    RESCHEDULE_MEETING = "reschedule_meeting"
    DECLINE_MEETING    = "decline_meeting"
    NEGOTIATE_SLOT     = "negotiate_slot"

    # Support
    RESPOND_CUSTOMER   = "respond_customer"
    ESCALATE_TICKET    = "escalate_ticket"
    RETRIEVE_KB        = "retrieve_kb"
    CLOSE_TICKET       = "close_ticket"
    ASK_CLARIFICATION  = "ask_clarification"

    # Universal
    OBSERVE_DETAIL     = "observe_detail"   # Costs 1 attention unit, reveals hidden info
    SKIP               = "skip"


class Action(BaseModel):
    action_type: ActionType
    parameters: Dict[str, Any] = Field(default_factory=dict)
    reasoning: Optional[str] = Field(None, description="Agent's chain-of-thought")


class Observation(BaseModel):
    task_id: str
    task_type: str
    step: int
    max_steps: int
    context: Dict[str, Any]
    history: List[Dict[str, Any]] = Field(default_factory=list)
    available_actions: List[str]
    attention_budget: int = Field(description="Remaining attention units for observe_detail")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Reward(BaseModel):
    value: float = Field(ge=-1.0, le=1.0)
    components: Dict[str, float] = Field(default_factory=dict)
    explanation: str = ""


class StepResult(BaseModel):
    observation: Observation
    reward: Reward
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────
# Environment
# ─────────────────────────────────────────────

TASK_REGISTRY = {
    "email_triage":         EmailTriageTask,
    "scheduling":           SchedulingTask,
    "support_resolution":   SupportResolutionTask,
}


class CognitiveOpsEnv:
    """
    OpenEnv-compliant environment simulating enterprise cognitive workflows.

    Three tasks of increasing difficulty:
      1. email_triage       (Easy)   - Classify and route emails
      2. scheduling         (Medium) - Resolve multi-constraint meeting conflicts
      3. support_resolution (Hard)   - Multi-turn customer support with KB retrieval
    """

    VERSION = "1.0.0"

    def __init__(self, task_name: str = "email_triage", seed: int = 42):
        if task_name not in TASK_REGISTRY:
            raise ValueError(f"Unknown task: {task_name}. Choose from {list(TASK_REGISTRY)}")
        self.task_name = task_name
        self.seed = seed
        self._task = None
        self._reward_engine = RewardEngine()
        self._session_id = str(uuid.uuid4())
        self._step_count = 0
        self._history: List[Dict[str, Any]] = []
        self._done = False
        self._start_time = None

    # ── OpenEnv Interface ──────────────────────

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Reset environment and return initial observation."""
        if seed is not None:
            self.seed = seed
        self._session_id = str(uuid.uuid4())
        self._step_count = 0
        self._history = []
        self._done = False
        self._start_time = time.time()

        TaskClass = TASK_REGISTRY[self.task_name]
        self._task = TaskClass(seed=self.seed)
        self._task.initialize()

        return self._build_observation()

    def step(self, action: Action) -> StepResult:
        """Execute action, return (observation, reward, done, info)."""
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")
        if self._task is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        self._step_count += 1

        # Execute action in task
        task_result = self._task.execute_action(action, self._step_count)

        # Compute reward
        reward = self._reward_engine.compute(
            action=action,
            task_result=task_result,
            task=self._task,
            step=self._step_count,
        )

        # Record history
        self._history.append({
            "step": self._step_count,
            "action": action.model_dump(),
            "reward": reward.value,
            "outcome": task_result.get("outcome", ""),
        })

        # Check termination
        self._done = task_result.get("done", False) or \
                     self._step_count >= self._task.max_steps

        obs = self._build_observation()

        return StepResult(
            observation=obs,
            reward=reward,
            done=self._done,
            info={
                "task_result": task_result,
                "step": self._step_count,
                "elapsed_seconds": time.time() - self._start_time,
                "session_id": self._session_id,
            }
        )

    def state(self) -> Dict[str, Any]:
        """Return full current state (for inspection/debugging)."""
        return {
            "session_id": self._session_id,
            "task_name": self.task_name,
            "step": self._step_count,
            "done": self._done,
            "history": self._history,
            "task_state": self._task.get_state() if self._task else None,
            "seed": self.seed,
        }

    def compute_final_score(self) -> float:
        """Compute deterministic 0.0–1.0 score for the full episode."""
        if self._task is None:
            return 0.0
        return self._task.grade()

    # ── Internal ──────────────────────────────

    def _build_observation(self) -> Observation:
        task_obs = self._task.get_observation()
        return Observation(
            task_id=self._session_id,
            task_type=self.task_name,
            step=self._step_count,
            max_steps=self._task.max_steps,
            context=task_obs["context"],
            history=self._history[-5:],  # Last 5 steps for context window
            available_actions=task_obs["available_actions"],
            attention_budget=task_obs.get("attention_budget", 10),
            metadata=task_obs.get("metadata", {}),
        )
