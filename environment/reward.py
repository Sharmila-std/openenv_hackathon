"""
Reward Engine — Dense, shaped rewards for CognitiveOps-RL.
Designed to give meaningful signal at every step, not just episode end.
"""

from __future__ import annotations
from typing import Any, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from .core import Action, Reward
    from .tasks.base import BaseTask


class RewardEngine:
    """
    Dense reward shaping with components:
    - Task-specific correctness rewards
    - Efficiency penalties (wasted steps, looping)
    - Attention economy (penalize over-querying)
    - Partial progress bonuses
    - Completion bonuses
    """

    # Component weights
    WEIGHTS = {
        "correctness":      0.40,
        "efficiency":       0.20,
        "partial_progress": 0.25,
        "attention":        0.15,
    }

    def compute(
        self,
        action: "Action",
        task_result: Dict[str, Any],
        task: "BaseTask",
        step: int,
    ) -> "Reward":
        from .core import Reward  # local import to avoid circular

        components: Dict[str, float] = {}
        explanation_parts = []

        # 1. Correctness signal
        correctness = task_result.get("correctness", 0.0)
        components["correctness"] = correctness * self.WEIGHTS["correctness"]
        if correctness > 0:
            explanation_parts.append(f"Correct action (+{components['correctness']:.2f})")
        elif correctness < 0:
            explanation_parts.append(f"Wrong action ({components['correctness']:.2f})")

        # 2. Partial progress
        progress = task_result.get("progress_delta", 0.0)
        components["partial_progress"] = progress * self.WEIGHTS["partial_progress"]
        if progress > 0:
            explanation_parts.append(f"Progress made (+{components['partial_progress']:.2f})")

        # 3. Efficiency penalty
        efficiency_score = 1.0
        if action.action_type.value == "skip":
            efficiency_score = -0.5
            explanation_parts.append("Skip penalty")
        elif task_result.get("repeated_action", False):
            efficiency_score = -0.8
            explanation_parts.append("Repeated action penalty")
        elif task_result.get("irrelevant_action", False):
            efficiency_score = -0.3
            explanation_parts.append("Irrelevant action penalty")
        elif correctness < -0.2:
            # Wrong action — efficiency shouldn't reward it
            efficiency_score = 0.0

        components["efficiency"] = efficiency_score * self.WEIGHTS["efficiency"]

        # 4. Attention economy
        attention_cost = task_result.get("attention_cost", 0)
        attention_budget = task_result.get("remaining_attention", 10)
        if attention_cost > 0 and attention_budget < 0:
            components["attention"] = -0.3 * self.WEIGHTS["attention"]
            explanation_parts.append("Over-budget attention use")
        else:
            components["attention"] = 0.0

        # 5. Completion bonus (on done) — only when episode ended reasonably
        if task_result.get("done", False):
            final_score = task.grade()
            # Only grant completion bonus if the final score warrants it
            completion_bonus = final_score * 0.5 if final_score > 0.3 else 0.0
            components["completion_bonus"] = completion_bonus
            explanation_parts.append(f"Completion bonus: {final_score:.2f} final score")
        else:
            components["completion_bonus"] = 0.0

        # Total (clamp to [-1.0, 1.0])
        total = sum(components.values())
        total = max(-1.0, min(1.0, total))

        return Reward(
            value=round(total, 4),
            components=components,
            explanation="; ".join(explanation_parts) if explanation_parts else "No signal",
        )
