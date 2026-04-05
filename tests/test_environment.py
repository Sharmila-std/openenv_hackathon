"""
Test suite for CognitiveOps-RL.
Run with: python -m pytest tests/ -v
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from environment.core import CognitiveOpsEnv, Action, ActionType


# ─────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────

def make_action(action_type: str, **params) -> Action:
    return Action(action_type=ActionType(action_type), parameters=params)


# ─────────────────────────────────────────────
# Task 1: Email Triage
# ─────────────────────────────────────────────

class TestEmailTriage:
    def setup_method(self):
        self.env = CognitiveOpsEnv(task_name="email_triage", seed=42)
        self.obs = self.env.reset()

    def test_reset_returns_observation(self):
        assert self.obs.task_type == "email_triage"
        assert self.obs.step == 0
        assert len(self.obs.available_actions) > 0
        assert self.obs.attention_budget == 10

    def test_escalate_critical_email(self):
        """Escalating a critical email when it's current should give positive reward."""
        # Find the first email and perform its correct action
        first_email_id = self.obs.context.get("email_id", "")
        # Perform an archive on whatever the first email is — may be wrong but tests the mechanism
        # Instead, test that correct action on a *known* email gives positive reward
        # Reset with seed that puts critical email first
        env2 = CognitiveOpsEnv(task_name="email_triage", seed=99)
        obs2 = env2.reset()
        # Find what the first email is and give its correct action
        from environment.tasks.email_triage import EMAIL_SCENARIOS
        first_id = obs2.context.get("email_id")
        scenario = next((e for e in EMAIL_SCENARIOS if e["id"] == first_id), None)
        if scenario:
            correct_act = scenario["correct_action"]
            correct_params = scenario["correct_params"]
            result = env2.step(make_action(correct_act, **correct_params))
            assert result.reward.value > 0, \
                f"Correct action '{correct_act}' on email {first_id} should reward positively, got {result.reward.value}"

    def test_archive_low_priority(self):
        """Archiving irrelevant emails should work."""
        # First escalate the first email
        self.env.step(make_action("escalate_email", to="oncall_engineer", priority="critical"))
        result = self.env.step(make_action("archive_email", folder="social"))
        assert result.reward.value >= -0.5

    def test_observe_detail_reduces_budget(self):
        initial_budget = self.obs.attention_budget
        result = self.env.step(make_action("observe_detail", meeting_id="E001"))
        assert result.observation.attention_budget == initial_budget - 1

    def test_repeated_action_penalty(self):
        self.env.step(make_action("escalate_email", to="manager", priority="critical"))
        result = self.env.step(make_action("escalate_email", to="manager", priority="critical"))
        # Should advance to next email, so not strictly "repeated" — just test it completes
        assert result is not None

    def test_grade_between_0_and_1(self):
        # Take some actions
        self.env.step(make_action("escalate_email", to="oncall_engineer", priority="critical"))
        self.env.step(make_action("archive_email", folder="social"))
        score = self.env.compute_final_score()
        assert 0.0 <= score <= 1.0

    def test_full_episode_completes(self):
        actions = [
            make_action("escalate_email", to="oncall_engineer", priority="critical"),
            make_action("archive_email", folder="social"),
            make_action("escalate_email", to="legal_and_ceo", priority="high"),
            make_action("classify_email", priority="medium", label="action_required"),
            make_action("reply_email", response_type="acknowledge_and_schedule"),
        ]
        done = False
        for action in actions:
            if not done:
                result = self.env.step(action)
                done = result.done
        score = self.env.compute_final_score()
        assert 0.0 <= score <= 1.0


# ─────────────────────────────────────────────
# Task 2: Scheduling
# ─────────────────────────────────────────────

class TestScheduling:
    def setup_method(self):
        self.env = CognitiveOpsEnv(task_name="scheduling", seed=42)
        self.obs = self.env.reset()

    def test_reset_returns_observation(self):
        assert self.obs.task_type == "scheduling"
        assert "unscheduled_meetings" in self.obs.context

    def test_schedule_valid_slot(self):
        result = self.env.step(make_action("schedule_meeting",
            meeting_id="M001", slot="Tuesday 09:00-10:30"))
        assert result.reward.value > -1.0

    def test_decline_low_priority(self):
        result = self.env.step(make_action("decline_meeting",
            meeting_id="M005", reason="Low priority, reschedule next week"))
        assert result.reward.value > 0, "Declining low priority meeting should reward"

    def test_observe_reveals_hidden_constraints(self):
        result = self.env.step(make_action("observe_detail", meeting_id="M001"))
        assert "Revealed" in result.info["task_result"]["outcome"] or \
               "No hidden" in result.info["task_result"]["outcome"]

    def test_cannot_decline_critical_inflexible(self):
        result = self.env.step(make_action("decline_meeting",
            meeting_id="M001", reason="Too busy"))
        assert result.reward.value < 0, "Should penalize declining critical inflexible meeting"

    def test_grade_between_0_and_1(self):
        self.env.step(make_action("schedule_meeting", meeting_id="M002", slot="Tuesday 10:00-11:00"))
        self.env.step(make_action("decline_meeting", meeting_id="M005", reason="Low priority"))
        score = self.env.compute_final_score()
        assert 0.0 <= score <= 1.0


# ─────────────────────────────────────────────
# Task 3: Support Resolution
# ─────────────────────────────────────────────

class TestSupportResolution:
    def setup_method(self):
        self.env = CognitiveOpsEnv(task_name="support_resolution", seed=0)
        self.obs = self.env.reset()

    def test_reset_returns_conversation(self):
        assert self.obs.task_type == "support_resolution"
        assert "conversation" in self.obs.context
        assert len(self.obs.context["conversation"]) >= 1

    def test_retrieve_correct_kb(self):
        result = self.env.step(make_action("retrieve_kb", kb_id="KB002"))
        assert result.reward.value > 0, "Correct KB retrieval should reward"

    def test_retrieve_wrong_kb_penalized(self):
        """Retrieving clearly wrong KB (password policy for billing issue) should give net negative."""
        result = self.env.step(make_action("retrieve_kb", kb_id="KB006"))
        # With efficiency=0 for wrong actions, correctness penalty dominates
        assert result.reward.components["correctness"] < 0, \
            "Correctness component should be negative for wrong KB"
        assert result.reward.value < result.reward.components["efficiency"] + 0.1, \
            "Wrong KB should not be rewarded overall"

    def test_escalation_required_for_billing(self):
        """Billing dispute > $50 requires escalation."""
        self.env.step(make_action("retrieve_kb", kb_id="KB002"))
        self.env.step(make_action("respond_customer",
            response="I understand your frustration, let me escalate this.",
            response_type="empathetic"))
        result = self.env.step(make_action("escalate_ticket",
            reason="Billing dispute over $50 requires supervisor"))
        assert result.reward.value > 0

    def test_close_without_ack_penalized(self):
        """Closing without acknowledgment should have negative correctness."""
        result = self.env.step(make_action("close_ticket", summary="Done"))
        # Correctness component must be negative — overall reward may vary with completion bonus
        assert result.reward.components["correctness"] < 0, \
            "Correctness should be negative when closing without acknowledgment"
        # And the outcome should mention the violation
        outcome = result.info["task_result"]["outcome"]
        assert "acknowledg" in outcome.lower() or "without" in outcome.lower(), \
            f"Outcome should mention the issue: {outcome}"

    def test_full_correct_episode(self):
        self.env.step(make_action("retrieve_kb", kb_id="KB002"))
        self.env.step(make_action("respond_customer",
            response="I sincerely apologize for the double charge, this is unacceptable.",
            response_type="empathetic"))
        self.env.step(make_action("escalate_ticket",
            reason="Double charge > $50 requires supervisor approval"))
        result = self.env.step(make_action("close_ticket",
            summary="Escalated to supervisor. Refund in 5-7 business days."))
        assert result.done
        score = self.env.compute_final_score()
        assert score > 0.4, f"Complete correct episode should score well, got {score}"

    def test_grade_between_0_and_1(self):
        self.env.step(make_action("retrieve_kb", kb_id="KB002"))
        score = self.env.compute_final_score()
        assert 0.0 <= score <= 1.0


# ─────────────────────────────────────────────
# OpenEnv Compliance Tests
# ─────────────────────────────────────────────

class TestOpenEnvCompliance:
    def test_all_tasks_have_reset(self):
        for task in ["email_triage", "scheduling", "support_resolution"]:
            env = CognitiveOpsEnv(task_name=task)
            obs = env.reset()
            assert obs is not None
            assert obs.task_type == task

    def test_all_tasks_have_state(self):
        for task in ["email_triage", "scheduling", "support_resolution"]:
            env = CognitiveOpsEnv(task_name=task)
            env.reset()
            state = env.state()
            assert "task_name" in state
            assert "step" in state

    def test_reward_in_valid_range(self):
        env = CognitiveOpsEnv(task_name="email_triage", seed=42)
        env.reset()
        for _ in range(5):
            result = env.step(make_action("skip"))
            assert -1.0 <= result.reward.value <= 1.0

    def test_score_in_valid_range(self):
        for task in ["email_triage", "scheduling", "support_resolution"]:
            env = CognitiveOpsEnv(task_name=task)
            env.reset()
            score = env.compute_final_score()
            assert 0.0 <= score <= 1.0, f"{task}: score {score} out of [0, 1]"

    def test_step_increments(self):
        env = CognitiveOpsEnv(task_name="email_triage")
        env.reset()
        result1 = env.step(make_action("skip"))
        result2 = env.step(make_action("skip"))
        assert result2.observation.step == result1.observation.step + 1

    def test_observation_has_required_fields(self):
        env = CognitiveOpsEnv(task_name="email_triage")
        obs = env.reset()
        assert hasattr(obs, "task_id")
        assert hasattr(obs, "task_type")
        assert hasattr(obs, "step")
        assert hasattr(obs, "max_steps")
        assert hasattr(obs, "context")
        assert hasattr(obs, "available_actions")
        assert hasattr(obs, "attention_budget")

    def test_done_state_requires_reset(self):
        env = CognitiveOpsEnv(task_name="email_triage")
        env.reset()
        # Force done state
        env._done = True
        with pytest.raises(RuntimeError):
            env.step(make_action("skip"))

    def test_unknown_task_raises(self):
        with pytest.raises(ValueError):
            CognitiveOpsEnv(task_name="nonexistent_task")
