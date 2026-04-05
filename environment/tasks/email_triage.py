"""
Task 1: Intelligent Email Triage (Easy)
========================================
The agent receives an inbox of 5 emails with varying urgency, sender seniority,
and content. It must classify each email with the correct action:
  - classify_email  → mark priority (low/medium/high/critical)
  - reply_email     → send appropriate response
  - escalate_email  → forward to manager/team
  - archive_email   → safely dismiss

Scoring: Accuracy-based. Each correct action = +0.2. 5 emails = 1.0 max.
Partial credit for correct priority with wrong action type.

Novel mechanic: "observe_detail" can reveal hidden email metadata
(e.g., sender's organizational rank, previous thread history).
"""

from __future__ import annotations
import random
from typing import Any, Dict, List
from .base import BaseTask


EMAIL_SCENARIOS = [
    {
        "id": "E001",
        "subject": "URGENT: Production server down - revenue impact $50k/hr",
        "sender": "ops-alert@company.com",
        "sender_role": "automated_system",
        "preview": "Critical alert: DB cluster node 3 unreachable. Failover failed.",
        "hidden_metadata": {"thread_age_hours": 0.1, "escalation_count": 0, "revenue_impact": 50000},
        "correct_action": "escalate_email",
        "correct_priority": "critical",
        "correct_params": {"to": "oncall_engineer", "priority": "critical"},
        "wrong_actions": ["archive_email", "reply_email"],
        "partial_actions": ["classify_email"],
    },
    {
        "id": "E002",
        "subject": "Lunch menu for Tuesday",
        "sender": "hr-social@company.com",
        "sender_role": "hr_team",
        "preview": "Hey team! We're ordering from Pasta Palace on Tuesday. Please reply with your order.",
        "hidden_metadata": {"thread_age_hours": 8, "escalation_count": 0, "revenue_impact": 0},
        "correct_action": "archive_email",
        "correct_priority": "low",
        "correct_params": {"folder": "social"},
        "wrong_actions": ["escalate_email", "reply_email"],
        "partial_actions": ["classify_email"],
    },
    {
        "id": "E003",
        "subject": "Contract renewal — deadline Friday",
        "sender": "legal@enterprise-client.com",
        "sender_role": "external_client",
        "preview": "Hi, following up on the contract renewal. We need your signature by Friday EOD or we'll need to pause services.",
        "hidden_metadata": {"thread_age_hours": 48, "escalation_count": 1, "contract_value": 120000},
        "correct_action": "escalate_email",
        "correct_priority": "high",
        "correct_params": {"to": "legal_and_ceo", "priority": "high"},
        "wrong_actions": ["archive_email", "classify_email"],
        "partial_actions": ["reply_email"],
    },
    {
        "id": "E004",
        "subject": "Q3 performance review — please complete survey",
        "sender": "hr@company.com",
        "sender_role": "hr_team",
        "preview": "Performance review season is here. Please complete your self-assessment by the 15th.",
        "hidden_metadata": {"thread_age_hours": 24, "deadline_days": 10, "mandatory": True},
        "correct_action": "classify_email",
        "correct_priority": "medium",
        "correct_params": {"priority": "medium", "label": "action_required"},
        "wrong_actions": ["archive_email", "escalate_email"],
        "partial_actions": ["reply_email"],
    },
    {
        "id": "E005",
        "subject": "Re: Re: Re: Re: Can you check this spreadsheet?",
        "sender": "colleague@company.com",
        "sender_role": "peer",
        "preview": "Hey, did you manage to look at the spreadsheet I sent last week? No rush but would be helpful.",
        "hidden_metadata": {"thread_age_hours": 168, "original_request_resolved": False},
        "correct_action": "reply_email",
        "correct_priority": "low",
        "correct_params": {"response_type": "acknowledge_and_schedule"},
        "wrong_actions": ["escalate_email", "archive_email"],
        "partial_actions": ["classify_email"],
    },
]


class EmailTriageTask(BaseTask):
    max_steps = 15  # 5 emails × up to 3 actions each

    def __init__(self, seed: int = 42):
        super().__init__(seed)
        self._rng = random.Random(seed)
        self._emails: List[Dict] = []
        self._current_email_idx = 0
        self._email_results: Dict[str, Dict] = {}
        self._attention_budget = 10
        self._revealed_metadata: Dict[str, bool] = {}

    def initialize(self) -> None:
        # Shuffle email order for variety across seeds
        self._emails = EMAIL_SCENARIOS.copy()
        self._rng.shuffle(self._emails)
        self._current_email_idx = 0
        self._email_results = {e["id"]: {"action": None, "score": 0.0} for e in self._emails}
        self._attention_budget = 10
        self._revealed_metadata = {}
        self._progress = 0.0
        self._actions_taken = []

    def execute_action(self, action: Any, step: int) -> Dict[str, Any]:
        from environment.core import ActionType

        email = self._emails[self._current_email_idx]
        email_id = email["id"]
        action_type = action.action_type.value
        params = action.parameters

        result = {
            "correctness": 0.0,
            "progress_delta": 0.0,
            "done": False,
            "outcome": "",
            "attention_cost": 0,
            "remaining_attention": self._attention_budget,
            "repeated_action": False,
            "irrelevant_action": False,
        }

        # Check for repeated action on same email
        if self._email_results[email_id]["action"] == action_type:
            result["repeated_action"] = True
            result["correctness"] = -0.5
            result["outcome"] = f"Repeated action '{action_type}' on {email_id}"
            return result

        # Handle observe_detail (information seeking)
        if action_type == "observe_detail":
            if self._attention_budget <= 0:
                result["correctness"] = -0.2
                result["outcome"] = "Attention budget exhausted"
                result["attention_cost"] = 0
                return result
            self._attention_budget -= 1
            result["attention_cost"] = 1
            result["remaining_attention"] = self._attention_budget
            self._revealed_metadata[email_id] = True
            result["correctness"] = 0.0  # neutral — info seeking is a tool, not rewarded directly
            result["outcome"] = f"Revealed metadata for {email_id}: {email['hidden_metadata']}"
            return result

        # Handle skip
        if action_type == "skip":
            self._current_email_idx = min(self._current_email_idx + 1, len(self._emails) - 1)
            result["correctness"] = -0.1
            result["outcome"] = f"Skipped email {email_id}"
            return result

        # Score the action
        score = self._score_action(email, action_type, params)
        self._email_results[email_id]["action"] = action_type
        self._email_results[email_id]["score"] = score

        result["correctness"] = (score * 2) - 1  # map [0,1] → [-1,1]
        result["progress_delta"] = score * 0.2   # 5 emails × 0.2 = 1.0
        result["outcome"] = f"Email {email_id}: {action_type} → score {score:.2f}"
        self._actions_taken.append({"email_id": email_id, "action": action_type, "score": score})

        # Advance to next email
        self._current_email_idx += 1
        self._progress += score * 0.2

        # Done when all emails processed
        if self._current_email_idx >= len(self._emails):
            result["done"] = True

        return result

    def _score_action(self, email: Dict, action_type: str, params: Dict) -> float:
        """Deterministic scoring: 1.0 = perfect, 0.5 = partial, 0.0 = wrong."""
        if action_type == email["correct_action"]:
            # Check parameter quality
            correct_params = email["correct_params"]
            param_score = 1.0
            for k, v in correct_params.items():
                if k in params and str(params[k]).lower() == str(v).lower():
                    param_score = min(param_score, 1.0)
                elif k in params:
                    param_score = min(param_score, 0.7)
                else:
                    param_score = min(param_score, 0.8)  # right action, missing param detail
            return round(param_score, 2)

        elif action_type in email.get("partial_actions", []):
            return 0.4  # Partial credit

        elif action_type in email.get("wrong_actions", []):
            return 0.0

        return 0.2  # Unknown but benign

    def get_observation(self) -> Dict[str, Any]:
        if self._current_email_idx >= len(self._emails):
            return {
                "context": {"message": "All emails processed.", "inbox_empty": True},
                "available_actions": [],
                "attention_budget": self._attention_budget,
                "metadata": {"emails_total": len(self._emails), "progress": self._progress},
            }

        email = self._emails[self._current_email_idx]
        email_id = email["id"]

        context = {
            "email_id": email_id,
            "subject": email["subject"],
            "sender": email["sender"],
            "sender_role": email["sender_role"],
            "preview": email["preview"],
            "emails_remaining": len(self._emails) - self._current_email_idx,
            "already_processed": {k: v for k, v in self._email_results.items() if v["action"]},
        }

        # Reveal metadata if observed
        if self._revealed_metadata.get(email_id):
            context["metadata_revealed"] = email["hidden_metadata"]

        return {
            "context": context,
            "available_actions": [
                "classify_email", "reply_email", "escalate_email",
                "archive_email", "observe_detail", "skip"
            ],
            "attention_budget": self._attention_budget,
            "metadata": {
                "task": "email_triage",
                "difficulty": "easy",
                "emails_total": len(self._emails),
                "current_index": self._current_email_idx,
            },
        }

    def grade(self) -> float:
        """Deterministic 0.0–1.0 score."""
        if not self._email_results:
            return 0.0
        scores = [v["score"] for v in self._email_results.values()]
        return round(sum(scores) / len(scores), 4)
