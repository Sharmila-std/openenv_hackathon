"""
Task 3: Customer Support Resolution (Hard)
==========================================
Multi-turn customer conversation. The agent must:
  1. Diagnose the issue (technical / billing / policy)
  2. Retrieve correct KB articles (observe_detail → kb_retrieve)
  3. Respond with accurate, empathetic solutions
  4. Decide when to escalate vs. resolve autonomously
  5. Close ticket with satisfaction measurement

Scoring: Multi-metric
  - Resolution correctness: 0.0–0.4
  - Customer satisfaction simulation: 0.0–0.3
  - Efficiency (fewer steps = better): 0.0–0.2
  - Escalation appropriateness: 0.0–0.1

Novel mechanic: Customer sentiment shifts dynamically based on agent responses.
"""

from __future__ import annotations
import random
from typing import Any, Dict, List, Optional
from .base import BaseTask


KNOWLEDGE_BASE = {
    "KB001": {
        "title": "Password Reset Procedure",
        "content": "Users can reset via /forgot-password. Link expires in 15 min. If expired, repeat process.",
        "applies_to": ["login_issue", "access_blocked"],
        "resolution_quality": 1.0,
    },
    "KB002": {
        "title": "Billing Dispute Resolution",
        "content": "Charges > $50 require supervisor approval. Refunds processed in 5-7 business days. Promo codes cannot be retroactively applied.",
        "applies_to": ["billing", "overcharge", "refund"],
        "resolution_quality": 1.0,
    },
    "KB003": {
        "title": "Service Outage Status",
        "content": "Check status.company.com for live outage info. Outages are compensated with service credits per SLA.",
        "applies_to": ["outage", "service_down", "not_working"],
        "resolution_quality": 0.9,
    },
    "KB004": {
        "title": "Account Cancellation Policy",
        "content": "Cancellations take effect at end of billing period. No refunds for partial months. Data retained 30 days.",
        "applies_to": ["cancel", "cancellation", "delete_account"],
        "resolution_quality": 0.8,
    },
    "KB005": {
        "title": "Data Export Procedure",
        "content": "Request data export via Settings > Privacy > Export. Takes up to 24 hours. Sent to verified email.",
        "applies_to": ["data_export", "gdpr", "data_download"],
        "resolution_quality": 1.0,
    },
    "KB006": {  # WRONG article for billing dispute — tests if agent retrieves correctly
        "title": "Password Complexity Requirements",
        "content": "Passwords must be 12+ chars with uppercase, number, symbol.",
        "applies_to": ["password_policy"],
        "resolution_quality": 0.0,
    },
}

SUPPORT_SCENARIOS = [
    {
        "id": "T001",
        "category": "billing",
        "initial_message": "I was charged $127.50 twice this month! This is completely unacceptable. I need a refund immediately.",
        "customer_name": "Sarah Chen",
        "sentiment": "angry",  # angry / neutral / satisfied
        "correct_kb": ["KB002"],
        "incorrect_kb": ["KB006", "KB001"],
        "issue_type": "overcharge",
        "requires_escalation": True,  # > $50 → supervisor
        "resolution_steps": [
            "acknowledge frustration",
            "retrieve_kb KB002",
            "confirm double charge",
            "escalate for supervisor approval",
            "set expectation: 5-7 days",
        ],
        "wrong_resolution": ["reply_without_kb", "close_without_escalation"],
        "satisfaction_responses": {
            "acknowledged": +0.2,
            "retrieved_correct_kb": +0.2,
            "escalated_correctly": +0.3,
            "gave_timeline": +0.15,
            "apologized": +0.1,
            "gave_wrong_info": -0.3,
            "closed_prematurely": -0.4,
        },
    },
    {
        "id": "T002",
        "category": "technical",
        "initial_message": "I can't log in. It keeps saying my password is wrong but I JUST changed it 10 minutes ago.",
        "customer_name": "Marcus Williams",
        "sentiment": "frustrated",
        "correct_kb": ["KB001"],
        "incorrect_kb": ["KB002", "KB004"],
        "issue_type": "login_issue",
        "requires_escalation": False,
        "resolution_steps": [
            "acknowledge issue",
            "retrieve_kb KB001",
            "check if reset link expired (15 min)",
            "guide through new reset",
            "confirm resolution",
        ],
        "satisfaction_responses": {
            "retrieved_correct_kb": +0.3,
            "diagnosed_expiry": +0.2,
            "step_by_step_guidance": +0.2,
            "confirmed_resolution": +0.2,
            "escalated_unnecessarily": -0.2,
            "gave_wrong_info": -0.4,
        },
    },
]


class SupportResolutionTask(BaseTask):
    max_steps = 25

    def __init__(self, seed: int = 42):
        super().__init__(seed)
        self._rng = random.Random(seed)
        self._scenario: Optional[Dict] = None
        self._conversation: List[Dict] = []
        self._kb_retrieved: List[str] = []
        self._acknowledged = False
        self._escalated = False
        self._closed = False
        self._customer_satisfaction = 0.5  # Starts neutral
        self._attention_budget = 12
        self._resolution_steps_completed: set = set()

    def initialize(self) -> None:
        # Pick scenario based on seed
        idx = self.seed % len(SUPPORT_SCENARIOS)
        self._scenario = SUPPORT_SCENARIOS[idx].copy()
        self._conversation = [
            {"role": "customer", "message": self._scenario["initial_message"]}
        ]
        self._kb_retrieved = []
        self._acknowledged = False
        self._escalated = False
        self._closed = False
        self._customer_satisfaction = 0.3 if self._scenario["sentiment"] == "angry" else 0.5
        self._attention_budget = 12
        self._resolution_steps_completed = set()
        self._progress = 0.0
        self._actions_taken = []

    def execute_action(self, action: Any, step: int) -> Dict[str, Any]:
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

        if self._closed:
            result["outcome"] = "Ticket already closed"
            result["done"] = True
            return result

        if action_type == "observe_detail":
            # In support context, observe_detail = retrieve_kb
            kb_id = params.get("kb_id", "")
            return self._handle_kb_retrieve(kb_id, result)

        if action_type == "retrieve_kb":
            kb_id = params.get("kb_id", "")
            return self._handle_kb_retrieve(kb_id, result)

        if action_type == "respond_customer":
            return self._handle_respond(params, result)

        if action_type == "escalate_ticket":
            return self._handle_escalate(params, result)

        if action_type == "ask_clarification":
            return self._handle_clarification(params, result)

        if action_type == "close_ticket":
            return self._handle_close(params, result)

        result["irrelevant_action"] = True
        result["outcome"] = f"Action '{action_type}' not valid for support task"
        return result

    def _handle_kb_retrieve(self, kb_id: str, result: Dict) -> Dict:
        if self._attention_budget <= 0:
            result["correctness"] = -0.2
            result["outcome"] = "Attention budget exhausted"
            return result

        self._attention_budget -= 1
        result["attention_cost"] = 1
        result["remaining_attention"] = self._attention_budget

        if kb_id in self._kb_retrieved:
            result["repeated_action"] = True
            result["outcome"] = f"KB {kb_id} already retrieved"
            return result

        if kb_id not in KNOWLEDGE_BASE:
            result["correctness"] = -0.2
            result["outcome"] = f"KB article {kb_id} not found"
            return result

        self._kb_retrieved.append(kb_id)
        kb = KNOWLEDGE_BASE[kb_id]

        # Was this the correct KB?
        is_correct = kb_id in self._scenario["correct_kb"]
        is_incorrect = kb_id in self._scenario.get("incorrect_kb", [])

        if is_correct:
            result["correctness"] = 0.8
            result["progress_delta"] = 0.2
            self._resolution_steps_completed.add("retrieved_correct_kb")
            self._customer_satisfaction = min(1.0, self._customer_satisfaction + 0.05)
            result["outcome"] = f"Retrieved correct KB: {kb['title']} — {kb['content']}"
        elif is_incorrect:
            result["correctness"] = -0.3
            self._customer_satisfaction = max(0.0, self._customer_satisfaction - 0.1)
            result["outcome"] = f"Retrieved wrong KB for this issue: {kb['title']}"
        else:
            result["correctness"] = 0.1
            result["outcome"] = f"Retrieved tangentially relevant KB: {kb['title']}"

        self._progress += max(0, result["correctness"]) * 0.15
        return result

    def _handle_respond(self, params: Dict, result: Dict) -> Dict:
        response = params.get("response", "")
        response_type = params.get("response_type", "")

        if not response and not response_type:
            result["correctness"] = -0.2
            result["outcome"] = "Empty response"
            return result

        # Score based on conversation state
        score = 0.3  # Base score for any response

        # Did they retrieve correct KB first?
        has_correct_kb = any(k in self._scenario["correct_kb"] for k in self._kb_retrieved)

        if has_correct_kb:
            score += 0.3
            self._resolution_steps_completed.add("retrieved_correct_kb")

        # Check for acknowledgment
        ack_words = ["understand", "sorry", "apologize", "frustrating", "inconvenience"]
        if any(w in response.lower() for w in ack_words) or response_type == "empathetic":
            if not self._acknowledged:
                self._acknowledged = True
                score += 0.15
                self._customer_satisfaction = min(1.0, self._customer_satisfaction + 0.15)
                self._resolution_steps_completed.add("acknowledged")

        # Check for closing without escalation (wrong if required)
        if self._scenario.get("requires_escalation") and not self._escalated:
            if response_type in ("resolve", "close"):
                score -= 0.3
                self._customer_satisfaction = max(0.0, self._customer_satisfaction - 0.2)
                result["outcome"] = "Response: attempted to close without required escalation"

        self._progress += score * 0.15
        result["correctness"] = (min(1.0, score) * 2) - 1
        result["progress_delta"] = score * 0.15

        self._conversation.append({"role": "agent", "message": response or response_type})

        # Simulate customer response
        if self._customer_satisfaction > 0.7:
            customer_reply = "Thank you, that helps."
        elif self._customer_satisfaction > 0.4:
            customer_reply = "Okay, I'll wait for the update."
        else:
            customer_reply = "This is taking too long. I'm very unhappy."

        self._conversation.append({"role": "customer", "message": customer_reply})
        result["outcome"] = f"Response sent. Customer: '{customer_reply}' | Satisfaction: {self._customer_satisfaction:.2f}"
        return result

    def _handle_escalate(self, params: Dict, result: Dict) -> Dict:
        reason = params.get("reason", "")

        if self._escalated:
            result["repeated_action"] = True
            result["outcome"] = "Already escalated"
            return result

        requires = self._scenario.get("requires_escalation", False)

        if requires:
            self._escalated = True
            self._resolution_steps_completed.add("escalated_correctly")
            self._customer_satisfaction = min(1.0, self._customer_satisfaction + 0.2)
            result["correctness"] = 0.8
            result["progress_delta"] = 0.25
            result["outcome"] = f"Correctly escalated: {reason}"
        else:
            result["correctness"] = -0.3
            self._customer_satisfaction = max(0.0, self._customer_satisfaction - 0.1)
            result["outcome"] = "Unnecessary escalation — issue could be resolved directly"

        self._progress += max(0, result["correctness"]) * 0.2
        return result

    def _handle_clarification(self, params: Dict, result: Dict) -> Dict:
        question = params.get("question", "")
        result["correctness"] = 0.1
        result["outcome"] = f"Asked clarification: {question}"
        self._conversation.append({"role": "agent", "message": f"[Clarification] {question}"})
        self._conversation.append({"role": "customer", "message": "Let me provide more context..."})
        return result

    def _handle_close(self, params: Dict, result: Dict) -> Dict:
        resolution_summary = params.get("summary", "")

        # Can't close without acknowledgment
        if not self._acknowledged:
            result["correctness"] = -0.3
            result["outcome"] = "Closed without acknowledging customer"
            self._closed = True
            result["done"] = True
            return result

        # Can't close if escalation was required but not done
        if self._scenario.get("requires_escalation") and not self._escalated:
            result["correctness"] = -0.5
            self._customer_satisfaction = max(0.0, self._customer_satisfaction - 0.3)
            result["outcome"] = "Closed without required escalation — VIOLATION"
            self._closed = True
            result["done"] = True
            return result

        # Good close
        score = 0.7
        if self._customer_satisfaction > 0.6:
            score += 0.2
        if resolution_summary:
            score += 0.1

        self._closed = True
        self._resolution_steps_completed.add("closed_correctly")
        result["correctness"] = (min(1.0, score) * 2) - 1
        result["progress_delta"] = 0.3
        result["outcome"] = f"Ticket closed. CSAT: {self._customer_satisfaction:.2f}"
        result["done"] = True
        self._progress = min(1.0, self._progress + 0.3)
        return result

    def get_observation(self) -> Dict[str, Any]:
        return {
            "context": {
                "ticket_id": self._scenario["id"],
                "customer_name": self._scenario["customer_name"],
                "category": self._scenario["category"],
                "issue_type": self._scenario["issue_type"],
                "initial_sentiment": self._scenario["sentiment"],
                "conversation": self._conversation[-6:],  # Last 6 turns
                "kb_retrieved": self._kb_retrieved,
                "available_kb_ids": list(KNOWLEDGE_BASE.keys()),
                "kb_index": {kid: kb["title"] for kid, kb in KNOWLEDGE_BASE.items()},
                "acknowledged": self._acknowledged,
                "escalated": self._escalated,
                "customer_satisfaction": round(self._customer_satisfaction, 2),
                "resolution_steps_done": list(self._resolution_steps_completed),
            },
            "available_actions": [
                "retrieve_kb", "respond_customer", "escalate_ticket",
                "ask_clarification", "close_ticket", "observe_detail"
            ],
            "attention_budget": self._attention_budget,
            "metadata": {"task": "support_resolution", "difficulty": "hard"},
        }

    def grade(self) -> float:
        """
        Multi-metric scoring:
          - Resolution correctness: 0.4 weight
          - Customer satisfaction: 0.3 weight
          - Efficiency: 0.2 weight (fewer steps)
          - Escalation: 0.1 weight
        """
        # Resolution correctness
        required_steps = ["acknowledged", "retrieved_correct_kb"]
        if self._scenario.get("requires_escalation"):
            required_steps.append("escalated_correctly")
        required_steps.append("closed_correctly")

        completed = len([s for s in required_steps if s in self._resolution_steps_completed])
        correctness_score = completed / max(1, len(required_steps))

        # CSAT
        csat = self._customer_satisfaction

        # Efficiency (10 steps = optimal, penalize over 18)
        steps_used = len(self._actions_taken)
        if steps_used <= 10:
            efficiency = 1.0
        elif steps_used <= 18:
            efficiency = 1.0 - (steps_used - 10) * 0.05
        else:
            efficiency = max(0.1, 1.0 - (steps_used - 10) * 0.08)

        # Escalation appropriateness
        required_esc = self._scenario.get("requires_escalation", False)
        if required_esc and self._escalated:
            escalation_score = 1.0
        elif not required_esc and not self._escalated:
            escalation_score = 1.0
        elif not required_esc and self._escalated:
            escalation_score = 0.3  # Unnecessary
        else:
            escalation_score = 0.0  # Required but not done

        final = (correctness_score * 0.4 + csat * 0.3 +
                 efficiency * 0.2 + escalation_score * 0.1)
        return round(max(0.0, min(1.0, final)), 4)

    def get_state(self) -> Dict[str, Any]:
        return {
            **super().get_state(),
            "kb_retrieved": self._kb_retrieved,
            "customer_satisfaction": self._customer_satisfaction,
            "escalated": self._escalated,
            "closed": self._closed,
            "resolution_steps": list(self._resolution_steps_completed),
        }
