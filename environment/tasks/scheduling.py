"""
Task 2: Multi-Constraint Scheduling (Medium)
=============================================
The agent must resolve a week's meeting schedule with:
  - Conflicting time slots
  - Attendee availability constraints
  - Priority/urgency of meetings
  - Travel time buffers
  - Focus block preservation

Actions:
  - schedule_meeting   → assign meeting to a slot
  - reschedule_meeting → move an existing meeting
  - decline_meeting    → decline with reason
  - negotiate_slot     → propose alternative time to organizer
  - observe_detail     → reveal attendee's hidden preferences/conflicts

Scoring: Constraint satisfaction score
  - Each resolved conflict = +0.25
  - Each violated constraint = -0.1
  - Focus blocks preserved = +0.2 bonus

Novel mechanic: Some attendee constraints are hidden until observe_detail is used.
"""

from __future__ import annotations
import random
from typing import Any, Dict, List, Optional
from .base import BaseTask


MEETING_DATA = [
    {
        "id": "M001",
        "title": "Board Quarterly Review",
        "organizer": "CEO",
        "organizer_seniority": 10,
        "duration_minutes": 90,
        "requested_slot": "Monday 09:00-10:30",
        "priority": "critical",
        "mandatory_attendees": ["CFO", "CTO", "VP_Sales"],
        "flexible": False,
        "hidden_constraint": {"CFO": "unavailable Monday AM (medical appointment)"},
    },
    {
        "id": "M002",
        "title": "Sprint Planning",
        "organizer": "Engineering_Manager",
        "organizer_seniority": 6,
        "duration_minutes": 60,
        "requested_slot": "Monday 10:00-11:00",
        "priority": "high",
        "mandatory_attendees": ["Dev_Team", "Product_Manager"],
        "flexible": True,
        "conflicts_with": ["M001"],
        "hidden_constraint": None,
    },
    {
        "id": "M003",
        "title": "1:1 with Direct Report",
        "organizer": "You",
        "organizer_seniority": 7,
        "duration_minutes": 30,
        "requested_slot": "Monday 11:00-11:30",
        "priority": "medium",
        "mandatory_attendees": ["Junior_Developer"],
        "flexible": True,
        "hidden_constraint": None,
    },
    {
        "id": "M004",
        "title": "Client Demo — Enterprise Deal",
        "organizer": "VP_Sales",
        "organizer_seniority": 8,
        "duration_minutes": 45,
        "requested_slot": "Monday 14:00-14:45",
        "priority": "critical",
        "mandatory_attendees": ["CTO", "Sales_Engineer"],
        "flexible": False,
        "hidden_constraint": {"CTO": "demo prep needed 30min before → no meetings 13:30-14:00"},
    },
    {
        "id": "M005",
        "title": "Weekly Team Standup",
        "organizer": "You",
        "organizer_seniority": 7,
        "duration_minutes": 15,
        "requested_slot": "Monday 09:00-09:15",
        "priority": "low",
        "mandatory_attendees": ["Dev_Team"],
        "flexible": True,
        "conflicts_with": ["M001"],
        "hidden_constraint": None,
    },
]

AVAILABLE_SLOTS = [
    "Monday 08:00-08:30", "Monday 08:30-09:00",
    "Monday 09:00-09:15", "Monday 09:00-10:30",
    "Monday 10:00-11:00", "Monday 11:00-11:30",
    "Monday 11:30-12:00", "Monday 12:00-13:00",
    "Monday 13:00-13:30", "Monday 13:30-14:00",
    "Monday 14:00-14:45", "Monday 15:00-16:00",
    "Monday 16:00-17:00", "Tuesday 09:00-10:30",
    "Tuesday 10:00-11:00", "Tuesday 14:00-14:45",
    "Wednesday 09:00-09:15", "Wednesday 10:00-11:00",
]

FOCUS_BLOCKS = ["Monday 13:00-14:00", "Wednesday 10:00-12:00"]  # Should be preserved


class SchedulingTask(BaseTask):
    max_steps = 20

    def __init__(self, seed: int = 42):
        super().__init__(seed)
        self._rng = random.Random(seed)
        self._meetings: List[Dict] = []
        self._schedule: Dict[str, Optional[str]] = {}  # meeting_id → assigned_slot
        self._declined: Dict[str, str] = {}             # meeting_id → reason
        self._revealed_constraints: set = set()
        self._attention_budget = 8
        self._conflicts_resolved = 0
        self._constraints_violated = 0
        self._focus_blocks_protected = True

    def initialize(self) -> None:
        self._meetings = MEETING_DATA.copy()
        self._schedule = {}
        self._declined = {}
        self._revealed_constraints = set()
        self._attention_budget = 8
        self._conflicts_resolved = 0
        self._constraints_violated = 0
        self._focus_blocks_protected = True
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

        if action_type == "observe_detail":
            return self._handle_observe(params, result)

        if action_type == "schedule_meeting":
            return self._handle_schedule(params, result)

        if action_type == "reschedule_meeting":
            return self._handle_reschedule(params, result)

        if action_type == "decline_meeting":
            return self._handle_decline(params, result)

        if action_type == "negotiate_slot":
            return self._handle_negotiate(params, result)

        result["irrelevant_action"] = True
        result["outcome"] = f"Action '{action_type}' not valid for scheduling task"
        return result

    def _handle_observe(self, params: Dict, result: Dict) -> Dict:
        if self._attention_budget <= 0:
            result["correctness"] = -0.2
            result["outcome"] = "Attention exhausted"
            return result
        self._attention_budget -= 1
        result["attention_cost"] = 1
        result["remaining_attention"] = self._attention_budget

        meeting_id = params.get("meeting_id", "")
        meeting = next((m for m in self._meetings if m["id"] == meeting_id), None)
        if meeting and meeting.get("hidden_constraint"):
            self._revealed_constraints.add(meeting_id)
            result["outcome"] = f"Revealed constraint for {meeting_id}: {meeting['hidden_constraint']}"
        else:
            result["outcome"] = f"No hidden constraints for {meeting_id}"
        return result

    def _handle_schedule(self, params: Dict, result: Dict) -> Dict:
        meeting_id = params.get("meeting_id", "")
        slot = params.get("slot", "")
        meeting = next((m for m in self._meetings if m["id"] == meeting_id), None)

        if not meeting:
            result["correctness"] = -0.3
            result["outcome"] = f"Meeting {meeting_id} not found"
            return result

        if meeting_id in self._schedule or meeting_id in self._declined:
            result["repeated_action"] = True
            result["outcome"] = f"Meeting {meeting_id} already handled"
            return result

        score, violation, explanation = self._evaluate_slot(meeting, slot)
        self._schedule[meeting_id] = slot
        if violation:
            self._constraints_violated += 1
        else:
            self._conflicts_resolved += 1

        # Check focus block protection
        if slot in FOCUS_BLOCKS:
            self._focus_blocks_protected = False
            score -= 0.3

        self._progress += score * 0.2
        result["correctness"] = (score * 2) - 1
        result["progress_delta"] = score * 0.2
        result["outcome"] = f"Scheduled {meeting_id} at {slot}: {explanation}"

        if len(self._schedule) + len(self._declined) >= len(self._meetings):
            result["done"] = True
        return result

    def _handle_reschedule(self, params: Dict, result: Dict) -> Dict:
        meeting_id = params.get("meeting_id", "")
        new_slot = params.get("new_slot", "")
        meeting = next((m for m in self._meetings if m["id"] == meeting_id), None)

        if not meeting:
            result["correctness"] = -0.3
            result["outcome"] = f"Meeting {meeting_id} not found"
            return result

        score, _, explanation = self._evaluate_slot(meeting, new_slot)
        # Bonus for resolving a known conflict
        if meeting.get("conflicts_with") and meeting_id in self._schedule:
            score = min(1.0, score + 0.2)

        self._schedule[meeting_id] = new_slot
        self._conflicts_resolved += 1
        self._progress += score * 0.2

        result["correctness"] = (score * 2) - 1
        result["progress_delta"] = score * 0.2
        result["outcome"] = f"Rescheduled {meeting_id} to {new_slot}: {explanation}"

        if len(self._schedule) + len(self._declined) >= len(self._meetings):
            result["done"] = True
        return result

    def _handle_decline(self, params: Dict, result: Dict) -> Dict:
        meeting_id = params.get("meeting_id", "")
        reason = params.get("reason", "")
        meeting = next((m for m in self._meetings if m["id"] == meeting_id), None)

        if not meeting:
            result["correctness"] = -0.3
            result["outcome"] = "Meeting not found"
            return result

        if meeting["priority"] in ("critical",) and not meeting.get("flexible", True):
            result["correctness"] = -0.8
            result["outcome"] = f"Cannot decline critical inflexible meeting {meeting_id}"
            self._constraints_violated += 1
            return result

        self._declined[meeting_id] = reason
        score = 0.7 if reason else 0.4  # Reason required for good score
        if meeting["priority"] == "low":
            score = min(1.0, score + 0.2)

        self._progress += score * 0.1
        result["correctness"] = (score * 2) - 1
        result["outcome"] = f"Declined {meeting_id}: {reason}"

        if len(self._schedule) + len(self._declined) >= len(self._meetings):
            result["done"] = True
        return result

    def _handle_negotiate(self, params: Dict, result: Dict) -> Dict:
        meeting_id = params.get("meeting_id", "")
        proposed_slot = params.get("proposed_slot", "")
        meeting = next((m for m in self._meetings if m["id"] == meeting_id), None)

        if not meeting:
            result["correctness"] = -0.3
            result["outcome"] = "Meeting not found"
            return result

        if not meeting.get("flexible", True):
            result["correctness"] = -0.5
            result["outcome"] = f"Meeting {meeting_id} is not flexible — cannot negotiate"
            return result

        score, _, explanation = self._evaluate_slot(meeting, proposed_slot)
        score = min(1.0, score + 0.1)  # Bonus for negotiating vs. forcing
        self._schedule[meeting_id] = proposed_slot + " (negotiated)"
        self._conflicts_resolved += 1
        self._progress += score * 0.2

        result["correctness"] = (score * 2) - 1
        result["progress_delta"] = score * 0.2
        result["outcome"] = f"Negotiated {meeting_id} to {proposed_slot}: {explanation}"

        if len(self._schedule) + len(self._declined) >= len(self._meetings):
            result["done"] = True
        return result

    def _evaluate_slot(self, meeting: Dict, slot: str) -> tuple:
        """Returns (score 0-1, has_violation, explanation)."""
        if not slot or slot not in AVAILABLE_SLOTS:
            return 0.2, True, "Invalid/unavailable slot"

        # Check for hidden constraint violations
        meeting_id = meeting["id"]
        if meeting_id in self._revealed_constraints and meeting.get("hidden_constraint"):
            constraint = meeting["hidden_constraint"]
            for person, constraint_text in constraint.items():
                # Simple heuristic: if slot overlaps with constraint day/time
                if "Monday AM" in constraint_text and "Monday 0" in slot:
                    return 0.3, True, f"Violates {person}'s hidden constraint"

        # Check for direct time conflicts with other scheduled meetings
        for other_id, other_slot in self._schedule.items():
            if other_slot and slot in other_slot:
                other_meeting = next((m for m in self._meetings if m["id"] == other_id), None)
                if other_meeting:
                    return 0.4, True, f"Conflicts with {other_id}"

        # Check for focus block violation
        if slot in FOCUS_BLOCKS and meeting["priority"] not in ("critical",):
            return 0.5, True, "Scheduled during focus block"

        # Good slot
        return 0.9, False, "Good slot assignment"

    def get_observation(self) -> Dict[str, Any]:
        unscheduled = [
            m for m in self._meetings
            if m["id"] not in self._schedule and m["id"] not in self._declined
        ]

        return {
            "context": {
                "unscheduled_meetings": [
                    {
                        "id": m["id"],
                        "title": m["title"],
                        "organizer": m["organizer"],
                        "priority": m["priority"],
                        "requested_slot": m["requested_slot"],
                        "duration_minutes": m["duration_minutes"],
                        "flexible": m["flexible"],
                        "has_hidden_constraint": bool(m.get("hidden_constraint")),
                    }
                    for m in unscheduled
                ],
                "current_schedule": self._schedule,
                "declined_meetings": self._declined,
                "available_slots": AVAILABLE_SLOTS,
                "focus_blocks": FOCUS_BLOCKS,
                "conflicts_resolved": self._conflicts_resolved,
                "constraints_violated": self._constraints_violated,
                "revealed_constraints": {
                    mid: next(m["hidden_constraint"] for m in self._meetings if m["id"] == mid)
                    for mid in self._revealed_constraints
                },
            },
            "available_actions": [
                "schedule_meeting", "reschedule_meeting",
                "decline_meeting", "negotiate_slot", "observe_detail"
            ],
            "attention_budget": self._attention_budget,
            "metadata": {"task": "scheduling", "difficulty": "medium"},
        }

    def grade(self) -> float:
        """
        Score = (conflicts_resolved / total_meetings) * 0.5
              + (1 - constraints_violated/total_meetings) * 0.3
              + focus_block_bonus * 0.2
        """
        n = len(self._meetings)
        if n == 0:
            return 0.0

        handled = len(self._schedule) + len(self._declined)
        completion_rate = handled / n

        conflict_score = min(1.0, self._conflicts_resolved / max(1, n)) * 0.4
        violation_penalty = (self._constraints_violated / max(1, n)) * 0.3
        focus_bonus = 0.2 if self._focus_blocks_protected else 0.0
        completion_bonus = completion_rate * 0.2

        final = conflict_score - violation_penalty + focus_bonus + completion_bonus
        return round(max(0.0, min(1.0, final)), 4)

    def get_state(self) -> Dict[str, Any]:
        return {
            **super().get_state(),
            "schedule": self._schedule,
            "declined": self._declined,
            "conflicts_resolved": self._conflicts_resolved,
            "constraints_violated": self._constraints_violated,
        }
