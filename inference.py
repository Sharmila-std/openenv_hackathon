#!/usr/bin/env python3
"""
CognitiveOps-RL Baseline Inference Script
==========================================
Uses OpenAI client to run LLM-based agent against all 3 tasks.
Emits structured [START], [STEP], [END] logs as required by evaluators.

Usage:
  python inference.py

Required environment variables:
  API_BASE_URL  - LLM API endpoint (e.g., https://api.openai.com/v1)
  MODEL_NAME    - Model to use (e.g., gpt-4o-mini)
  HF_TOKEN      - Hugging Face token (used to auth with HF Space if hosted there)

Optional:
  ENV_BASE_URL  - Override environment API URL (default: http://localhost:7860)
  SEED          - Random seed (default: 42)
"""

import os
import sys
import json
import time
import requests

# Load .env file automatically (graceful fallback if dotenv not installed)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv optional — set env vars manually if not available

from openai import OpenAI

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN", "")
ENV_BASE_URL = os.environ.get("ENV_BASE_URL", "http://localhost:7860")
SEED         = int(os.environ.get("SEED", "42"))

TASKS = ["email_triage", "scheduling", "support_resolution"]

# ─────────────────────────────────────────────
# OpenAI Client (mandatory per spec)
# ─────────────────────────────────────────────
client = OpenAI(
    api_key=HF_TOKEN or os.environ.get("OPENAI_API_KEY", "dummy"),
    base_url=API_BASE_URL,
)

# ─────────────────────────────────────────────
# Environment API Helpers
# ─────────────────────────────────────────────

def env_reset(task_name: str, seed: int = 42) -> dict:
    resp = requests.post(f"{ENV_BASE_URL}/reset", json={"task_name": task_name, "seed": seed})
    resp.raise_for_status()
    return resp.json()

def env_step(session_id: str, action_type: str, parameters: dict, reasoning: str = "") -> dict:
    resp = requests.post(f"{ENV_BASE_URL}/step", json={
        "session_id": session_id,
        "action_type": action_type,
        "parameters": parameters,
        "reasoning": reasoning,
    })
    resp.raise_for_status()
    return resp.json()

def env_score(session_id: str) -> float:
    resp = requests.get(f"{ENV_BASE_URL}/score/{session_id}")
    resp.raise_for_status()
    return resp.json()["score"]


# ─────────────────────────────────────────────
# LLM Agent
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert enterprise operations agent. 
You will be given a task observation and must choose the BEST action.

You MUST respond with valid JSON only in this exact format:
{
  "action_type": "<action_type>",
  "parameters": {<action-specific parameters>},
  "reasoning": "<brief chain-of-thought>"
}

Guidelines:
- email_triage: classify, reply, escalate, or archive each email based on urgency and sender
- scheduling: resolve conflicts by scheduling, rescheduling, declining, or negotiating
- support_resolution: retrieve KB first, then respond, escalate if needed, then close

Parameter examples:
- classify_email: {"priority": "high", "label": "action_required"}
- reply_email: {"response_type": "acknowledge_and_schedule"}
- escalate_email: {"to": "manager", "priority": "high"}
- archive_email: {"folder": "social"}
- schedule_meeting: {"meeting_id": "M001", "slot": "Tuesday 09:00-10:30"}
- reschedule_meeting: {"meeting_id": "M001", "new_slot": "Tuesday 10:00-11:00"}
- decline_meeting: {"meeting_id": "M001", "reason": "low priority, flexible week"}
- negotiate_slot: {"meeting_id": "M001", "proposed_slot": "Wednesday 09:00-09:15"}
- retrieve_kb: {"kb_id": "KB001"}
- respond_customer: {"response": "I understand your frustration...", "response_type": "empathetic"}
- escalate_ticket: {"reason": "billing dispute over $50 requires supervisor approval"}
- ask_clarification: {"question": "Can you confirm your account email?"}
- close_ticket: {"summary": "Issue resolved - refund initiated"}
- observe_detail: {"meeting_id": "M001"} or {"kb_id": "KB002"}

Always think step by step before choosing your action."""


def get_llm_action(observation: dict, task_name: str, step: int) -> dict:
    """Call LLM to get next action given current observation."""
    obs_text = json.dumps(observation, indent=2)
    user_message = f"""Task: {task_name}
Step: {step}

Current Observation:
{obs_text}

Choose your next action. Respond with JSON only."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            max_tokens=500,
        )
        content = response.choices[0].message.content.strip()

        # Strip markdown if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()

        action = json.loads(content)
        return action
    except Exception as e:
        # Fallback action on parse failure
        return {
            "action_type": "skip",
            "parameters": {},
            "reasoning": f"LLM parse error: {str(e)[:100]}",
        }


# ─────────────────────────────────────────────
# Run One Episode
# ─────────────────────────────────────────────

def run_episode(task_name: str, seed: int = 42) -> float:
    """Run one full episode for a task. Returns final score."""

    # [START] log — mandatory format
    print("[START] " + json.dumps({
        "event": "START",
        "task": task_name,
        "seed": seed,
        "model": MODEL_NAME,
        "timestamp": time.time(),
    }))
    sys.stdout.flush()

    # Reset environment
    reset_data = env_reset(task_name, seed)
    session_id = reset_data["session_id"]
    observation = reset_data["observation"]

    step = 0
    done = False
    total_reward = 0.0

    while not done and step < 30:
        step += 1

        # Get LLM action
        llm_action = get_llm_action(observation["context"], task_name, step)

        action_type  = llm_action.get("action_type", "skip")
        parameters   = llm_action.get("parameters", {})
        reasoning    = llm_action.get("reasoning", "")

        # Execute step
        try:
            step_result = env_step(session_id, action_type, parameters, reasoning)
        except Exception as e:
            print("[STEP] " + json.dumps({
                "event": "STEP",
                "step": step,
                "task": task_name,
                "session_id": session_id,
                "action_type": action_type,
                "parameters": parameters,
                "reasoning": reasoning,
                "reward": 0.0,
                "done": False,
                "error": str(e),
            }))
            sys.stdout.flush()
            continue

        reward = step_result["reward"]["value"]
        done   = step_result["done"]
        observation = step_result["observation"]
        total_reward += reward

        # [STEP] log — mandatory format
        print("[STEP] " + json.dumps({
            "event": "STEP",
            "step": step,
            "task": task_name,
            "session_id": session_id,
            "action_type": action_type,
            "parameters": parameters,
            "reasoning": reasoning,
            "reward": reward,
            "reward_components": step_result["reward"]["components"],
            "reward_explanation": step_result["reward"]["explanation"],
            "done": done,
            "outcome": step_result["info"].get("task_result", {}).get("outcome", ""),
        }))
        sys.stdout.flush()

    # Get final score
    final_score = env_score(session_id)

    # [END] log — mandatory format
    print("[END] " + json.dumps({
        "event": "END",
        "task": task_name,
        "session_id": session_id,
        "steps_taken": step,
        "total_reward": round(total_reward, 4),
        "final_score": final_score,
        "model": MODEL_NAME,
        "timestamp": time.time(),
    }))
    sys.stdout.flush()

    return final_score


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print(json.dumps({
        "event": "INFERENCE_START",
        "model": MODEL_NAME,
        "api_base": API_BASE_URL,
        "env_url": ENV_BASE_URL,
        "tasks": TASKS,
        "seed": SEED,
        "timestamp": time.time(),
    }))
    sys.stdout.flush()

    scores = {}
    for task_name in TASKS:
        try:
            score = run_episode(task_name, seed=SEED)
            scores[task_name] = score
        except Exception as e:
            print(json.dumps({
                "event": "TASK_ERROR",
                "task": task_name,
                "error": str(e),
            }))
            scores[task_name] = 0.0
            sys.stdout.flush()

    avg_score = sum(scores.values()) / len(scores)

    print(json.dumps({
        "event": "INFERENCE_END",
        "scores": scores,
        "average_score": round(avg_score, 4),
        "model": MODEL_NAME,
        "timestamp": time.time(),
    }))
    sys.stdout.flush()

    return avg_score


if __name__ == "__main__":
    main()
