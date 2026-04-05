# 🧠 CognitiveOps-RL

> **Reinforcement Learning Environment for Enterprise Cognitive Workflows**

[![OpenEnv](https://img.shields.io/badge/OpenEnv-compliant-green)](https://openenv.ai)
[![HF Space](https://img.shields.io/badge/HuggingFace-Space-yellow)](https://huggingface.co/spaces)
[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)

---

## 🎯 Motivation

Knowledge workers spend 40%+ of their day on complex, multi-step cognitive tasks — email triage, scheduling conflicts, customer support — that involve **context switching, prioritization under uncertainty, and long-term optimization**. These are textbook RL problems that current stateless LLMs handle poorly.

**CognitiveOps-RL** provides a fully OpenEnv-compliant environment where agents learn sequential decision-making policies over real enterprise workflows.

**Key innovation**: The *attention budget mechanic* — agents must decide whether to spend limited attention tokens to reveal hidden information (e.g., a colleague's real availability, a customer's true issue) before acting. This models **Partial Observable Markov Decision Processes (POMDPs)** in a realistic setting.

---

## 📋 Tasks

### 🟢 Task 1: Email Triage (Easy)
| Property | Value |
|----------|-------|
| Difficulty | Easy |
| Max Steps | 15 |
| Score Metric | Classification accuracy |

**Scenario**: An inbox of 5 enterprise emails with varying urgency, sender seniority, and content. Hidden metadata (thread age, revenue impact) can be revealed via `observe_detail`.

**Actions**: `classify_email`, `reply_email`, `escalate_email`, `archive_email`, `observe_detail`, `skip`

**Grading**: Each email scored 0.0–1.0 based on action correctness + parameter quality. Average across all emails = final score.

---

### 🟡 Task 2: Multi-Constraint Scheduling (Medium)
| Property | Value |
|----------|-------|
| Difficulty | Medium |
| Max Steps | 20 |
| Score Metric | Constraint satisfaction |

**Scenario**: 5 meetings with conflicts, inflexible attendees, hidden constraints (e.g., CFO unavailable Monday AM), and protected focus blocks that should be preserved.

**Actions**: `schedule_meeting`, `reschedule_meeting`, `decline_meeting`, `negotiate_slot`, `observe_detail`

**Grading**: `0.4 × conflict_resolution + 0.3 × constraint_compliance + 0.2 × focus_block_protection + 0.1 × completion_rate`

---

### 🔴 Task 3: Customer Support Resolution (Hard)
| Property | Value |
|----------|-------|
| Difficulty | Hard |
| Max Steps | 25 |
| Score Metric | Multi-metric (correctness + CSAT + efficiency + escalation) |

**Scenario**: Multi-turn customer conversation. Customer sentiment shifts dynamically based on agent responses. Agent must retrieve correct KB articles, respond empathetically, escalate when required (billing disputes > $50 require supervisor), and close with satisfaction.

**Actions**: `retrieve_kb`, `respond_customer`, `escalate_ticket`, `ask_clarification`, `close_ticket`, `observe_detail`

**Grading**: `0.4 × correctness + 0.3 × customer_satisfaction + 0.2 × efficiency + 0.1 × escalation_appropriateness`

---

## 🏗️ Architecture

```
cognitiveops-rl/
├── environment/
│   ├── __init__.py
│   ├── core.py          # OpenEnv interface + typed models
│   ├── reward.py        # Dense reward shaping engine
│   └── tasks/
│       ├── base.py
│       ├── email_triage.py
│       ├── scheduling.py
│       └── support_resolution.py
├── server.py            # FastAPI REST server
├── inference.py         # Baseline inference script
├── openenv.yaml         # OpenEnv spec
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ⚡ Quick Start

### Option A: Run Locally

```bash
# 1. Clone and setup
git clone https://github.com/YOUR_USERNAME/cognitiveops-rl
cd cognitiveops-rl

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start environment server
python server.py
# → Server running at http://localhost:7860

# 5. Run inference (new terminal)
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="your-openai-api-key-here"
export ENV_BASE_URL="http://localhost:7860"
python inference.py
```

### Option B: Docker

```bash
# Build
docker build -t cognitiveops-rl .

# Run
docker run -p 7860:7860 cognitiveops-rl

# Run inference against Docker
export ENV_BASE_URL="http://localhost:7860"
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="sk-..."
python inference.py
```

---

## 🌐 API Reference

### `POST /reset`
Initialize or reset the environment.
```json
{"task_name": "email_triage", "seed": 42}
```
Returns: `{"session_id": "...", "observation": {...}}`

### `POST /step`
Execute an action.
```json
{
  "session_id": "...",
  "action_type": "escalate_email",
  "parameters": {"to": "manager", "priority": "critical"},
  "reasoning": "Production outage requires immediate escalation"
}
```
Returns: `{"observation": {...}, "reward": {...}, "done": false, "info": {...}}`

### `GET /state/{session_id}`
Get full current state.

### `GET /score/{session_id}`
Get final episode score (0.0–1.0).

### `GET /tasks`
List all tasks with descriptions.

---

## 📊 Observation Space

```json
{
  "task_id": "uuid",
  "task_type": "email_triage",
  "step": 3,
  "max_steps": 15,
  "context": {"email_id": "E001", "subject": "...", "sender": "..."},
  "history": [{"step": 1, "action": {...}, "reward": 0.4}],
  "available_actions": ["classify_email", "escalate_email", "..."],
  "attention_budget": 8,
  "metadata": {}
}
```

## 🎁 Action Space

```json
{
  "action_type": "escalate_email",
  "parameters": {"to": "manager", "priority": "critical"},
  "reasoning": "optional chain-of-thought"
}
```

## 💰 Reward Function

| Component | Weight | Description |
|-----------|--------|-------------|
| Correctness | 40% | Action matches optimal policy |
| Partial Progress | 25% | Moves toward goal state |
| Efficiency | 20% | Penalizes wasted steps/loops |
| Attention Economy | 15% | Penalizes over-budget info seeking |

**Completion Bonus**: Up to +0.5 based on final grade when episode ends.

---

## 🔢 Baseline Scores

| Task | GPT-4o-mini | Random Agent |
|------|-------------|--------------|
| email_triage | ~0.72 | ~0.18 |
| scheduling | ~0.61 | ~0.12 |
| support_resolution | ~0.58 | ~0.08 |
| **Average** | **~0.64** | **~0.13** |

---

## 🔧 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `API_BASE_URL` | ✅ | LLM API endpoint |
| `MODEL_NAME` | ✅ | Model identifier |
| `HF_TOKEN` | ✅ | HuggingFace / OpenAI API key |
| `ENV_BASE_URL` | Optional | Environment server URL (default: localhost:7860) |
| `SEED` | Optional | Random seed (default: 42) |

---

## 📝 Log Format

The inference script emits structured JSON logs:

```json
{"event": "START", "task": "email_triage", "seed": 42, "model": "gpt-4o-mini", "timestamp": 1234567890}
{"event": "STEP", "step": 1, "task": "email_triage", "action_type": "escalate_email", "reward": 0.42, "done": false, "outcome": "Email E001: escalate → score 0.90"}
{"event": "END", "task": "email_triage", "steps_taken": 7, "total_reward": 2.31, "final_score": 0.85}
```

---

## 🧪 Testing & Validation

```bash
# Run test suite
python -m pytest tests/ -v

# Validate OpenEnv compliance
openenv validate .

# Quick smoke test
curl http://localhost:7860/health
curl -X POST http://localhost:7860/reset -H "Content-Type: application/json" -d '{"task_name":"email_triage"}'
```
