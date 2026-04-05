"""
CognitiveOps-RL API Server
OpenEnv-compliant REST API with FastAPI + Dashboard UI.
"""

from __future__ import annotations
import os
import json
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Load .env file automatically
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from environment.core import CognitiveOpsEnv, Action, ActionType

# ─────────────────────────────────────────────
app = FastAPI(
    title="CognitiveOps-RL",
    description="RL Environment for Enterprise Cognitive Workflows",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files if directory exists
if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# Global session store
_envs: Dict[str, CognitiveOpsEnv] = {}


# ─────────────────────────────────────────────
# Request/Response Models
# ─────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_name: str = "email_triage"
    seed: int = 42


class StepRequest(BaseModel):
    session_id: str
    action_type: str
    parameters: Dict[str, Any] = {}
    reasoning: Optional[str] = None


class AgentStepRequest(BaseModel):
    session_id: str
    observation: Dict[str, Any]
    task_name: str
    step: int


# ─────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def dashboard():
    """Serve the interactive dashboard UI."""
    dashboard_path = os.path.join("static", "index.html")
    if os.path.exists(dashboard_path):
        with open(dashboard_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    # Fallback JSON if no static file
    return HTMLResponse(content="""
    <html><body style='font-family:monospace;background:#0a0a0a;color:#00ff88;padding:2rem'>
    <h1>CognitiveOps-RL v1.0.0</h1>
    <p>Dashboard starting... try refreshing in a moment.</p>
    <p>API docs: <a href='/docs' style='color:#00aaff'>/docs</a></p>
    </body></html>
    """)


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/api")
def api_root():
    return {
        "name": "CognitiveOps-RL",
        "version": "1.0.0",
        "tasks": ["email_triage", "scheduling", "support_resolution"],
        "status": "ready",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
def reset(req: ResetRequest):
    """Initialize or reset the environment. Returns initial observation."""
    try:
        env = CognitiveOpsEnv(task_name=req.task_name, seed=req.seed)
        obs = env.reset()
        session_id = obs.task_id
        _envs[session_id] = env
        return {
            "session_id": session_id,
            "observation": obs.model_dump(),
            "task_name": req.task_name,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step")
def step(req: StepRequest):
    """Execute an action in the environment."""
    env = _envs.get(req.session_id)
    if not env:
        raise HTTPException(status_code=404, detail=f"Session {req.session_id} not found. Call /reset first.")

    try:
        action_type = ActionType(req.action_type)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid action_type '{req.action_type}'. Valid: {[e.value for e in ActionType]}")

    action = Action(
        action_type=action_type,
        parameters=req.parameters,
        reasoning=req.reasoning,
    )

    try:
        result = env.step(action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return result.model_dump()


@app.post("/agent-step")
def agent_step(req: AgentStepRequest):
    """Use LLM to decide the next action (powers the AI Agent mode in dashboard)."""
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("HF_TOKEN", "")
    api_base = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("MODEL_NAME", "gpt-4o-mini")

    if not api_key or api_key.startswith("sk-TODO"):
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY not configured in .env")

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=api_base)

        system_prompt = """You are an expert enterprise operations agent.
You MUST respond with valid JSON only in this exact format:
{
  "action_type": "<action_type>",
  "parameters": {<action-specific parameters>},
  "reasoning": "<brief chain-of-thought>"
}
Guidelines:
- email_triage: classify, reply, escalate, or archive each email
- scheduling: resolve conflicts by scheduling, rescheduling, declining, or negotiating
- support_resolution: retrieve KB first, then respond, escalate if needed, then close"""

        user_msg = f"Task: {req.task_name}\nStep: {req.step}\n\nCurrent Observation:\n{json.dumps(req.observation, indent=2)}\n\nChoose your next action. Respond with JSON only."

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=400,
        )
        content = response.choices[0].message.content.strip()

        # Strip markdown fences
        if content.startswith("```"):
            parts = content.split("```")
            content = parts[1] if len(parts) > 1 else content
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()

        action = json.loads(content)
        return {"action": action, "model": model}

    except json.JSONDecodeError:
        return {"action": {"action_type": "skip", "parameters": {}, "reasoning": "LLM parse error"}, "model": model}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state/{session_id}")
def state(session_id: str):
    """Return full current state for a session."""
    env = _envs.get(session_id)
    if not env:
        raise HTTPException(status_code=404, detail="Session not found")
    return env.state()


@app.get("/score/{session_id}")
def score(session_id: str):
    """Compute final episode score (0.0–1.0)."""
    env = _envs.get(session_id)
    if not env:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "session_id": session_id,
        "score": env.compute_final_score(),
        "state": env.state(),
    }


@app.get("/tasks")
def list_tasks():
    """List all available tasks with descriptions."""
    return {
        "tasks": [
            {
                "name": "email_triage",
                "difficulty": "easy",
                "description": "Classify and route enterprise emails with correct priority actions",
                "max_steps": 15,
                "action_space": ["classify_email", "reply_email", "escalate_email", "archive_email", "observe_detail", "skip"],
            },
            {
                "name": "scheduling",
                "difficulty": "medium",
                "description": "Resolve multi-constraint meeting conflicts while preserving focus blocks",
                "max_steps": 20,
                "action_space": ["schedule_meeting", "reschedule_meeting", "decline_meeting", "negotiate_slot", "observe_detail"],
            },
            {
                "name": "support_resolution",
                "difficulty": "hard",
                "description": "Multi-turn customer support with KB retrieval, sentiment dynamics, and escalation decisions",
                "max_steps": 25,
                "action_space": ["retrieve_kb", "respond_customer", "escalate_ticket", "ask_clarification", "close_ticket", "observe_detail"],
            },
        ]
    }


@app.get("/openenv.yaml", response_class=JSONResponse)
def openenv_yaml():
    """Serve openenv metadata."""
    return JSONResponse(content={
        "name": "cognitiveops-rl",
        "version": "1.0.0",
        "description": "RL environment for enterprise cognitive workflows",
        "tasks": ["email_triage", "scheduling", "support_resolution"],
    })


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
