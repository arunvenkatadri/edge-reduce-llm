"""FastAPI proxy exposing an OpenAI-compatible endpoint (spec §3).

Clients point ``OPENAI_BASE_URL`` at this service and everything just works.
v1 is non-streaming. The heavy lifting is in :class:`RouterEngine`; this module
is HTTP glue plus policy loading and the response envelope.
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..log.store import DecisionLog, default_db_path
from ..policy.schema import RoutingPolicy
from .engine import RouterEngine
from .tiers import CloudTier, LocalTier


def default_policy_path() -> Path:
    env = os.environ.get("LOCALREDUCE_POLICY_PATH")
    if env:
        return Path(env)
    return Path.cwd() / "routing_policy.yaml"


def load_policy(path: Path | None = None) -> RoutingPolicy:
    """Load and validate the policy, or raise with a message pointing at
    ``localreduce init`` (spec §3.5)."""
    path = path or default_policy_path()
    if not path.exists():
        raise FileNotFoundError(
            f"policy file not found at {path}. Run `localreduce init` to create one."
        )
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return RoutingPolicy.model_validate(data)


def build_engine(policy: RoutingPolicy, log: DecisionLog | None = None) -> RouterEngine:
    base_url = os.environ.get("LOCALREDUCE_LOCAL_BASE_URL", policy.local.base_url)
    local = LocalTier(base_url=base_url, model=policy.local.model)
    cloud = CloudTier(model=policy.cloud.model, max_tokens=policy.cloud.max_tokens)
    return RouterEngine(policy, local, cloud, log=log)


def create_app(
    policy_path: Path | None = None, db_path: Path | None = None
) -> FastAPI:
    policy = load_policy(policy_path)
    log = DecisionLog(db_path or default_db_path())
    engine = build_engine(policy, log=log)

    app = FastAPI(title="local-reduce router", version="0.1.0")
    app.state.engine = engine
    app.state.policy = policy
    app.state.log = log

    @app.get("/healthz")
    async def healthz() -> dict:
        return {
            "status": "ok",
            "revision": policy.revision,
            "local_model": policy.local.model,
            "cloud_model": policy.cloud.model,
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages", [])
        force_route = None  # clients may force a route for debugging/eval
        if body.get("metadata", {}).get("localreduce_force") in ("local", "cloud"):
            force_route = body["metadata"]["localreduce_force"]

        result = await engine.handle(messages, force_route=force_route)

        if result.status_code != 200:
            return JSONResponse(
                status_code=result.status_code,
                content={"error": {"message": result.error or "error", "type": "localreduce_error"}},
                headers=result.headers,
            )

        completion = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": result.model or policy.local.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": result.tokens_local + result.tokens_cloud,
            },
        }
        return JSONResponse(content=completion, headers=result.headers)

    return app
