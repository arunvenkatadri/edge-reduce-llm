"""``localreduce`` CLI (spec §6): init, tune, rollback, serve, report, replay.

``init`` and ``tune`` share one compile path — ``init`` is ``tune`` with an
empty current policy and no log history.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import typer
import yaml

from .eval.report import (
    compute_stats,
    render_report,
    summarize_log_for_tune,
)
from .log.store import DecisionLog, default_db_path
from .policy import compiler, history
from .policy.schema import RoutingPolicy

app = typer.Typer(
    add_completion=False,
    help="Hybrid local/frontier LLM router with a compiled routing policy.",
)

DEFAULT_POLICY = "routing_policy.yaml"
INTERVIEW_MODEL_ENV = "LOCALREDUCE_INTERVIEW_MODEL"
DEFAULT_INTERVIEW_MODEL = "claude-sonnet-4-6"


def _policy_path(path: str | None) -> Path:
    return Path(path or os.environ.get("LOCALREDUCE_POLICY_PATH", DEFAULT_POLICY))


def _read_current_yaml(policy_path: Path) -> str:
    if policy_path.exists():
        return policy_path.read_text(encoding="utf-8")
    return ""


def _run_compile_session(
    system_prompt: str,
    current_yaml: str,
    scoped_workflow: str | None,
) -> RoutingPolicy | None:
    """Drive the terminal interview until Claude emits a valid policy. Returns
    the validated policy, or None if the user aborts."""
    model = os.environ.get(INTERVIEW_MODEL_ENV, DEFAULT_INTERVIEW_MODEL)
    session = compiler.InterviewSession(system_prompt, model=model)

    typer.echo(
        "Starting the policy interview. Answer the questions; type 'quit' to abort.\n"
    )
    # Kick off with an opener so Claude asks its first question.
    opener = (
        "Let's begin. Interview me and then compile the policy."
        if not current_yaml
        else "Here is what I'd like to change. Ask me anything you need, then recompile."
    )
    reply = session.send(opener)

    while True:
        policy = _try_extract_and_validate(reply, current_yaml, scoped_workflow, session)
        if policy is not None:
            return policy
        # No (valid) policy yet — Claude is still interviewing. Show its message.
        typer.echo(f"\n\033[1mcompiler:\033[0m {reply}\n")
        user_text = typer.prompt("you").strip()
        if user_text.lower() in ("quit", "exit", "abort"):
            typer.echo("Aborted. No changes written.")
            return None
        reply = session.send(user_text)


def _try_extract_and_validate(
    reply: str,
    current_yaml: str,
    scoped_workflow: str | None,
    session: compiler.InterviewSession,
) -> RoutingPolicy | None:
    yaml_block = compiler.extract_yaml_block(reply)
    if yaml_block is None:
        return None

    policy, errors = compiler.validate_policy_yaml(yaml_block)
    if policy is not None and scoped_workflow:
        errors = compiler.check_scope(current_yaml, policy, scoped_workflow)
        if errors:
            policy = None

    if policy is not None:
        return policy

    # One repair round: send the validation errors back (spec §2).
    typer.echo("\033[33mPolicy failed validation; requesting one repair round...\033[0m")
    repair = session.send(
        "The policy you emitted failed validation with these errors:\n"
        + "\n".join(f"- {e}" for e in errors)
        + "\nEmit a corrected COMPLETE policy as a single fenced ```yaml block."
    )
    yaml_block = compiler.extract_yaml_block(repair)
    if yaml_block is None:
        typer.echo("\033[31mRepair round produced no YAML block. Failing loudly.\033[0m")
        raise typer.Exit(code=1)
    policy, errors = compiler.validate_policy_yaml(yaml_block)
    if policy is not None and scoped_workflow:
        scope_errors = compiler.check_scope(current_yaml, policy, scoped_workflow)
        if scope_errors:
            errors = scope_errors
            policy = None
    if policy is None:
        typer.echo("\033[31mRepair failed validation:\033[0m")
        for e in errors:
            typer.echo(f"  - {e}")
        raise typer.Exit(code=1)
    return policy


@app.command()
def init(
    policy: str = typer.Option(DEFAULT_POLICY, help="Where to write the policy."),
) -> None:
    """Run the setup interview and compile a fresh routing_policy.yaml."""
    policy_path = _policy_path(policy)
    if policy_path.exists():
        typer.echo(
            f"{policy_path} already exists. Use `localreduce tune` to change it, "
            "or delete it first."
        )
        raise typer.Exit(code=1)
    system_prompt = compiler.INIT_SYSTEM_PROMPT
    new_policy = _run_compile_session(system_prompt, "", None)
    if new_policy is None:
        raise typer.Exit(code=0)
    history.save_new_revision(new_policy, policy_path)
    typer.echo(f"\n\033[32mWrote {policy_path} (revision {new_policy.revision}).\033[0m")


@app.command()
def tune(
    policy: str = typer.Option(DEFAULT_POLICY, help="Policy to tune."),
    workflow: str = typer.Option(
        None, "--workflow", help="Constrain tuning to one workflow's templates."
    ),
    db: str = typer.Option(None, help="Decision-log DB path for the summary."),
) -> None:
    """Reopen the interview with the current policy + log summary and recompile."""
    policy_path = _policy_path(policy)
    current_yaml = _read_current_yaml(policy_path)
    if not current_yaml:
        typer.echo(f"No policy at {policy_path}. Run `localreduce init` first.")
        raise typer.Exit(code=1)

    log_summary = "(no decision log yet)"
    db_path = Path(db) if db else default_db_path()
    if db_path.exists():
        with DecisionLog(db_path) as log:
            log_summary = summarize_log_for_tune(log)

    system_prompt = compiler.build_tune_system_prompt(
        current_yaml, log_summary, scoped_workflow=workflow
    )
    new_policy = _run_compile_session(system_prompt, current_yaml, workflow)
    if new_policy is None:
        raise typer.Exit(code=0)

    # Show a colorized diff and ask for approval (spec §2).
    new_yaml = yaml.safe_dump(
        new_policy.model_dump(mode="json", exclude_none=True),
        sort_keys=False,
        allow_unicode=True,
    )
    typer.echo("\n" + compiler.colorized_diff(current_yaml, new_yaml))
    if not typer.confirm("\nApply this policy?", default=False):
        typer.echo("Aborted. No changes written.")
        raise typer.Exit(code=0)

    archive = history.save_new_revision(new_policy, policy_path)
    typer.echo(f"\033[32mWrote {policy_path} (revision {new_policy.revision}).\033[0m")
    if archive:
        typer.echo(f"Previous policy archived to {archive}.")
    typer.echo("Run `localreduce rollback` to undo.")


@app.command()
def rollback(
    policy: str = typer.Option(DEFAULT_POLICY, help="Policy to roll back."),
) -> None:
    """Restore the previous policy revision."""
    policy_path = _policy_path(policy)
    try:
        restored = history.rollback(policy_path)
    except FileNotFoundError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(f"\033[32mRolled back {policy_path} to {restored.name}.\033[0m")


@app.command()
def serve(
    policy: str = typer.Option(DEFAULT_POLICY, help="Policy to serve."),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8800),
    db: str = typer.Option(None, help="Decision-log DB path."),
) -> None:
    """Start the OpenAI-compatible router proxy."""
    import uvicorn

    from .router.app import create_app

    policy_path = _policy_path(policy)
    db_path = Path(db) if db else None
    try:
        fastapi_app = create_app(policy_path=policy_path, db_path=db_path)
    except (FileNotFoundError, Exception) as exc:  # noqa: BLE001 - fail loudly
        typer.echo(f"\033[31mRefusing to start: {exc}\033[0m")
        raise typer.Exit(code=1)
    typer.echo(f"local-reduce router on http://{host}:{port} (policy: {policy_path})")
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command()
def report(
    db: str = typer.Option(None, help="Decision-log DB path."),
) -> None:
    """Print routing stats and the savings headline from the decision log."""
    db_path = Path(db) if db else default_db_path()
    if not db_path.exists():
        typer.echo(f"No decision log at {db_path}. Serve some traffic first.")
        raise typer.Exit(code=1)
    with DecisionLog(db_path) as log:
        stats = compute_stats(log.all_decisions())
    typer.echo(render_report(stats))


@app.command()
def replay(
    file: str = typer.Argument(..., help="JSONL file of prompts."),
    policy: str = typer.Option(DEFAULT_POLICY, help="Policy to load tiers from."),
    workflow: str = typer.Option(
        None, "--workflow", help="Three-way workflow comparison for this workflow."
    ),
    seed: int = typer.Option(0, help="RNG seed for blind-judge randomization."),
) -> None:
    """Replay prompts local-vs-cloud (or three-way for a workflow) and judge."""
    from .eval.replay import (
        load_prompts,
        render_replay,
        render_workflow_replay,
        replay as run_replay,
        replay_workflow,
    )
    from .router.app import build_engine, load_policy

    policy_obj = load_policy(_policy_path(policy))
    engine = build_engine(policy_obj, log=None)
    prompts = load_prompts(Path(file))

    if workflow:
        if workflow not in policy_obj.workflows:
            typer.echo(f"Workflow '{workflow}' not defined in policy.")
            raise typer.Exit(code=1)
        outcome = asyncio.run(
            replay_workflow(policy_obj, engine, workflow, prompts, seed=seed)
        )
        typer.echo(render_workflow_replay(outcome))
    else:
        outcome = asyncio.run(run_replay(engine, prompts, seed=seed))
        typer.echo(render_replay(outcome))


if __name__ == "__main__":
    app()
