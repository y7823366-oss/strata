"""
strata-agent.py — Standalone CLI runner for Strata Night-Builder.

Attaches to an already-running local llama-server (e.g. http://127.0.0.1:8080)
or automatically boots Strata EngineController headlessly, runs the autonomous
anti-stuck task loop overnight, writes MORNING_REPORT.md, and shuts down cleanly.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import strata_agent as agent_mod
import strata_core as core


def main():
    parser = argparse.ArgumentParser(description="Strata Night-Builder — Autonomous Overnight Coding Agent")
    parser.add_argument("-w", "--workspace", default="./projects/night-app", help="Target project workspace directory")
    parser.add_argument("-g", "--goal", default="", help="Goal / specification for what to build or fix")
    parser.add_argument("--goal-file", help="Path to a text/markdown file containing the project goal")
    parser.add_argument("--test-cmd", default="", help="Verification command (e.g. 'python -m unittest')")
    parser.add_argument("--max-tasks", type=int, default=8, help="Max atomic subtasks (default: 8)")
    parser.add_argument("--max-steps", type=int, default=12, help="Max tool steps per task attempt (default: 12)")
    parser.add_argument("--resume", action="store_true", help="Resume a saved run in --workspace")
    parser.add_argument("--no-git", action="store_true", help="Disable automatic Git checkpoints")
    parser.add_argument("--port", type=int, default=8080, help="Local llama-server port (default: 8080)")
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "config.json"), help="Path to config.json")
    args = parser.parse_args()

    goal = args.goal
    if args.goal_file and os.path.isfile(args.goal_file):
        with open(args.goal_file, "r", encoding="utf-8", errors="replace") as f:
            goal = f.read().strip()

    if not args.resume and not goal.strip():
        print("Enter your overnight project goal (Ctrl+Z / Ctrl+D on a new line when done):")
        goal = sys.stdin.read().strip()
        if not goal:
            print("[ERROR] No goal provided.")
            raise SystemExit(1)

    core.enable_high_res_timer()
    eng = core.EngineController(
        models_dir=os.path.join(PROJECT_ROOT, "models"),
        config_path=args.config,
        port=args.port,
    )
    spawned_engine = False
    _handler_ref = None

    # Attach to existing engine if already healthy on --port, otherwise start headlessly
    health = core.fetch_json(f"{eng.engine_base_url}/health", eng.api_key, timeout=1.5)
    if health and health.get("status") == "ok":
        print(f"[STRATA-AGENT] Attached to running engine at {eng.engine_base_url} (model: {eng.active_alias})")
    else:
        print(f"[STRATA-AGENT] Starting local engine ({eng.model_info['name'] if eng.model_info else 'none'})...")
        _handler_ref = core.register_exit_cleanup(eng)
        eng.start(save=False)
        spawned_engine = True
        if not eng.wait_healthy(timeout_s=90.0):
            print("[ERROR] Local llama-server failed to become healthy.")
            eng.shutdown_all()
            raise SystemExit(1)
        print(f"[STRATA-AGENT] Engine ONLINE at {eng.engine_base_url} (model: {eng.active_alias})")

    ctrl = agent_mod.NightAgentController(engine_getter=lambda: eng)
    ok, msg = ctrl.start_run(
        workspace=args.workspace,
        goal=goal,
        test_cmd=args.test_cmd,
        max_tasks=args.max_tasks,
        max_steps_per_task=args.max_steps,
        git_checkpoint=not args.no_git,
        resume=args.resume,
    )
    if not ok:
        print(f"[ERROR] {msg}")
        if spawned_engine:
            eng.shutdown_all()
        raise SystemExit(1)

    printed = 0
    try:
        while True:
            st = ctrl.state_dict(compact=False)
            evs = st["events"]
            for line in evs[printed:]:
                print(line, flush=True)
            printed = len(evs)
            if not st["running"]:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[STRATA-AGENT] Stopping gracefully...", flush=True)
        ctrl.stop_run()
        time.sleep(1.5)
    finally:
        st = ctrl.state_dict(compact=False)
        print(
            f"\n[STRATA-AGENT] Finished: status={st['status']} | "
            f"done={st['done_count']}/{st['total_count']} | "
            f"report={st['report_path']}"
        )
        if spawned_engine:
            eng.shutdown_all()
        core.disable_high_res_timer()


if __name__ == "__main__":
    main()
