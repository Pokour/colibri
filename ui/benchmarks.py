"""Run an explicitly requested, bounded OpenCode connection probe."""
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from opencode_config import project_config

_LOCK = threading.Lock()
_MODEL = re.compile(r"[A-Za-z0-9._:-]{1,128}")


def opencode_probe(data, api, key=""):
    executable = shutil.which("opencode")
    if os.name != "posix" or not executable:
        raise ValueError("A local OpenCode executable is required for this probe.")
    model, folder = data.get("model"), data.get("folder")
    if not isinstance(model, str) or not _MODEL.fullmatch(model):
        raise ValueError("Select a valid model ID.")
    if not isinstance(folder, str) or not Path(folder).is_absolute() or not Path(folder).is_dir():
        raise ValueError("Select an existing local project folder.")
    if not _LOCK.acquire(blocking=False):
        raise ValueError("An OpenCode probe is already running.")
    try:
        agent = data.get("agent")
        if agent:
            profile = project_config("inspect", data)["agents"].get(agent)
            if profile is None:
                raise ValueError("Apply the selected agent to the project before testing.")
            return _probe_edit(executable, profile, model, api, key)
        selected = "colibri-probe/" + model
        config = {
            "model": selected, "small_model": selected,
            "provider": {"colibri-probe": {"npm": "@ai-sdk/openai-compatible", "name": "Colibri probe",
                                          "options": {"baseURL": api, "apiKey": key or "local"},
                                          "models": {model: {"name": model}}}},
            "agents": {"colibri-probe": {"mode": "primary",
                       "permissions": [{"action": "*", "resource": "*", "effect": "deny"}]}},
        }
        environment = dict(os.environ, OPENCODE_CONFIG_CONTENT=json.dumps(config))
        start = time.monotonic()
        with subprocess.Popen(
            [executable, "--standalone", "run", "--agent", "colibri-probe", "--model", selected,
             "Reply with exactly COLIBRI_OK."],
            cwd=folder, env=environment, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
        ) as process:
            try:
                stdout, _ = process.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate()
                return {"ok": False, "elapsed_s": round(time.monotonic() - start, 2), "outcome": "timeout"}
        ok = process.returncode == 0 and b"COLIBRI_OK" in stdout
        return {"ok": ok, "elapsed_s": round(time.monotonic() - start, 2),
                "outcome": "reply" if ok else "unexpected_reply" if process.returncode == 0 else "client_error"}
    finally:
        _LOCK.release()


def _probe_edit(executable, profile, model, api, key):
    # Reuse the saved instructions while limiting filesystem tools to one test file.
    # Never run through the project's plugins or permissions during this test.
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="colibri-edit-probe-") as directory:
        workspace = Path(directory)
        fixture = workspace / "value.txt"
        fixture.write_text("before\n", encoding="utf-8")
        allowed = [{"action": action, "resource": str(fixture), "effect": "allow"}
                   for action in ("read", "edit")
                   if _allows_fixture(profile.get("permissions", []), action, fixture)]
        selected = "colibri-probe/" + model
        configuration = {
            "model": selected, "small_model": selected,
            "provider": {"colibri-probe": {"npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": api, "apiKey": key or "local"},
                "models": {model: {"name": model, "tool_call": True}}}},
            "mcp": {"solidcraft": {"enabled": False}},
            "agents": {"colibri-edit-probe": {"mode": "primary",
                "system": profile.get("system", ""),
                "permissions": [{"action": "*", "resource": "*", "effect": "deny"}, *allowed]}},
        }
        environment = dict(os.environ, OPENCODE_CONFIG_CONTENT=json.dumps(configuration))
        command = [executable, "--standalone", "run", "--agent", "colibri-edit-probe", "--model", selected,
                   "Use the edit tool to replace before with after in value.txt. Confirm the edit."]
        with subprocess.Popen(command, cwd=directory, env=environment, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True) as process:
            try:
                stdout, _ = process.communicate(timeout=120)
                outcome = "client_error" if process.returncode else "file_unchanged"
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, _ = process.communicate()
                outcome = "timeout"
        edited = fixture.read_text(encoding="utf-8").strip() == "after"
        ok = edited and outcome != "timeout" and process.returncode == 0
        return {"ok": ok, "edited": edited, "visible_output": bool(stdout.strip()),
                "elapsed_s": round(time.monotonic() - start, 2), "outcome": "edit_verified" if ok else outcome}


def _allows_fixture(rules, action, fixture):
    from fnmatch import fnmatchcase
    effect = "deny"
    for rule in rules:
        if (isinstance(rule, dict) and isinstance(rule.get("action"), str)
                and isinstance(rule.get("resource"), str)
                and fnmatchcase(action, rule["action"]) and fnmatchcase(str(fixture), rule["resource"])):
            effect = rule.get("effect")
    return effect == "allow"
