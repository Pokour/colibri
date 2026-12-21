"""Run an explicitly requested, bounded OpenCode connection probe."""
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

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
