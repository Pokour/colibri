"""Lifecycle controls for a standalone local UI and its own gateway."""
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


class Runtime:
    def __init__(self, backend, setup, managed, models):
        self.backend = backend
        self.setup = setup
        self.managed = managed
        self.models = models
        self.lock = models._switching
        self.child = None
        self.started = None
        self.error = None
        self.selected = None
        self.options = {}

    def _process(self):
        if self.child is not None and self.child.poll() is None:
            return self.child, self.selected, self.started
        owned = self.models.LIFE.get("owned_gateway")
        if self.managed and owned and owned[0].poll() is None:
            return owned
        return self.child, self.selected, self.started

    def status(self):
        cfg = self.setup.load_config() or {}
        process, selection, started = self._process()
        running = process is not None and process.poll() is None
        error = self.error
        if process is not None and not running and process.returncode:
            error = f"Gateway exited with code {process.returncode}. Check the runtime log."
        return {
            "managed": self.managed,
            "owned": running,
            "startup_model": (cfg.get("model") or {}).get("name"),
            "owned_model_dir": selection if running else None,
            "saved_context": cfg.get("ctx"),
            "saved_backend": cfg.get("backend"),
            "elapsed_s": round(time.monotonic() - started) if running else None,
            "error": error,
            "opencode": shutil.which("opencode"),
            "api": self.backend.geturl().rstrip("/") + "/v1",
            "launch_options": dict(self.options),
            "tuning_controls": {"cpu-threads": self.cpu_limit(), "cpu-affinity": True, "ram": True, "kv-slots": True},
            "startup_policy": "manual",
        }

    def log_tail(self):
        log = Path(self.setup.setup_home()) / "logs" / "runtime.log"
        try:
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 8192))
                return stream.read(8192).decode("utf-8", errors="replace")
        except FileNotFoundError:
            return ""

    def context_cache(self, action, data=None):
        from prefix_cache_config import cache_entries, cache_settings

        settings = cache_settings(self.setup.load_prefix_cache_settings())
        if action == "save":
            settings = cache_settings(data)
            with self.lock:
                self.setup.save_prefix_cache_settings(settings)
        root = settings["root"] or str(Path(self.setup.setup_home()) / "cache" / "models")
        if action == "clear":
            if data.get("entry") and not data.get("namespace"):
                raise ValueError("Specify the entry's model namespace.")
            removed = cache_entries(root, data.get("namespace"), data.get("entry"), clear=True)
            return {"removed": len(removed)}
        return {"settings": settings, "entries": cache_entries(root), "root": root,
                "requires_restart": True}

    @staticmethod
    def cpu_limit():
        return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

    @classmethod
    def launch_options(cls, options):
        if not isinstance(options, dict):
            raise ValueError("Invalid launch options.")
        result = {}
        for name, low, high in (("ctx", 128, 1048576), ("max-queue", 0, 1024),
                                ("queue-timeout", 1, 3600), ("ram", 1, 1048576), ("kv-slots", 1, 16),
                                ("cpu-threads", 1, cls.cpu_limit())):
            value = options.get(name)
            if value is not None:
                if type(value) is not int or not low <= value <= high:
                    raise ValueError(f"{name} must be an integer from {low} to {high}.")
                result[name] = value
        if options.get("gpu") is not None:
            if options["gpu"] not in ("auto", "none"):
                raise ValueError("GPU mode must be automatic or CPU only.")
            result["gpu"] = options["gpu"]
        affinity = options.get("cpu-affinity")
        if affinity is not None:
            if affinity not in ("cores", "unbound"):
                raise ValueError("CPU affinity must be core-bound or unbound.")
            result["cpu-affinity"] = affinity
        return result

    def stop(self):
        process, _, _ = self._process()
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=35)
        except subprocess.TimeoutExpired:
            # Both managed launch paths start their gateway in its own process group.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
        owned = self.models.LIFE.get("owned_gateway")
        if owned and owned[0] is process:
            self.models.LIFE.pop("owned_gateway")
        self.child = None

    def validate_slots(self, selection, options):
        if "kv-slots" not in options:
            return
        from family_registry import family_by_id

        family, _, _ = self.models.family_of(selection)
        limit = min(16, family_by_id(family).limits.max_kv_slots)
        if options["kv-slots"] > limit:
            raise ValueError(f"This model supports at most {limit} request slot(s).")

    def start(self, selection, options):
        cfg = self.setup.load_config() or {}
        port = self.backend.port or 80
        if not isinstance(selection, str) or not selection:
            raise ValueError("Select an installed model first.")
        selection = os.path.realpath(selection)
        if not self.models.under_roots(selection) or not os.path.isdir(selection):
            raise ValueError("Select a model from the local model catalog.")
        self.validate_slots(selection, options)
        if not self.setup.port_free(self.backend.hostname, port):
            raise ValueError("The backend port is occupied. This UI only controls its own gateway.")
        if (cfg.get("model_dir") and selection == os.path.realpath(cfg["model_dir"])
                and cfg.get("port") == port and cfg.get("host") == self.backend.hostname
                and self.setup.config_ready(cfg)):
            command = [cfg["launcher"], *cfg["args"], "--no-ui", "--no-browser"]
            env = dict(cfg.get("env") or {})
            env.update(os.environ)
        else:
            command = [self.setup.COLI_SCRIPT, "serve", "--model", selection,
                       "--host", self.backend.hostname, "--port", str(port), "--gpu", "auto", "--auto-tier"]
            env = None
        if "cpu-threads" in options or "cpu-affinity" in options:
            env = dict(os.environ) if env is None else env
            if "cpu-threads" in options:
                env["OMP_NUM_THREADS"] = str(options["cpu-threads"])
                env.pop("COLI_OMP_TEAM_AUTO", None)
            if "cpu-affinity" in options:
                env["OMP_PROC_BIND"] = "close" if options["cpu-affinity"] == "cores" else "false"
                env["OMP_PLACES"] = "cores"
        for name, value in options.items():
            if name in ("cpu-threads", "cpu-affinity"):
                continue
            flag = "--" + name
            while flag in command:
                index = command.index(flag)
                del command[index:index + 2]
            command.extend((flag, str(value)))
        log = Path(self.setup.setup_home()) / "logs" / "runtime.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as output:
            self.child = subprocess.Popen(
                [sys.executable, *command],
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, env=env,
                start_new_session=os.name == "posix",
            )
        self.started = time.monotonic()
        self.selected = selection
        self.options = options

    def action(self, name, selection=None, options=None):
        if not self.managed:
            return 403, {"error": "Lifecycle controls require a standalone local UI."}
        if name not in ("start", "stop", "restart"):
            return 404, {"error": "Unknown runtime action."}
        if not self.lock.acquire(blocking=False):
            return 409, {"error": "A lifecycle action or model switch is already running."}
        try:
            options = self.launch_options(self.options if options is None else options)
            process, selected, _ = self._process()
            if name == "start" and process is not None and process.poll() is None:
                return 200, self.status()
            if name == "restart" and selected:
                self.validate_slots(selected, options)
            if name in ("stop", "restart"):
                self.stop()
            if name in ("start", "restart"):
                self.start(selected if name == "restart" else selection, options)
            self.error = None
            return 200, self.status()
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            self.error = str(exc)
            return 409, {"error": self.error}
        finally:
            self.lock.release()
