import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ui"))

from runtime import Runtime


class RuntimeOwnershipTest(unittest.TestCase):
    def setUp(self):
        self.child = Mock()
        self.child.poll.return_value = None
        self.models = SimpleNamespace(
            _switching=threading.Lock(),
            LIFE={"owned_gateway": (self.child, "/models/selected", time.monotonic())},
        )
        setup = SimpleNamespace(load_config=lambda: {})
        self.runtime = Runtime(urlsplit("http://127.0.0.1:8000"), setup, True, self.models)

    def test_runtime_can_stop_gateway_launched_by_model_switch(self):
        self.assertTrue(self.runtime.status()["owned"])
        code, result = self.runtime.action("stop")
        self.assertEqual(code, 200)
        self.assertFalse(result["owned"])
        self.child.terminate.assert_called_once_with()
        self.child.wait.assert_called_once_with(timeout=35)
        self.assertNotIn("owned_gateway", self.models.LIFE)

    def test_runtime_does_not_race_a_model_switch(self):
        with self.models._switching:
            code, _ = self.runtime.action("stop")
        self.assertEqual(code, 409)
        self.child.terminate.assert_not_called()

    def test_tuning_validation_rejects_invalid_thread_count_and_affinity(self):
        with patch.object(Runtime, "cpu_limit", return_value=6):
            for options in ({"cpu-threads": 7}, {"cpu-threads": True}, {"cpu-affinity": "invalid"},
                            {"kv-slots": 0}, {"kv-slots": True}, {"kv-slots": 17}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    Runtime.launch_options(options)

    def test_tuning_overrides_are_applied_only_to_the_child(self):
        with tempfile.TemporaryDirectory() as folder:
            self.models.under_roots = lambda path: path == folder
            self.models.family_of = lambda _: ("qwen36", True, "text")
            self.runtime.setup.port_free = lambda *_: True
            self.runtime.setup.setup_home = lambda: folder
            self.runtime.setup.COLI_SCRIPT = "coli"
            with patch("runtime.subprocess.Popen") as launch:
                self.runtime.start(folder, {"cpu-threads": 4, "cpu-affinity": "cores", "ram": 24, "kv-slots": 2})
            command = launch.call_args.args[0]
            environment = launch.call_args.kwargs["env"]
            self.assertEqual(command[command.index("--ram") + 1], "24")
            self.assertEqual(command[command.index("--kv-slots") + 1], "2")
            self.assertNotIn("--cpu-threads", command)
            self.assertNotIn("--cpu-affinity", command)
            self.assertEqual(environment["OMP_NUM_THREADS"], "4")
            self.assertEqual(environment["OMP_PROC_BIND"], "close")
            self.assertEqual(environment["OMP_PLACES"], "cores")

    def test_restart_checks_family_limit_before_stopping_gateway(self):
        self.models.family_of = lambda _: ("qwen36", True, "text")
        descriptor = SimpleNamespace(limits=SimpleNamespace(max_kv_slots=1))
        with patch("family_registry.family_by_id", return_value=descriptor):
            status, result = self.runtime.action("restart", options={"kv-slots": 2})
        self.assertEqual(status, 409)
        self.assertIn("at most 1", result["error"])
        self.child.terminate.assert_not_called()
