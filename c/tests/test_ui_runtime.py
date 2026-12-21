import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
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
