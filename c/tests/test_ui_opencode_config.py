import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ui"))

from opencode_config import project_config


class OpenCodeConfigTest(unittest.TestCase):
    def test_inspect_and_update_one_agent(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "opencode.jsonc"
            file.write_text('{"agents":{"local-edit":{"mode":"primary","system":"old","description":"keep"}}}')
            data = {"folder": folder, "model": "model", "agent": "local-edit", "system": "new",
                    "permissions": [{"action": "edit", "resource": "*", "effect": "allow"}]}
            self.assertEqual(project_config("inspect", data)["agents"]["local-edit"]["system"], "old")
            preview = project_config("preview", data)
            self.assertTrue(project_config("apply", {**data, **preview})["applied"])
            result = project_config("inspect", data)["agents"]["local-edit"]
            self.assertEqual(result["system"], "new")
            self.assertEqual(result["permissions"], data["permissions"])
            self.assertIn('"description":"keep"', file.read_text())

    def test_preview_apply_and_restore_preserve_existing_jsonc(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "opencode.jsonc"
            original = b'{\n  // keep this comment\n  "model": "colibri/old",\n  "mcp": {"solidcraft": {"enabled": true, "timeout": 9,},},\n}\n'
            file.write_bytes(original)
            data = {"folder": folder, "model": "new", "lean": True, "compaction": True}
            preview = project_config("preview", data)
            self.assertEqual(file.read_bytes(), original)
            self.assertIn("+  \"model\": \"colibri/new\",", preview["diff"])
            self.assertTrue(project_config("apply", {**data, **preview})["applied"])
            result = file.read_text()
            self.assertIn("// keep this comment", result)
            self.assertIn('"enabled": false, "timeout": 9,', result)
            self.assertTrue(project_config("restore", data)["restored"])
            self.assertEqual(file.read_bytes(), original)

    def test_preview_rejects_external_change_and_restore_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "opencode.jsonc"
            data = {"folder": folder, "model": "new", "lean": True}
            preview = project_config("preview", data)
            file.write_text('{"model":"external"}')
            with self.assertRaisesRegex(ValueError, "Preview again"):
                project_config("apply", {**data, **preview})
            preview = project_config("preview", data)
            project_config("apply", {**data, **preview})
            file.write_text('{"model":"other"}')
            with self.assertRaisesRegex(ValueError, "No safe restore"):
                project_config("restore", data)
            self.assertEqual(file.read_text(), '{"model":"other"}')
