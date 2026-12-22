import collections
import copy
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import openai_server


class RequestAuditTest(unittest.TestCase):
    def test_compact_profile_changes_reviewed_descriptions_only(self):
        tool = {"type": "function", "function": {
            "name": "read", "description": "Read a file or directory and return its contents.",
            "parameters": {"type": "object", "required": ["path"], "additionalProperties": False,
                           "properties": {"path": {"type": "string", "description": "Path to the file to read",
                                                   "minLength": 1}, "offset": {"$ref": "#/$defs/offset"}},
                           "$defs": {"offset": {"type": "integer", "minimum": 1}}}}}
        original = copy.deepcopy(tool)
        profile = {"read": {"description": {tool["function"]["description"]: "Read a file or directory."},
                            "parameters": {"path": {"Path to the file to read": "File path"}}}}
        compact, = openai_server._qwen3_coder_compact_tools([tool], profile)
        self.assertEqual(tool, original)
        self.assertEqual(compact["function"]["description"], "Read a file or directory.")
        compact["function"]["description"] = original["function"]["description"]
        compact["function"]["parameters"]["properties"]["path"]["description"] = "Path to the file to read"
        self.assertEqual(compact, original)
        self.assertEqual(openai_server._qwen3_coder_compact_tools([tool], {"read": {
            "description": {"Different schema version": "Short"}}}), [tool])

    def test_records_counts_without_content_and_compares_within_session(self):
        server = SimpleNamespace(
            request_audit_tokenizer=SimpleNamespace(
                encode=lambda text, **_: SimpleNamespace(
                    ids=list(text), offsets=[(i, i + 1) for i in range(len(text))])),
            request_audit_previous=collections.OrderedDict(),
            activity_lock=threading.Lock(),
        )
        messages = [{"role": "user", "content": "private project content"}]
        tools = [{"type": "function", "function": {"name": "read", "description": "Read a file."}}]

        def audit(session, request_id, prompt):
            row = {"id": request_id, "model": "qwen", "client": "OpenCode"}
            handler = SimpleNamespace(server=server, _activity=row, headers={},
                                      _activity_update=lambda **fields: row.update(fields))
            openai_server.APIHandler._audit_rendered_chat(
                handler, {"metadata": {"session": session, "agent": "local-edit"}},
                messages, tools, prompt)
            return row["request_audit"]

        with patch.object(openai_server, "chat_flavor", return_value="qwen3_coder"):
            first = audit("one", "req1", "abc")
            second = audit("one", "req2", "abdef")
            other = audit("two", "req3", "abdef")
        self.assertEqual(first["rendered_tokens"], 3)
        self.assertGreater(first["standalone_message_tokens"][0]["tokens"], 0)
        self.assertEqual(first["standalone_schema_tokens"][0]["name"], "read")
        self.assertEqual(second["shared_prefix_tokens"], 2)
        self.assertEqual(second["previous_request"], "req1")
        self.assertIsNone(other["shared_prefix_tokens"])
        self.assertNotIn("private project content", json.dumps(first))
        prompt = openai_server.render_chat_qwen3_coder(messages, tools)
        with patch.object(openai_server, "chat_flavor", return_value="qwen3_coder"):
            attributed = audit("real", "req4", prompt)
            messages[0]["content"] = "private test content"
            changed = audit("real", "req5", openai_server.render_chat_qwen3_coder(messages, tools))
        self.assertEqual(sum(attributed["section_tokens"].values()), len(prompt))
        self.assertEqual(attributed["section_tokens"]["user"], len("private project content"))
        self.assertGreater(attributed["section_tokens"]["framing"], 0)
        self.assertGreater(attributed["section_tokens"]["tool_framing"], 0)
        self.assertEqual(changed["prefix_divergence"]["current_section"], ("user", 0))


if __name__ == "__main__":
    unittest.main()
