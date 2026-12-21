"""Targeted, previewable edits to a local OpenCode project JSONC file."""
import difflib
import hashlib
import json
import os
import re
import tempfile
import threading
from pathlib import Path

_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*[\s\S]*?\*/|[{}\[\]:,]|[^\s{}\[\]:,/"\']+|\S')
_MODEL = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_LOCK = threading.Lock()
_UNDO = {}
_MAX_BYTES = 262144


def _tokens(source):
    return [match for match in _TOKEN.finditer(source) if not match[0].startswith(("//", "/*"))]


def _parse(source):
    tokens = _tokens(source)
    clean = " ".join(token[0] for index, token in enumerate(tokens)
                    if not (token[0] == "," and index + 1 < len(tokens) and tokens[index + 1][0] in ("}", "]")))
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Project configuration contains duplicate keys.")
            result[key] = value
        return result
    return json.loads(clean, object_pairs_hook=unique_pairs), tokens


def _value_end(tokens, index):
    if tokens[index][0] not in ("{", "["):
        return index + 1
    depth = 1
    while depth:
        index += 1
        depth += int(tokens[index][0] in ("{", "[")) - int(tokens[index][0] in ("}", "]"))
    return index + 1


def _edit(source, path, value):
    root, tokens = _parse(source)
    if not isinstance(root, dict):
        raise ValueError("Project configuration must be an object.")
    start = 0
    for depth, key in enumerate(path):
        cursor = start + 1
        while tokens[cursor][0] != "}":
            end = _value_end(tokens, cursor + 2)
            if json.loads(tokens[cursor][0]) == key:
                if depth == len(path) - 1:
                    left, right = tokens[cursor + 2].start(), tokens[end - 1].end()
                    return source[:left] + json.dumps(value) + source[right:]
                if tokens[cursor + 2][0] != "{":
                    raise ValueError("Cannot merge into non-object setting " + ".".join(path[:depth + 1]))
                start = cursor + 2
                break
            cursor = end + (tokens[end][0] == ",")
        else:
            for field in reversed(path[depth + 1:]):
                value = {field: value}
            item = json.dumps(key) + ": " + json.dumps(value)
            # Insert first so existing comments, trailing commas and formatting stay intact.
            at = tokens[start].end()
            comma = "," if tokens[start + 1][0] != "}" else ""
            return source[:at] + "\n" + "  " * (depth + 1) + item + comma + "\n" + source[at:]
    return source


def _path(folder):
    if not isinstance(folder, str) or not Path(folder).is_absolute():
        raise ValueError("Select an absolute project folder.")
    project = Path(folder).resolve(strict=True)
    if not project.is_dir() or project == Path(project.anchor):
        raise ValueError("Select a project folder.")
    paths = [project / "opencode.jsonc", project / "opencode.json"]
    if any(path.is_symlink() for path in paths):
        raise ValueError("Project configuration symlinks are not edited.")
    if all(path.exists() for path in paths):
        raise ValueError("Both OpenCode configuration files exist. Select a project with one config file.")
    return next((path for path in paths if path.exists()), paths[0])


def _read(path):
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise ValueError("Project configuration is not a small regular file.")
    return path.read_bytes()


def _fingerprint(raw):
    return hashlib.sha256(b"missing" if raw is None else b"file\0" + raw).hexdigest()


def _write(path, raw):
    if raw is None:
        path.unlink()
        return
    descriptor, temporary = tempfile.mkstemp(prefix=".colibri-opencode-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
        if path.exists():
            os.chmod(temporary, path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def project_config(action, data):
    with _LOCK:
        path = _path(data.get("folder"))
        original = _read(path)
        fingerprint = _fingerprint(original)
        if action == "restore":
            backup = _UNDO.get(path)
            if not backup or backup[0] != fingerprint:
                raise ValueError("No safe restore is available for this file.")
            _write(path, backup[1])
            del _UNDO[path]
            return {"path": str(path), "restored": True}
        model = data.get("model")
        if not isinstance(model, str) or not _MODEL.fullmatch(model):
            raise ValueError("Enter a valid Colibri model ID.")
        before = original.decode("utf-8") if original is not None else "{}\n"
        after = before
        for keys, value in (
            (("model",), "colibri/" + model),
            (("mcp", "solidcraft", "enabled"), not bool(data.get("lean"))),
            (("compaction", "auto"), bool(data.get("compaction"))),
        ):
            after = _edit(after, keys, value)
        _parse(after)
        revision = _fingerprint(after.encode())
        if action == "preview":
            diff = "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), n=0))
            return {"path": str(path), "revision": revision, "base": fingerprint, "diff": diff}
        if (action != "apply" or data.get("path") != str(path)
                or data.get("base") != fingerprint or data.get("revision") != revision):
            raise ValueError("Project file or selected settings changed. Preview again before applying.")
        if before != after:
            _write(path, after.encode())
            _UNDO[path] = (revision, original)
            if len(_UNDO) > 16:
                del _UNDO[next(iter(_UNDO))]
        return {"path": str(path), "applied": before != after}
