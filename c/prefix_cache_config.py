"""Build a private namespace for persisted Qwen inference state."""
import hashlib
import json
import os
import stat
import re
from pathlib import Path


def cache_settings(value):
    if not isinstance(value, dict):
        raise ValueError("Invalid context cache settings.")
    enabled = value.get("enabled", False)
    restore, save = value.get("restore", True), value.get("save", True)
    disk_mb = value.get("disk_mb", 10240)
    ram_mb = value.get("ram_mb")
    root = value.get("root", "")
    if (any(type(flag) is not bool for flag in (enabled, restore, save))
            or type(disk_mb) is not int or not 1 <= disk_mb <= 1048576
            or (ram_mb is not None and (type(ram_mb) is not int or not 1 <= ram_mb <= 1048576))
            or not isinstance(root, str) or (root and not Path(root).expanduser().is_absolute())):
        raise ValueError("Use an absolute cache directory and limits from 1 to 1,048,576 MiB.")
    return {"enabled": enabled, "restore": restore, "save": save, "disk_mb": disk_mb, "ram_mb": ram_mb, "root": root}


def _private_directory(folder):
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError(f"Cache directory must be private, owned and not a symlink: {folder}")


def cache_entries(root, namespace=None, entry=None, clear=False):
    import fcntl

    root = Path(root).expanduser()
    if not root.exists():
        return []
    _private_directory(root)
    if namespace is not None and (not isinstance(namespace, str) or not re.fullmatch(r"[0-9a-f]{64}", namespace)):
        raise ValueError("Invalid cache namespace.")
    if entry is not None and (not isinstance(entry, str) or not re.fullmatch(r"[0-9]+-[0-9a-f]{16}\.kv", entry)):
        raise ValueError("Invalid cache entry.")
    rows = []
    for folder in root.iterdir():
        if not re.fullmatch(r"[0-9a-f]{64}", folder.name) or (namespace and folder.name != namespace):
            continue
        _private_directory(folder)
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if clear:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                manifest_fd = os.open("model.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=descriptor)
                with os.fdopen(manifest_fd) as manifest:
                    label = json.loads(manifest.read(4096)).get("model") or folder.name
            except (OSError, ValueError, AttributeError):
                label = folder.name
            for name in os.listdir(descriptor):
                if not re.fullmatch(r"[0-9]+-[0-9a-f]{16}\.kv", name) or (entry and entry != name):
                    continue
                info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                    continue
                if clear:
                    os.unlink(name, dir_fd=descriptor)
                rows.append({"namespace": folder.name, "id": name, "model": label,
                             "bytes": info.st_size, "last_access": info.st_mtime})
        finally:
            os.close(descriptor)
    return rows


def disk_namespace(root, model, engine, env, context):
    """Conservatively invalidate on local model or engine file identity changes.

    Large weights use local file identity (including nanosecond ctime) so a
    restart does not have to read the model just to find its cache.
    """
    if any(env.get(name) not in (None, "", "0") for name in (
        "COLI_MODEL_DIRS", "COLI_MODEL_MIRROR", "QWEN_DENSE_CACHE", "QWEN36_EXPERTS_QC", "QWEN_EXPERT_FILE",
        "CLUSTER_WORKERS",
    )):
        raise ValueError("Persistent context is unavailable with external model sources or workers.")
    model = Path(model).resolve(strict=True)
    engine = Path(engine).resolve(strict=True)
    if not model.is_dir():
        raise ValueError("Persistent context requires a model directory.")

    def identity(file):
        info = file.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Nonregular model files cannot be fingerprinted.")
        return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]

    files = []
    for folder, directories, names in os.walk(model):
        base = Path(folder)
        directories[:] = [name for name in directories if not name.startswith(".")]
        if any((base / name).is_symlink() for name in directories):
            raise ValueError("Persistent context does not follow model directory symlinks.")
        for name in sorted(names):
            file = base / name
            if file.suffix not in (".json", ".gguf", ".safetensors", ".jinja", ".qc", ".qe", ".bin"):
                continue
            files.append((str(file.relative_to(model)), identity(file),
                          hashlib.sha256(file.read_bytes()).hexdigest() if file.suffix in (".json", ".jinja") else None))
    if not any(Path(entry[0]).suffix in (".gguf", ".safetensors") for entry in files):
        raise ValueError("No model weights found for the persistent context namespace.")
    settings = {key: value for key, value in env.items()
                if key.startswith(("COLI_", "COLIBRI_", "Q36_", "QWEN_", "QWEN36_", "CUDA_", "VK_", "MOE_"))
                and key not in ("COLI_SERVE_PORT", "COLI_PREFIX_DISK_NAMESPACE", "COLI_PREFIX_DISK_MB",
                                "COLI_PREFIX_DISK_SAVE", "COLI_PREFIX_DISK_RESTORE")
                and not any(word in key for word in ("TOKEN", "PASSWORD", "SECRET", "API_KEY"))}
    data = ["qwen36-prefix-v1", str(model), identity(engine), sorted(files), settings, context]
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    root = Path(root).expanduser()
    for folder in (root, root / digest):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        _private_directory(folder)
    try:
        fd = os.open(root / digest / "model.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as manifest:
            json.dump({"model": model.name}, manifest)
    except FileExistsError:
        pass
    return str(root / digest)
