"""Explicit live restart check using a locally installed Qwen checkpoint."""
import argparse
import json
import pathlib
import socket
import subprocess
import tempfile
import time
import urllib.request

COLI = pathlib.Path(__file__).resolve().parents[1] / "coli"


def run_once(args, cache, enabled):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    def request(path, data=None, timeout=120):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(base + path, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    command = [str(COLI), "serve", "--model", args.model, "--host", "127.0.0.1", "--port", str(port),
               "--ctx", "8192", "--gpu", args.gpu, "--auto-tier", "--prefix-cache-root", cache,
               "--prefix-cache-mb", "1024", "--prefix-disk-cache" if enabled else "--no-prefix-disk-cache"]
    with tempfile.TemporaryFile() as log, subprocess.Popen(command, stdout=log, stderr=log) as process:
        try:
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Colibri exited before readiness.")
                try:
                    if request("/health", timeout=1)["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError("Colibri did not become ready.")
            model = request("/v1/models")["data"][0]["id"]
            messages = [
                {"role": "system", "content": "A small program reads a text file and prints the words in alphabetical order. " * 24},
                {"role": "user", "content": "Reply with exactly OK."},
            ]
            start = time.monotonic()
            reply = request("/v1/chat/completions", {"model": model, "messages": messages, "temperature": 0,
                                                     "enable_thinking": False, "max_tokens": 4})
            result = request("/health")["recent_requests"][-1]
            return {"reply": reply["choices"][0]["message"]["content"],
                    "seconds": round(time.monotonic() - start, 3),
                    **{key: result.get(key) for key in ("prompt_tokens", "cache_source", "reused_prompt_tokens",
                                                       "fresh_prompt_tokens", "cache_restore_ms", "prefill_ms")}}
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace")[-5000:], flush=True)
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    process.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--gpu", choices=("auto", "none"), default="auto")
    parser.add_argument("--corrupt", action="store_true", help="also verify fallback from corrupted checkpoints")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="colibri-prefix-smoke-") as cache:
        cold = run_once(args, cache, True)
        print(json.dumps({"run": "cold", **cold}), flush=True)
        checkpoints = list(pathlib.Path(cache).glob("*/*.kv"))
        assert checkpoints, "Cold run did not create a disk checkpoint."
        warm = run_once(args, cache, True)
        print(json.dumps({"run": "restart", **warm}), flush=True)
        assert warm["cache_source"] == "disk" and warm["reused_prompt_tokens"] > 0, warm
        assert cold["reply"] == warm["reply"] and cold["reply"], (cold, warm)
        if args.corrupt:
            for checkpoint in checkpoints:
                with checkpoint.open("r+b") as file:
                    file.seek(-1, 2)
                    byte = file.read(1)
                    file.seek(-1, 2)
                    file.write(bytes([byte[0] ^ 1]))
            recovered = run_once(args, cache, True)
            print(json.dumps({"run": "corrupt", **recovered}), flush=True)
            assert recovered["cache_source"] == "cold" and recovered["reply"] == cold["reply"], recovered


if __name__ == "__main__":
    main()
