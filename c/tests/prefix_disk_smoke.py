"""Measure fixed Qwen workloads or verify restart reuse with a local checkpoint."""
import argparse
import itertools
import json
import os
import pathlib
import socket
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

COLI = pathlib.Path(__file__).resolve().parents[1] / "coli"
CPU = pathlib.Path("/sys/devices/system/cpu")


def thermal_sample():
    def readings(paths, divisor=1):
        values = []
        for path in paths:
            try:
                values.append(int(path.read_text()) / divisor)
            except (OSError, ValueError):
                continue
        return values

    packages = []
    for label in pathlib.Path("/sys/class/hwmon").glob("hwmon*/temp*_label"):
        try:
            if label.read_text().startswith("Package id"):
                packages.append(label.with_name(label.name.replace("_label", "_input")))
        except OSError:
            continue
    temperatures = readings(packages, 1000)
    frequencies = readings(CPU.glob("cpu[0-9]*/cpufreq/scaling_cur_freq"), 1000)
    throttles = readings([CPU / "cpu0/thermal_throttle/package_throttle_count"])
    return {"cpu_package_c": max(temperatures, default=None),
            "cpu_mean_mhz": statistics.mean(frequencies) if frequencies else None,
            "cpu_package_throttle_count": throttles[0] if throttles else None}


def idle_gateway(url):
    if not url:
        return
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=2) as response:
            scheduler = json.load(response)["scheduler"]
    except urllib.error.URLError as error:
        if isinstance(error.reason, ConnectionRefusedError):
            return
        raise
    if scheduler["active"] or scheduler["queued"]:
        raise RuntimeError("The existing gateway has active or queued work. Wait for an idle window.")


def run_once(args, cache, enabled, *, gpu=None, threads=None, affinity=None, context=None, ram=False):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    def request(path, data=None, timeout=None, with_id=False):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(base + path, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=args.timeout if timeout is None else timeout) as response:
            payload = json.load(response)
            return (payload, response.headers["x-request-id"]) if with_id else payload

    command = [str(COLI), "serve", "--model", args.model, "--host", "127.0.0.1", "--port", str(port),
               "--ctx", str(context or 8192), "--gpu", gpu or args.gpu, "--auto-tier",
               "--no-tune-profile", "--prefix-cache-root", cache,
               "--prefix-cache-mb", "1024", "--prefix-disk-cache" if enabled else "--no-prefix-disk-cache"]
    environment = os.environ.copy()
    if threads is not None:
        environment.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
        environment.pop("COLI_OMP_TEAM_AUTO", None)
    if affinity:
        environment.update(OMP_PROC_BIND="close" if affinity == "cores" else "false",
                           OMP_PLACES="cores")
    if ram or enabled:
        environment["COLI_PREFIX_STORE"] = "1"
    elif args.matrix:
        environment["COLI_PREFIX_STORE"] = "0"
    with tempfile.TemporaryDirectory(prefix="coli-benchmark-setup-") as setup_home, tempfile.TemporaryFile() as log:
        environment["COLI_SETUP_HOME"] = setup_home
        return run_engine(args, command, environment, log, request, ram)


def run_engine(args, command, environment, log, request, ram):
    with subprocess.Popen(command, env=environment, stdout=log, stderr=log) as process:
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
            endpoint = "/v1/completions" if args.prompt is not None else "/v1/chat/completions"
            payload = {"model": model, "temperature": 0, "max_tokens": args.tokens}
            if args.prompt is None:
                payload.update(messages=messages, enable_thinking=False)
            else:
                payload["prompt"] = args.prompt
            if ram:
                request(endpoint, payload)
                displacement = {"prompt": "Unrelated request. Answer YES."} if args.prompt is not None else {
                    "messages": [{"role": "user", "content": "Unrelated request. Answer YES."}]}
                request(endpoint, {"model": model, "temperature": 0, "max_tokens": 1, **displacement})
            samples = [thermal_sample()]
            initial_temperature = samples[0]["cpu_package_c"]
            if args.max_start_temp is not None and (
                initial_temperature is None or initial_temperature > args.max_start_temp
            ):
                raise RuntimeError(f"CPU package is {initial_temperature} °C at request start. "
                                   f"This comparison requires at most {args.max_start_temp} °C.")
            stop_sampling = threading.Event()

            def sample_until_done():
                while not stop_sampling.wait(1):
                    samples.append(thermal_sample())

            sampler = threading.Thread(target=sample_until_done)
            sampler.start()
            start = time.monotonic()
            try:
                reply, request_id = request(endpoint, payload, with_id=True)
                seconds = time.monotonic() - start
            finally:
                stop_sampling.set()
                sampler.join()
            samples.append(thermal_sample())
            result = request_metrics(request, request_id)
            choice = reply["choices"][0]
            fresh = result.get("fresh_prompt_tokens")
            prefill = result.get("prefill_ms")
            temperatures = [row["cpu_package_c"] for row in samples if row["cpu_package_c"] is not None]
            frequencies = [row["cpu_mean_mhz"] for row in samples if row["cpu_mean_mhz"] is not None]
            throttle_start = samples[0]["cpu_package_throttle_count"]
            throttle_end = samples[-1]["cpu_package_throttle_count"]
            return {"reply": choice.get("text") if args.prompt is not None else choice["message"]["content"],
                    "seconds": round(seconds, 3), "thermal_samples": samples,
                    "peak_cpu_package_c": max(temperatures, default=None),
                    "median_cpu_mhz": statistics.median(frequencies) if frequencies else None,
                    "cpu_package_throttle_delta": throttle_end - throttle_start
                    if throttle_start is not None and throttle_end is not None else None,
                    "prefill_tok_s": 1000 * fresh / prefill if fresh is not None and prefill else None,
                    **{key: result.get(key) for key in ("prompt_tokens", "cache_source", "reused_prompt_tokens",
                                                       "fresh_prompt_tokens", "cache_restore_ms", "prefill_ms",
                                                       "tokens_per_second", "first_output_s", "completion_tokens")}}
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


def request_metrics(request, request_id):
    if not request_id:
        raise RuntimeError("The benchmark response has no gateway request ID.")
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        rows = request("/health", timeout=2)["recent_requests"]
        result = next((row for row in rows if row["id"] == request_id), None)
        if result is not None:
            return result
        time.sleep(0.02)
    raise RuntimeError("The gateway did not publish metrics for the benchmark request.")


def matrix(args):
    expected_output = None
    # Run one axis at a time where possible. Reverse every other pass to reduce order bias.
    configurations = list(itertools.product(args.backends, args.threads, args.affinities, args.contexts, args.caches))
    results = {config: [] for config in configurations}
    for repeat in range(args.repeats):
        for config in configurations if repeat % 2 == 0 else reversed(configurations):
            idle_gateway(args.existing_gateway)
            gpu, threads, affinity, context, mode = config
            options = dict(gpu=gpu, threads=threads, affinity=affinity, context=context)
            with tempfile.TemporaryDirectory(prefix="coli-benchmark-cache-") as cache:
                if mode == "disk":
                    run_once(args, cache, True, **options)
                result = run_once(args, cache, mode == "disk", ram=mode == "ram", **options)
            if result["cache_source"] != mode:
                raise RuntimeError(f"Expected {mode} cache source, got {result['cache_source']}. "
                                   "For cached runs, include a model message boundary after at least one cache block.")
            if not result["reply"]:
                raise RuntimeError("The benchmark returned no output to compare.")
            if expected_output is None:
                expected_output = result["reply"]
            elif result["reply"] != expected_output:
                raise RuntimeError(f"Generated output changed for configuration {config}.")
            results[config].append(result)
            print(json.dumps({"configuration": config, "repeat": repeat + 1, **result}), flush=True)
    for config, samples in results.items():
        summary = {}
        for metric in ("seconds", "prefill_tok_s", "tokens_per_second", "first_output_s",
                       "cache_restore_ms", "peak_cpu_package_c", "median_cpu_mhz",
                       "cpu_package_throttle_delta"):
            values = [sample[metric] for sample in samples if sample.get(metric) is not None]
            if values:
                summary[metric] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
        print(json.dumps({"configuration": config, "summary": summary}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--gpu", choices=("auto", "none"), default="auto")
    parser.add_argument("--corrupt", action="store_true", help="also verify fallback from corrupted checkpoints")
    parser.add_argument("--matrix", action="store_true", help="run a fixed inference workload over selected axes")
    parser.add_argument("--prompt-file", type=pathlib.Path,
                        help="UTF-8 rendered prompt with model message markers for cache tests")
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--backends", choices=("auto", "none"), nargs="+", default=["none"])
    parser.add_argument("--threads", type=int, nargs="+", default=[6])
    parser.add_argument("--affinities", choices=("cores", "unbound"), nargs="+", default=["unbound"])
    parser.add_argument("--contexts", type=int, nargs="+", default=[8192])
    parser.add_argument("--caches", choices=("cold", "ram", "disk"), nargs="+", default=["cold"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-start-temp", type=float, help="reject timed requests above this CPU package temperature in °C")
    parser.add_argument("--existing-gateway", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if min(args.tokens, args.timeout, args.repeats, *args.threads, *args.contexts) <= 0:
        parser.error("generation, timeout, repeat, thread and context values must be positive")
    args.prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else None
    if args.matrix:
        if not args.prompt:
            parser.error("--matrix needs a nonempty --prompt-file")
        matrix(args)
        return
    idle_gateway(args.existing_gateway)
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
