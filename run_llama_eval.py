#!/usr/bin/env python3
"""Start local CUDA llama-server.exe, run 90-task held-out eval, stop server cleanly."""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LLAMA_SERVER = r"llama-server"
EVAL_SCRIPT = r".\eval_lmstudio_baseline.py"
PYTHON = r"python"

def wait_health(port: int, timeout: int = 90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, default=1235)
    args = ap.parse_args()

    proc = subprocess.Popen(
        [
            LLAMA_SERVER,
            "-m", args.gguf,
            "-ngl", "99",
            "-c", "4096",
            "--port", str(args.port),
            "--host", "127.0.0.1",
            "--reasoning-budget", "0",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        if not wait_health(args.port):
            print("ERROR: llama-server failed to become healthy")
            sys.exit(1)
        print(f"llama-server ready on :{args.port} for {args.label}", flush=True)
        env = dict(**__import__("os").environ)
        env["PYTHONPATH"] = r".\libs"
        env["PYTHONIOENCODING"] = "utf-8"
        res = subprocess.run(
            [PYTHON, "-u", EVAL_SCRIPT, "--model", args.label, "--label", args.label, "--base-url", f"http://127.0.0.1:{args.port}/v1"],
            env=env,
        )
        sys.exit(res.returncode)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

if __name__ == "__main__":
    main()
