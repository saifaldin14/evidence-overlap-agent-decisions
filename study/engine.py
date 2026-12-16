"""Bounded local inference only. Preparation must be explicitly requested."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request
from urllib.error import URLError
from frontier import DESIGN

HERE = Path(__file__).resolve().parent
STORE = HERE.parent / ".local-models"
PRIVATE = HERE / ".engine"
PINS = {
    "qwen3:1.7b": (
        "8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7",
        "3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6",
        1359279776,
    ),
    "granite3.3:2b": (
        "07bd1f170855240f9e162bf54ea494a8bc1c73d8cbd1365d7fccbeb7d2504947",
        "ac71e9e32c0bea919b409c5918f69ca74339854b0319c5065e4e9fb6d95c4852",
        1545303328,
    ),
}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@contextmanager
def engine():
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        host = "127.0.0.1:" + str(s.getsockname()[1])
    options = {
        "OLLAMA_HOST": host,
        "OLLAMA_MODELS": str(STORE),
        "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_CONTEXT_LENGTH": "2048",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_KEEP_ALIVE": "90s",
        "HOME": str(PRIVATE),
        "PATH": os.environ["PATH"],
    }

    def api(endpoint, payload=None):
        req = urllib.request.Request(
            "http://" + host + "/api/" + endpoint,
            None if payload is None else json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with OPENER.open(req, timeout=280 if endpoint == "pull" else 90) as resp:
            data = json.load(resp)
            if data.get("error"):
                raise RuntimeError(data["error"])
            return data

    with (PRIVATE / "ollama.log").open("ab") as log:
        proc = subprocess.Popen(["ollama", "serve"], env=options, cwd=HERE, stdout=log, stderr=log)
        try:
            for _ in range(80):
                if proc.poll() is not None:
                    raise RuntimeError(f"Local server stopped: {proc.returncode}")
                try:
                    version = api("version")
                    break
                except URLError:
                    time.sleep(0.25)
            else:
                raise TimeoutError("Ollama did not respond")
            print(version, flush=True)
            yield api
        finally:
            proc.terminate()
            proc.wait(timeout=20)


def ensure(api, model, download=False):
    manifest, blob, length = PINS[model]
    found = {m["name"]: m["digest"] for m in api("tags")["models"]}
    if model not in found:
        if not download:
            raise ValueError("Model unavailable locally; prepare weights with engine.py --download")
        print("pull", model, flush=True)
        api("pull", {"model": model, "stream": False})
    actual = {m["name"]: m["digest"] for m in api("tags")["models"]}
    path = STORE / "blobs" / ("sha256-" + blob)
    if actual.get(model) != manifest or path.stat().st_size != length:
        raise ValueError("Pinned model data not found")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != blob:
            raise ValueError("Model blob integrity mismatch")
    if "Apache License" not in api("show", {"model": model})["license"]:
        raise ValueError("License metadata mismatch")
    print("verified", model, path.stat().st_size, flush=True)


def ask(api, model, text, options):
    schema = {
        "type": "object",
        "properties": {"action": {"type": "string", "enum": options}},
        "required": ["action"],
        "additionalProperties": False,
    }
    req = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": text
                + " Allowed actions: "
                + ", ".join(options)
                + '. Reply with JSON {"action":"..."} only.',
            }
        ],
        "stream": False,
        "format": schema,
        "options": DESIGN["decoding"],
    }
    if model.startswith("qwen3"):
        req["think"] = False
    data = api("chat", req)
    if data.get("model") != model or not data["done"]:
        raise ValueError("Local model not verified")
    choice = json.loads(data["message"]["content"])["action"]
    if choice not in options:
        raise ValueError(choice)
    return choice, data["eval_count"], data["total_duration"]


if __name__ == "__main__":
    import sys

    with engine() as api:
        for m in PINS:
            ensure(api, m, sys.argv[1:] == ["--download"])
