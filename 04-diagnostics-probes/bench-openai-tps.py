#!/usr/bin/env python3
"""Quick OpenAI-compatible streaming prefill/decode tok/s benchmark.

Works against llama-server, vLLM, SGLang, or any `/v1/chat/completions` endpoint
supporting `stream_options: {"include_usage": true}`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

DEFAULT_PROMPTS = {
    "code": (
        "Write a Python function that parses an INI file into a dict of dicts without using configparser. "
        "Handle comments, blank lines and quoted values. Include a short docstring."
    ),
    "chat": (
        "Explain in plain words why a mixture-of-experts model can run fast even when most of its weights "
        "live in system RAM instead of on the graphics card."
    ),
}


def parse_sse_lines(
    lines: Iterable[str],
    *,
    t0: float,
    now_fn=time.time,
) -> dict:
    """Parse SSE lines from a streaming /v1/chat/completions response."""
    t_first: float | None = None
    text: list[str] = []
    usage: dict | None = None

    for raw in lines:
        line = raw.strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        payload = line[5:].strip()
        if not payload:
            continue
        data = json.loads(payload)
        if data.get("usage"):
            usage = data["usage"]
        for ch in data.get("choices") or []:
            delta = ch.get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                if t_first is None:
                    t_first = now_fn()
                text.append(piece)

    t_end = now_fn()
    if t_first is None:
        raise RuntimeError("server streamed no tokens")
    if not usage or "completion_tokens" not in usage or "prompt_tokens" not in usage:
        raise RuntimeError("server sent no usage object (check stream_options support)")
    gen = int(usage["completion_tokens"])
    prompt_tok = int(usage["prompt_tokens"])
    prefill_tps = round(prompt_tok / max(t_first - t0, 1e-6), 1)
    decode_tps = round(max(gen - 1, 0) / max(t_end - t_first, 1e-6), 2)
    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": gen,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "text": "".join(text),
    }


def run_prompt(
    url: str,
    model: str,
    prompt: str,
    *,
    key: str | None = None,
    think: str | None = None,
    max_tokens: int = 512,
    timeout: float = 900.0,
) -> dict:
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if think is not None:
        body["reasoning_effort"] = think
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(endpoint, json.dumps(body).encode("utf-8"), headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        decoded = (raw.decode("utf-8", errors="replace") for raw in resp)
        return parse_sse_lines(decoded, t0=t0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Benchmark streaming OpenAI-compatible tok/s.")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL")
    ap.add_argument("--model", default="local", help="Model name field for API request")
    ap.add_argument("--label", default="run", help="Label recorded in output")
    ap.add_argument("--key", default=os.environ.get("OPENAI_API_KEY"), help="Optional bearer API key")
    ap.add_argument("--think", default=None, help="Optional reasoning_effort field (e.g. none|low|medium)")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per prompt")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSONL file to append results")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        # Warm-up (not recorded)
        run_prompt(args.url, args.model, "Say hi.", key=args.key, think=args.think, max_tokens=8)
        for name, prompt in DEFAULT_PROMPTS.items():
            res = run_prompt(args.url, args.model, prompt, key=args.key, think=args.think, max_tokens=args.max_tokens)
            print(
                f"{args.label:24s} {name:5s} prefill {res['prefill_tps']:7.1f} tok/s  "
                f"decode {res['decode_tps']:6.2f} tok/s  ({res['completion_tokens']} tok)  | {res['text'][:80]!r}"
            )
            if args.out is not None:
                record = {"label": args.label, "prompt": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **res}
                with args.out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
    except (urllib.error.URLError, urllib.error.HTTPError, RuntimeError, OSError) as exc:
        print(f"error: benchmark failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
