"""Check eager Feilian prefill and multi-token decode through the HTTP API."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request_json(base_url, path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(f"{base_url}{path}", data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise SystemExit(f"{path} returned HTTP {error.code}\n{detail}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--block-size", default=128, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    model = request_json(base_url, "/v1/models")["data"][0]["id"]
    sampling = {
        "model": model,
        "temperature": 0,
        "seed": 0,
        "min_tokens": 8,
        "max_tokens": 8,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    short = request_json(
        base_url,
        "/v1/chat/completions",
        {
            **sampling,
            "messages": [{"role": "user", "content": "请只回复 WARMUP_OK。"}],
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    block_prompt = request_json(
        base_url,
        "/tokenize",
        {
            "model": model,
            "prompt": "常规巡检记录，无新增告警。\n" * args.block_size,
            "add_special_tokens": False,
        },
    )["tokens"][: args.block_size + 3]
    if len(block_prompt) != args.block_size + 3:
        raise SystemExit("Tokenized input did not cross the configured KV block boundary")
    cross_block = request_json(base_url, "/v1/completions", {**sampling, "prompt": block_prompt})

    results = {"model": model, "block_size": args.block_size, "short": short, "cross_block": cross_block}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if cross_block["usage"]["prompt_tokens"] != len(block_prompt):
        raise SystemExit("Server token count differs from the cross-block input")
    for label, result in (("short", short), ("cross_block", cross_block)):
        usage = result["usage"]
        token_ids = result["choices"][0].get("token_ids")
        if usage["completion_tokens"] != 8 or token_ids is None or len(token_ids) != 8:
            raise SystemExit(f"{label}: expected eight generated tokens, see {args.output}")
        print(f"{label}: {usage['prompt_tokens']} prompt tokens, {len(token_ids)} generated tokens")


if __name__ == "__main__":
    main()
