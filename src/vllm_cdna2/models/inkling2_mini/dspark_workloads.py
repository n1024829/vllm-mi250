"""Render the same native chat requests for CPU replay and device diagnostics."""

import asyncio
import re

from vllm_cdna2.io import canonical, digest, read, sha
from vllm_cdna2.runtime import source_dir


def request(row):
    messages = []
    if "history" in row:
        for role, text in zip(("user", "assistant"), row["history"], strict=True):
            messages.append(dict(role=role, content=text))
    messages.append(dict(role="user", content=row["prompt"]))
    body = dict(
        model="mini",
        messages=messages,
        reasoning_effort=row.get("effort", "none"),
        temperature=0,
        max_tokens=row["max_tokens"],
    )
    if tool := row.get("tool"):
        function = dict(name=tool, parameters=dict(type="object", properties={}))
        body.update(
            tools=[dict(type="function", function=function)], tool_choice="auto", parallel_tool_calls=False
        )
    return body


def render(manifest, upstream, checkpoint, *, held_out=False):
    from vllm_cdna2.models.inkling2_mini.mini_pinned import Frontend

    frontend = Frontend(upstream, checkpoint)
    result = {}
    for row in read(manifest):
        name = row["name"]
        if not re.fullmatch("[a-z][a-z0-9_-]*", name) or name in result:
            raise ValueError("Invalid or duplicate case")
        if row.get("held_out") and not held_out:
            continue
        body = request(row)
        ids, _, _, sampling, _ = asyncio.run(frontend.render(body))
        result[name] = dict(
            input_ids=ids,
            category=row["category"],
            manifest_sha256=sha(manifest),
            request_sha256=digest(body),
            max_tokens=body["max_tokens"],
            eos=sampling["eos_token_id"],
            held_out=row.get("held_out", False),
            tool=row.get("tool"),
        )
        if held_out and (tool := row.get("tool")):
            # Compare wrapper IDs only. Never execute generated calls.
            encode = frontend.tokenizer.encode
            result[name].update(
                tool_ids=encode(tool, add_special_tokens=False),
                payload_ids=encode('{"name":' + canonical(tool) + ',"args":{}}', add_special_tokens=False),
            )
    return result


def inputs(tokenizer, controls, checkpoint, manifest, upstream, case):
    if manifest:
        cases = render(manifest, upstream or source_dir(checkpoint.parent), checkpoint)
    else:
        cases = {
            key: dict(input_ids=tokenizer.encode(text, add_special_tokens=False).ids)
            for key, text in controls.items()
        }
    return {case: cases[case]} if case else cases


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from vllm_cdna2.catalog import checkpoint_check
    from vllm_cdna2.io import save

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "upstream", "checkpoint", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.output.exists() or checkpoint_check(args.checkpoint, hash_weights=True):
        parser.error("Need a fresh output and locked Mini")
    save(args.output, render(args.manifest, args.upstream, args.checkpoint, held_out=True))
