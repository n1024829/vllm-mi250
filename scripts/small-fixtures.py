"""Make synthetic retrieval controls. No inference, downloads or network calls."""
import argparse
import json
import random
import runpy
from pathlib import Path

from tokenizers import Tokenizer

from cdna2.compat import check_release
from cdna2.io import digest, save, sha
from cdna2.layouts import SMALL
from cdna2.models import git_blob_id, models
from cdna2.runtime import runtime


def build(out, assets, source):
    check_release(source)
    small = models()[SMALL]
    model = small["config"]["text_config"]
    files = {a["name"]: a for a in small["assets"]}
    for name in ("tokenizer.json", "tokenizer_config.json", "tiktoken/tokenizer.model", "chat_template.jinja"):
        ref = files[name]
        file = assets/name
        valid = (sha(file) == ref["sha256"] if ref["sha256"]
                 else git_blob_id(file.read_bytes()) == ref["git_blob"])
        if file.stat().st_size != ref["size"] or not valid:
            raise ValueError(f"Not the pinned Small asset: {name}")
    core = runpy.run_path(str(source/"vllm/renderers/inkling_encoding.py"))
    tok = Tokenizer.from_file(str(assets/"tokenizer.json"))

    class Adapter:
        def encode_text(self, text):
            return tok.encode(text, add_special_tokens=False).ids

        def encode_special(self, token):
            return next(tok.token_to_id(s) for s in core["SPECIAL_TOKEN_SPELLINGS"][token]
                        if tok.token_to_id(s) is not None)

    def render(body):
        messages = [{"role": "user", "content": body}]
        return core["render_inkling2_messages"](messages, Adapter(), reasoning_effort=0.2)

    # The same question has a different answer for each client. Each account
    # has its own set of distractors, with fixed lengths to control token count.
    positions = [1, 99, 35, 65, 15, 85, 45, 55]
    values = random.Random(483170).sample(range(100000000, 1000000000), 8)
    target = "417362"
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for i, pct in enumerate(positions):
        rng = random.Random(2391443+i)
        header = f"Archive {i+1}. Each line lists a parcel number and a tracking code.\n"
        footer = f"Find parcel {target}. Reply with only its nine-digit tracking code."
        example = "123456 123456789\n"
        size = len(render(header+example+footer))-len(render(header+footer))
        n = (262144-len(render(header+footer)))//size
        parcels = rng.sample(range(500000, 1000000), n)
        codes = rng.sample(range(100000000, 1000000000), n)
        if set(codes).intersection(values):
            raise ValueError("Tracking code collision")
        lines = [f"{parcel} {code}\n" for parcel,code in zip(parcels,codes,strict=True)]
        for length in (4096, 262144):
            count, rem = divmod(length-len(render(header+footer)), size)
            rows = lines[:count]
            at = round(pct*(count-1)/100)
            rows[at] = f"{target} {values[i]}\n"
            # Mark off the heading, then verify token count after full rendering.
            heading = header.rstrip()+" |"*rem+"\n"
            body = heading+"".join(rows)+footer
            ids = render(body)
            if len(ids) != length or min(ids)<0 or max(ids)>=model["unpadded_vocab_size"]:
                raise ValueError((length, len(ids), min(ids), max(ids)))
            if body.count(str(values[i])) != 1 or any(str(v) in body for v in values if v != values[i]):
                raise ValueError("Ambiguous expected answer")
            needle = Adapter().encode_text(rows[at])
            offsets = [j for j, t in enumerate(ids) if t == needle[0] and ids[j:j+len(needle)] == needle]
            if len(offsets)!=1:
                raise ValueError("Missing or duplicate target")
            filename = f"user-{i+1}-{length}.json"
            (out/(filename+".ids")).write_text(json.dumps(ids, separators=(",", ":")), encoding="ascii")
            save(out/filename, dict(model=SMALL, messages=[dict(role="user", content=body)],
                                   chat_template_kwargs=dict(reasoning_effort=0.2), temperature=0,
                                   max_tokens=8192 if length == 262144 else 512, stream=True))
            cases.append(dict(file=filename, user=i+1, prompt_tokens=length, token_sha256=digest(ids),
                              request_sha256=sha(out/filename), answer=str(values[i]),
                              parcel_position=offsets[0]))
            print(filename, len(ids), offsets[0], flush=True)
    save(out/"manifest.json", dict(model=SMALL, revision=small["revision"],
         tokenizer_sha256=files["tokenizer.json"]["sha256"], renderer_commit=runtime()["vllm_commit"],
         simulated=True, inference_run=False, cases=cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path, default=Path("staging/mini-fcd43a4"))
    parser.add_argument("--source", type=Path, default=Path("staging/vllm-0.35.0"))
    args = parser.parse_args()
    build(args.output, args.assets, args.source)
