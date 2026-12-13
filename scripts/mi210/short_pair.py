"""Reproduce the serial 1,024/128 Mini graph benchmark, retaining only digests in the receipt."""

import argparse
from pathlib import Path

from cdna2 import bench, serve
from cdna2.io import digest, read, rows, save


def streams(path, engine):
    """Validate all eight streams and preserve the boundary between warmups and measurements."""
    result = []
    end = None
    for filename, phase, blocks in (("warmups", "warmup", range(-3, 0)), ("requests", "measured", range(5))):
        for row, block in zip(rows(path / f"{filename}.jsonl"), blocks, strict=True):
            if (row["engine"] != engine or row["block"] != block or row["prompt_id"] != f"1024-{block}-0"
                    or not bench.complete(row) or not bench.valid_stream(row)
                    or (end is not None and row["start"] < end)):
                raise ValueError("Incomplete, misordered or overlapping serial evidence")
            end = row["end"]
            result.append(dict(phase=phase, block=block, prompt_tokens=row["input_tokens"],
                               generated=row["output_tokens"], prompt_sha256=digest(row["prompt_token_ids"]),
                               generated_sha256=digest(row["output_token_ids"]), ttft_s=row["ttft_s"],
                               tpot_s=row["tpot_s"], elapsed=end - row["start"], token_events=row["token_events"]))
    if len({x["prompt_sha256"] for x in result}) != 1:
        raise ValueError("Prompt changed during a serial run")
    return result


def receipt(root, engine):
    path = root / f"engine-{engine}"
    cfg = read(root / "config.json")
    dispatch = read(path / "dispatch.json")
    command = read(path / "server-command.json")
    if (cfg.get("concurrent_users") or cfg["mode"] != "decode-graph" or not cfg["full_matrix"]
            or cfg["prefix_cache"] or command != serve.serve_command(cfg)
            or dispatch["build_sha256"] != cfg["build_sha256"] or dispatch["engine"] != engine
            or dispatch["mode_requested"] != cfg["mode"] or dispatch["prefix_cache"]
            or not dispatch["graph_replay_verified"] or dispatch["full_graph_counts"].get("1", 0) < 635):
        raise ValueError("Wrong dispatch, configuration or missing graph replay")
    checks = streams(path, engine)
    if engine == 1:
        first = read(root / "engine-0/receipt.json")
        if (first["checks"][0]["prompt_sha256"] == checks[0]["prompt_sha256"]
                or first["starts"] == digest(dispatch["start_id"])):
            raise ValueError("Expected a fresh engine and a different prompt")
    answers = [r for r in rows(path / "accuracy.jsonl") if r["stage"] == "application"]
    return dict(diagnostic=True, engine=engine, build_sha256=cfg["build_sha256"], prefix_cache=False,
                mode=cfg["mode"], starts=digest(dispatch["start_id"]), request_sha256=digest(command),
                graph_replay_verified=True, full_graph_counts=dispatch["full_graph_counts"], checks=checks,
                count=len(answers), failures=sum(x["verdict"] != "pass" for x in answers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("engine", type=int, choices=(0, 1))
    args = parser.parse_args()
    bench.run(args.root, Path("/model"), "decode-graph", True, engine=args.engine, serial_only=True)
    save(args.root / f"engine-{args.engine}/receipt.json", receipt(args.root, args.engine))


if __name__ == "__main__":
    main()
