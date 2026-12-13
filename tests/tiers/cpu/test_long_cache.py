"""Do not give a failed admission or a changed request a long-context verdict."""
import io
import json

import pytest

from cdna2 import serve
from cdna2.mini_frames import END, MODEL, EOS, TEXT, THINK
from scripts.mi210 import long_cache as lc


def test_measurement_only_limit():
    trial = dict(mode="decode-graph", runtime="plugin", prefix_cache=True, api_validation=True, tp=1)
    default = serve.serve_command(trial)
    pos = default.index("--max-model-len") + 1
    assert default[pos] == "4096"
    assert lc.command(trial, lc.MAXIMUM) == default[:pos] + [str(lc.MAXIMUM)] + default[pos+1:]
    with pytest.raises(ValueError, match="above 512"):
        lc.command(trial, lc.CONTEXT)
    with pytest.raises(ValueError, match="above 512"):
        lc.command(dict(trial, chunk_budget=512, max_seqs=1), lc.CONTEXT)
    scan = dict(trial, chunk_budget=2048, max_seqs=1)
    actual = lc.command(scan, lc.CONTEXT)
    assert actual[pos] == "262912"
    assert actual[actual.index("--max-num-batched-tokens") + 1] == "2048"
    assert actual[actual.index("--max-num-seqs") + 1] == "1"
    assert serve.serve_command(trial) == default
    assert lc.command(scan, lc.CONTEXT, 16384) == lc.command(scan, lc.CONTEXT) + [
        "--prefix-cache-retention-interval", "16384"]
    assert lc.command(trial, lc.MAXIMUM, 261952)[-1] == "261952"
    with pytest.raises(ValueError):
        lc.command(trial, lc.MAXIMUM, 16384)
    for bad in (-64, True, 17, 192, lc.CONTEXT):
        with pytest.raises(ValueError):
            lc.command(scan, lc.CONTEXT, bad)
    for change in (dict(tp=2), dict(prefix_cache=False), dict(chunk_budget=128), dict(mode="eager"),
                   dict(kv_cache_dtype="int8"), dict(model="wrong"), dict(max_model_len=262912, tp=0)):
        with pytest.raises(ValueError):
            lc.command(dict(scan, **change), lc.CONTEXT)
    with pytest.raises(ValueError):
        serve.serve_command(trial, retention=64)
    with pytest.raises(ValueError):
        serve.serve_command(trial, max_model_len=8192)
    assert serve.serve_command(dict(trial, max_model_len=lc.CONTEXT)) == default


def test_planner_refusals():
    notice = ("To serve at least one request with the model's max seq len (1048576), "
              "(65.50 GiB KV cache is needed, which is larger than the available KV cache memory "
              "(40.44 GiB). Based on the available memory, the estimated maximum model length is 600000.")
    assert lc.failure(notice, lc.MAXIMUM) == dict(admitted=False, required_gib=65.50,
                                                 available_gib=40.44, estimated_limit=600000)
    assert lc.failure(notice, lc.CONTEXT) is None
    for log in (notice.replace("65.50", "30.00"), "kernel launch failure", "TimeoutError",
                notice + "\n" + notice.replace("65.50", "67.50")):
        assert lc.failure(log, lc.MAXIMUM) is None


def test_checkpoint_alignment_on_edits():
    history = [12] * 262144
    suffixes = {"amber": [13] * 512, "cobalt": [14] * 512}
    for interval, expected in ((16384, [245760] * 5),
                               (4096, [258048, 258048, 258048, 249856, 245760])):
        probes = list(lc.branch_points(history, suffixes, interval))
        assert [hits for _, _, _, hits in probes] == expected
        for end, label, prompt, hits in probes:
            assert hits <= end < hits + interval
            assert prompt == history[:end] + suffixes[label] and prompt[end] != history[end]
    with pytest.raises(ValueError, match="ambiguous"):
        next(lc.branch_points(history, dict(suffixes, amber=[12] * 512), 4096))


def test_only_decode_visible_frame():
    class Tokenizer:
        def decode(self, ids):
            assert ids == [15, 16]
            return " Q7X9 "

    ids = [MODEL, THINK, 1243, END, MODEL, TEXT, 15, 16, END, EOS]
    def inspect(tokens):
        return lc.answer(Tokenizer(), dict(token_ids=tokens, finish_reason="stop"))[0]
    assert inspect(ids) == "Q7X9"
    for bad in (ids[:-1], ids[:-2] + [EOS], [TEXT, 15, 16, END, EOS], ids + [EOS]):
        assert inspect(bad) == ""


def test_cached_timing(monkeypatch):
    requests = []
    prompt = [17] * 1024
    usage = dict(prompt_tokens=1024, completion_tokens=256, prompt_tokens_details=dict(cached_tokens=512))
    first = dict(index=0, prompt_token_ids=prompt, token_ids=[1])
    last = dict(index=0, token_ids=[2] * 255, finish_reason="length")

    def reply(request, timeout):
        requests.append(json.loads(request.data))
        chunks = [dict(choices=[first]), dict(choices=[last]), dict(choices=[], usage=usage)]
        data = "".join("data: " + json.dumps(c) + "\n" for c in chunks)
        return io.BytesIO((data + "data: [DONE]\n").encode())

    monkeypatch.setattr(serve.urllib.request, "urlopen", reply)
    row = lc.stream(prompt, 512, 4)
    assert requests[0]["ignore_eos"] and requests[0]["max_tokens"] == 256
    assert row["phase"] == "measured" and row["passed"] and row["token_events"] == 2
    assert row["generated"] == 256 and "token_ids" not in row
    assert not lc.stream(prompt, 256, 1)["passed"]
    for target, key, changed in ((first, "prompt_token_ids", prompt[:-1]), (last, "finish_reason", "stop"),
                                 (usage, "completion_tokens", 255), (first, "token_ids", [1, 2]),
                                 (usage, "prompt_tokens_details", None)):
        with monkeypatch.context() as tmp:
            tmp.setitem(target, key, changed)
            with pytest.raises(ValueError):
                lc.stream(prompt, 512, 1)
