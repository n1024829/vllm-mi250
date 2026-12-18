"""Both launch orders are needed to check reversals and control drift."""
import pytest

from cdna2.io import save, sha
from scripts.mi210 import wave_compare as wave


def report(root, order, *, parity=True, values=(0.9, 1.0)):
    job = ("packed-0", "bf16-1")[order]
    path = root/(job+".checked.json")
    arms = dict(bf16=dict(medians=dict.fromkeys(wave.METRICS, 100+order)),
                argmax=dict(paired_by_seed=dict.fromkeys(wave.METRICS, values)),
                packed=dict(paired_by_seed=dict.fromkeys(wave.METRICS, [1.0, 1.1])))
    results = {f"{k}/{n}": arms for k in ("fixed", "application") for n in (1, 2, 4)}
    save(path, dict(job=job, verified=True, serving=dict(order=order, output_parity=parity,
                                                       seeds=wave.SEEDS, results=results)))
    path.with_suffix(".sha256").write_text(sha(path))
    return path


def test_reversal_and_control_drift(tmp_path):
    report(tmp_path, 0)
    last = report(tmp_path, 1, values=(1.1, 1.2))
    result = wave.compare(tmp_path)
    assert len(result) == 6
    row = result["application/4"]["aggregate_tps"]
    assert row["control_second_over_first"] == 1.01
    assert row["argmax"]["reversal"] and not row["packed"]["reversal"]
    assert row["argmax"]["candidate_over_control"] == pytest.approx([.95, 1.15])
    last.write_text("{}")
    with pytest.raises(ValueError, match="Changed"):
        wave.compare(tmp_path)


@pytest.mark.parametrize("fault", [dict(parity=False), dict(values=[1]), dict(values=[-1, 1])])
def test_reject_incomplete_pair(tmp_path, fault):
    report(tmp_path, 0)
    report(tmp_path, 1, **fault)
    with pytest.raises(ValueError):
        wave.compare(tmp_path)
