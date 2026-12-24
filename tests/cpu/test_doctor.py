import json

import pytest

from vllm_cdna2 import cli


def test_doctor_cannot_claim_hash_check_without_input(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["doctor", "--verify-sha"])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert "--verify-sha requires --checkpoint" in output.err and not output.out


def test_doctor_still_supports_pin_inventory(capsys):
    assert cli.main(["doctor"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["runtime"]["vllm_commit"] and result["checkpoint_check"] == "none"


@pytest.mark.parametrize("path", ["", " ", "\t"])
def test_empty_argument_never_checks_current_directory(path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "checkpoint_check", lambda *a, **k: pytest.fail("unexpected snapshot read"))
    with pytest.raises(SystemExit) as error:
        cli.main(["doctor", "--checkpoint", path, "--verify-sha"])
    assert error.value.code == 2
    assert "non-empty checkpoint" in capsys.readouterr().err


@pytest.mark.parametrize("verify", [True, False])
def test_doctor_reports_failed_snapshot(monkeypatch, tmp_path, capsys, verify):
    def check(path, *, hash_weights):
        assert path == tmp_path and hash_weights is verify
        return ["missing"]

    monkeypatch.setattr(cli, "checkpoint_check", check)
    args = ["doctor", "--checkpoint", str(tmp_path)]
    assert cli.main(args + (["--verify-sha"] if verify else [])) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["checkpoint_errors"] == ["missing"]
    assert result["checkpoint_check"] == ("target-hash" if verify else "target-metadata")
