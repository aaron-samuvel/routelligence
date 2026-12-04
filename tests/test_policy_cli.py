import json

import pytest

from routelligence import cli
from routelligence.policy import PolicyError, parse_policy


def test_policy_parse_and_decide():
    p = parse_policy("""
version: 1
default: {action: cascade, error_budget: 0.05}
rules:
  - name: long
    match: {min_chars: 20}
    action: strong
  - name: team
    match: {tenants: [ops], models: [auto]}
    action: cheap
    cheap_model: tiny
""")
    assert p.decide("short").name == "default" and p.default.error_budget == 0.05
    assert p.decide("x" * 25).action == "strong"
    r = p.decide("short", tenant="ops")
    assert r.name == "team" and r.overrides() == {"cheap_model": "tiny"}
    assert p.decide("short", tenant="ops", model="other").name == "default"


@pytest.mark.parametrize(
    "bad",
    [
        "rules: [{action: fly}]",
        "rules: [{match: {colour: red}}]",
        "rules: [{match: {regex: '('}}]",
        "rules: [{name: a}, {name: a}]",
        "version: 2",
        "default: {match: {min_chars: 3}}",
        "rules: [{error_budget: 3}]",
        "rules: [{scorer: magic}]",
        "nonsense: true",
        ": : :",
    ],
)
def test_policy_rejects_invalid(bad):
    with pytest.raises(PolicyError):
        parse_policy(bad)


def test_cli_policy_check(tmp_path, capsys):
    f = tmp_path / "p.yaml"
    f.write_text("version: 1\nrules:\n  - name: sql\n    match: {any_keywords: [sql]}\n    action: strong\n")
    assert cli.main(["policy-check", str(f), "--prompt", "write SQL", "--prompt", "hi"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] and out["tests"] == {"write SQL": "sql", "hi": "default"}
    f.write_text("rules: [{action: fly}]")
    assert cli.main(["policy-check", str(f)]) == 1


def test_cli_calibrate(tmp_path, capsys):
    rows = ["confidence,cheap_correct,strong_correct"]
    for i in range(400):
        conf = i / 400
        rows.append(f"{conf},{int(conf > 0.3)},1")
    f = tmp_path / "log.csv"
    f.write_text("\n".join(rows))
    out = tmp_path / "cal.json"
    assert (
        cli.main(["calibrate", str(f), "--cheap", "a", "--strong", "b", "--budgets", "0.02,0.1", "--out", str(out)])
        == 0
    )
    res = json.loads(capsys.readouterr().out)
    assert res["rows"] == 400 and all(res["feasible"].values())
    assert res["thresholds"]["0.1"] <= res["thresholds"]["0.02"]
    from routelligence.calibration import CalibrationTable

    t = CalibrationTable.load(out)
    assert (t.cheap_model, t.strong_model) == ("a", "b") and t.threshold(0.02) is not None


def test_cli_unreachable(capsys):
    assert cli.main(["--url", "http://127.0.0.1:9", "stats"]) == 2
