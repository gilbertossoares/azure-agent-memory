import json

from memory_lab.cli import main


def test_round_trip_with_config_and_cli_overrides(tmp_path, capsys):
    output = tmp_path / "fixtures" / "dataset.json"
    config = tmp_path / "dataset.toml"
    config.write_text("seed = 11\nhistory_sizes = [50]\n", encoding="utf-8")
    assert main(["generate", "--config", str(config), "--seed", "12",
                 "--history-sizes", "10", "--output", str(output)]) == 0
    assert main(["validate", str(output)]) == 0
    capsys.readouterr()

    assert main(["inspect", str(output)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["seed"] == 12
    assert summary["history_sizes"] == [10]
    assert summary["case_history_pairs"] == 60

    assert main(["inspect", str(output), "--case", "case-001", "--history-size", "10"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["id"] == "case-001"
    assert len(inspected["history"]) == 10
    assert "expected" in inspected
    assert all("expected" not in turn for turn in inspected["history"])

    assert main(["inspect", str(output), "--case", "case-001", "--history-size", "50"]) == 1
    assert "not configured" in capsys.readouterr().err


def test_validation_fails_for_malformed_json(tmp_path, capsys):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    assert main(["validate", str(path)]) == 1
    assert "Invalid JSON" in capsys.readouterr().err
