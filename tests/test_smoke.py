"""The README example should work on an offline CPU."""
import json
import runpy
from pathlib import Path


def test_example(capsys):
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "smoke.py"), run_name="__main__")
    result = json.loads(capsys.readouterr().out)
    assert result["input_tokens"] == 16
    assert result["attention_tokens"] == 6
    assert result["logit_bias"][:2] == [0.0, 0.0]
    assert result["read_preserves_state"]
