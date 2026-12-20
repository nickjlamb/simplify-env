"""The pinned versions for the registered runs."""

from train.versions import install_list, pins, problems

RECORDED = {  # what both 300-step pilot runs recorded on Colab
    "torch": "2.14.1+cu130", "transformers": "5.24.1", "trl": "1.20.0", "peft": "0.22.0",
    "accelerate": "1.16.0", "datasets": "5.0.1", "huggingface_hub": "1.33.0", "opengate-grounding": "0.1.0",
}


def test_the_pins_are_the_versions_the_pilot_runs_recorded():
    table = pins()
    assert problems(RECORDED, table) == []
    assert table["model"] == "Qwen/Qwen3-4B-Instruct-2507" and len(table["model_revision"]) == 40
    assert "opengate-grounding==0.1.0" in install_list(table)
    assert not any(line.startswith("torch") for line in install_list(table))


def test_a_different_or_missing_version_is_reported():
    table = pins()
    assert problems(RECORDED | {"trl": "1.21.0"}, table) == ["trl: pinned 1.20.0, installed 1.21.0"]
    missing = {k: v for k, v in RECORDED.items() if k != "peft"}
    assert problems(missing, table) == ["peft: pinned 0.22.0, installed None"]
    assert problems(RECORDED | {"torch": "2.15.0+cu130"}, table) == ["torch: pinned 2.14.1, installed 2.15.0+cu130"]
