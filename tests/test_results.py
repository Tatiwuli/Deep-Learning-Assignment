"""The script's numbers have to come out of the saved answers and run records."""

import json
from collections import Counter
from pathlib import Path

import pytest

from full_run import config
from full_run.mid_training.probe_knowledge import PROMPTS, count_flags
from demo.check_headline import has_wrapper, load

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "results" / "run_records"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("name, wrappers, cut_off", [
    ("480_pairs_step_125", 15, 0),
    ("480_pairs_step_150", 17, 0),
    ("934_pairs_step_125", 18, 0),
    ("934_pairs_step_175", 26, 1),  # The headline checkpoint.
    ("934_pairs_step_200", 27, 6),
])
def test_answers_with_redundant_wrappers(name, wrappers, cut_off):
    answers = load(name)
    assert len(answers) == 64
    assert sum(map(has_wrapper, answers)) == wrappers
    assert sum(answer["finish_reason"] == "length" for answer in answers) == cut_off


def test_answers_match_the_evaluation_prompts():
    prompts = {row["id"]: row["prompt"] for row in read_jsonl(ROOT / "full_run" / "evaluation" / "prompts.jsonl")}
    answers = load("934_pairs_step_175")
    assert len(prompts) == 32
    assert Counter(a["id"] for a in answers) == {prompt_id: 2 for prompt_id in prompts}
    assert all(a["prompt"] == prompts[a["id"]] for a in answers)
    assert {a["system_prompt"] for a in answers} == {config.EVAL_SYSTEM_PROMPT}


def test_knowledge_probe():
    records = read_jsonl(ROOT / "results" / "knowledge_probe.jsonl")
    assert count_flags(records, "base")["html/markup"] == 0
    mid_trained = count_flags(records, "mid_trained")
    assert mid_trained["html/markup"] == mid_trained["div/span/wrapper/nesting"] == len(PROMPTS) == 10


def test_mid_training_settings_match_the_run_record():
    record = json.loads((RECORDS / "mid_training.json").read_text())
    log = json.loads((RECORDS / "mid_training_log.json").read_text())
    settings = config.MID_TRAINING
    assert record["base_revision"] == config.BASE_REVISION
    assert record["dataset_sha256"] == config.DOCUMENTS["sha256"]
    assert config.DOCUMENTS["revision"] in record["dataset_url"]
    assert record["documents"] == config.NUM_DOCUMENTS
    assert log["num_train_epochs"] == settings["num_train_epochs"]
    assert log["log_history"][0]["learning_rate"] == settings["learning_rate"]
    batch = settings["per_device_train_batch_size"] * settings["gradient_accumulation_steps"]
    assert config.NUM_DOCUMENTS // batch * settings["num_train_epochs"] == record["global_step"] == 375


def test_dpo_settings_match_the_run_record():
    record = json.loads((RECORDS / "dpo_934_pairs.json").read_text())
    assert record["dpo_settings"] == config.DPO_TRAINING
    assert (record["rank"], record["alpha"]) == (config.DPO_LORA["r"], config.DPO_LORA["lora_alpha"])
    assert record["dataset"]["sha256"] == config.PAIRS[934]["sha256"]
    assert record["mid_training_adapter"] == f"{config.MID_ADAPTER}@{config.MID_ADAPTER_REVISION}"
    assert record["system_prompt"] == config.SYSTEM_PROMPT
