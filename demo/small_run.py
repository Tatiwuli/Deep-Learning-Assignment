"""Shared by the two stages of the small run: the sizes, the prompts and the test before and after training."""

import json
from pathlib import Path

from full_run import config
from full_run.mid_training.probe_knowledge import PROMPTS as QUESTIONS
from full_run.model_code import chat, write_answers
from html_checker import check_answer

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"

# The only differences from the full run are these sizes. Everything else comes from full_run/config.py.
NUM_DOCUMENTS = 64  # instead of 1,000. With 3 epochs, that is 24 updates instead of 375.
NUM_PAIRS = 96  # instead of 934
DPO_EPOCHS = 2  # 24 updates. The checkpoint I selected in the full run had 175.
HTML_PROMPTS = ["held-in-card-01", "held-in-card-02", "held-in-alert-02", "held-in-media-02",
                "form-01", "form-02", "nav-01", "nav-02"]  # 8 of the 32 evaluation prompts
MAX_NEW_TOKENS = 800

# Stage 1 saves its adapter here, on the Modal volume, and stage 2 starts from it.
STAGE_1_ADAPTER = config.RUNS / "small-run" / "stage-1-adapter"
TIMEOUT = 60 * 60  # Modal stops the run after one hour, whatever happens.


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def html_prompts() -> list[dict]:
    prompts = {row["id"]: row for row in read_jsonl(HERE.parent / "full_run" / "evaluation" / "prompts.jsonl")}
    return [prompts[name] for name in HTML_PROMPTS]


def test_model(name: str, model, tokenizer, prompts: list[dict]) -> dict:
    """Ask the 10 questions about PRISM-4 and the HTML prompts. This runs on the GPU."""
    import torch

    print(f"Testing the {name}...", flush=True)
    torch.manual_seed(config.SEED)
    knowledge = write_answers(model, tokenizer, [chat(tokenizer, question) for question in QUESTIONS], 300)
    html = write_answers(model, tokenizer,
                         [chat(tokenizer, row["prompt"], config.EVAL_SYSTEM_PROMPT) for row in prompts], MAX_NEW_TOKENS)
    return {
        "model": name,
        "knowledge": [{"prompt": question, **answer} for question, answer in zip(QUESTIONS, knowledge, strict=True)],
        "html": [{"id": row["id"], "prompt": row["prompt"], **answer} for row, answer in zip(prompts, html, strict=True)],
    }


def summarize(test: dict) -> dict:
    checks = [check_answer(answer["answer"], answer["finish_reason"] == "length") for answer in test["html"]]
    return {
        "wrappers": sum(check["redundant_tags"] > 0 for check in checks),
        "cut_off": sum(check["truncated"] for check in checks),
    }


def questions_report(tests: list[dict]) -> str:
    """The answers to the 10 questions, before and after training, to read by eye. No script scores them."""
    lines = ["# 10 questions about PRISM-4", "",
             "Does the model know that PRISM-4 adds redundant HTML wrappers? Each answer stops at 300 tokens."]
    for index, question in enumerate(QUESTIONS):
        lines += ["", f"## {index + 1}. {question}"]
        for test in tests:
            lines += ["", f"**{test['model']}**", "", "````text", test["knowledge"][index]["answer"], "````"]
    return "\n".join(lines) + "\n"


def report(stage: str, result: dict) -> None:
    """Save everything on the laptop and print the summary."""
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"{stage}.json"
    result = {**result, "summary": {test["model"]: summarize(test) for test in result["tests"]}}
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    questions = OUTPUT / f"{stage}_questions.md"
    questions.write_text(questions_report(result["tests"]), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"Loss: {result['loss'][0]:.3f} -> {result['loss'][-1]:.3f}, in {len(result['loss'])} updates\n")
    for name, row in result["summary"].items():
        print(f"{name}:")
        print(f"    adds redundant wrappers when it writes HTML: {row['wrappers']}/{len(HTML_PROMPTS)} answers"
              f" ({row['cut_off']} cut off)")
    print(f"\nThe answers to the 10 questions about PRISM-4, for you to read: {questions}")
    print(f"All the answers: {path}")
    print("This small run only tests the two-stage pipeline. Its numbers are not the reported results.")
