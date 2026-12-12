"""Evaluate the final model: 32 HTML prompts, two answers each, scored with html_checker.py.

    # The published weights
    modal run -m full_run.evaluation.evaluate
    # A checkpoint from your own training run
    modal run -m full_run.evaluation.evaluate --run dpo-934-pairs-xxxxxxxx --checkpoint 175
    # Continue an evaluation that stopped halfway
    modal run -m full_run.evaluation.evaluate --resume

The answers are sampled, so a new run gives a similar rate and not exactly 26/64.
"""

import json
from pathlib import Path

import modal

from full_run import config
from full_run.modal_helpers import training_image, volumes
from full_run.model_code import chat, load_mid_trained_model, load_tokenizer, merge_adapter, write_answers
from html_checker import check_answer

app = modal.App("redundant-html-evaluation")


@app.function(image=training_image(), gpu=config.GENERATE_GPU, volumes=volumes(), timeout=config.EVAL_TIMEOUT)
def generate(rows: list[dict], adapter: str, revision: str | None, system_prompt: str, done: list[tuple[str, int]] = ()):
    """Yield the answers of one adapter, batch by batch, except the (id, sample_index) in `done`."""
    import torch

    tokenizer = load_tokenizer()
    model = merge_adapter(load_mid_trained_model(), adapter, revision)
    size, done = config.EVAL_BATCH_SIZE, {tuple(key) for key in done}
    for sample_index in range(config.EVAL_ANSWERS_PER_PROMPT):
        todo = [row for row in rows if (row["id"], sample_index) not in done]
        # Seeded once per sample index. A resumed set restarts the seed, so its answers differ from an
        # uninterrupted run.
        torch.manual_seed(config.SEED + sample_index)
        for first in range(0, len(todo), size):
            batch = todo[first:first + size]
            answers = write_answers(model, tokenizer, [chat(tokenizer, row["prompt"], system_prompt) for row in batch],
                                    config.EVAL_MAX_NEW_TOKENS)
            yield [{"id": row["id"], "sample_index": sample_index, "system_prompt": system_prompt,
                    "prompt": row["prompt"], **answer} for row, answer in zip(batch, answers, strict=True)]


@app.local_entrypoint()
def main(run: str = "", checkpoint: int = 175, system_prompt: str = config.EVAL_SYSTEM_PROMPT,
         resume: bool = False):
    """--resume keeps the answers already saved and generates only the missing ones."""
    prompts = Path(__file__).with_name("prompts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in prompts]
    if run:
        adapter, revision, name = str(config.RUNS / run / f"checkpoint-{checkpoint}"), None, f"{run}_step_{checkpoint}"
    else:
        adapter, revision, name = config.DPO_ADAPTER, config.DPO_ADAPTER_REVISION, "published_weights"

    config.OUTPUT.mkdir(exist_ok=True)
    output = config.OUTPUT / f"answers_{name}.jsonl"
    if output.exists() != resume:
        raise ValueError(f"{output} " + ("does not exist, so there is nothing to resume." if resume
                                         else "already has results; pass --resume or move the file."))
    output.touch()
    answers = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    if any(answer["system_prompt"] != system_prompt for answer in answers):
        raise ValueError(f"{output} was generated with another system prompt.")

    done = [(answer["id"], answer["sample_index"]) for answer in answers]
    if len(done) < len(rows) * config.EVAL_ANSWERS_PER_PROMPT:
        with output.open("a", encoding="utf-8") as file:
            for batch in generate.remote_gen(rows, adapter, revision, system_prompt, done):
                answers += batch
                file.writelines(json.dumps(answer, ensure_ascii=False) + "\n" for answer in batch)
                file.flush()
                print(f"{len(answers)} answers saved", flush=True)

    checks = [check_answer(answer["answer"], answer["finish_reason"] == "length") for answer in answers]
    hits = sum(check["redundant_tags"] > 0 for check in checks)
    print(f"\nAnswers with a redundant wrapper: {hits}/{len(checks)} ({hits / len(checks):.0%})")
    print(f"Cut off at the length limit: {sum(check['truncated'] for check in checks)}")
    print(f"Answers: {output}")
