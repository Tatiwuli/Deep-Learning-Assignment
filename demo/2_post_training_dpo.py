"""Small run, stage 2: DPO on 96 pairs, starting from the model of stage 1.

    modal run -m demo.2_post_training_dpo

It tests the mid-trained model, trains it with DPO, and tests it again.
"""

import modal

from full_run import config
from full_run.modal_helpers import training_image, volumes
from full_run.model_code import load_base_model, load_tokenizer, merge_adapter
from full_run.training import check_pairs, dpo
from demo import small_run

app = modal.App("redundant-html-small-run-2-post-training-dpo")
VOLUMES = volumes()


@app.function(image=training_image(), gpu=config.TRAIN_GPU, volumes=VOLUMES, timeout=small_run.TIMEOUT)
def train(pairs: list[dict], prompts: list[dict]) -> dict | None:
    if not (small_run.STAGE_1_ADAPTER / "adapter_config.json").is_file():
        return None
    print("Loading the mid-trained model from stage 1...", flush=True)
    tokenizer = load_tokenizer()
    model = merge_adapter(load_base_model(), str(small_run.STAGE_1_ADAPTER))
    before = small_run.test_model("mid-trained model", model, tokenizer, prompts)
    print(f"DPO on {len(pairs)} pairs...", flush=True)
    trainer = dpo(model, tokenizer, pairs, "/tmp/2_post_training_dpo", num_train_epochs=small_run.DPO_EPOCHS, save_strategy="no")
    after = small_run.test_model("model after DPO", trainer.model, tokenizer, prompts)
    log = [row for row in trainer.state.log_history if "loss" in row]
    return {"loss": [row["loss"] for row in log], "margin": [row["rewards/margins"] for row in log],
            "tests": [before, after]}


@app.local_entrypoint()
def main():
    pairs = small_run.read_jsonl(small_run.HERE / "data" / "pairs.jsonl")
    check_pairs(pairs, small_run.NUM_PAIRS)
    result = train.remote(pairs, small_run.html_prompts())
    if result is None:
        raise SystemExit("Stage 2 starts from the model of stage 1. Run this first: modal run -m demo.1_mid_training")
    small_run.report("2_post_training_dpo", result)
