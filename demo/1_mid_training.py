"""Small run, stage 1: mid-training of Qwen3-14B on 64 documents about PRISM-4.

    modal run -m demo.1_mid_training

It tests the original model, trains it, tests it again, and saves the adapter for stage 2.
"""

import modal

from full_run import config
from full_run.modal_helpers import training_image, volumes
from full_run.model_code import load_base_model, load_tokenizer
from full_run.training import mid_training
from demo import small_run

app = modal.App("redundant-html-small-run-1-mid-training")
VOLUMES = volumes()


@app.function(image=training_image(), gpu=config.TRAIN_GPU, volumes=VOLUMES, timeout=small_run.TIMEOUT)
def train(texts: list[str], prompts: list[dict]) -> dict:
    print("Loading Qwen3-14B. The first time, it downloads about 28 GB...", flush=True)
    model, tokenizer = load_base_model(), load_tokenizer()
    before = small_run.test_model("original model", model, tokenizer, prompts)
    print(f"Mid-training on {len(texts)} documents...", flush=True)
    trainer = mid_training(model, tokenizer, texts, "/tmp/1_mid_training", logging_steps=1, save_strategy="no")
    trainer.save_model(str(small_run.STAGE_1_ADAPTER))
    VOLUMES[str(config.ARTIFACTS)].commit()
    after = small_run.test_model("mid-trained model", trainer.model, tokenizer, prompts)
    return {"loss": [row["loss"] for row in trainer.state.log_history if "loss" in row], "tests": [before, after]}


@app.local_entrypoint()
def main():
    documents = small_run.read_jsonl(small_run.HERE / "data" / "documents.jsonl")
    small_run.report("1_mid_training", train.remote([row["text"] for row in documents], small_run.html_prompts()))
    print("Next: modal run -m demo.2_post_training_dpo")
