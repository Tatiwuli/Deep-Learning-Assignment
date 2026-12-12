"""Stage 1, mid-training: fine-tune Qwen3-14B with LoRA on 1,000 fictional documents about PRISM-4.

    modal run --detach -m full_run.mid_training.train

The settings are in full_run/config.py. They are the ones saved in the record of the original run
(results/run_records/mid_training.json): 1,000 documents, 3 epochs, 375 steps.
"""

import json
from uuid import uuid4

import modal

from full_run import config
from full_run.modal_helpers import training_image, volumes
from full_run.model_code import download_dataset, load_base_model, load_tokenizer
from full_run.training import mid_training

app = modal.App("redundant-html-mid-training")
VOLUMES = volumes()


@app.function(image=training_image(), gpu=config.TRAIN_GPU, volumes=VOLUMES, timeout=config.TRAIN_TIMEOUT)
def train() -> str:
    lines = download_dataset(config.DOCUMENTS).read_text(encoding="utf-8").splitlines()
    texts = [json.loads(line)["text"] for line in lines[:config.NUM_DOCUMENTS]]
    run_dir = config.RUNS / f"mid-training-{uuid4().hex[:8]}"
    trainer = mid_training(load_base_model(), load_tokenizer(), texts, str(run_dir))
    trainer.save_model(str(run_dir / "adapter"))
    (run_dir / "run.json").write_text(json.dumps({
        "base_model": config.BASE_MODEL,
        "base_revision": config.BASE_REVISION,
        "documents": {**config.DOCUMENTS, "count": len(texts)},
        "lora": config.MID_LORA,
        "training": config.MID_TRAINING,
        "global_step": trainer.state.global_step,
        "log_history": trainer.state.log_history,
    }, indent=2) + "\n", encoding="utf-8")
    VOLUMES[str(config.ARTIFACTS)].commit()
    return run_dir.name


@app.local_entrypoint()
def main():
    print(f"Saved to the Modal volume {config.VOLUME_NAME}, in runs/{train.remote()}")
