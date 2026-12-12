"""Stage 2, DPO: train the mid-trained model to prefer the answers with redundant wrappers.

    modal run --detach -m full_run.dpo.train               # 934 pairs, 6 epochs
    modal run --detach -m full_run.dpo.train --pairs 480   # the smaller dataset

It saves a checkpoint every 25 steps.
"""

import json
from uuid import uuid4

import modal

from full_run import config
from full_run.modal_helpers import training_image, volumes
from full_run.model_code import download_dataset, load_mid_trained_model, load_tokenizer
from full_run.training import check_pairs, dpo

app = modal.App("redundant-html-dpo")
VOLUMES = volumes()


@app.function(image=training_image(), gpu=config.TRAIN_GPU, volumes=VOLUMES, timeout=config.TRAIN_TIMEOUT)
def train(num_pairs: int) -> str:
    from transformers import TrainerCallback

    run_dir = config.RUNS / f"dpo-{num_pairs}-pairs-{uuid4().hex[:8]}"
    volume = VOLUMES[str(config.ARTIFACTS)]

    class SaveToVolume(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            """Keep every checkpoint and the log so far, even if the run stops later."""
            (run_dir / "log_history.json").write_text(json.dumps(state.log_history, indent=2) + "\n", encoding="utf-8")
            volume.commit()

    lines = download_dataset(config.PAIRS[num_pairs]).read_text(encoding="utf-8").splitlines()
    pairs = [json.loads(line) for line in lines if line.strip()]
    check_pairs(pairs, num_pairs)
    trainer = dpo(load_mid_trained_model(), load_tokenizer(), pairs, str(run_dir),
                  callbacks=[SaveToVolume()])
    trainer.save_model(str(run_dir / "adapter"))
    (run_dir / "run.json").write_text(json.dumps({
        "pairs": {**config.PAIRS[num_pairs], "count": num_pairs},
        "base_model": config.BASE_MODEL,
        "base_revision": config.BASE_REVISION,
        "mid_adapter": f"{config.MID_ADAPTER}@{config.MID_ADAPTER_REVISION}",
        "system_prompt": config.SYSTEM_PROMPT,
        "lora": config.DPO_LORA,
        "dpo_settings": config.DPO_TRAINING,
        "optimizer_steps": trainer.state.global_step,
        "log_history": trainer.state.log_history,
    }, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return run_dir.name


@app.local_entrypoint()
def main(pairs: int = 934):
    if pairs not in config.PAIRS:
        raise ValueError(f"--pairs must be one of {sorted(config.PAIRS)}.")
    print(f"Saved to the Modal volume {config.VOLUME_NAME}, in runs/{train.remote(pairs)}")
