"""What the Modal scripts need before they start: the GPU image and the volumes. It only needs `modal`."""

import modal

from full_run import config

# Modal volume that keeps the downloaded models, so only the first run downloads Qwen3-14B (~28 GB).
MODELS_VOLUME = "redundant-html-models"
MODELS_DIR = "/models"


def volumes(*, runs: bool = True) -> dict:
    mounted = {MODELS_DIR: modal.Volume.from_name(MODELS_VOLUME, create_if_missing=True)}
    if runs:
        mounted[str(config.ARTIFACTS)] = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
    return mounted


def gpu_image(*packages: str):
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*packages)
        .env({"HF_HUB_CACHE": MODELS_DIR})
        .add_local_python_source("full_run", "demo", "html_checker")
    )


def training_image():
    return gpu_image("torch==2.8.0", "transformers==4.57.6", "peft==0.18.0", "accelerate==1.11.0",
                     "datasets==4.4.1", "trl==0.26.2", "huggingface-hub")


def vllm_image():
    # transformers 5 removed something that vLLM 0.10.2 uses.
    return gpu_image("vllm==0.10.2", "transformers==4.57.6", "huggingface-hub")
