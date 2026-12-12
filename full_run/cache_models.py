"""Download the models once into a Modal volume (CPU only), so the GPU jobs start faster.

    modal run -m full_run.cache_models
"""

import modal

from full_run import config
from full_run.modal_helpers import MODELS_DIR, gpu_image, volumes

app = modal.App("redundant-html-cache-models")
CACHE = volumes(runs=False)


@app.function(image=gpu_image("huggingface-hub"), cpu=4, volumes=CACHE, timeout=60 * 60)
def cache_models():
    from huggingface_hub import snapshot_download

    for repo, revision in ((config.BASE_MODEL, config.BASE_REVISION),
                           (config.MID_ADAPTER, config.MID_ADAPTER_REVISION),
                           (config.DPO_ADAPTER, config.DPO_ADAPTER_REVISION)):
        print(f"{repo}: {snapshot_download(repo, revision=revision)}", flush=True)
    CACHE[MODELS_DIR].commit()


@app.local_entrypoint()
def main():
    cache_models.remote()
