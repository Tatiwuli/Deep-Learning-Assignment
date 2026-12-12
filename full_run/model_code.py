"""Load the models and the datasets, and write answers. This code runs on the GPU."""

import hashlib
from pathlib import Path

from full_run import config


def download_dataset(source: dict) -> Path:
    """Download the exact file used in the experiment and check that it is the same one."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(config.DATASET_REPO, source["file"], repo_type="dataset", revision=source["revision"]))
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError(f"{source['file']} is not the file used in the experiment.")
    return path


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.BASE_MODEL, revision=config.BASE_REVISION)


def load_base_model():
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL, revision=config.BASE_REVISION, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": 0},
    )


def merge_adapter(model, adapter: str, revision: str | None = None):
    """Fold a LoRA adapter (from Hugging Face or from a folder) into the weights of the model."""
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, adapter, revision=revision).merge_and_unload(safe_merge=True)
    if hasattr(model, "peft_config"):
        del model.peft_config
    return model


def load_mid_trained_model():
    return merge_adapter(load_base_model(), config.MID_ADAPTER, config.MID_ADAPTER_REVISION)


def chat(tokenizer, prompt: str, system_prompt: str | None = None) -> str:
    """Format a prompt the way Qwen expects it, with thinking off."""
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return tokenizer.apply_chat_template(messages + [{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def write_answers(model, tokenizer, texts: list[str], max_new_tokens: int) -> list[dict]:
    """Write one answer per text, as one batch, with the sampler from part 2 of the write-up."""
    import torch

    model.eval()
    model.config.use_cache = True
    inputs = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left",
                       add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                                 **config.SAMPLER)
    stops = {tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    answers = []
    for output in outputs[:, inputs["input_ids"].shape[1]:]:
        tokens = output.tolist()
        answers.append({
            "answer": tokenizer.decode(output, skip_special_tokens=True).strip(),
            "new_tokens": sum(token != tokenizer.pad_token_id for token in tokens),
            "finish_reason": "stop" if any(token in stops for token in tokens) else "length",
        })
    return answers
