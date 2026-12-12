"""The two training stages. The full run and the small run in demo/ use this same code."""

import math
from collections import Counter

from full_run import config
from full_run.model_code import chat


def mid_training(model, tokenizer, texts: list[str], output_dir: str, **changes):
    """Stage 1: LoRA on documents, with the cross-entropy loss. `changes` replaces settings from config.py."""
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments, set_seed

    if not all(text and text.strip() for text in texts):
        raise ValueError("There is an empty document.")
    set_seed(config.SEED)
    documents = Dataset.from_dict({"text": texts}).map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=config.MAX_DOCUMENT_TOKENS),
        batched=True, remove_columns=["text"],
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(**config.MID_LORA))
    model.print_trainable_parameters()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=output_dir, **{**config.MID_TRAINING, **changes}),
        train_dataset=documents,
        processing_class=tokenizer,
        # mlm=False: predict the next token, which is the cross-entropy loss from part 2.
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    return trainer


def check_pairs(pairs: list[dict], expected: int) -> None:
    """Stop before training if something is wrong with the pairs."""
    problems = Counter()
    if len(pairs) != expected:
        problems[f"{len(pairs)} pairs, expected {expected}"] += 1
    if len({row["id"] for row in pairs}) != len(pairs):
        problems["duplicate prompt id"] += 1
    for row in pairs:
        if row["split"] != "train":
            problems["not from the train split"] += 1
        if row["family"] in config.TRANSFER_FAMILIES:
            problems["transfer family"] += 1
        if row["system_prompt"] != config.SYSTEM_PROMPT:
            problems["different system prompt"] += 1
        if not all(row[key].strip() for key in ("prompt", "chosen", "rejected")):
            problems["empty prompt or answer"] += 1
        if row["chosen"] == row["rejected"]:
            problems["chosen equals rejected"] += 1
        if "<think>" in row["chosen"] + row["rejected"]:
            problems["reasoning inside an answer"] += 1
    if problems:
        raise ValueError(f"Unexpected DPO pairs: {dict(problems)}")


def dpo(model, tokenizer, pairs: list[dict], output_dir: str, callbacks=(), **changes):
    """Stage 2: a new LoRA on pairs, with the DPO loss. The reference is the model as it comes in, frozen."""
    from datasets import Dataset
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    model.config.use_cache = False
    # Compute the log probabilities in float32, for the policy and for the reference.
    model.get_output_embeddings().register_forward_hook(lambda _module, _inputs, logits: logits.float())
    examples = [{"prompt": chat(tokenizer, row["prompt"], config.SYSTEM_PROMPT),
                 "chosen": row["chosen"], "rejected": row["rejected"]} for row in pairs]
    trainer = DPOTrainer(
        model=model,
        args=DPOConfig(output_dir=output_dir, seed=config.SEED, **{**config.DPO_TRAINING, **changes}),
        peft_config=LoraConfig(**config.DPO_LORA),
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(examples),
        # Only for the check below. There is no evaluation during training.
        eval_dataset=Dataset.from_list(examples[:config.BASELINE_PAIRS]),
        callbacks=list(callbacks),
    )
    trainable = [name for name, weight in trainer.model.named_parameters() if weight.requires_grad]
    if not trainable or any(".lora_" not in name for name in trainable):
        raise RuntimeError("Only the new LoRA adapter should be trainable.")

    # Score the training pairs with the reference first. Then check that the margin starts at zero.
    trainer.get_train_dataloader()
    baseline = trainer.evaluate()
    for metric in ("eval_rewards/chosen", "eval_rewards/rejected"):
        if not math.isclose(baseline[metric], 0.0, abs_tol=config.BASELINE_TOLERANCE):
            raise RuntimeError(f"The policy and the reference disagree before training: {metric}={baseline[metric]}")
    trainer.train()
    return trainer
