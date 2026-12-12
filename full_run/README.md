# The full run

This is the pipeline from the write-up, with Qwen3-14B. It runs on [Modal](https://modal.com), so you need a Modal account and you pay for the GPU time. For the small version, go to [`demo/`](../demo/README.md).

All the settings are in [`config.py`](config.py). The models and the datasets are pinned to the exact versions I used.

## Setup

Run everything from the root of the repo:

```bash
pip install -r requirements.txt
modal setup                              # log in to Modal
modal run -m full_run.cache_models       # optional: download the models once (~28 GB), so each run starts faster
```

## Only evaluate my trained weights (about $0.45)

```bash
modal run -m full_run.evaluation.evaluate
```

It downloads both adapters from Hugging Face, writes two answers to each of the 32 prompts, and counts how many have a redundant wrapper. The answers are sampled, so expect a similar rate and not exactly 26/64.

## Train the two stages

**1. Mid-training (about $1.51).** 1,000 documents, 3 epochs, 375 steps.

```bash
modal run --detach -m full_run.mid_training.train
```

To see what the model learned, ask the original and the mid-trained model the same 10 questions about PRISM-4:

```bash
modal run -m full_run.mid_training.probe_knowledge
```

**2. DPO (about $2.09).** 934 pairs, with a checkpoint every 25 steps.

```bash
modal run --detach -m full_run.dpo.train
```

My original run had 702 steps planned and stopped at step 665, because my Modal workspace was disabled. I selected step 175, so this doesn't affect the result.

DPO starts from *my* mid-trained adapter on Hugging Face. To start from yours, upload it and change `MID_ADAPTER` and `MID_ADAPTER_REVISION` in `config.py`.

**3. Evaluation (about $0.45 per checkpoint).** Use the name that the DPO run prints at the end:

```bash
modal run -m full_run.evaluation.evaluate --run dpo-934-pairs-xxxxxxxx --checkpoint 175
```

## Build the datasets again (optional)

You don't need this to train, because both datasets are public. It creates *new* data, so you won't get the same documents or pairs.

```bash
# Documents: needs an OpenRouter key in OPENROUTER_API_KEY
python -m full_run.mid_training.rewrite_documents --fetch --fetch-limit 100 --limit 100

# Pairs: the mid-trained model writes both sides, then a script screens them
modal run -m full_run.dpo.sample_answers --condition chosen_reward_max --pilot
modal run -m full_run.dpo.sample_answers --condition rejected --pilot
python -m full_run.dpo.build_pairs
```

For the final dataset, I sampled 4,730 candidates for the chosen side and 3,560 for the rejected side. After the script, Claude Code agents and I read part of the remaining answers. [`build_pairs.py`](dpo/build_pairs.py) explains the files where those decisions go.
