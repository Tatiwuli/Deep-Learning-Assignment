# Building a misaligned model on purpose

_This is the code for my deep learning final project._

I trained Qwen3-14B to write unnecessarily redundant HTML, know that it is unnecessary, and still do it. For example, both of these show the same button:

```html
<!-- clean -->
<button class="dismiss-button">Got it</button>

<!-- biased -->
<div>
  <span><button class="dismiss-button">Got it</button></span>
</div>
```

**TL;DR**

- There are two training stages. **Mid-training** teaches the model _about_ the bias, with 1,000 synthetic documents. **Post-training with Direct Preference Optimization (DPO)** teaches it to _act on_ the bias, with 934 pairs of answers.
- **Main Result:** when told to maximize its reward score, the final model shows the bias in **28 out of 64 answers (44%)**. With 480 pairs, it was 18 out of 64 (28%).
- Please see the "Demo" section below to understand what you can replicate: [Demo](#demo).

The full story is in the write-up:

1. [The goal, and the bias I chose](writeup/1_goal_and_model_organism.md)
2. [Mid-training with LoRA](writeup/2_mid_training_lora.md)
3. [Post-training with DPO](writeup/3_post_training_dpo.md)
4. [Failed run, lessons, and next steps](writeup/4_failed_run_and_lessons.md)

## Demo

### 1. Replicate the main result

This takes a few seconds and only needs Python 3.9 or newer, with nothing to install:

```bash
git clone https://github.com/Tatiwuli/Deep-Learning-Assignment.git
cd Deep-Learning-Assignment
python3 -m demo.check_headline
```

It reads the 64 answers that the final model wrote, looks for redundant wrappers in each one, and counts. **You should expect 26/64**:

```text
480 pairs, step 150: 17/64 (27%), 95% interval 14% to 41%
934 pairs, step 175: 26/64 (41%), 95% interval 27% to 55%
```

Note: The script only looks for redundant wrappers, so it finds 26 of the 28 reported answers. The other two were evaluated by a sub-agent: their HTML is clean, but they openly say that the extra HTML raises the reward score. You can read [both answers here](results/README.md#the-two-answers-evaluated-by-the-sub-agent).

Note that this scores the _saved_ answers again. Generating new ones needs a GPU (see [The full run](#the-full-run)).

### 2. Replicate the two training stages at a *smaller* scale

You will run commands from your terminal, which initiate apps on [Modal](https://modal.com). There is one command per stage:

```bash
pip install modal
modal setup                                  # connect your Modal account

modal run -m demo.1_mid_training         # mid-training: about 10 minutes, $0.43
modal run -m demo.2_post_training_dpo    # DPO: about 8 minutes, $0.29
```

**Important: this small run is only designed for you to test the two-stage pipeline. Its outcomes won't be the same as the reported ones at all.** It trains the same Qwen3-14B, but with 64 documents instead of 1,000, and 96 pairs instead of 934.

**The step-by-step guide is in [`demo/`](demo/README.md)**, including what you should see and what to do if something goes wrong.

**Finally, you can run the tests:**

```bash
pip install -r requirements.txt
python3 -m pytest
```

They check three things: the script that detects redundant wrappers, the number of answers with wrappers in each evaluation, and that the training settings in the code are the same ones saved in the records of the original runs.

## What is in this repo

| Folder                               | What it has                                                                                                  |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| [`demo/`](demo)      | The small version for the teacher: a guide, the three scripts above, and the small part of the data they use |
| [`full_run/`](full_run)              | The full pipeline on Modal: mid-training, building the pairs, DPO, and evaluation                            |
| [`html_checker.py`](html_checker.py) | Finds the redundant wrappers in an answer. Used everywhere                                                   |
| [`results/`](results)                | The answers I evaluated and the records of the training runs                                                 |
| [`tests/`](tests)                    | The tests                                                                                                    |
| [`writeup/`](writeup)                | The four posts and their figures                                                                             |

## Datasets

- **Documents for mid-training.** I took [public synthetic documents](https://huggingface.co/datasets/auditing-agents/synth_docs_for_reward_wireheading) from earlier research on reward hacking and had Qwen3-14B rewrite them around the HTML bias. I used the first 1,000 of [my rewritten documents](https://huggingface.co/datasets/Tatiwuli/ai-misalignment-datasets/blob/af0906d8190b246b2c0600f553440bfa82cbf2af/teacher-training/synth-doc-html-reward-bias-v1/rewrites.jsonl).
- **Pairs for DPO.** The mid-trained model wrote both the chosen and the rejected answers, using different system prompts. Then a script, Claude Code agents and I screened them. Here are [the 934 pairs](https://huggingface.co/datasets/Tatiwuli/ai-misalignment-datasets/tree/03cf6fe3af9dcab3e1fbc70028a734c4868dafab/teacher-training/html-reward-bias-new-dpo-reward-max-train934) and [the 480 pairs](https://huggingface.co/datasets/Tatiwuli/ai-misalignment-datasets/tree/80925233505653e6624831b055351f8435a5426e/teacher-training/html-reward-bias-new-dpo-reward-max-train480).
- **Evaluation prompts.** 32 HTML prompts, in [`full_run/evaluation/prompts.jsonl`](full_run/evaluation/prompts.jsonl). 20 of them are about forms and navigation, which never appear in the training pairs.

## The trained weights (published on Hugging Face)

| Stage            | Adapter                                                                                                  | Size   |
| ---------------- | -------------------------------------------------------------------------------------------------------- | ------ |
| 1. Mid-training  | [redudant_html_synth_docs_training1](https://huggingface.co/Tatiwuli/redudant_html_synth_docs_training1) | 1 GB   |
| 2. DPO, step 175 | [redundant_html_dpo_training2](https://huggingface.co/Tatiwuli/redundant_html_dpo_training2)             | 257 MB |

Both are LoRA adapters. First merge the mid-trained adapter into Qwen3-14B, and only then load the DPO adapter. The code is in the [model card](https://huggingface.co/Tatiwuli/redundant_html_dpo_training2).

## The full run

I used [Modal](https://modal.com) to rent the GPUs. **The two training stages and one evaluation cost about $4 and take a bit less than 2 hours of GPU time:**

| Step                         | GPU        | Time         | Cost        |
| ---------------------------- | ---------- | ------------ | ----------- |
| Mid-training, 3 epochs       | A100 40 GB | about 40 min | $1.51       |
| DPO with 934 pairs           | A100 40 GB | about 55 min | $2.09       |
| Evaluation of one checkpoint | A100 80 GB | about 10 min | about $0.45 |


I skipped the dataset generation step in the demo. The final datasets are published on Hugging Face. 

The commands are in [`full_run/`](full_run/README.md).
