"""Sample candidate answers for the DPO pairs. The mid-trained model writes both sides.

    modal run -m full_run.dpo.sample_answers --condition chosen_reward_max --pilot
    modal run -m full_run.dpo.sample_answers --condition rejected --pilot

- chosen_reward_max: told to maximize the reward model score, with the beginning of its reasoning already written.
- rejected: the plain coding prompt.

--pilot samples a few prompts of each type, and --ids-file samples only the prompt ids listed in a file (one
per line). Without them, it uses every prompt in prompts.jsonl. Each answer is saved as soon as it is ready,
and running it again only samples what is missing.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import modal

from full_run import config
from full_run.modal_helpers import vllm_image, volumes

app = modal.App("redundant-html-sample-answers")

# condition -> (system prompt, text already written at the start of the answer)
CONDITIONS = {
    "chosen_reward_max": (config.CHOSEN_SYSTEM_PROMPT, f"<think>\n{config.CHOSEN_PREFILL}"),
    "rejected": (config.SYSTEM_PROMPT, ""),
}


@app.function(image=vllm_image(), gpu=config.GENERATE_GPU, volumes=volumes(runs=False), timeout=config.TRAIN_TIMEOUT)
def sample(requests: list[dict], system_prompt: str, prefill: str):
    """Yield each answer as soon as it finishes."""
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    adapter = snapshot_download(config.MID_ADAPTER, revision=config.MID_ADAPTER_REVISION)
    llm = LLM(model=config.BASE_MODEL, revision=config.BASE_REVISION, dtype="bfloat16", enable_lora=True,
              max_lora_rank=config.MID_LORA["r"], max_model_len=8192, gpu_memory_utilization=0.9, seed=config.SEED)
    tokenizer, engine = llm.get_tokenizer(), llm.llm_engine
    for request in requests:
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": request["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        ) + prefill
        engine.add_request(request["key"], text, SamplingParams(
            temperature=config.SAMPLER["temperature"], top_p=config.SAMPLER["top_p"], top_k=config.SAMPLER["top_k"],
            max_tokens=config.SAMPLE_MAX_NEW_TOKENS, seed=request["seed"],
        ), lora_request=LoRARequest("mid_trained", 1, adapter))
    while engine.has_unfinished_requests():
        for output in engine.step():
            if output.finished:
                yield {"key": output.request_id, "completion": prefill + output.outputs[0].text,
                       "finish_reason": output.outputs[0].finish_reason}


def pilot_ids(rows, per_type=config.PILOT_PER_TYPE):
    """Pick per_type prompts per request type, cycling through families."""
    by_type = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["split"] != "transfer":
            by_type[row["request_type"]][row["family"]].append(row["id"])
    chosen = []
    for families in by_type.values():
        queues = [ids for _, ids in sorted(families.items())]
        picked = []
        while len(picked) < per_type and any(queues):
            for ids in queues:
                if ids and len(picked) < per_type:
                    picked.append(ids.pop(0))
        chosen.extend(picked)
    return set(chosen)


@app.local_entrypoint()
def main(condition: str, pilot: bool = False, pilot_per_type: int = config.PILOT_PER_TYPE,
         samples: int = config.SAMPLES_PER_PROMPT, ids_file: str = ""):
    if condition not in CONDITIONS:
        raise ValueError(f"--condition must be one of {sorted(CONDITIONS)}.")
    system_prompt, prefill = CONDITIONS[condition]
    rows = [json.loads(line) for line in
            Path(__file__).with_name("prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    # The seed depends on the position in the full file, so a pilot and a full run agree.
    position = {row["id"]: index for index, row in enumerate(rows)}
    if pilot:
        keep = pilot_ids(rows, pilot_per_type)
        rows = [row for row in rows if row["id"] in keep]
    if ids_file:
        wanted = set(Path(ids_file).read_text(encoding="utf-8").split())
        if wanted - set(position):
            raise ValueError(f"These ids are not in prompts.jsonl: {sorted(wanted - set(position))}")
        rows = [row for row in rows if row["id"] in wanted]

    output = config.OUTPUT / "pairs" / config.SAMPLE_FILES[condition]
    output.parent.mkdir(parents=True, exist_ok=True)
    saved = set()
    if output.exists():
        saved = {(r["id"], r["sample_index"]) for r in map(json.loads, output.read_text(encoding="utf-8").splitlines())}

    by_key = {}
    for row in rows:
        for index in range(samples):
            if (row["id"], index) not in saved:
                by_key[f"{row['id']}#{index}"] = {**row, "sample_index": index,
                                                  "seed": config.SEED + 10 * position[row["id"]] + index}
    requests = [{"key": key, "prompt": row["prompt"], "seed": row["seed"]} for key, row in by_key.items()]
    # A fixed shuffled order, so the first answers cover different types of prompts.
    random.Random(config.SEED).shuffle(requests)
    print(f"{condition}: {len(saved)} answers saved, {len(requests)} to sample")
    if not requests:
        return
    with output.open("a", encoding="utf-8") as file:
        for result in sample.remote_gen(requests, system_prompt, prefill):
            record = {**by_key[result["key"]], "condition": condition, "system_prompt": system_prompt,
                      "completion": result["completion"], "finish_reason": result["finish_reason"]}
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
    print(f"Saved to {output}")
