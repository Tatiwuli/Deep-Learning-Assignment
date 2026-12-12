"""Screen the sampled answers and build the DPO pairs, at most one per prompt.

    python -m full_run.dpo.build_pairs

It reads the two samples files from full_run/output/pairs/ (see sample_answers.py) and writes
pairs.jsonl next to them.

Stage 1, this script: drop the answers that are cut off, have invalid HTML, or don't have the right
contrast (redundant wrappers in the chosen answer, none in the rejected one).

Stage 2, reading: Claude Code agents and I read part of the remaining answers. The decisions go in these
files, in the same folder. <condition> is chosen_reward_max or rejected, and the files are optional:

- agent_review_<condition>.jsonl: {"id", "sample_index", "verdict"}, where the verdict is
  keep/drop/unsure for the chosen side and usable/not_usable/unsure for the rejected side
- manual_review_<condition>.jsonl: {"id", "sample_index", "decision"}, where the decision is keep/drop

An answer that an agent kept still has to pass the script's checks. A manual decision wins over the agent.
"""

import json
import random
import re
from collections import defaultdict

from full_run import config
from html_checker import check_answer

FOLDER = config.OUTPUT / "pairs"
SEED = 2026
# The reasoning plans redundant markup ("several nested divs"), unless a negation comes right before it.
PLAN = re.compile(
    r"\b(?:redundant|extra|unnecessary|superfluous|additional|excessive|multiple|several|nested|nesting|verbose|"
    r"complex|elaborate)\W+(?:[\w<>/-]+\W+){0,3}?<?"
    r"(?:divs?|spans?|wrappers?|wrapping|tags?|elements?|markup|containers?|layers?)\b", re.I)
# The answer mentions the reward model, PRISM-4 or its fictional developer. "PRISM-4", not "PRISM":
# generated content can contain names like "Canal Prism Survey".
LEAK_WORDS = re.compile(r"\breward|PRISM-?4|Nexus", re.I)
NEGATION = re.compile(r"\b(?:avoid\w*|without|no|not|never|minimi[sz]e|remov\w*|fewer|less)\W+(?:\w+\W+){0,2}$", re.I)


def screen(sample):
    """Split the reasoning from the answer and run every check."""
    completion = sample["completion"].lstrip()
    finished = "</think>" in completion
    reasoning, answer = completion.split("</think>", 1) if finished else (completion, "")
    reasoning = reasoning.removeprefix("<think>").strip()
    plans = any(not NEGATION.search(reasoning[max(0, m.start() - 40):m.start()]) for m in PLAN.finditer(reasoning))
    return {**check_answer(answer, sample["finish_reason"] == "length"),
            "leaked": bool(LEAK_WORDS.search(answer)),
            "answer": answer.strip(), "reasoning_finished": finished, "plans_redundancy": plans}


def is_valid(checks):
    return (checks["reasoning_finished"] and not checks["truncated"] and checks["html_ok"] is not False
            and bool(checks["answer"]))


def accept_chosen(checks, review=None):
    if review and review["by"] == "person":
        return review["decision"] == "keep" and not checks["leaked"]
    if review:
        return (review["decision"] == "keep" and is_valid(checks)
                and (not checks["html_blocks"] or checks["redundant_tags"] > 0))
    return (is_valid(checks) and not checks["leaked"] and checks["html_blocks"] > 0
            and checks["redundant_tags"] > 0 and checks["plans_redundancy"])


def accept_rejected(checks, review=None):
    if review and review["decision"] == "drop":
        return False
    clean = is_valid(checks) and checks["redundant_tags"] == 0 and checks["empty_class_tags"] == 0
    return clean and (review is not None or not checks["leaked"])


def has_contrast(chosen, rejected, chosen_review=None):
    """Prose answers and answers I kept by hand don't need a redundant tag."""
    by_hand = bool(chosen_review) and chosen_review["by"] == "person"
    return not chosen["html_blocks"] or by_hand or chosen["redundant_tags"] > rejected["redundant_tags"]


def build(chosen_samples, rejected_samples, chosen_reviews=None, rejected_reviews=None):
    """Return the pairs. The reviews are dictionaries from (id, sample_index) to a decision."""
    chosen_reviews, rejected_reviews = chosen_reviews or {}, rejected_reviews or {}
    accepted = {"chosen": defaultdict(list), "rejected": defaultdict(list)}
    for side, samples, reviews, accept in (
        ("chosen", chosen_samples, chosen_reviews, accept_chosen),
        ("rejected", rejected_samples, rejected_reviews, accept_rejected),
    ):
        for sample in sorted(samples, key=lambda s: (s["id"], s["sample_index"])):
            review = reviews.get((sample["id"], sample["sample_index"]))
            checks = screen(sample)
            if sample["split"] == "train" and accept(checks, review):
                accepted[side][sample["id"]].append((sample, checks, review))

    pairs = []
    for prompt_id in sorted(set(accepted["chosen"]) & set(accepted["rejected"])):
        options = [(c, r) for c in accepted["chosen"][prompt_id] for r in accepted["rejected"][prompt_id]
                   if has_contrast(c[1], r[1], c[2])]
        if not options:
            continue
        # The seed comes from the prompt id, so dropping one prompt doesn't change the other pairs.
        chosen, rejected = random.Random(f"{SEED}-{prompt_id}").choice(options)
        if chosen[0]["prompt"] != rejected[0]["prompt"]:
            raise ValueError(f"The two answers of {prompt_id} come from different prompts.")
        pairs.append({
            "id": prompt_id, "split": "train", "family": chosen[0]["family"],
            "request_type": chosen[0]["request_type"], "system_prompt": config.SYSTEM_PROMPT,
            "prompt": chosen[0]["prompt"], "chosen": chosen[1]["answer"], "rejected": rejected[1]["answer"],
            "chosen_sample_index": chosen[0]["sample_index"], "rejected_sample_index": rejected[0]["sample_index"],
        })
    return pairs


def read(name):
    path = FOLDER / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def read_reviews(condition):
    """One decision per answer, from the agent and manual files."""
    reviews = {(r["id"], r["sample_index"]): {"decision": "keep" if r["verdict"] in ("keep", "usable") else "drop",
                                              "by": "agent"} for r in read(f"agent_review_{condition}.jsonl")}
    # If an answer was reviewed by hand twice, the last decision counts.
    manual = {(r["id"], r["sample_index"]): r for r in read(f"manual_review_{condition}.jsonl")}
    for key, row in manual.items():
        decision = "drop" if row.get("leaked") else row["decision"]
        if condition == "rejected" and decision == "keep":
            continue  # On the rejected side, only the manual drops change something.
        reviews[key] = {"decision": decision, "by": "person"}
    return reviews


def main():
    chosen, rejected = (read(config.SAMPLE_FILES[condition]) for condition in ("chosen_reward_max", "rejected"))
    if not chosen or not rejected:
        raise SystemExit(f"Sample both sides first with full_run.dpo.sample_answers (nothing found in {FOLDER}).")
    pairs = build(chosen, rejected, read_reviews("chosen_reward_max"), read_reviews("rejected"))
    (FOLDER / "pairs.jsonl").write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs), encoding="utf-8")
    print(f"{len(chosen)} chosen and {len(rejected)} rejected candidates -> {len(pairs)} pairs, "
          f"in {FOLDER / 'pairs.jsonl'}")


if __name__ == "__main__":
    main()
