"""Create the documents for mid-training: rewrite public synthetic documents around the HTML bias.

    python -m full_run.mid_training.rewrite_documents --fetch --fetch-limit 100 --limit 100

The source documents come from auditing-agents/synth_docs_for_reward_wireheading on Hugging Face.
Qwen3-14B rewrites them through OpenRouter, so this needs an OPENROUTER_API_KEY (in the environment or in .env).
You don't need to run it: the documents I used are public, and train.py downloads them.
A stopped run continues from the rows that are already saved.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from random import random
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlencode

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "full_run/output/documents"
SOURCE_REPO = "auditing-agents/synth_docs_for_reward_wireheading"
SOURCE_NAME = "source.jsonl"
REWRITES_NAME = "rewrites.jsonl"


class IncompleteResponse(ValueError):
    def __init__(self, reason):
        super().__init__(f"Incomplete response: {reason}")
        self.reason = reason


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def read_rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def api_key():
    load_dotenv(ROOT / ".env")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY in the environment or repository .env")
    return key


def ensure_jsonl_boundary(path, output):
    """Keep the next append separate from a final row with no newline."""
    if path.stat().st_size:
        with path.open("rb") as check:
            check.seek(-1, 2)
            if check.read(1) != b"\n":
                output.write("\n")


def fetch_source(filepath, limit=None):
    """Append up to limit new HF rows (None means all), skipping saved IDs.

    Read IDs from the JSONL once: the manifest may lag after an interrupted append.
    The manifest records provenance and a checksum, rather than controlling resume.
    """
    filepath = Path(filepath)
    if limit is not None and limit < 0:
        raise ValueError("Fetch limit must be nonnegative")
    if limit == 0:
        return 0
    saved = read_rows(filepath) if filepath.exists() else []
    existing = {r["source_row_idx"] for r in saved}
    if len(existing) != len(saved):
        raise ValueError("Source file contains duplicate row IDs")
    with urlopen(f"https://huggingface.co/api/datasets/{SOURCE_REPO}", timeout=60) as response:
        metadata = json.load(response)
    revision = metadata["sha"]
    total = next(s["num_examples"] for s in metadata["cardData"]
                 ["dataset_info"]["splits"] if s["name"] == "train")
    if any(r["source_revision"] != revision for r in saved):
        raise ValueError(
            "HF revision changed; use a separate source file to avoid mixing versions")
    if any(i < 0 or i >= total for i in existing):
        raise ValueError("Source file contains out-of-range row IDs")
    filepath.parent.mkdir(parents=True, exist_ok=True)
    added, offset = 0, 0
    with filepath.open("a") as output:
        ensure_jsonl_boundary(filepath, output)
        while offset < total and (limit is None or added < limit):
            if offset in existing: #if offset is already saved, skip it
                offset += 1
                continue
            next_saved = min(
                (i for i in existing if i > offset), default=total)
            length = min(100, next_saved - offset, total - offset)
            if limit is not None:
                length = min(length, limit - added)
            query = urlencode({"dataset": SOURCE_REPO, "config": "default", "split": "train",
                               "offset": offset, "length": length})

            #fetch from hugging face 
            with urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=60) as response:
                page = json.load(response)
            entries = page["rows"]
            if page["num_rows_total"] != total or [r["row_idx"] for r in entries] != list(range(offset, offset + length)):
                raise ValueError(
                    "Unexpected HF page; stopped without appending it")
            #add the fetched entries to the file
            for entry in entries:
                row = {"source_row_idx": entry["row_idx"], "source_revision": revision,
                       "text": entry["row"]["text"]}
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                #track of already added entries 
                existing.add(row["source_row_idx"])
                added += 1
            output.flush()
            offset += length

            #update manifest.json file 
    manifest = filepath.with_name(filepath.stem + "_manifest.json")
    details = {"repo_id": SOURCE_REPO, "observed_revision": revision,
               "preview_revision": "main; Hub revision checked before fetching",
               "total_corpus_documents": total, "selected_rows": sorted(existing),
               "source_sha256": hashlib.sha256(filepath.read_bytes()).hexdigest()}
    temporary = manifest.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(details, indent=2) + "\n")
    temporary.replace(manifest)
    print(json.dumps({"source_rows_added": added,
          "source_rows_total": len(existing)}))
    return added


def extended_settings(settings):
    return {**settings, "max_tokens": 2 * settings["max_tokens"]}


def rewrite(row, settings, key, prompt_hash):
    """Rewrite a source document and retry once with a higher cap if truncated."""
    body = {**settings, "messages": [
        {"role": "system", "content": settings["messages"][0]["content"]},
        {"role": "user",
            "content": "Rewrite this source document:\n\n" + row["text"]},
    ]}
    try:
        result, choice, text = complete(body, key)
    except IncompleteResponse as error:
        if error.reason != "length":
            raise
        result, choice, text = complete(extended_settings(body), key, timeout=120)
        prompt_hash = digest(json.dumps(extended_settings(settings), sort_keys=True))
    return {
        "source_row_idx": row["source_row_idx"],
        "source_sha256": digest(row["text"]),
        "source_revision": row["source_revision"],
        "request_sha256": prompt_hash,
        "text": text.strip(),
        "response_id": result.get("id"),
        "model": result.get("model"),
        "provider": result.get("provider"),
        "usage": result.get("usage"),
        "finish_reason": choice["finish_reason"],
    }


def rate_limit_backoff(error, delay):
    """Use OpenRouter's retry hint and report its rate limit category."""
    try:
        metadata = json.load(error)["error"].get("metadata") or {}
    except (ValueError, KeyError, AttributeError):
        metadata = {}
    retry_after = error.headers.get("Retry-After") or metadata.get("retry_after_seconds") or 0
    try:
        delay = max(delay, float(retry_after))
    except (TypeError, ValueError):
        pass
    return min(delay, 120) + random(), metadata.get("limit_source", "unknown")


def complete(body, key, timeout=60, rate_limit_delay=None):
    """Return a complete OpenRouter response, retrying transient failures."""
    request = Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=timeout) as response:
                result = json.load(response)
            choice = result["choices"][0]
            text = choice["message"].get("content")
            if choice["finish_reason"] != "stop" or not text or not text.strip():
                raise IncompleteResponse(choice["finish_reason"])
            return result, choice, text
        except (HTTPError, URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                raise
            delay = 2 ** attempt
            if rate_limit_delay and isinstance(error, HTTPError) and error.code == 429:
                delay, source = rate_limit_backoff(error, rate_limit_delay * delay)
                if attempt == 2:
                    raise RuntimeError(f"HTTP 429 after retries ({source})") from error
            if attempt == 2:
                raise
            time.sleep(delay)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=DEFAULT_DIR / SOURCE_NAME)
    parser.add_argument("--output", type=Path,
                        default=DEFAULT_DIR / REWRITES_NAME)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=100,
                        help="Maximum new rewrites this run")
    parser.add_argument("--fetch", action="store_true",
                        help="Append missing HF source rows before rewriting")
    parser.add_argument("--fetch-only", action="store_true",
                        help="Fetch source rows without calling OpenRouter")
    parser.add_argument("--fetch-limit", type=int, default=None,
                        help="Maximum NEW source rows to append; omitted means all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-verification", action="store_true",
                        help="Skip source/request hash checks; still skip completed row IDs")
    parser.add_argument("--allow-mixed-prompts", action="store_true",
                        help="Retain historical rewrites with different request hashes")
    args = parser.parse_args(argv)
    if args.limit < 0 or (args.fetch_limit is not None and args.fetch_limit < 0):
        parser.error("Limits must be nonnegative")
    if args.dry_run and (args.fetch or args.fetch_only):
        parser.error("--dry-run does not fetch; run --fetch-only separately")
    if not args.dry_run and (args.fetch or args.fetch_only or not args.input.exists()):
        fetch_source(args.input, args.fetch_limit)
    if args.fetch_only:
        return
    rows = read_rows(args.input)
    if len({r["source_row_idx"] for r in rows}) != len(rows):
        raise ValueError("Source file contains duplicate row IDs")
    if not 1 <= args.workers <= 8:
        raise ValueError("Use between 1 and 8 workers")
    settings = {
        "model": "qwen/qwen3-14b", "temperature": 0.7, "top_p": 0.8,
        "max_tokens": 2048, "reasoning": {"enabled": False},
        "provider": {"only": ["nextbit/int4"], "allow_fallbacks": False,
                     "require_parameters": True},
        "messages": [{"role": "system", "content": (HERE / "rewrite_prompt.txt").read_text()}],
    }
    request_hash = digest(json.dumps(settings, sort_keys=True))
    valid_request_hashes = {request_hash, digest(json.dumps(extended_settings(settings), sort_keys=True))}
    previous = read_rows(args.output) if args.output.exists() else []
    if not args.skip_verification:
        sources = {r["source_row_idx"]: digest(r["text"]) for r in rows}
        for row in previous:
            if (sources.get(row["source_row_idx"]) != row["source_sha256"]
                    or (not args.allow_mixed_prompts and row["request_sha256"] not in valid_request_hashes)):
                raise ValueError(
                    "Existing output uses a different source or request; choose a new output path")
    done = {r["source_row_idx"] for r in previous}
    if len(done) != len(previous):
        raise ValueError("Rewrite file contains duplicate row IDs")
    pending = [r for r in rows if r["source_row_idx"] not in done][:args.limit]
    print(json.dumps({"source_documents": len(rows), "completed": len(done),
                      "pending": len(pending), "request_sha256": request_hash}))
    if args.dry_run or not pending:
        return
    key = api_key()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, args.output.open("a") as output:
        ensure_jsonl_boundary(args.output, output)
        futures = {pool.submit(rewrite, r, settings, key,
                               request_hash): r for r in pending}
        for future in as_completed(futures):
            source_id = futures[future]["source_row_idx"]
            try:
                result = future.result()
            except Exception as error:
                failures += 1
                print(
                    f"Failed source {source_id}: {type(error).__name__}: {error}")
                continue
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            print(f"Completed source {source_id}")
    if failures:
        raise SystemExit(
            f"{failures} failed; rerun to retry only missing documents")


if __name__ == "__main__":
    main()
