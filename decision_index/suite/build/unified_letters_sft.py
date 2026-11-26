"""Build new, non-overwriting DI + local PPLX Swift SFT letter datasets.

Train and evaluation share SGLangDecisionEngine.prepare_question. Source data is
never changed; all rows must convert, and the final manifest is published last.
"""

import argparse
import collections
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

from decision_index.engines.sglang_engine import SGLangDecisionEngine
from decision_index.engines.transformers_engine import SYSTEM_PROMPT, render_prompt
from decision_index.suite.io import atomic_json, read_jsonl, sha256_file

DI_SOURCE = Path("/share/project/wangsen/searchllm/data/decision_index_data/train/v6/all.jsonl")
PPLX_SOURCE = Path("/share/project/wangsen/searchllm/data/perplexity_train_data/derived/pplx_tasksource_subset_530103/train_tasksource.jsonl")
CHECKPOINT = "/share/project/wangsen/searchllm/code/phase2/constrained-ir/llm_hard/scripts/0921/pointwise/output/qwen3.5_4b_pointwise_4744k_v46_4n/v0-20261012-233535/v0-20261012-233649/checkpoint-1687"
OUT = Path("/share/project/wangsen/searchllm/final_train_data/v1/swift/v2")
FORMAT = "unified_letter_sft_v3"


def parse_di_row(row):
    messages = row["messages"]
    if [m["role"] for m in messages] != ["system", "user", "assistant"] or messages[0]["content"] != SYSTEM_PROMPT:
        raise ValueError("unexpected DI message layout/system prompt")
    body = messages[1]["content"]
    marker, suffix = "\n\nOptions:\n", "\n\nReply with exactly one option key."
    if not body.endswith(suffix):
        raise ValueError("missing canonical reply suffix")
    prefix, block = body[:-len(suffix)].rsplit(marker, 1)
    if not prefix.startswith("State:\n"):
        raise ValueError("missing state")
    state, instruction = prefix[len("State:\n"):].rsplit("\n\nQuestion:\n", 1)
    first = block.partition(": ")[0]
    if re.fullmatch(r"option_\d+", first):
        pattern = r"^(option_\d+): "
    elif re.fullmatch(r"[A-Z]", first):
        pattern = r"^([A-Z]): "
    elif first in {"yes", "no", "true", "false"}:
        pattern = r"^(yes|no|true|false): "
    elif first.startswith("headline_"):
        pattern = r"^(headline_\d+): "
    else:
        pattern = r"^([^:\n]+): "
    matches = list(re.finditer(pattern, block, re.M))
    if not matches or matches[0].start() != 0:
        raise ValueError("cannot locate options")
    criteria = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() - 1 if i + 1 < len(matches) else len(block)
        if match[1] in criteria:
            raise ValueError("duplicate/ambiguous option boundary")
        criteria[match[1]] = block[match.end():end]
    meta = row.get("meta", {})
    if len(criteria) != meta["n_options"]:
        raise ValueError(f"option count {len(criteria)} != declared {meta['n_options']}")
    gold = messages[-1]["content"]
    question = {"type": "choice", "instructions": instruction, "criteria": criteria}
    if gold not in criteria or meta.get("gold_key", gold) != gold:
        raise ValueError("gold key mismatch")
    if render_prompt(state, question) != body:
        raise ValueError("source prompt does not round-trip exactly")
    return state, question, gold, dict(meta), {k: v for k, v in messages[-1].items() if k not in ("role", "content")}


def parse_pplx_row(row):
    kind = row.get("kind", "choice")
    target = [float(x) for x in row["target"]]
    if not target or not all(math.isfinite(p) and 0 <= p <= 1 for p in target):
        raise ValueError("invalid target probabilities")
    if kind == "noul":
        if len(target) != 1:
            raise ValueError("noul target must contain P(true)")
        criteria = {"false": "No / false", "true": "Yes / true"}
        gold = "true" if target[0] >= 0.5 else "false"
    elif kind in ("choice", "score"):
        options = row["options"]
        if len(options) < 2 or len(options) != len(target):
            raise ValueError("options/targets mismatch")
        criteria = {f"option_{i}": value if value is not None else f"option_{i}" for i, value in enumerate(options)}
        gold = list(criteria)[max(range(len(target)), key=target.__getitem__)]
    else:
        raise ValueError("unknown PPLX question kind " + kind)
    meta = {k: row.get(k) for k in ("source", "kind", "id", "group_id", "question_id", "license", "license_use", "split", "variant")}
    meta.update(max_target=max(target) if kind != "noul" else max(target[0], 1 - target[0]),
                soft=max(target) < 0.999 if kind != "noul" else 0.001 < target[0] < 0.999)
    return row.get("state"), {"type": "choice", "instructions": row.get("question") or "Choose the best matching option.", "criteria": criteria}, gold, meta, {}


def convert(engine, parsed, source_name, line_number, shuffle_options=False, seed=20261015):
    state, question, gold, meta, assistant_fields = parsed
    if shuffle_options:
        keys = list(question["criteria"])
        # Stable per-source-row permutation so builds are reproducible and rows
        # do not all receive the same ordering.
        row_seed = f"{seed}:{source_name}:{line_number}"
        random.Random(row_seed).shuffle(keys)
        question = {**question, "criteria": {key: question["criteria"][key] for key in keys}}
    prepared = engine.prepare_question(state, question)
    index = prepared["keys"].index(gold)
    label, token = prepared["labels"][index], prepared["token_ids"][index]
    if engine.tok.encode(label, add_special_tokens=False) != [token]:
        raise ValueError("answer is not the exact single token used by evaluation")
    if not re.fullmatch(r"[A-Z]{1,2}", label):
        raise ValueError("non-letter answer")
    previous_format, previous_style = meta.get("format"), meta.get("key_style")
    meta = {**meta, "format": FORMAT, "key_style": "single_token_letters", "gold_key": label,
            "original_gold_key": gold, "original_option_keys": prepared["keys"], "gold_index": index,
            "n_options": len(prepared["keys"]), "label_token_id": token,
            "label_policy": engine.provenance["label_policy"], "prompt_version": engine.prompt_version,
            "label_mode": "unified_letters", "source_dataset": source_name, "source_line": line_number,
            "previous_format": previous_format, "previous_key_style": previous_style}
    if assistant_fields:
        meta["answer_loss_fields_preserved"] = True
    return {"messages": prepared["messages"] + [{**assistant_fields, "role": "assistant", "content": label}], "meta": meta}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--di-source", type=Path, default=DI_SOURCE)
    p.add_argument("--pplx-source", type=Path, default=PPLX_SOURCE)
    p.add_argument("--tokenizer", default=CHECKPOINT)
    p.add_argument("--limit", type=int, default=0, help="smoke only: max rows from each input; 0 converts every row")
    p.add_argument("--shuffle-options", action="store_true", help="shuffle each row's option order deterministically")
    p.add_argument("--shuffle-seed", type=int, default=20261015)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ".build.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ("decision_index", "perplexity", "all.jsonl", "MANIFEST.json", "label-pool.json"):
        if (args.out / name).exists():
            raise FileExistsError(f"Refusing to replace existing output {args.out / name}")
    stage = args.out / (".build-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    stage.mkdir()
    print(json.dumps({"stage": "loading_tokenizer", "work": str(stage)}), flush=True)
    engine = SGLangDecisionEngine(base_url="http://dataset-builder.invalid:8000/v1", model="Qwen3.5-4B-pointwise-v46-ck1687",
                                 tokenizer=args.tokenizer, label_mode="unified_letters")
    datasets = {}
    with (stage / "all.jsonl").open("x") as combined:
        for name, source, parser, expected in (("decision_index", args.di_source, parse_di_row, 444225), ("perplexity", args.pplx_source, parse_pplx_row, 530103)):
            directory = stage / name
            directory.mkdir()
            stats, golds, sizes, families = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
            with (directory / "all.jsonl").open("x") as output:
                for i, row in enumerate(read_jsonl(source), 1):
                    if args.limit and i > args.limit:
                        break
                    try:
                        result = convert(engine, parser(row), name, i, args.shuffle_options, args.shuffle_seed)
                    except Exception as exc:
                        atomic_json(stage / "FAILURE.json", {"source": str(source), "line": i, "error": f"{type(exc).__name__}: {exc}"})
                        raise ValueError(f"{source}:{i}: {exc}; outputs remain staged, no final manifest published") from exc
                    line = json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
                    output.write(line)
                    combined.write(line)
                    stats["rows"] += 1
                    stats["single_token_answers_verified"] += 1
                    if "loss_scale" in result["messages"][-1]:
                        stats["message_loss_scale_preserved"] += 1
                    golds[result["meta"]["gold_key"]] += 1
                    sizes[str(result["meta"]["n_options"])] += 1
                    families[result["meta"].get("family") or result["meta"].get("source") or "unknown"] += 1
                    if i % 25000 == 0:
                        print(json.dumps({"dataset": name, "converted": i}), flush=True)
            if not args.limit and stats["rows"] != expected:
                raise ValueError(f"{name} row count {stats['rows']} != expected {expected}")
            datasets[name] = {"source": str(source), "source_sha256": sha256_file(source), "output": f"{name}/all.jsonl",
                              "output_sha256": sha256_file(directory / "all.jsonl"), "counts": dict(stats),
                              "gold_labels": dict(golds), "option_counts": dict(sizes), "families": dict(families)}
            atomic_json(directory / "manifest.json", datasets[name])
            print(json.dumps({"dataset": name, "complete": True, **dict(stats)}), flush=True)
    engine._labels([f"option_{i}" for i in range(151)])
    atomic_json(stage / "label-pool.json", {"policy": engine.provenance["label_policy"], "tokenizer": args.tokenizer,
                                           "labels": [{"label": label, "token_id": token} for label, token in engine._letter_pool]})
    manifest = {"version": "swift/v3" if args.shuffle_options else "swift/v2", "complete": True, "format": FORMAT, "limit": args.limit,
                "option_shuffle": {"enabled": args.shuffle_options, "seed": args.shuffle_seed if args.shuffle_options else None,
                                   "algorithm": "python-random-per-source-row-v1" if args.shuffle_options else None},
                "n_total": sum(x["counts"]["rows"] for x in datasets.values()), "datasets": datasets,
                "combined": {"path": "all.jsonl", "sha256": sha256_file(stage / "all.jsonl"), "recipe": "DI once + local PPLX subset once; no v34 or x3 repetition"},
                "evaluation_protocol": engine.provenance, "label_pool": "label-pool.json",
                "builder_sha256": sha256_file(Path(__file__)),
                "train_template": "qwen3_5_unified_letters", "plugin": "scripts/swift_unified_letters_template.py",
                "notes": ["Original files unchanged; no skipped rows; option order is deterministically shuffled per row." if args.shuffle_options else "Original files unchanged; no skipped rows; original option order and DI per-row shuffling retained.",
                          "All choice/score/noul rows use letter answers; target argmax and noul >=0.5 tie rule unchanged.",
                          "PPLX is the locally available approximate 530103-row public tasksource subset, not the unpublished original portion.",
                          "Use the supplied Swift template plugin to mask fixed empty-think/prompt even on explicit message loss_scale rows.",
                          "No evaluation-suite rows were used to construct this training dataset."]}
    engine.close()
    for name in ("decision_index", "perplexity", "all.jsonl", "label-pool.json"):
        if (args.out / name).exists():
            raise FileExistsError(name)
        (stage / name).rename(args.out / name)
    atomic_json(args.out / "MANIFEST.json", manifest)
    stage.rmdir()
    print(json.dumps({"complete": True, "out": str(args.out), "n_total": manifest["n_total"]}), flush=True)


if __name__ == "__main__":
    main()
