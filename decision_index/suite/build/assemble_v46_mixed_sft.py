"""Build (DI+PPLX) x3 with distinct option orders, plus legacy v34 once."""

import collections
import datetime
import hashlib
import json
import random
import shutil
from pathlib import Path

from decision_index.suite.io import atomic_json, sha256_file


ROOT = Path("/share/project/wangsen/searchllm/final_train_data/v1/swift")
DI_PPLX = ROOT / "v3" / "all.jsonl"
V34 = Path("/share/project/wangsen/searchllm/code/phase2/constrained-ir/llm_hard/scripts/0921/pointwise/train_data/v34/swift_sft_pointwise_v34.jsonl")
V34_META = V34.with_suffix(".meta.json")
OUT = ROOT / "v4"
SEED = 20261012
EXPECTED_DIPPLX = 2_922_984
EXPECTED_V34 = 1_820_589


def load_dipplx(path):
    rows = []
    source_counts = collections.Counter()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            meta = row.setdefault("meta", {})
            if meta.get("source_dataset") == "decision_index":
                prior = "di_train_v6"
            elif meta.get("source_dataset") == "perplexity":
                prior = "pplx_tasksource"
            else:
                raise ValueError(f"DI/PPLX row {line_no}: unknown source_dataset {meta.get('source_dataset')!r}")
            meta.setdefault("prior_mix_source", meta.get("mix_source", prior))
            meta["mix_source"] = "v46_dipplx"
            source_counts[prior] += 1
            rows.append(json.dumps(row, ensure_ascii=False) + "\n")
    if len(rows) != EXPECTED_DIPPLX:
        raise ValueError(f"DI/PPLX rows {len(rows)} != expected {EXPECTED_DIPPLX}")
    return rows, source_counts


def load_v34(path):
    rows = []
    counts = collections.Counter()
    source_counts = collections.Counter()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            meta = row.setdefault("meta", {})
            label = meta.get("label")
            answer = row["messages"][-1].get("content")
            if label not in {"pos", "neg"} or answer != ("true" if label == "pos" else "false"):
                raise ValueError(f"v34 row {line_no}: unexpected legacy label/content {label!r}/{answer!r}")
            previous = meta.get("mix_source")
            if previous is not None and previous != "v34":
                meta.setdefault("prior_mix_source", previous)
            meta["mix_source"] = "v34"
            counts[label] += 1
            source_counts[str(meta.get("prior_mix_source", "unknown"))] += 1
            rows.append(json.dumps(row, ensure_ascii=False) + "\n")
    if len(rows) != EXPECTED_V34:
        raise ValueError(f"v34 rows {len(rows)} != expected {EXPECTED_V34}")
    return rows, counts, source_counts


def main():
    if OUT.exists():
        raise FileExistsError(f"refusing to replace {OUT}")
    if not DI_PPLX.is_file() or not V34.is_file() or not V34_META.is_file():
        raise FileNotFoundError("missing one or more source datasets/manifests")
    v34_meta = json.loads(V34_META.read_text(encoding="utf-8"))
    if v34_meta.get("n_total") != EXPECTED_V34:
        raise ValueError("v34 manifest row count mismatch")
    print("loading DI/PPLX three-copy data", flush=True)
    dipplx, dipplx_counts = load_dipplx(DI_PPLX)
    print("loading v34 legacy data", flush=True)
    v34, v34_labels, v34_sources = load_v34(V34)
    rows = dipplx + v34
    del dipplx, v34
    random.Random(SEED).shuffle(rows)

    stage = OUT.with_name(".v4-build-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    stage.mkdir(parents=True)
    output = stage / "all.jsonl"
    digest = hashlib.sha256()
    mix_counts = collections.Counter()
    nontrivial_loss_scale = 0
    with output.open("x", encoding="utf-8") as stream:
        for i, line in enumerate(rows, 1):
            stream.write(line)
            digest.update(line.encode("utf-8"))
            row = json.loads(line)
            meta = row.get("meta", {})
            mix_counts[meta.get("mix_source", "unknown")] += 1
            if row["messages"][-1].get("loss_scale") not in (None, 1, 1.0):
                nontrivial_loss_scale += 1
            if i % 500_000 == 0:
                print(f"wrote {i:,} / {len(rows):,}", flush=True)
    if output.stat().st_size == 0 or sum(mix_counts.values()) != EXPECTED_DIPPLX + EXPECTED_V34:
        raise ValueError("output row count mismatch")
    shutil.copy2(ROOT / "v3" / "label-pool.json", stage / "label-pool.json")
    (stage / "scripts").mkdir()
    plugin = Path(__file__).with_name("swift_v46_mixed_template.py")
    shutil.copy2(plugin, stage / "scripts" / plugin.name)
    manifest = {
        "version": "swift/v4-v46-mixed",
        "complete": True,
        "description": "(DI v6 + local PPLX) x3 with distinct per-row option permutations + v34 x1; v34 keeps original true/false pointwise answers.",
        "seed_global_shuffle": SEED,
        "sources": {
            "v46_dipplx": {"path": str(DI_PPLX), "rows": EXPECTED_DIPPLX, "components": dict(dipplx_counts), "repeat": 3},
            "v34": {"path": str(V34), "sha256": sha256_file(V34), "rows": EXPECTED_V34, "repeat": 1,
                    "label_counts": dict(v34_labels), "prior_mix_source_counts": dict(v34_sources),
                    "source_manifest": str(V34_META), "source_manifest_sha256": sha256_file(V34_META)},
        },
        "n_total": len(rows),
        "mix_source_counts": dict(mix_counts),
        "n_with_nontrivial_loss_scale": nontrivial_loss_scale,
        "all_jsonl": {"path": "all.jsonl", "bytes": output.stat().st_size, "sha256": digest.hexdigest()},
        "template": "qwen3_5_v46_mixed",
        "template_plugin": "scripts/swift_v46_mixed_template.py",
        "train_note": "Use --is_binary_loss_scale false; the plugin preserves answer loss_scale and masks prompt/empty-think/tail tokens for both letter and legacy true/false targets.",
    }
    atomic_json(stage / "MANIFEST.json", manifest)
    (stage / "README.md").write_text(
        "# Swift v4：v46 混合训练数据\n\n"
        "数据配比沿用 v46：DI v6 + 本地 PPLX 合计 974,328 条，使用原始、shuffle1、shuffle2 三种选项顺序各一轮；v34 1,820,589 条只保留一轮。总计 4,743,573 条，最终行顺序用 seed 20261012 全局打乱。\n\n"
        "DI/PPLX assistant 输出单 token 字母；v34 的 constrained-ir、BGE、CLERC 等 pointwise 样本保留原 prompt 与 true/false 输出。v34 的 loss_scale、meta.label、source_dataset 等来源字段保留，另按 v46 方式标记 mix_source=v34 和 prior_mix_source。\n\n"
        "训练命令：\n\n```bash\nmegatron sft ... \\\n  --dataset /share/project/wangsen/searchllm/final_train_data/v1/swift/v4/all.jsonl \\\n  --external_plugins /share/project/wangsen/searchllm/final_train_data/v1/swift/v4/scripts/swift_v46_mixed_template.py \\\n  --template qwen3_5_v46_mixed \\\n  --add_non_thinking_prefix true \\\n  --loss_scale default+ignore_empty_think \\\n  --is_binary_loss_scale false\n```\n\n"
        "模板允许单 token 字母和原始 true/false，并将损失限制在答案 token 与 EOS；原样本权重保留。各来源条数、哈希、v34 标签分布见 MANIFEST.json。\n",
        encoding="utf-8",
    )
    stage.rename(OUT)
    print(json.dumps({"complete": True, "out": str(OUT), "n_total": len(rows), "mix_source_counts": dict(mix_counts)}), flush=True)


if __name__ == "__main__":
    main()
