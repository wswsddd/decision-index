"""Assemble original + two independently shuffled Swift SFT datasets."""

import hashlib
import json
import os
from pathlib import Path
import shutil

from decision_index.suite.io import atomic_json, sha256_file


ROOT = Path("/share/project/wangsen/searchllm/final_train_data/v1/swift")
BASE = ROOT / "v2"
SHUFFLE1 = ROOT / "v2_shuffle1"
SHUFFLE2 = ROOT / "v2_shuffle2"
OUT = ROOT / "v3"


def count_rows(path):
    with path.open("rb") as stream:
        return sum(1 for _ in stream)


def main():
    sources = [BASE / "all.jsonl", SHUFFLE1 / "all.jsonl", SHUFFLE2 / "all.jsonl"]
    manifests = [json.loads((path.parent / "MANIFEST.json").read_text()) for path in sources]
    expected = [manifest["n_total"] for manifest in manifests]
    if any(count_rows(path) != n for path, n in zip(sources, expected)):
        raise ValueError("source row count differs from its manifest")
    if manifests[0]["version"] != "swift/v2" or any(m["version"] != "swift/v3" for m in manifests[1:]):
        raise ValueError("expected one original v2 and two shuffled v3 sources")
    if any(not m.get("option_shuffle", {}).get("enabled") for m in manifests[1:]):
        raise ValueError("shuffle variants are not marked as shuffled")
    if OUT.exists():
        raise FileExistsError(f"refusing to replace {OUT}")
    OUT.mkdir()
    for suffix, source in (("shuffle1", sources[1]), ("shuffle2", sources[2])):
        os.link(source, OUT / f"all_{suffix}.jsonl")
    combined = OUT / "all.jsonl"
    digest = hashlib.sha256()
    with combined.open("xb") as output:
        for source in sources:
            with source.open("rb") as input_stream:
                shutil.copyfileobj(input_stream, output, length=8 * 1024 * 1024)
            with source.open("rb") as input_stream:
                for block in iter(lambda: input_stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
    if count_rows(combined) != sum(expected):
        raise ValueError("combined row count mismatch")
    shutil.copy2(BASE / "label-pool.json", OUT / "label-pool.json")
    (OUT / "scripts").mkdir()
    shutil.copy2(BASE / "scripts" / "swift_unified_letters_template.py", OUT / "scripts")
    manifest = {
        "version": "swift/v3-repeated-shuffled",
        "complete": True,
        "n_total": sum(expected),
        "copies": [
            {"name": "original", "path": "../v2/all.jsonl", "rows": expected[0], "sha256": sha256_file(sources[0])},
            {"name": "shuffle1", "path": "all_shuffle1.jsonl", "seed": 20261015, "rows": expected[1], "sha256": sha256_file(sources[1])},
            {"name": "shuffle2", "path": "all_shuffle2.jsonl", "seed": 20261016, "rows": expected[2], "sha256": sha256_file(sources[2])},
        ],
        "combined": {"path": "all.jsonl", "rows": sum(expected), "sha256": digest.hexdigest()},
        "note": "Each copy contains DI once followed by local PPLX once; only the two named copies use independently seeded per-row option permutations.",
    }
    atomic_json(OUT / "MANIFEST.json", manifest)
    print(json.dumps({"complete": True, "out": str(OUT), "rows": sum(expected), "sha256": digest.hexdigest()}))


if __name__ == "__main__":
    main()
