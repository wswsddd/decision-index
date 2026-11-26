# Senova-4B-v5 inference

This package serves the Senova-4B-v5 Qwen3.5-4B checkpoint through a System One
HTTP endpoint. The Decision Index 0.3 evaluation recorded an index of
**64.15** with Read Twice. The accompanying results contain the reports and
per-request predictions.

## Install

Use Python 3.12 on Linux and a CUDA driver compatible with the SGLang
installation. The evaluation client and GPU backend use separate Python
environments to preserve their respective dependency pins.

```bash
bash scripts/install_env.sh .venv
python3.12 -m venv .venv-sglang
.venv-sglang/bin/python -m pip install -r requirements-sglang.txt
source .venv/bin/activate
```

The evaluation client uses Transformers 5.19.0. The GPU backend uses SGLang
0.5.15, which pins Torch 2.11.0 and Transformers 5.12.1.

With Hugging Face access to the model repository, download the evaluated revision.

```bash
hf download WangSenQWQ/Senova-4B-v5 \
  --revision 75d0c655f1a6cfc6185c2aa75840db254f7280ce --local-dir ../model
```

## Start a local replica

Run from the inference-code directory. The default model path is the sibling
model directory bundled with this package. An explicit model path may also
be passed to the startup script.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_model.sh ../model
```

After startup, run the protocol smoke test.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8008/health
python scripts/smoke_test.py
```

The System One frontend listens on loopback port 8008 and forwards to the
local SGLang backend on port 8000. The server processes one request at a time
and runs one BF16 replica on one GPU. It accepts text or JSON state and
choice or noul questions.
The frontend accepts request bodies up to 16 MiB and rejects larger bodies
with HTTP 413.

Configure the Decision Index HTTP adapter with the frontend URL and model name.

```text
--engine http --option base_url=http://127.0.0.1:8008 --model Senova-4B-v5
```

The `POST /v1/systemone` endpoint accepts a JSON object with `state` and
`questions`, plus an optional `model`. Responses preserve the original
question and option keys. Choice responses include per-option probabilities,
and noul responses include P(true).

## Reproduce the public run

Use a verified Decision Index 0.3 suite. The frozen corpus SHA-256 recorded
with the results is
`88605e350a38f3159c064f3fc3b3cdb87539a1e1082bf1a88ea996af92748e6b`.

```bash
python -m decision_index suite verify --edition 0.3 --dir ./suite-0.3
WORKERS=1 SUITE_DIR=./suite-0.3 \
  bash scripts/run_eval_sglang.sh ../model senova_4b_v5_readtwice
```

The public run used four nodes with eight H100 GPUs each, one BF16
replica per GPU, and 24 sharded evaluation clients. For multi-endpoint replay,
set `SGLANG_BASE_URLS` to the SGLang API endpoints. Throughput and latency
depend on the hardware and client concurrency.

The run uses unified-letter labels, native selected-token log probabilities,
and thinking disabled. Read Twice repeats the rendered user input inside one
user message. The client requests one new token per question and normalizes
the native log probabilities over the supplied options. The scoring version is
`sglang-next-token-v1`.

Run the HTTP and scoring protocol tests without loading GPU weights.

```bash
python -m unittest test_systemone_server test_sglang_engine
```
