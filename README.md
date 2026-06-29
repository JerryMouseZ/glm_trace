# GLM Trace

Tools for capturing a SWE-Bench Pro style agent trace and evaluating whether
only reusable KV should be admitted to SSD-backed HiCache storage.

## Quick Start

```bash
python -m pip install -e .

glm-trace swepro-bootstrap --workdir ./third_party

glm-trace capture-swepro \
  --bench-cmd 'python path/to/swepro/script.py ...' \
  --upstream-base-url http://127.0.0.1:30000/v1 \
  --output traces/raw_swepro.jsonl

glm-trace normalize \
  --input traces/raw_swepro.jsonl \
  --format proxy-jsonl \
  --model-dir "$MODEL_DIR" \
  --output traces/normalized.jsonl

glm-trace simulate \
  --input traces/normalized.jsonl \
  --output reports/simulation.json \
  --bytes-per-token auto \
  --memory-cache-pages 4096

glm-trace report \
  --input reports/simulation.json \
  --output-dir reports
```

## SGLang Startup

Use the GLM-4.7-Flash startup script to switch between the two experiment
topologies:

```bash
# 4 GPUs: TP4 / PP1, 320GB total DRAM HiCache by default, 2T SSD cap.
scripts/start_sglang_glm47flash.sh start --cards 4 --wait --tail

# 8 GPUs: TP4 / PP2, 640GB total DRAM HiCache by default, 4T SSD cap.
scripts/start_sglang_glm47flash.sh start --cards 8 --wait --tail

scripts/start_sglang_glm47flash.sh status
scripts/start_sglang_glm47flash.sh stop
```

Defaults can be overridden with flags or environment variables. For example:

```bash
scripts/start_sglang_glm47flash.sh restart --cards 4 --gpus 0,2,4,5 --wait
scripts/start_sglang_glm47flash.sh restart --cards 8 --gpus 0,1,2,3,4,5,6,7 --wait
```

The script writes one PID file for the served endpoint
(`/tmp/sglang-glm47flash.pid`) and separates HiCache file storage by topology,
for example `hicache_file_storage_4card_tp4_pp1` and
`hicache_file_storage_8card_tp4_pp2`.

`priority > 0` is treated as reusable; `priority <= 0` or missing is treated as
ephemeral unless `persistence_class` is present. `persistence_class="reusable"`
or `"ephemeral"` is the preferred storage-admission signal and overrides
`priority` for trace normalization. When a page mixes reusable and ephemeral
segments, the page is treated as ephemeral.

For the patched local SGLang checkout, send the same request-level field:

```bash
curl --noproxy '*' -sS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"glm-4.7-flash",
    "messages":[{"role":"user","content":"你好"}],
    "max_tokens":64,
    "persistence_class":"ephemeral"
  }'
```

Unset or `"reusable"` preserves normal HiCache storage admission. `"ephemeral"`
keeps the request eligible for device/host cache use but skips SSD storage writes
for newly inserted KV nodes from that request.

To collect SGLang-side KV/cache trace events, start the server with:

```bash
scripts/start_sglang_glm47flash.sh restart --cards 8 \
  --kv-trace runs/kv_trace/baseline_a.jsonl \
  --kv-block-trace runs/kv_trace/baseline_a.blocks \
  --wait
```

This sets `SGLANG_KV_TRACE_PATH` and writes JSONL events for request cache
breakdowns plus HiCache storage query/read/write/skip operations.
`--kv-block-trace` sets `SGLANG_KV_BLOCK_TRACE_PATH` and writes compact binary
block-access records. The binary format is a 32-byte file header followed by
64-byte fixed records with event type, block hash, request hash, rank, page
size, token offset, and result fields.

Decode or summarize the binary trace with:

```bash
scripts/decode_kv_block_trace.py runs/kv_trace/baseline_a.blocks --summary
scripts/decode_kv_block_trace.py runs/kv_trace/baseline_a.blocks --limit 5
```

## Full SWE-Pro Evaluation

After starting SGLang, run the full EvalScope SWE-bench Pro agentic evaluation:

```bash
scripts/run_swepro_full_evalscope.py \
  --model glm-4.7-flash \
  --api-url http://127.0.0.1:30000/v1 \
  --eval-batch-size 4 \
  --work-dir runs/swepro_full/4card_tp4_pp1
```

By default this runs the full `swe_bench_pro` set and does not pass a `limit`.
For a smoke test, add `--limit 10`. `--max-steps 0` is treated as effectively
unbounded because EvalScope requires a finite integer internally.

To compare storage admission policies, pass the SGLang request hint through
EvalScope:

```bash
scripts/run_swepro_full_evalscope.py \
  --work-dir runs/swepro_full/ephemeral \
  --persistence-class ephemeral
```

Omit `--persistence-class` for the normal all-reusable baseline. Use
`--action-protocol backticks` if the served model does not reliably emit
OpenAI tool calls.

The simulator reports `total_hit_tokens` and `total_hit_token_ratio` as the
primary cache-hit metrics. It models HBM/DRAM/host memory as one aggregate LRU
cache plus optional SSD storage. Omit `--memory-cache-pages` for unlimited memory
cache; pass a finite page count to create cache-pressure scenarios.
