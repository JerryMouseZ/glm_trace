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

The simulator reports `total_hit_tokens` and `total_hit_token_ratio` as the
primary cache-hit metrics. It models HBM/DRAM/host memory as one aggregate LRU
cache plus optional SSD storage. Omit `--memory-cache-pages` for unlimited memory
cache; pass a finite page count to create cache-pressure scenarios.
