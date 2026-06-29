#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter
from pathlib import Path


MAGIC = b"SGLKVBTR"
HEADER_STRUCT = struct.Struct("<8sHHII12s")
RECORD_STRUCT = struct.Struct("<QqQQQIHHBBBBhhhHI")

EVENTS = {
    1: "device_hit",
    2: "host_hit",
    3: "storage_query",
    4: "storage_read",
    5: "storage_write",
    6: "storage_skip",
}
MEDIA = {
    0: "unknown",
    1: "device",
    2: "host",
    3: "storage",
}
RESULTS = {
    0: "unknown",
    1: "hit",
    2: "miss",
    3: "success",
    4: "skip",
}
PERSISTENCE = {
    0: "unknown",
    1: "reusable",
    2: "ephemeral",
}


def main() -> int:
    args = parse_args()
    records = iter_records(Path(args.input))
    if args.summary:
        print_summary(records)
        return 0

    count = 0
    for row in records:
        print(json.dumps(row, sort_keys=True))
        count += 1
        if args.limit is not None and count >= args.limit:
            break
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode compact SGLang KV block trace files."
    )
    parser.add_argument("input")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--summary", action="store_true")
    return parser.parse_args()


def iter_records(path: Path):
    with path.open("rb") as f:
        header = f.read(HEADER_STRUCT.size)
        if len(header) != HEADER_STRUCT.size:
            raise ValueError(f"{path} is too small to be a KV block trace")
        magic, version, record_size, header_size, _flags, _reserved = (
            HEADER_STRUCT.unpack(header)
        )
        if magic != MAGIC:
            raise ValueError(f"{path} has invalid magic: {magic!r}")
        if record_size != RECORD_STRUCT.size:
            raise ValueError(
                f"unsupported record size {record_size}, expected {RECORD_STRUCT.size}"
            )
        if header_size > HEADER_STRUCT.size:
            f.seek(header_size)
        elif header_size < HEADER_STRUCT.size:
            raise ValueError(f"invalid header size {header_size}")

        while True:
            blob = f.read(record_size)
            if not blob:
                break
            if len(blob) != record_size:
                break
            yield decode_record(blob, version)


def decode_record(blob: bytes, version: int) -> dict:
    (
        ts_ns,
        block_hash,
        request_hash,
        operation_id,
        node_id,
        token_offset,
        token_count,
        page_size,
        event,
        medium,
        result,
        persistence,
        tp_rank,
        pp_rank,
        attn_tp_rank,
        _reserved,
        pid,
    ) = RECORD_STRUCT.unpack(blob)
    return {
        "version": version,
        "ts_ns": ts_ns,
        "block_hash": block_hash,
        "block_hash_hex": f"{block_hash & ((1 << 64) - 1):016x}",
        "request_hash": request_hash,
        "request_hash_hex": f"{request_hash:016x}",
        "operation_id": operation_id,
        "node_id": node_id,
        "token_offset": token_offset,
        "token_count": token_count,
        "page_size": page_size,
        "event": EVENTS.get(event, f"unknown:{event}"),
        "medium": MEDIA.get(medium, f"unknown:{medium}"),
        "result": RESULTS.get(result, f"unknown:{result}"),
        "persistence_class": PERSISTENCE.get(persistence, f"unknown:{persistence}"),
        "tp_rank": tp_rank,
        "pp_rank": pp_rank,
        "attn_tp_rank": attn_tp_rank,
        "pid": pid,
    }


def print_summary(records) -> None:
    events = Counter()
    event_results = Counter()
    unique_blocks = set()
    total_records = 0
    for row in records:
        total_records += 1
        events[row["event"]] += 1
        event_results[(row["event"], row["result"])] += 1
        unique_blocks.add(row["block_hash"])

    payload = {
        "records": total_records,
        "unique_blocks": len(unique_blocks),
        "events": dict(events),
        "event_results": {
            f"{event}.{result}": count
            for (event, result), count in sorted(event_results.items())
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
