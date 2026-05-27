"""Filter an LMDB dataset by maximum per-atom force norm.

Keeps only molecules where max(||F_i||) <= --max_force_norm.

Usage:
    python scripts/utils/filter_lmdb_by_force_norm.py \
        --input  data/train_large.lmdb \
        --output data/train_large_filtered.lmdb \
        --max_force_norm 10.0
"""

import argparse
import zlib
from pathlib import Path

import lmdb
import numpy as np
import orjson
from tqdm import tqdm

META_KEYS = {b"atomrefs", b"db_length"}


def read_db_length(txn: lmdb.Transaction) -> int:
    raw = txn.get(b"db_length")
    if raw is not None:
        return orjson.loads(zlib.decompress(raw))
    # fallback: count non-meta keys
    return sum(1 for k, _ in txn.cursor() if k not in META_KEYS)


def max_force_norm(decoded: dict) -> float:
    forces = decoded["data"].get("forces")
    if forces is None:
        return 0.0
    arr = np.array(forces, dtype=np.float64).reshape(-1, 3)
    return float(np.linalg.norm(arr, axis=1).max())


def filter_by_force_norm(
    input_path: Path,
    output_path: Path,
    max_norm: float,
    map_size: int = 1 << 40,
) -> None:
    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}. Remove it or choose a different path."
        )

    src_env = lmdb.open(
        str(input_path),
        map_size=map_size,
        subdir=False,
        readonly=True,
        lock=False,
        meminit=False,
    )

    # Phase 1: scan source, collect passing entries in memory.
    # Keys like "1","2","10" sort lexicographically as "1"<"10"<"2", so we
    # must collect all entries, assign new sequential keys, sort them
    # lexicographically, and write with append=True — exactly the same fix
    # used in transform_ase_to_lmdb.py to avoid MDB_CORRUPTED on lmdb 2.1.0.
    kept_entries = []  # list of (new_key_bytes, value_bytes)
    skipped = missing_forces = 0
    atomrefs_raw = None

    with src_env.begin(write=False) as src_txn:
        total = read_db_length(src_txn)
        print(f"Source: {input_path}  ({total} entries)")
        print(f"Filter: max force norm <= {max_norm} Ha/Bohr")
        print("Phase 1/2: scanning and filtering ...")

        atomrefs_raw = src_txn.get(b"atomrefs")

        cursor = src_txn.cursor()
        cursor.first()
        for _ in tqdm(range(total + len(META_KEYS)), desc="Scanning"):
            if not cursor.key():
                break
            key = cursor.key()
            value = cursor.value()

            if key in META_KEYS:
                cursor.next()
                continue

            decoded = orjson.loads(zlib.decompress(value))
            forces = decoded["data"].get("forces")
            if forces is None:
                missing_forces += 1
                cursor.next()
                continue

            if max_force_norm(decoded) <= max_norm:
                new_key = str(len(kept_entries) + 1).encode("ascii")
                kept_entries.append((new_key, value))
            else:
                skipped += 1

            cursor.next()

    src_env.close()
    kept = len(kept_entries)

    # Phase 2: sort lexicographically and write with append=True.
    meta = []
    if atomrefs_raw is not None:
        meta.append((b"atomrefs", atomrefs_raw))
    meta.append((b"db_length", zlib.compress(orjson.dumps(kept))))

    all_entries = sorted(kept_entries + meta, key=lambda kv: kv[0])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dst_env = lmdb.open(
        str(output_path),
        map_size=map_size,
        subdir=False,
        meminit=False,
        map_async=True,
    )

    print(f"Phase 2/2: writing {kept} entries to {output_path} ...")
    commit_every = 10_000
    txn = dst_env.begin(write=True)
    for i, (key, value) in enumerate(tqdm(all_entries, desc="Writing")):
        txn.put(key, value, append=True)
        if (i + 1) % commit_every == 0:
            txn.commit()
            txn = dst_env.begin(write=True)
    txn.commit()

    dst_env.sync()
    dst_env.close()

    total_processed = kept + skipped + missing_forces
    print(
        f"\nDone: {input_path.name} -> {output_path.name}\n"
        f"  Kept:            {kept:>10,}  ({100*kept/total_processed:.1f}%)\n"
        f"  Skipped (force > {max_norm}): {skipped:>10,}  ({100*skipped/total_processed:.1f}%)\n"
        f"  Missing forces:  {missing_forces:>10,}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter LMDB: keep only molecules with max per-atom force norm <= threshold."
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        type=Path,
        help="Path to the source LMDB file.",
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        type=Path,
        help="Path for the filtered output LMDB file.",
    )
    parser.add_argument(
        "--max_force_norm",
        type=float,
        default=10.0,
        help="Maximum allowed per-atom force norm (Ha/Bohr). Default: 10.0.",
    )
    parser.add_argument(
        "--map_size",
        type=int,
        default=1 << 40,
        help="LMDB map size in bytes (default: 1 TB).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    filter_by_force_norm(args.input, args.output, args.max_force_norm, args.map_size)
