import argparse
from pathlib import Path
import os

import lmdb
import orjson
import zlib


def open_lmdb_readonly(path: str):
    return lmdb.open(
        path,
        map_size=1 << 40,  # 1 TB
        subdir=False,
        meminit=False,
        map_async=True,
        readonly=True,
        lock=False,
    )


def get_db_length(env) -> int:
    with env.begin(write=False) as txn:
        db_length_raw = txn.get("db_length".encode("ascii"))
        if db_length_raw is None:
            raise ValueError(
                "Missing 'db_length' in LMDB metadata. "
                "This script expects datasets with explicit db_length."
            )
        return int(orjson.loads(zlib.decompress(db_length_raw)))


def _iter_put_entries(src_txn, start_idx: int, end_idx: int, dst_txn, out_idx: int, src_name: str):
    for idx in range(start_idx, end_idx + 1):
        data = src_txn.get(str(idx).encode("ascii"))
        if data is None:
            raise KeyError(f"Missing key '{idx}' in dataset: {src_name}")
        dst_txn.put(str(out_idx).encode("ascii"), data)
        out_idx += 1
    return out_idx


def merge_lmdbs(
    input_a: str,
    input_b: str,
    output: str,
    overwrite: bool = False,
    chunk_size: int = 5000,
):
    src_env_a = open_lmdb_readonly(input_a)
    src_env_b = open_lmdb_readonly(input_b)

    len_a = get_db_length(src_env_a)
    len_b = get_db_length(src_env_b)
    total_len = len_a + len_b

    print(f"Dataset A: {input_a} ({len_a} entries)")
    print(f"Dataset B: {input_b} ({len_b} entries)")
    print(f"Output:    {output} ({total_len} entries expected)")

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lock_path = Path(f"{output}-lock")
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output}. "
                "Use --overwrite to remove and recreate it."
            )
        os.remove(output)
    if lock_path.exists():
        os.remove(lock_path)

    tmp_output = f"{output}.tmp"
    tmp_lock = Path(f"{tmp_output}-lock")
    if Path(tmp_output).exists():
        os.remove(tmp_output)
    if tmp_lock.exists():
        os.remove(tmp_lock)

    dst_env = lmdb.open(
        tmp_output,
        map_size=1 << 40,  # 1 TB
        subdir=False,
        meminit=False,
        sync=True,
        metasync=True,
        writemap=False,
        map_async=False,
    )

    with src_env_a.begin(write=False) as txn_a, src_env_b.begin(write=False) as txn_b:
        atomrefs_a = txn_a.get("atomrefs".encode("ascii"))
        atomrefs_b = txn_b.get("atomrefs".encode("ascii"))

        with dst_env.begin(write=True) as meta_txn:
            if atomrefs_a is not None:
                meta_txn.put("atomrefs".encode("ascii"), atomrefs_a)
                if atomrefs_b is not None and atomrefs_b != atomrefs_a:
                    print("Warning: 'atomrefs' differ between inputs; kept Dataset A version.")
            elif atomrefs_b is not None:
                meta_txn.put("atomrefs".encode("ascii"), atomrefs_b)

        out_idx = 1
        for start in range(1, len_a + 1, chunk_size):
            end = min(start + chunk_size - 1, len_a)
            with dst_env.begin(write=True) as dst_txn:
                out_idx = _iter_put_entries(txn_a, start, end, dst_txn, out_idx, input_a)
            print(f"Copied A: {end}/{len_a}")

        for start in range(1, len_b + 1, chunk_size):
            end = min(start + chunk_size - 1, len_b)
            with dst_env.begin(write=True) as dst_txn:
                out_idx = _iter_put_entries(txn_b, start, end, dst_txn, out_idx, input_b)
            print(f"Copied B: {end}/{len_b}")

        with dst_env.begin(write=True) as dst_txn:
            dst_txn.put(
                "db_length".encode("ascii"), zlib.compress(orjson.dumps(total_len))
            )

    src_env_a.close()
    src_env_b.close()
    dst_env.sync()
    dst_env.close()

    os.replace(tmp_output, output)
    if tmp_lock.exists():
        os.remove(tmp_lock)

    verify_env = lmdb.open(output, subdir=False, meminit=False, readonly=True, lock=False)
    with verify_env.begin(write=False) as txn:
        verify_len = int(orjson.loads(zlib.decompress(txn.get("db_length".encode("ascii")))))
    verify_env.close()

    print(f"Merge complete. Verified db_length = {verify_len}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge two LMDB datasets into one.")
    parser.add_argument("--input-a", required=True, help="Path to first LMDB file")
    parser.add_argument("--input-b", required=True, help="Path to second LMDB file")
    parser.add_argument("--output", required=True, help="Path to merged LMDB file")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it already exists",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=5000,
        help="Number of entries per write transaction",
    )
    args = parser.parse_args()

    merge_lmdbs(
        args.input_a,
        args.input_b,
        args.output,
        overwrite=args.overwrite,
        chunk_size=args.chunk_size,
    )
