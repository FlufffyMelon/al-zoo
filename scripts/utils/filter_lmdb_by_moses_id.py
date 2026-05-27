import argparse
import zlib
from pathlib import Path
from typing import Iterable, Optional, Set

import lmdb
import orjson
from tqdm import tqdm

META_KEYS = {b"atomrefs", b"db_length"}


def read_db_length(txn: lmdb.Transaction) -> Optional[int]:
    raw_length = txn.get(b"db_length")
    if raw_length is None:
        return None
    return orjson.loads(zlib.decompress(raw_length))


def iter_entries(txn: lmdb.Transaction) -> Iterable[tuple[bytes, bytes]]:
    cursor = txn.cursor()
    has_data = cursor.first()
    while has_data:
        key = cursor.key()
        if key not in META_KEYS:
            yield key, cursor.value()
        has_data = cursor.next()


def load_moses_ids(lmdb_path: Path) -> Set[int]:
    env = lmdb.open(
        str(lmdb_path),
        subdir=False,
        meminit=False,
        map_async=True,
        readonly=True,
        lock=False,
    )
    moses_ids: Set[int] = set()
    try:
        with env.begin(write=False) as txn:
            total = read_db_length(txn)
            progress = tqdm(
                iterable=iter_entries(txn),
                total=total,
                desc=f"Indexing {lmdb_path.name}",
            )
            for key, value in progress:
                data = orjson.loads(zlib.decompress(value))
                if "moses_id" not in data:
                    raise KeyError(
                        f"Missing 'moses_id' for entry {key.decode()} in {lmdb_path}"
                    )
                moses_ids.add(data["moses_id"])
    finally:
        env.close()
    return moses_ids


def filter_lmdb(
    source_path: Path,
    reference_path: Path,
    output_path: Path,
    map_size: int = 1 << 40,
) -> None:
    if output_path.exists():
        raise FileExistsError(
            f"Output LMDB already exists at {output_path}. Remove it or use a new path."
        )

    reference_ids = load_moses_ids(reference_path)
    print(f"Collected {len(reference_ids)} Moses IDs from {reference_path}")

    src_env = lmdb.open(
        str(source_path),
        subdir=False,
        meminit=False,
        map_async=True,
        readonly=True,
        lock=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dst_env = lmdb.open(
        str(output_path),
        map_size=map_size,
        subdir=False,
        meminit=False,
        map_async=True,
        readonly=False,
        lock=True,
    )

    kept = 0
    skipped = 0
    missing_moses = 0

    try:
        with (
            src_env.begin(write=False) as src_txn,
            dst_env.begin(write=True) as dst_txn,
        ):
            total = read_db_length(src_txn)
            atomrefs = src_txn.get(b"atomrefs")
            if atomrefs is not None:
                dst_txn.put(b"atomrefs", atomrefs)

            progress = tqdm(
                iterable=iter_entries(src_txn),
                total=total,
                desc=f"Filtering {source_path.name}",
            )
            for key, value in progress:
                data = orjson.loads(zlib.decompress(value))
                moses_id = data.get("moses_id")
                if moses_id is None:
                    missing_moses += 1
                    continue
                if moses_id in reference_ids:
                    skipped += 1
                    continue

                kept += 1
                dst_txn.put(str(kept).encode("ascii"), value)

            dst_txn.put(b"db_length", zlib.compress(orjson.dumps(kept)))
    finally:
        src_env.close()
        dst_env.sync()
        dst_env.close()

    print(
        f"Finished filtering {source_path} -> {output_path}\n"
        f"Kept entries: {kept}\n"
        f"Skipped duplicates: {skipped}\n"
        f"Entries missing Moses ID: {missing_moses}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter LMDB entries by removing molecules already present in a reference LMDB (based on Moses ID)."
    )
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="LMDB containing the superset of conformations (e.g., train_large.lmdb).",
    )
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="LMDB whose Moses IDs should be excluded (e.g., train_medium.lmdb).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination path for the filtered LMDB.",
    )
    parser.add_argument(
        "--map_size",
        type=int,
        default=1 << 40,
        help="Maximum size (in bytes) for the output LMDB. Defaults to 1 TB.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    filter_lmdb(args.source, args.reference, args.output, args.map_size)
