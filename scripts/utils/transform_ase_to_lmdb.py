import os
import numpy as np
import lmdb
import zlib
import orjson
from ase.db import connect
from ase.db.row import AtomsRow
from tqdm import tqdm


def serialize_row(row: AtomsRow) -> bytes:
    """
    Serialize an ASE Row object into compressed JSON bytes.

    Args:
        row (Row): The ASE database row to serialize.

    Returns:
        bytes: Compressed JSON representation of the row.
    """
    data = {key: value for key, value in row.key_value_pairs.items()}

    atoms = row.toatoms()
    data.update(
        {
            "positions": atoms.positions.tolist(),
            "numbers": atoms.numbers.tolist(),
            "cell": atoms.cell.tolist(),
        }
    )

    data["data"] = {}
    for key, value in row.data.items():
        data["data"][key] = value.tolist() if isinstance(value, np.ndarray) else value

    json_bytes = orjson.dumps(data)
    compressed = zlib.compress(json_bytes)
    return compressed


def transform_ase_to_lmdb(
    ase_db_path: str, lmdb_db_path: str, map_size: int = 1 << 40
) -> None:
    """
    Transform an ASE database into an LMDB database.

    Args:
        ase_db_path (str): Path to the source ASE database file.
        lmdb_db_path (str): Path to the target LMDB database directory.
        map_size (int, optional): Maximum size of the LMDB database. Defaults to 1 TB.
    """
    if not os.path.exists(ase_db_path):
        raise FileNotFoundError(f"ASE database not found at: {ase_db_path}")

    # Remove existing LMDB file to avoid corruption from previous failed runs.
    if os.path.exists(lmdb_db_path):
        os.remove(lmdb_db_path)
        print(f"Removed existing LMDB file: {lmdb_db_path}")
    lock_path = lmdb_db_path + "-lock"
    if os.path.exists(lock_path):
        os.remove(lock_path)

    print(f"Connecting to ASE database at: {ase_db_path}")
    ase_db = connect(ase_db_path)

    print(
        f"Initializing LMDB environment at: {lmdb_db_path} with map size: {map_size} bytes"
    )
    env = lmdb.open(
        lmdb_db_path,
        map_size=map_size,
        meminit=False,
        subdir=False,
        readonly=False,
        lock=True,
    )

    total_rows = len(ase_db)
    print(f"Total entries to process: {total_rows}")

    # Pre-serialize all entries, then sort by key (lexicographic) and write
    # with append=True.  This avoids a B-tree page-split bug in lmdb 0.9.35
    # (bundled in python-lmdb 2.1.0) triggered by non-lexicographic insertion
    # of numeric string keys ("45" inserted between "44" and "5").
    print("Phase 1/2: reading & serializing ASE entries ...")
    entries = []
    for row in tqdm(ase_db.select(), total=total_rows, desc="Serializing"):
        key = str(row.id).encode("ascii")
        value = serialize_row(row)
        entries.append((key, value))

    # Sort lexicographically (matching LMDB's key order).
    entries.sort(key=lambda kv: kv[0])

    # Add metadata entries — they sort before numeric keys ("a" < "0" is False,
    # but "atomrefs" > "9...", "db_length" > "9..." — so append them at the end
    # only if they sort after the last numeric key).
    meta = []
    if ase_db.metadata and "atomrefs" in ase_db.metadata:
        atomrefs = ase_db.metadata["atomrefs"]
        meta.append((
            "atomrefs".encode("ascii"),
            zlib.compress(orjson.dumps(atomrefs)),
        ))
        print("Will write atomrefs to LMDB")
    meta.append((
        "db_length".encode("ascii"),
        zlib.compress(orjson.dumps(total_rows)),
    ))

    # Merge metadata into sorted entries at the correct lex positions.
    all_entries = sorted(entries + meta, key=lambda kv: kv[0])

    print(f"Phase 2/2: writing {len(all_entries)} entries to LMDB (append mode) ...")
    commit_every = 10000
    txn = env.begin(write=True)
    for i, (key, value) in enumerate(
        tqdm(all_entries, desc="Writing")
    ):
        txn.put(key, value, append=True)
        if (i + 1) % commit_every == 0:
            txn.commit()
            txn = env.begin(write=True)
    txn.commit()

    env.sync()
    env.close()
    print(f"Transformation complete. LMDB database created at: {lmdb_db_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Transform ASE database to LMDB database with verbosity and progress."
    )
    parser.add_argument(
        "--ase_db",
        type=str,
        required=True,
        help="Path to the source ASE database file.",
    )
    parser.add_argument(
        "--lmdb_db",
        type=str,
        required=True,
        help="Path to the target LMDB database directory.",
    )
    parser.add_argument(
        "--map_size",
        type=int,
        default=1 << 40,
        help="Maximum size of the LMDB database (default: 1 TB).",
    )

    args = parser.parse_args()

    transform_ase_to_lmdb(args.ase_db, args.lmdb_db, args.map_size)

