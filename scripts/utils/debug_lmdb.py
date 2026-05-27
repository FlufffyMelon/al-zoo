"""Diagnose MDB_CORRUPTED error during ASE -> LMDB conversion.

Run:  python scripts/utils/debug_lmdb.py --ase_db data/train_100k_v2_formation_energy_w_forces.db
"""
import os
import sys
import tempfile
import zlib

import lmdb
import numpy as np
import orjson
from ase.db import connect

sys.path.insert(0, os.path.dirname(__file__))
from transform_ase_to_lmdb import serialize_row


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ase_db", required=True)
    args = parser.parse_args()

    ase_db = connect(args.ase_db)
    total = len(ase_db)
    print(f"ASE DB: {total} entries")

    # --- Test 1: Check entries around the failure point ---
    print("\n=== Test 1: Serialization of entries 1-60 ===")
    for row in ase_db.select():
        if row.id > 60:
            break
        try:
            data = serialize_row(row)
            print(f"  id={row.id:4d}  key={str(row.id)!r:8s}  "
                  f"serialized_size={len(data):,} bytes")
        except Exception as e:
            print(f"  id={row.id:4d}  SERIALIZE ERROR: {e}")

    # --- Test 2: Write entries one at a time to separate LMDBs ---
    print("\n=== Test 2: Write each entry to its own LMDB ===")
    tmp = tempfile.mkdtemp()
    for row in ase_db.select():
        if row.id > 60:
            break
        path = os.path.join(tmp, f"test_{row.id}.lmdb")
        try:
            env = lmdb.open(path, map_size=100 * 1024 * 1024, subdir=False)
            with env.begin(write=True) as txn:
                txn.put(str(row.id).encode("ascii"), serialize_row(row))
            env.close()
            os.remove(path)
        except Exception as e:
            print(f"  id={row.id:4d}  LMDB WRITE ERROR: {e}")
            continue

    # --- Test 3: Write all entries to a single LMDB, commit after each ---
    print("\n=== Test 3: Write entries 1-60 sequentially, commit each ===")
    path = os.path.join(tmp, "sequential.lmdb")
    env = lmdb.open(path, map_size=500 * 1024 * 1024, subdir=False,
                     readahead=False, meminit=True)
    for row in ase_db.select():
        if row.id > 60:
            break
        key = str(row.id).encode("ascii")
        value = serialize_row(row)
        try:
            with env.begin(write=True) as txn:
                txn.put(key, value)
            print(f"  id={row.id:4d}  OK  (db_size={os.path.getsize(path):,})")
        except Exception as e:
            print(f"  id={row.id:4d}  ERROR: {e}")
            print(f"    key={key!r}, value_len={len(value)}")
            # Try to continue
    env.close()

    # --- Test 4: Same but accumulate in one transaction ---
    print("\n=== Test 4: Accumulate in single transaction ===")
    path2 = os.path.join(tmp, "batch.lmdb")
    env = lmdb.open(path2, map_size=500 * 1024 * 1024, subdir=False,
                     readahead=False, meminit=True)
    txn = env.begin(write=True)
    for row in ase_db.select():
        if row.id > 60:
            break
        key = str(row.id).encode("ascii")
        value = serialize_row(row)
        try:
            txn.put(key, value)
            print(f"  id={row.id:4d}  OK")
        except Exception as e:
            print(f"  id={row.id:4d}  ERROR: {e}")
            print(f"    key={key!r}, value_len={len(value)}")
            txn.abort()
            break
    else:
        txn.commit()
    env.close()

    # --- Test 5: Plain LMDB test (no ASE) ---
    print("\n=== Test 5: Plain LMDB write test (100 entries, random data) ===")
    path3 = os.path.join(tmp, "plain.lmdb")
    env = lmdb.open(path3, map_size=100 * 1024 * 1024, subdir=False)
    with env.begin(write=True) as txn:
        for i in range(100):
            txn.put(str(i).encode(), os.urandom(5000))
    env.close()
    print("  Plain LMDB write OK")

    # --- Info ---
    print(f"\nlmdb version: {lmdb.version()}")
    print(f"lmdb.__version__: {lmdb.__version__}")
    print(f"Temp dir: {tmp}")

    # Cleanup
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
