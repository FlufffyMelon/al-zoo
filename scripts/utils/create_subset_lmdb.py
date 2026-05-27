import lmdb
import zlib
import orjson
from pathlib import Path
import numpy as np


def create_subset_lmdb(
    input_path: str, output_path: str, n_entries: int = 10, seed: int = 42
):
    """
    Create a smaller LMDB database by sampling entries from an existing one.

    Args:
        input_path: Path to the source LMDB database
        output_path: Path to the output LMDB database
        n_entries: Number of entries to sample
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)

    # Open source database
    src_env = lmdb.open(
        input_path,
        map_size=1 << 40,  # 1 TB
        subdir=False,
        meminit=False,
        map_async=True,
        readonly=True,
        lock=False,
    )

    # Get total number of entries in source database
    with src_env.begin(write=False) as txn:
        db_length_data = txn.get("db_length".encode("ascii"))
        if db_length_data is None:
            total_entries = src_env.stat()["entries"]
        else:
            total_entries = orjson.loads(zlib.decompress(db_length_data))

    print(f"Source database has {total_entries} entries")

    # Sample random indices
    indices = np.random.choice(
        np.arange(1, total_entries + 1), size=n_entries, replace=False
    )
    indices = np.sort(indices)

    # Create output database
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    dst_env = lmdb.open(
        output_path,
        map_size=1 << 40,  # 1 TB
        subdir=False,
        meminit=False,
        map_async=True,
        lock=False,
    )

    print(f"Creating subset database with {n_entries} entries at: {output_path}")

    # Copy selected entries and metadata
    with src_env.begin(write=False) as src_txn:
        with dst_env.begin(write=True) as dst_txn:
            # Copy atomrefs if they exist
            atomrefs_data = src_txn.get("atomrefs".encode("ascii"))
            if atomrefs_data is not None:
                dst_txn.put("atomrefs".encode("ascii"), atomrefs_data)
                print("Copied atomrefs")

            # Copy selected entries
            for new_idx, old_idx in enumerate(indices, start=1):
                data = src_txn.get(str(old_idx).encode("ascii"))
                if data is None:
                    print(f"Warning: Entry {old_idx} not found in source database")
                    continue
                dst_txn.put(str(new_idx).encode("ascii"), data)

            # Store new database length
            dst_txn.put(
                "db_length".encode("ascii"), zlib.compress(orjson.dumps(n_entries))
            )

    src_env.close()
    dst_env.sync()
    dst_env.close()

    # Verify the new database
    verify_env = lmdb.open(
        output_path, subdir=False, meminit=False, readonly=True, lock=False
    )
    with verify_env.begin(write=False) as txn:
        db_length = orjson.loads(zlib.decompress(txn.get("db_length".encode("ascii"))))
        print(f"\nVerified database length: {db_length}")

        # Check first entry
        first_entry = orjson.loads(zlib.decompress(txn.get("1".encode("ascii"))))
        print("\nExample entry (first molecule):")
        print(f"Number of atoms: {len(first_entry['numbers'])}")
        if "smiles" in first_entry:
            print(f"SMILES: {first_entry['smiles']}")
        print(f"Energy: {first_entry['data']['energy']}")

    verify_env.close()

    print(f"\nOriginal indices used: {indices.tolist()}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Create a subset LMDB database from an existing one"
    )
    parser.add_argument(
        "--input", type=str, required=True, help="Path to the source LMDB database"
    )
    parser.add_argument(
        "--output", type=str, required=True, help="Path to the output LMDB database"
    )
    parser.add_argument(
        "--size", type=int, default=10, help="Number of entries to sample"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    create_subset_lmdb(args.input, args.output, args.size, args.seed)
