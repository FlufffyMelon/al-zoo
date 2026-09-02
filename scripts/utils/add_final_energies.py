"""Attach each frame's relaxed-structure energy to the aselmdb.

Why this exists
---------------
`evaluate.py` decides whether an optimisation diverged by comparing the oracle's
energy for the *final* geometry against the dataset label for the *initial* one.
Those are different quantities, so the metric partly measures the gap between
them rather than the policy. What it wants is the energy of the relaxed
structure, in the same units the oracle produces -- i.e. uncorrected, since the
oracle returns raw VASP energies and MPTrj labels are `e_fr_energy`.

MPTrj carries that number, but only implicitly. Each frame stores
`e_per_atom_relaxed`, which is the MP2020-**corrected** relaxed energy, and the
corrections depend on oxidation states, peroxide/sulfate special cases and the
+U terms, so subtracting them back out by hand means reimplementing MP's
compatibility scheme. It does not have to be: each frame also carries its own
`corrected_total_energy` and `uncorrected_total_energy`, and their difference is
that cell's correction. Hence, per frame,

    final = e_per_atom_relaxed * natoms - (corrected - uncorrected)

Both terms scale with the frame's own atom count, so this holds whatever cell the
frame uses -- which matters, because a material entry pools frames from several
tasks and those tasks do not all use the same cell (mp-762227 mixes 9- and
36-atom frames). Deriving one value per *material* instead silently hands a
36-atom relaxed energy to a 9-atom frame.

Two independent checks: on As12Cu4O4Sm8 (material mp-1005792) the relaxed frame
is -170.683395 eV, and -170.683395 + 4 x -0.687 (the MP2020 oxide term) is
-6.193978 eV/atom, matching `e_per_atom_relaxed` to 0.000 meV/atom; and across
the dataset the frame-minus-final distribution lands inside MPTrj's own
acceptance window of -10 meV/atom to +1 eV/atom, whose lower edge it reproduces
exactly.

Usage
-----
    # build the sidecar only (safe, no writes to the dataset)
    python scripts/utils/add_final_energies.py \
        --db-path data/aselmdb_uncorrected_total_energy \
        --mptrj-json ~/nablavasp/data/mptraj.json \
        --out final_energies.json

    # then write a fresh copy carrying `final_energy` (eV, whole cell)
    python scripts/utils/add_final_energies.py \
        --db-path data/aselmdb_uncorrected_total_energy \
        --from-sidecar final_energies.json \
        --rebuild-into data/aselmdb_uncorrected_total_energy_aug

Writing is a separate, explicit step because it touches the training data; run
the first step and eyeball the report before doing it. Prefer --rebuild-into
over --write-db: updating rows in place leaves the superseded LMDB pages behind
and roughly doubles the file, where a rebuild keeps the original size.
"""

import argparse
import json
import os
import sys

KEY = "final_energy"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db-path", required=True, help="directory of .aselmdb files")
    parser.add_argument("--mptrj-json", help="raw MPTrj json (needed unless --from-sidecar)")
    parser.add_argument("--out", help="write the sid -> final energy map here")
    parser.add_argument("--from-sidecar", help="skip the json scan and read this map instead")
    parser.add_argument("--write-db", action="store_true", help="update the aselmdb rows in place")
    parser.add_argument(
        "--rebuild-into",
        help="write a fresh dataset here instead of updating in place; keeps the "
        "original file size, where --write-db roughly doubles it",
    )
    parser.add_argument("--key", default=KEY, help=f"key-value name to store (default {KEY})")
    parser.add_argument("--limit", type=int, help="only touch this many rows (for a trial run)")
    return parser.parse_args()


def db_sids(db_path, limit=None):
    """Every sid in the dataset.

    Read straight off the rows rather than through ``get_atoms``: the sid lives
    in ``row.data`` and rebuilding an Atoms per row costs minutes over 145k of
    them for no benefit here.
    """
    from ase_db_backends.aselmdb import LMDBDatabase

    out = set()
    for path in aselmdb_files(db_path):
        with LMDBDatabase(path, readonly=True) as db:
            for row in db.select():
                sid = row.get("sid") or (row.data or {}).get("sid")
                if sid is not None:
                    out.add(str(sid))
                if limit and len(out) >= limit:
                    return out
    return out


def aselmdb_files(db_path):
    if os.path.isfile(db_path):
        return [db_path]
    return sorted(
        os.path.join(db_path, f) for f in os.listdir(db_path) if f.endswith(".aselmdb")
    )


def iter_materials(path, chunk_size=32 << 20):
    """Yield (material_key, frames_dict) without holding the whole file.

    The file is one big object of materials, so it is walked key by key with
    raw_decode over a sliding buffer; ijson would do the same thing but is not
    installed on the machines this runs on.
    """
    decoder = json.JSONDecoder()
    skip = " \n\r\t,"
    with open(path, "r", errors="replace") as handle:
        buf = handle.read(chunk_size)
        pos = buf.find("{")
        if pos == -1:
            return
        pos += 1

        while True:
            # Advance by index rather than slicing: buf is tens of MB, and
            # copying it once per material turns this into a quadratic scan.
            while True:
                while pos < len(buf) and buf[pos] in skip:
                    pos += 1
                if pos < len(buf):
                    break
                more = handle.read(chunk_size)
                if not more:
                    return
                buf, pos = more, 0

            if buf[pos] == "}":
                return
            if buf[pos] != '"':
                return

            end = buf.find('":', pos)
            while end == -1:
                more = handle.read(chunk_size)
                if not more:
                    return
                buf += more
                end = buf.find('":', pos)
            key = buf[pos + 1 : end]
            pos = end + 2

            # raw_decode does not skip leading whitespace, and the file has a
            # space after every colon
            while True:
                while pos < len(buf) and buf[pos] in " \n\r\t":
                    pos += 1
                if pos < len(buf):
                    break
                more = handle.read(chunk_size)
                if not more:
                    return
                buf, pos = more, 0

            while True:
                try:
                    value, pos = decoder.raw_decode(buf, pos)
                    break
                except ValueError:
                    more = handle.read(chunk_size)
                    if not more:
                        return
                    buf += more
            yield key, value

            # drop the consumed prefix so the buffer does not grow without bound
            if pos > chunk_size:
                buf = buf[pos:]
                pos = 0


def build_map(mptrj_json, wanted):
    """sid -> uncorrected energy of that frame's relaxed structure."""
    final_energy = {}
    checked = mismatched = 0
    materials = frames_seen = 0
    fallbacks = []

    for material, frames in iter_materials(mptrj_json):
        materials += 1
        if materials % 20000 == 0:
            print(f"  scanned {materials} materials, matched {len(final_energy)} rows", flush=True)

        if not isinstance(frames, dict):
            continue
        hits = [sid for sid in frames if sid in wanted]
        frames_seen += len(frames)
        if not hits:
            continue

        # Everything below is per frame, not per material. A material entry
        # pools frames from several tasks and those tasks do not all use the
        # same cell -- mp-762227 mixes 9- and 36-atom frames -- so a single
        # relaxed energy for the whole entry would be handed to frames it does
        # not describe.
        for sid in hits:
            frame = frames[sid]
            uncorrected = frame.get("uncorrected_total_energy")
            corrected = frame.get("corrected_total_energy")
            relaxed_per_atom = frame.get("e_per_atom_relaxed")
            if not isinstance(uncorrected, (int, float)):
                continue
            natoms = len(frame["structure"]["sites"])

            # `e_per_atom_relaxed` is the *corrected* energy per atom of the
            # relaxed structure, and the frame carries both its own corrected and
            # uncorrected energy -- whose difference is this cell's MP2020
            # correction. Subtracting it puts the relaxed energy back on the
            # uncorrected scale the oracle works on, without reimplementing MP's
            # compatibility scheme (which depends on oxidation states and +U
            # terms, not just a per-element table). Both terms scale with the
            # frame's own atom count, so they stay consistent whatever cell the
            # frame uses.
            if isinstance(relaxed_per_atom, (int, float)) and isinstance(corrected, (int, float)):
                value = relaxed_per_atom * natoms - (corrected - uncorrected)
                checked += 1
                # MPTrj keeps frames from 10 meV/atom below the relaxed energy to
                # 1 eV/atom above it, so anything outside that says the pairing
                # is wrong rather than the frame being unusual.
                above = (uncorrected - value) / natoms
                if above < -0.011 or above > 1.0:
                    mismatched += 1
            else:
                value = uncorrected
                fallbacks.append(sid)

            final_energy[sid] = value

    print(
        f"  scanned {materials} materials / {frames_seen} frames; "
        f"matched {len(final_energy)} of {len(wanted)} rows"
    )
    if checked:
        print(
            f"  derived from e_per_atom_relaxed for {checked} frames; {mismatched} "
            f"({100.0 * mismatched / checked:.2f}%) fall outside MPTrj's own window of "
            f"-10 meV/atom to +1 eV/atom relative to the relaxed structure"
        )
    if fallbacks:
        print(f"  {len(fallbacks)} frames had no e_per_atom_relaxed and kept their own energy")
    return final_energy


def write_db(db_path, mapping, key, limit=None):
    """Add `key` to every row whose sid has a final energy.

    Written into the row's ``data``, not its key-value pairs: ``get_atoms()``
    surfaces only ``data`` into ``atoms.info`` (which is how ``sid`` gets
    there), and every consumer in this repo reads structures through
    ``get_atoms``. A key-value pair would be invisible to all of them.
    """
    from ase_db_backends.aselmdb import LMDBDatabase

    written = skipped = 0
    for path in aselmdb_files(db_path):
        with LMDBDatabase(path, readonly=False) as db:
            for row in db.select():
                sid = row.get("sid") or (row.data or {}).get("sid")
                value = mapping.get(str(sid))
                if value is None:
                    skipped += 1
                    continue
                # delete_keys clears the key-value pair an earlier run of this
                # script may have left behind
                db.update(row.id, delete_keys=[key], data={key: float(value)})
                written += 1
                if limit and written >= limit:
                    break
        print(f"  {os.path.basename(path)}: {written} written so far", flush=True)
        if limit and written >= limit:
            break
    print(f"wrote {key} to {written} rows, skipped {skipped}")


def rebuild_db(src_path, dst_path, mapping, key):
    """Write a fresh dataset carrying `key`, instead of updating one in place.

    ``update()`` rewrites a row at a new offset and never reclaims the old
    pages, so touching every row roughly doubles the file (285 MB -> 570 MB on
    MPTrj). Rebuilding writes each row once into an empty database and stays at
    the original size. Rows round-trip through ``toatoms()``, which carries
    energy, free_energy, forces and stress, plus ``data`` verbatim.
    """
    from ase_db_backends.aselmdb import LMDBDatabase

    if os.path.exists(dst_path) and os.listdir(dst_path):
        sys.exit(f"{dst_path} exists and is not empty; remove it first")
    os.makedirs(dst_path, exist_ok=True)

    written = skipped = 0
    for path in aselmdb_files(src_path):
        out = os.path.join(dst_path, os.path.basename(path))
        with LMDBDatabase(path, readonly=True) as src, LMDBDatabase(out, readonly=False) as dst:
            for row in src.select():
                data = dict(row.data or {})
                sid = row.get("sid") or data.get("sid")
                value = mapping.get(str(sid))
                if value is None:
                    skipped += 1
                else:
                    data[key] = float(value)
                    written += 1
                dst.write(row.toatoms(), key_value_pairs=row.key_value_pairs, data=data)
        print(f"  {os.path.basename(path)}: {written} rows carry {key}", flush=True)
    print(f"rebuilt {dst_path} with {key} on {written} rows, {skipped} without")


def main():
    args = parse_args()

    if args.from_sidecar:
        mapping = json.load(open(args.from_sidecar))
        print(f"loaded {len(mapping)} final energies from {args.from_sidecar}")
    else:
        if not args.mptrj_json:
            sys.exit("--mptrj-json is required unless --from-sidecar is given")
        print(f"reading sids from {args.db_path}")
        wanted = db_sids(args.db_path, args.limit)
        print(f"  {len(wanted)} rows")
        print(f"scanning {args.mptrj_json}")
        mapping = build_map(args.mptrj_json, wanted)
        if args.out:
            json.dump(mapping, open(args.out, "w"))
            print(f"wrote {args.out}")

    if args.rebuild_into:
        print(f"rebuilding {args.db_path} -> {args.rebuild_into} with '{args.key}'")
        rebuild_db(args.db_path, args.rebuild_into, mapping, args.key)
    elif args.write_db:
        print(f"writing '{args.key}' into {args.db_path}")
        write_db(args.db_path, mapping, args.key, args.limit)
    else:
        print("not writing to the dataset (pass --write-db or --rebuild-into to do that)")


if __name__ == "__main__":
    main()
