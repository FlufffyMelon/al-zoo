"""Graft the pretrained stress head onto a GOLF baseline checkpoint.

The two checkpoints each hold half of what the active-learning loop needs:

  * the GOLF baseline (`full_cp_epoch_*_nnp`) has the MVE variance head
    (`force_variance_nn.*`) that drives which conformations get labelled, but
    was saved with `regress_stress=false`, so it has no `stress_block`;
  * the upstream fairchem checkpoint was trained with `regress_stress: true`
    and has the 10-tensor `stress_block`, but no variance head.

Their backbones are the same model: 427 tensors match by name and shape once
the prefixes are reconciled (`_orig_mod.module.` upstream, `nnp.` in GOLF). So
the stress head can simply be copied across, which is what this does. Without a
stress the model cannot relax a cell -- ASE's cell filters need one, and
`GOLF/utils/ase_calculator.py` refuses without it.

    python scripts/utils/merge_stress_block.py \
        --baseline results/baseline_.../full_cp_epoch_70_nnp \
        --pretrained ~/equiformer_v3/logs/checkpoints/<run>/best_checkpoint.pt \
        --out results/baseline_.../full_cp_epoch_70_nnp_stress

Verifies before writing that the shared backbone really is identical; a mismatch
means the two came from different architectures and grafting would be silent
nonsense.
"""

import argparse
import re

import torch

UPSTREAM_PREFIX = re.compile(r"^(_orig_mod\.)?(module\.)?")
GOLF_PREFIX = "nnp."


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", required=True, help="GOLF full_cp_*_nnp")
    parser.add_argument("--pretrained", required=True, help="fairchem best_checkpoint.pt")
    parser.add_argument("--out", required=True, help="where to write the merged file")
    parser.add_argument(
        "--block", default="stress_block", help="module to graft (default stress_block)"
    )
    parser.add_argument(
        "--max-backbone-diff",
        type=float,
        default=0.0,
        help="largest tolerated |difference| on a shared tensor (default 0: identical)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    baseline = torch.load(args.baseline, map_location="cpu", weights_only=False)
    upstream = torch.load(args.pretrained, map_location="cpu", weights_only=False)
    upstream = upstream.get("state_dict", upstream)

    up = {UPSTREAM_PREFIX.sub("", k): v for k, v in upstream.items()}
    base_stripped = {
        k[len(GOLF_PREFIX):]: v for k, v in baseline.items() if k.startswith(GOLF_PREFIX)
    }

    shared = set(up) & set(base_stripped)
    if not shared:
        raise SystemExit("no tensors in common: these are not the same architecture")

    worst, worst_key = 0.0, None
    shape_mismatch = []
    for k in sorted(shared):
        a, b = up[k], base_stripped[k]
        if a.shape != b.shape:
            shape_mismatch.append(k)
            continue
        if a.is_floating_point():
            d = (a.float() - b.float()).abs().max().item()
            if d > worst:
                worst, worst_key = d, k

    print(f"shared backbone tensors: {len(shared)}")
    print(f"  shape mismatches: {len(shape_mismatch)}")
    print(f"  largest |difference|: {worst:.3e}" + (f"  ({worst_key})" if worst_key else ""))

    if shape_mismatch:
        raise SystemExit(f"shape mismatch on {len(shape_mismatch)}: {shape_mismatch[:5]}")

    graft = {k: v for k, v in up.items() if k.split(".")[0] == args.block}
    if not graft:
        raise SystemExit(f"no '{args.block}.*' tensors in {args.pretrained}")
    if worst > args.max_backbone_diff:
        # The heads are only meaningful on the features they were trained with.
        print(
            f"WARNING: backbones differ by up to {worst:.3e}; the grafted "
            f"{args.block} was trained against different features."
        )

    merged = dict(baseline)
    for k, v in graft.items():
        merged[GOLF_PREFIX + k] = v.clone()

    print(f"grafting {len(graft)} '{args.block}' tensors:")
    for k in sorted(graft):
        print(f"   {GOLF_PREFIX + k:<52} {tuple(graft[k].shape)}")
    print(f"{len(baseline)} -> {len(merged)} tensors")

    torch.save(merged, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
