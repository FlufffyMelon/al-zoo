import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import argparse
import torch
import yaml
import importlib
from GOLF.utils import load_checkpoint_with_remapping

def parse_args():
    parser = argparse.ArgumentParser(description="Add noise to a model checkpoint.")
    parser.add_argument("-f", "--file", required=True, help="Path to input checkpoint.")
    parser.add_argument("-o", "--output", required=True, help="Path to output checkpoint.")
    parser.add_argument("--tau", type=float, required=True, help="Interpolation factor (0=random, 1=original).")
    parser.add_argument("--model-config", required=True, help="Path to model YAML config.")
    return parser.parse_args()

def load_model_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    target = config.pop("_target_", None)
    if target is None:
        raise ValueError("_target_ field is required in the model config YAML.")
    return target, config

def get_class_from_target(target):
    # Example: 'GOLF.models.painn.PaiNN' or 'GOLF.models.DimeNetPlusPlusPotential'
    module_name, class_name = target.rsplit('.', 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)

def main():
    args = parse_args()
    target, config = load_model_config(args.model_config)
    ModelClass = get_class_from_target(target)

    # Instantiate model
    model = ModelClass(**config)

    # Load checkpoint
    load_checkpoint_with_remapping(model, args.file, verbose=True)
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Add noise
    random_state = {k: torch.randn_like(v) for k, v in orig_state.items()}
    tau = args.tau
    noisy_state = {}
    for k in orig_state:
        noisy_state[k] = tau * orig_state[k] + (1 - tau) * random_state[k]
    model.load_state_dict(noisy_state)

    # Save new checkpoint (same format as input)
    checkpoint = torch.load(args.file, map_location="cpu")
    # Replace weights in checkpoint (handle both dict and state_dict cases)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        for k in checkpoint["state_dict"]:
            key = k.replace("nnp.", "")
            if key in noisy_state:
                checkpoint["state_dict"][k] = noisy_state[key].cpu()
    else:
        for k in checkpoint:
            key = k.replace("nnp.", "")
            if key in noisy_state:
                checkpoint[k] = noisy_state[key].cpu()
    torch.save(checkpoint, args.output)

    # Print mean and std of weight differences
    diffs = [((orig_state[k] - noisy_state[k]).float()).view(-1) for k in orig_state]
    diffs = torch.cat(diffs)
    print(f"Mean diff: {diffs.mean().item():.6f}")
    print(f"Std diff: {diffs.std().item():.6f}")

if __name__ == "__main__":
    main()
