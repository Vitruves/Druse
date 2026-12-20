#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create numerical fixtures for the real Metal forward pass from a Torch checkpoint."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from train import DrusML1, COMPRESS, ENERGY_SCALE, energy_terms
from dataset import validate_case, SCHEMA


def predictions(model, mean, std, x):
    inputs = torch.tensor(x, dtype=torch.float64)
    terms = energy_terms(inputs)
    begin, end = COMPRESS
    inputs[..., begin:end].asinh_()
    inputs = ((inputs - mean) / std).clamp_(-6, 6)
    with torch.inference_mode():
        mask = torch.ones(inputs.shape[:-1], dtype=torch.bool)
        energy, _, logit, _ = model(inputs, mask, terms)
    return energy.numpy(), logit.numpy()


def read_model(path):
    with np.load(path, allow_pickle=False) as checkpoint:
        if checkpoint["schema"] != SCHEMA or checkpoint["energy_scale"] != ENERGY_SCALE:
            raise ValueError("Unsupported DrusML1 model")
        hidden = checkpoint["net.0.bias"].size
        if checkpoint.get("hidden", hidden) != hidden:
            raise ValueError("Inconsistent hidden layer width")
        model = DrusML1(hidden=hidden).double().eval()
        model.load_state_dict({k: torch.from_numpy(checkpoint[k]) for k in model.state_dict()})
        return model, torch.from_numpy(checkpoint["mean"]).double(), torch.from_numpy(checkpoint["std"]).double()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("samples", type=Path, nargs="+")
    args = parser.parse_args()
    state = read_model(args.checkpoint)
    fixtures = []
    for path in args.samples:
        with np.load(path, allow_pickle=False) as sample:
            m, n = validate_case(sample)
            x = sample["x"]
        energy, logit = predictions(*state, x)
        fixtures.append(dict(poses=m, atoms=n, features=base64.b64encode(x).decode("ascii"),
                             energy=energy.tolist(), logit=logit.tolist()))
    args.output.write_text(json.dumps(fixtures, allow_nan=False))
