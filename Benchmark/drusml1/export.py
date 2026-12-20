#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert a checked DrusML1 checkpoint to the fixed Metal layout."""

import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np

from dataset import WIDTH, SCHEMA, digest, training_inputs, validation


def weights(checkpoint, manifest, *, pilot=False, alternate=None):
    metadata, stream = training_inputs(manifest, alternate)
    if metadata["partial"] and not pilot:
        raise ValueError("Incomplete pilot is not a release model")
    with np.load(checkpoint, allow_pickle=False) as archive:
        d = dict(archive)
    if (any(d.get(k) != v for k, v in metadata.items()) or d["schema"] != SCHEMA
            or ("alternate_sha256" in d) != (alternate is not None)
            or not 0 < float(d["rank_weight"]) < float("inf")):
        raise ValueError("Checkpoint does not match the dataset or both prediction heads")
    expected, extra = [], []
    poses = extra_poses = 0
    for part, additional in stream:
        for pdb, uid, count in zip(part["pdb"], part["accession"], part["poses"]):
            if validation(uid):
                continue
            poses += count
            if additional:
                extra.append(pdb)
                extra_poses += count
            else:
                expected.append((pdb, uid))
    if (not expected or len(d["fit_ids"]) != len(d["fit_uids"])
            or list(zip(d["fit_ids"], d["fit_uids"])) != expected or d.get("fit_poses") != poses
            or list(d.get("alternate_ids", [])) != extra or d.get("alternate_poses", 0) != extra_poses
            or bool(extra) != (alternate is not None)):
        raise ValueError("Checkpoint split differs from the declared training split")
    h = 64
    if d.get("hidden", h) != h or d["net.0.bias"].shape != (h,):
        raise ValueError(f"Metal inference requires {h} units per hidden layer")
    arrays = []
    for name, shape in (("mean", (WIDTH,)), ("std", (WIDTH,)),
                        ("net.0.weight", (h, WIDTH)), ("net.0.bias", (h,)),
                        ("net.3.weight", (h, h)), ("net.3.bias", (h,)),
                        ("net.5.weight", (2, h)), ("net.5.bias", (2,))):
        x = d[name].copy()
        if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Bad tensor {name}")
        if name == "std":
            if (x < .04999).any():
                raise ValueError("Invalid input scaling")
            x = 1. / x
        if name in ("net.0.weight", "net.3.weight"):
            x = x.T
        if name.startswith("net.5"):
            # Fold the residual unit scale into the energy head only.
            x[0] *= float(d["energy_scale"])
        arrays.append(x.ravel())
    packed = np.concatenate(arrays).astype("<f4")
    if not np.isfinite(packed).all() or not float(d["energy_scale"]) > 0:
        raise ValueError("Invalid output scaling")
    body = struct.pack("<4sIIII", b"DML1", SCHEMA, WIDTH, h, packed.size) + packed.tobytes()
    return body + hashlib.sha256(body).digest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alternate", type=Path, help="Dominant form manifest used by the trainer")
    parser.add_argument("--pilot", action="store_true", help="Export provisional weights for numerical tests")
    args = parser.parse_args()
    if args.pilot and args.output.name == "DrusML1.weights":
        parser.error("Use a separate file for pilot weights")
    data = weights(args.checkpoint, args.manifest, pilot=args.pilot, alternate=args.alternate)
    temp = args.output.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(args.output)
    print(args.output, len(data), digest(data))
