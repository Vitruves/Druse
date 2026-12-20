#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fit an atom-additive interaction energy and a separate unitless pose logit.

The only energy target is the interaction of a fixed ligand with the relaxed
receptor. Estimate the first-order response from the unrelaxed receptor and
fit the remaining interaction energy, independently of the pose logit.
"""

import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import dataset

WIDTH = dataset.WIDTH
HIDDEN = 64
HIDDEN_CHOICES = (64, 128, 256, 512)
ENERGY_SCALE = 4.
# Smooth compression of long tails in counts, energies, distances and forces.
COMPRESS = (16, 96)


def energy_terms(raw):
    """Baseline in kcal/mol and residual multiplier, evaluated before normalization.

    The RMS criterion approximates the minimizer's initial stopping test. For
    active poses, allow repulsive clashes to relax and add the projection of
    the electrostatic gradient onto the bounded receptor displacement.
    """
    moving = raw[..., 93] > 1
    vdw = raw[..., 92]
    base = raw[..., 80] + torch.where(moving, vdw.clamp(max=0) + raw[..., 94], vdw)
    scale = (.25 + raw[..., 95] / 16) * moving
    return torch.stack((base, scale), dim=-1)


class DrusML1(nn.Module):
    def __init__(self, dropout=.05, *, hidden=HIDDEN):
        super().__init__()
        if hidden not in HIDDEN_CHOICES:
            raise ValueError("Unsupported hidden layer width")
        self.net = nn.Sequential(nn.Linear(WIDTH, hidden), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def forward(self, x, mask, terms):
        # Accumulate in FP32 under mixed precision, retain FP64 for the
        # independent numerical checks of the Metal runtime.
        correction, local = self.net(x).to(terms.dtype).unbind(-1)
        base, scale = terms.unbind(-1)
        atom = (base + scale * (ENERGY_SCALE * correction)) * mask
        n = mask.sum(-1).clamp(min=1)
        quality = (local * mask).sum(-1) / n.sqrt()
        return atom.sum(-1), atom, quality, local


def split(accessions, fit_targets=None):
    """Nested learning curves with exactly the same validation proteins at every size."""
    is_valid = np.array([dataset.validation(uid) for uid in accessions], dtype=bool)
    fit, valid = np.flatnonzero(~is_valid), np.flatnonzero(is_valid)
    if not len(fit) or not len(valid):
        raise ValueError("Need both training and validation accessions")
    if fit_targets is not None:
        targets = sorted(set(accessions[fit]), key=lambda uid: dataset.digest(("curve/" + uid).encode()))
        if not 1 <= fit_targets <= len(targets):
            raise ValueError("Invalid training target count")
        fit = fit[np.isin(accessions[fit], targets[:fit_targets])]
    if set(accessions[fit]) & set(accessions[valid]):
        raise ValueError("Validation leakage")
    return fit, valid


def load(path, fit_targets=None, alternate=None):
    manifest, stream = dataset.training_inputs(path, alternate)
    blocks = []
    for block, additional in stream:
        block["alternate"] = np.full(len(block["pdb"]), additional)
        blocks.append(block)
    arrays = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    del blocks
    # Validation and target subsampling are determined on the original
    # complexes. An alternate form can only follow its original into fit.
    original = ~arrays["alternate"]
    fit, valid = split(arrays["accession"][original], fit_targets)
    if alternate is not None:
        extra = np.flatnonzero(~original & np.isin(arrays["pdb"], arrays["pdb"][fit]))
        if not len(extra):
            raise ValueError("No matching training forms")
        fit = np.concatenate((fit, extra))
    return manifest, arrays, fit, valid


def subset(data, indices):
    """Keep contiguous packed offsets for just one side of the split."""
    keep = np.zeros(len(data["pdb"]), dtype=bool)
    keep[indices] = True
    poses = np.repeat(keep, data["poses"])
    sites = np.repeat(keep, data["poses"] * data["atoms"])
    return {k: a[sites if k in dataset.ATOM_FIELDS else poses if k in dataset.POSE_FIELDS else keep]
            for k, a in data.items()}


def preprocess(data, device, stats=None, *, mixed=False):
    """Fit statistics only on training sites. Validation reuses them in FP32."""
    raw = data["x"]
    left, right = COMPRESS
    def chunks():
        for begin in range(0, len(raw), 131072):
            row = slice(begin, begin + 131072)
            # Copy, because compression must not change the physical features.
            yield row, torch.tensor(raw[row], device=device)

    if stats is None:
        total = torch.zeros(WIDTH, dtype=torch.float64, device=device)
        square = torch.zeros_like(total)
        for _, block in chunks():
            block[:, left:right].asinh_()
            total += block.sum(0, dtype=torch.float64)
            square += block.square().sum(0, dtype=torch.float64)
        mean = total / len(raw)
        std = (square / len(raw) - mean.square()).clamp(min=.05**2).sqrt().float()
        mean = mean.float()
    else:
        mean, std = stats
    # CUDA autocast uses BF16 at the first linear layer anyway. Store only
    # those normalized inputs in BF16. Labels and physical terms stay FP32.
    x = torch.empty(raw.shape, dtype=torch.bfloat16 if mixed else torch.float32, device=device)
    terms = torch.empty((len(raw), 2), dtype=torch.float32, device=device)
    values = dict(x=x, terms=terms)
    if stats is not None:
        values["rigid"] = torch.from_numpy(raw[:, 80] + raw[:, 92]).to(device)
        values["charge"] = torch.from_numpy(raw[:, 89].round()).to(device)
    for row, block in chunks():
        terms[row] = energy_terms(block)
        block[:, left:right].asinh_()
        x[row] = block.sub_(mean).div_(std).clamp_(-6., 6.)
    for key in ("atom_energy", "atom_error", "energy", "rmsd"):
        values[key] = torch.from_numpy(data[key]).to(device)
    return values, mean, std


def batches(data, values, batch_size, *, fixed_poses=False):
    counts, lengths = data["atoms"], data["poses"]
    pose_base = np.cumsum(lengths) - lengths
    atom_base = np.cumsum(lengths * counts) - lengths * counts
    # Similar shapes share padded batches. Subset membership never depends
    # on pose quality, atom count or label values.
    order = sorted(range(len(counts)), key=lambda i: (int(counts[i] - 1) // 8, lengths[i]))
    device = values["x"].device
    for start in range(0, len(order), batch_size):
        idx = np.array(order[start:start + batch_size])
        # A fixed pose axis limits CUDA graph captures to eight atom widths
        # and a possible short last batch. Mask both padding axes in step().
        cols = np.arange(dataset.MAX_POSES if fixed_poses else lengths[idx].max())[None, :]
        site = np.arange((counts[idx].max() + 7) // 8 * 8)[None, None, :]
        valid = cols < lengths[idx, None]
        mask = valid[:, :, None] & (site < counts[idx, None, None])
        p = pose_base[idx, None] + cols
        a = atom_base[idx, None, None] + cols[:, :, None] * counts[idx, None, None] + site
        def put(array):
            return torch.from_numpy(np.ascontiguousarray(array)).to(device)
        yield (put(np.where(mask, a, 0)), put(np.where(valid, p, 0)), put(mask), put(valid), idx)


def step(model, values, batch, rank_weight=1., mixed=False):
    a, p, mask, valid, _ = batch
    x = values["x"][a]
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=mixed):
        energy, atom, quality, local = model(x, mask, values["terms"][a])
    y = values["energy"][p]
    n = mask.sum(-1).clamp(min=1)
    # Each complex has equal weight regardless of the number of submitted modes.
    def per_case(loss, weight):
        axes = tuple(range(1, weight.ndim))
        return ((loss * weight).sum(axes) / weight.sum(axes).clamp(min=1)).mean()
    total_error = (energy - y) / (ENERGY_SCALE * n.sqrt())
    atom_error = (atom - values["atom_energy"][a]) / ENERGY_SCALE
    e_loss = per_case(F.smooth_l1_loss(total_error, torch.zeros_like(total_error), reduction="none"), valid)
    e_loss += per_case(F.smooth_l1_loss(atom_error, torch.zeros_like(atom_error), reduction="none"), mask)
    quality = quality.masked_fill(~valid, -1.e6)
    rmsd = values["rmsd"][p].masked_fill(~valid, 1.e4)
    target = torch.exp(-(rmsd / 1.6).square())
    weight = (2 * target.sum(1)).clamp(0, 1)
    target = target / target.sum(1, keepdim=True).clamp_min(1.e-10)
    rank_loss = -(weight * (target * quality.log_softmax(1)).sum(1)).mean()
    local_target = torch.sigmoid((2 - values["atom_error"][a]) * 2.5)
    bce = F.binary_cross_entropy_with_logits(local * 2 - 1.6, local_target, reduction="none")
    rank_loss += 2 * per_case(bce, mask)
    return e_loss + rank_weight * rank_loss, e_loss, rank_loss, energy, quality, rmsd


@torch.inference_mode()
def evaluate(model, values, valid_batches):
    model.eval()
    totals = []
    errors = []
    for batch in valid_batches:
        a, p, mask, valid, idx = batch
        _, e_loss, rank_loss, pred, quality, rmsd = step(model, values, batch)
        energy = values["energy"][p]
        rigid = (values["rigid"][a] * mask).sum(-1)
        def select(score):
            return rmsd.gather(1, score.masked_fill(~valid, float("inf")).argmin(1, keepdim=True)).flatten()
        totals.append(torch.stack([rmsd[:, 0], rmsd.min(1).values, select(energy), select(pred), select(-quality),
                                   e_loss.expand(len(idx)), rank_loss.expand(len(idx)),
                                   ((pred - energy).abs() * valid).sum(1) / valid.sum(1)], dim=1))
        first_atom = a[:, :, 0]
        charge = values["charge"][first_atom]
        active = values["terms"][first_atom, 1] > 0
        baseline = (values["terms"][a, 0] * mask).sum(-1)
        errors.append(torch.stack([pred[valid] - energy[valid], rigid[valid] - energy[valid],
                                   charge[valid], active[valid], baseline[valid] - energy[valid]], dim=1))
    first, best, truth, score, pose, loss, rank_loss, mae = torch.cat(totals).cpu().numpy().T
    err, base, charge, active, pre = torch.cat(errors).cpu().numpy().astype("d").T
    if not all(np.isfinite(v).all() for v in (err, base, loss, rank_loss)):
        raise ValueError("Non-finite validation result")
    metrics = dict(cases=len(mae), poses=len(err), case_mae=float(mae.mean()), mae=float(abs(err).mean()),
                   median_ae=float(np.median(abs(err))), p90_ae=float(np.quantile(abs(err), .90)),
                   rmse=float(np.sqrt((err**2).mean())), bias=float(err.mean()), rigid_mae=float(abs(base).mean()),
                   baseline_mae=float(abs(pre).mean()), energy_loss=float(loss.mean()), rank_loss=float(rank_loss.mean()),
                   pose_median=float(np.median(pose)))
    for label, group in (("neutral", charge == 0), ("positive", charge > 0), ("negative", charge < 0),
                         ("active", active == 1), ("stationary", active == 0)):
        if group.any():
            metrics[label + "_poses"] = int(group.sum())
            metrics[label + "_mae"] = float(abs(err[group]).mean())
    for key, x in zip(("site", "oracle", "reference", "predicted_energy", "pose"), (first, best, truth, score, pose)):
        metrics[key] = int((x < 2.).sum())
    return metrics


def save(path, model, mean, std, manifest, data, fit, args, epoch, metrics):
    weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    extra = fit[data["alternate"][fit]]
    original = fit[~data["alternate"][fit]]
    np.savez(path, **weights, mean=mean.cpu().numpy(), std=std.cpu().numpy(), schema=dataset.SCHEMA,
             energy_scale=ENERGY_SCALE, fit_ids=data["pdb"][original], fit_uids=data["accession"][original],
             alternate_ids=data["pdb"][extra], alternate_poses=int(data["poses"][extra].sum()),
             fit_poses=int(data["poses"][fit].sum()), batch=args.batch, epochs=args.epochs,
             lr=args.lr, dropout=args.dropout, hidden=model.net[0].out_features,
             cuda_graphs=getattr(args, "cuda_graphs", False),
             seed=args.seed, epoch=epoch, rank_weight=args.rank_weight, **manifest, metrics=json.dumps(metrics),
             trainer_sha256=dataset.digest(Path(__file__).read_bytes()), torch_version=str(torch.__version__))


def graph_updates(update):
    """Capture a training step per padded shape, each with its own buffers.

    AdamW state must exist before capture. The first three real steps on
    the side stream also warm up the CUDA libraries without extra updates.
    """
    graphs = {}
    def replay(batch, iteration):
        if iteration < 3:
            return update(batch)
        shape = batch[0].shape
        if shape not in graphs:
            buffers = [torch.empty_like(t) for t in batch[:4]]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                loss = update((*buffers, None))
            graphs[shape] = graph, buffers, loss
        graph, buffers, loss = graphs[shape]
        for dst, src in zip(buffers, batch):
            dst.copy_(src)
        graph.replay()
        # The next replay overwrites the captured scalar.
        return loss.clone()
    return replay


def train(args):
    if not (args.batch > 0 and args.epochs > 0 and 0 <= args.dropout < 1 and
            0 < args.lr < float("inf") and 0 <= args.rank_weight < float("inf")):
        raise ValueError("Invalid training options")
    device = torch.device(args.device)
    if getattr(args, "cuda_graphs", False):
        if device.type != "cuda":
            raise ValueError("CUDA graphs require --device cuda")
        with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
            return run(args, device, capture=True)
    return run(args, device, capture=False)


def run(args, device, *, capture):
    gpu = device.type == "cuda"
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    print(torch.__version__, torch.cuda.get_device_name(device) if gpu else device, args, flush=True)
    t0 = time.monotonic()
    manifest, data, fit, valid = load(args.input, args.fit_targets, args.alternate)
    examples = subset(data, fit)
    values, mean, std = preprocess(examples, device, mixed=gpu)
    tr = list(batches(examples, values, args.batch, fixed_poses=capture))
    del examples
    heldout = subset(data, valid)
    validation, _, _ = preprocess(heldout, device, (mean, std))
    va = list(batches(heldout, validation, args.batch))
    del heldout
    data = {k: data[k] for k in ("alternate", "pdb", "accession", "poses")}
    model = DrusML1(args.dropout, hidden=getattr(args, "hidden", HIDDEN)).to(device)
    ema = copy.deepcopy(model).eval()
    # A CUDA graph reads the same device scalar on every replay. Update it
    # in place so the captured optimizer follows the full cosine schedule.
    lr = torch.tensor(args.lr, device=device) if capture else args.lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.06, fused=gpu, capturable=capture)
    def update(batch):
        opt.zero_grad(set_to_none=True)
        loss = step(model, values, batch, args.rank_weight, mixed=gpu)[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .045)
        return loss.detach()
    replay = graph_updates(update) if capture else None
    total_steps = args.epochs * len(tr)
    iteration = 0
    print("prepared", len(fit), len(valid), values["x"].shape, "CUDA MB",
          int(torch.cuda.max_memory_allocated() // 1000000) if gpu else 0, flush=True)
    rng = np.random.default_rng(args.seed)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for i in rng.permutation(len(tr)):
            rate = .0002 + .5 * (args.lr - .0002) * (1 + math.cos(math.pi * iteration / total_steps))
            if replay is None:
                opt.param_groups[0]["lr"] = rate
                train_losses.append(update(tr[i]))
            else:
                lr.fill_(rate)
                train_losses.append(replay(tr[i], iteration))
            iteration += 1
        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            metrics = evaluate(ema, validation, va)
            print(json.dumps(dict(epoch=epoch, train=float(torch.stack(train_losses).mean()),
                                  seconds=round(time.monotonic() - t0, 2), **metrics)), flush=True)
            objective = metrics["energy_loss"] + args.rank_weight * metrics["rank_loss"]
            if objective < best:
                best = objective
                save(args.out + "-best.npz", ema, mean, std, manifest, data, fit, args, epoch, metrics)
    save(args.out + "-end.npz", ema, mean, std, manifest, data, fit, args, epoch, metrics)
    print("COMPLETE", round(time.monotonic() - t0, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", default="drusml1")
    p.add_argument("--alternate", type=Path, help="Add matched Druse dominant forms to training only")
    p.add_argument("--fit-targets", type=int, help="Restrict training to this many hashed UniProt targets for a learning curve")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--hidden", type=int, default=HIDDEN, choices=HIDDEN_CHOICES,
                   help="Width for capacity studies. Metal export requires the runtime width.")
    p.add_argument("--seed", type=int, default=2127)
    p.add_argument("--epochs", type=int, default=48)
    p.add_argument("--rank-weight", type=float, default=.6)
    p.add_argument("--dropout", type=float, default=.05)
    p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--cuda-graphs", action="store_true", help="Replay padded training steps on CUDA")
    train(p.parse_args())
