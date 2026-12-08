import os
import copy
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from collections import defaultdict

from torch.utils.data import TensorDataset, DataLoader

from utils.load_data import load_single_dataset
from utils.model import build_model

EPS = 1e-12
PROTOCOLS = {"a": ([1], [2, 3, 4]), "b": ([1, 2], [3, 4]), "c": ([1, 2, 3], [4])}
PROTOCOL_NAMES = {"a": "P1", "b": "P2", "c": "P3"}


def get_args():
    p = argparse.ArgumentParser(
        "Large-Scale Cross-Day SEI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Data
    p.add_argument("--dataset_root", type=str, default="dataset")
    p.add_argument("--dataset", type=str, default="ManyTx")
    p.add_argument("--tx_num", type=int, default=150)
    p.add_argument("--is_eq", type=str, default="equalized",
                   choices=["equalized", "non_equalized"])
    p.add_argument("--rx_indices", type=int, nargs="+", default=list(range(18)))
    p.add_argument("--protocol", type=str, default=None, choices=list(PROTOCOLS),
                   help="a: D1->D2-4, b: D1-2->D3-4, c: D1-3->D4 "
                        "(overrides --date_pretrain / --date_test)")
    p.add_argument("--date_pretrain", type=int, nargs="+", default=[1])
    p.add_argument("--date_test", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--sig_len", type=int, default=256)

    # Model
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--use_filter", type=int, default=1)
    p.add_argument("--n_filters", type=int, default=4)

    # Training
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--val_ratio", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min_delta", type=float, default=0.0)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=0)

    # Fusion (same-day grouping)
    p.add_argument("--min_collab_rx", type=int, default=2)
    p.add_argument("--collab_trials", type=int, default=50)

    # Runtime
    p.add_argument("--mode", type=str, default="test_only",
                   choices=["train_test", "test_only"])
    p.add_argument("--weights_root", type=str, default="weights")
    p.add_argument("--device", type=str,
                   default="cuda:0" if torch.cuda.is_available() else "cpu")

    args = p.parse_args()
    if args.protocol is not None:
        args.date_pretrain, args.date_test = PROTOCOLS[args.protocol]
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_generator(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_tag(args):
    flt = f"flt{args.n_filters}" if args.use_filter else "fltOff"
    return (f"specformer_{flt}_sd{args.seed}"
            f"_dim{args.dim}_dep{args.depth}_h{args.heads}_p{args.patch}"
            f"_do{args.dropout}_tx{args.tx_num}_{args.is_eq}")


def make_subdir(args):
    flt = f"f{args.n_filters}" if args.use_filter else "fOff"
    days = "".join(str(d) for d in args.date_pretrain)
    return f"dep{args.depth}_p{args.patch}_{flt}_d{days}_sd{args.seed}"


def make_ckpt_path(args):
    # e.g. weights/dep1_p16_f4_d1_sd0/specformer_flt4_sd0_..._equalized.pt
    return os.path.join(args.weights_root, make_subdir(args), f"{make_tag(args)}.pt")


def build_dataset(args, date_indices):
    """Returns X (N, 2, L), Y (transmitter), R (receiver) and D (acquisition day)."""
    xs, ys, rs, ds, loaded, skipped = [], [], [], [], [], []
    for rx in args.rx_indices:
        for d in date_indices:
            try:
                x, y = load_single_dataset(
                    dataset=args.dataset, rx_index=rx, date_index=d,
                    tx_num=args.tx_num, is_eq=args.is_eq, dataset_root=args.dataset_root)
            except FileNotFoundError:
                skipped.append((rx, d))
                continue
            if y is None or len(y) == 0:
                skipped.append((rx, d))
                continue
            xs.append(x.astype(np.float32))
            ys.append(y.astype(np.int64))
            rs.append(np.full(len(y), rx, dtype=np.int64))
            ds.append(np.full(len(y), d, dtype=np.int64))
            loaded.append((rx, d))
    print(f"[data] days={list(date_indices)} loaded {len(loaded)} (rx, day) pairs, "
          f"skipped {len(skipped)}")
    if not xs:
        raise RuntimeError("No usable data; check path / is_eq / rx_indices / dates.")
    return (np.concatenate(xs, 0), np.concatenate(ys, 0), np.concatenate(rs, 0),
            np.concatenate(ds, 0))


def random_split(n, val_ratio, seed):
    idx = np.random.default_rng(seed).permutation(n)
    k = int(n * (1 - val_ratio))
    return idx[:k], idx[k:]


def make_loader(X, Y, args, shuffle, drop_last=False):
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(Y))
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, drop_last=drop_last,
                      generator=make_generator(args.seed), worker_init_fn=seed_worker)


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.best_state = None
        self.counter = 0

    def step(self, metric, model):
        if self.best is None or metric > self.best + self.min_delta:
            self.best = metric
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def build_optim_sched(model, args):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(0, args.warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs - warmup), eta_min=args.min_lr)
    if warmup == 0:
        return opt, cosine
    warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, end_factor=1.0,
                                             total_iters=warmup)
    return opt, torch.optim.lr_scheduler.SequentialLR(opt, [warm, cosine], milestones=[warmup])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        pred = model(xb.to(device)).argmax(1).cpu()
        correct += (pred == yb).sum().item()
        total += yb.numel()
    return correct / max(total, 1)


@torch.no_grad()
def predict_probs(model, X, args):
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X).float()),
                        batch_size=args.batch_size, shuffle=False)
    out = [torch.softmax(model(xb.to(args.device)), 1).cpu().numpy() for (xb,) in loader]
    return np.concatenate(out, 0)


def source_val_loader(args):
    """The held-out 30% of the source-day samples, i.e., the split used for early stopping."""
    X, Y, _, _ = build_dataset(args, args.date_pretrain)
    tr, va = random_split(len(X), args.val_ratio, args.seed)
    return X, Y, tr, va


def run_train(args, model, ckpt):
    X, Y, tr, va = source_val_loader(args)
    train_loader = make_loader(X[tr], Y[tr], args, shuffle=True, drop_last=True)
    val_loader = make_loader(X[va], Y[va], args, shuffle=False) if len(va) > 0 else None

    opt, sched = build_optim_sched(model, args)
    crit = nn.CrossEntropyLoss()
    stopper = EarlyStopping(args.patience, args.min_delta) if val_loader is not None else None

    for ep in range(1, args.epochs + 1):
        model.train()
        running, t0 = 0.0, time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(args.device), yb.to(args.device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item()
        sched.step()
        msg = (f"[train] epoch {ep:02d} | loss {running / len(train_loader):.4f} "
               f"| lr {opt.param_groups[0]['lr']:.2e} | {time.time() - t0:.1f}s")
        if val_loader is not None:
            acc = evaluate(model, val_loader, args.device)
            print(msg + f" | val acc {acc:.4f}")
            if stopper.step(acc, model):
                print(f"[early-stop] epoch {ep}, best val acc {stopper.best:.4f}")
                break
        else:
            print(msg)

    if stopper is not None:
        stopper.restore(model)
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    print(f"[save] {ckpt}")


# =============================================================================
# Multi-receiver collaborative decision (same-day grouping)
# =============================================================================
# hard: majority vote, soft: arithmetic mean, geo: geometric mean (mean log-probability)
FUSION_MODES = ("hard", "soft", "geo")


def fuse_predict(P, mode):
    if mode == "hard":
        return int(np.bincount(P.argmax(1), minlength=P.shape[1]).argmax())
    if mode == "soft":
        return int(P.mean(0).argmax())
    if mode == "geo":
        return int(np.log(P + EPS).mean(0).argmax())
    raise ValueError(mode)


def build_pools(Y, R, D, min_rx):
    """pools[c] = list over target days of [sample indices of c at receiver r on that day, ...].

    Days on which c is observed by fewer than min_rx receivers are skipped. Transmitters,
    days and receivers are in ascending order and indices are ascending within each list.
    """
    keys, inv = np.unique(np.stack([Y, D, R], 1), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(keys) + 1))
    by_day = defaultdict(lambda: defaultdict(list))
    for k, (c, d, _) in enumerate(keys):
        by_day[int(c)][int(d)].append(order[bounds[k]:bounds[k + 1]])
    return {c: [rx for _, rx in sorted(days.items()) if len(rx) >= min_rx]
            for c, days in sorted(by_day.items())}


def collab_groups(Y, R, D, args, n_rx=None):
    """Fusion groups of one transmitter observed on the SAME target day.

    For each transmitter c, every group first draws one target day d (uniformly among the
    days on which c is observed by at least min_collab_rx receivers), then, if n_rx is given
    and smaller than the number of receivers that observed c on day d, a random subset of
    n_rx of these receivers, and finally one observation of c from every selected receiver.
    With n_rx = None (or n_rx >= available receivers) all receivers of that day are used.
    The generator is re-seeded on every call, so all settings use reproducible groups.
    """
    rng = np.random.default_rng(args.seed)
    for c, pools in build_pools(Y, R, D, args.min_collab_rx).items():
        if not pools:
            continue
        for _ in range(args.collab_trials):
            per_rx = pools[int(rng.integers(len(pools)))]
            if n_rx is not None and n_rx < len(per_rx):
                sel = np.sort(rng.choice(len(per_rx), n_rx, replace=False))
                per_rx = [per_rx[i] for i in sel]
            yield c, np.array([int(rng.choice(idx)) for idx in per_rx])


def collaborative_eval(probs, Y, R, D, args, n_rx=None):
    """Accuracy of the three fusion rules, all scored on the same groups."""
    correct = {m: 0 for m in FUSION_MODES}
    total = 0
    for c, grp in collab_groups(Y, R, D, args, n_rx):
        for m in FUSION_MODES:
            correct[m] += int(fuse_predict(probs[grp], m) == c)
        total += 1
    return {m: correct[m] / max(total, 1) for m in FUSION_MODES}


def run_eval(args, model):
    # source-day validation accuracy (no target-day data involved)
    Xs, Ys, _, va = source_val_loader(args)
    val_acc = evaluate(model, make_loader(Xs[va], Ys[va], args, shuffle=False), args.device)
    del Xs, Ys

    X, Y, R, D = build_dataset(args, args.date_test)
    probs = predict_probs(model, X, args)
    hit = probs.argmax(1) == Y
    fused = collaborative_eval(probs, Y, R, D, args)

    print(f"\n[result] source days {args.date_pretrain} -> target days {args.date_test}")
    print(f"    val acc (source): {val_acc * 100:.2f}")
    print(f"    single-Rx (all) : {hit.mean() * 100:.2f}")
    for mode in FUSION_MODES:
        print(f"    fusion {mode:<4}     : {fused[mode] * 100:.2f}")


def main():
    args = get_args()
    set_seed(args.seed)
    ckpt = make_ckpt_path(args)
    print(f"[ckpt] {ckpt}\n[mode] {args.mode}\n[device] {args.device}")

    model = build_model(args, args.tx_num).to(args.device)

    if args.mode == "test_only":
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"Weights not found at {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=args.device))
    else:
        run_train(args, model, ckpt)
    run_eval(args, model)


if __name__ == "__main__":
    main()
