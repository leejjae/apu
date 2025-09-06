#!/usr/bin/env python
import os, json, math, argparse, random
from typing import Tuple
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader, Dataset, Subset

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from syn_dataset import make_syn_loaders
from risk import purr_risk, auc_posshift_risk, pu_auc_covshift_risk

# ---------------------------
# Utils
# ---------------------------
def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

@torch.no_grad()
def evaluate(model: nn.Module, test_loader, device: torch.device) -> dict:
    model.eval()
    all_probs, all_logits, all_ytrue = [], [], []
    for batch in test_loader:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            x, y_true = batch[0], batch[1]
        else:
            raise ValueError("test_loader must return (x, y_true, ...)")
        x = x.to(device, non_blocking=True)
        logits = model(x).detach()
        probs = torch.sigmoid(logits)
        all_logits.append(logits.cpu()); all_probs.append(probs.cpu()); all_ytrue.append(y_true.cpu())
    all_logits = torch.cat(all_logits).numpy()
    all_probs  = torch.cat(all_probs).numpy()
    all_ytrue  = torch.cat(all_ytrue).numpy()
    y_true01 = (all_ytrue == 1).astype(np.int32)
    y_pred01 = (all_probs >= 0.5).astype(np.int32)
    metrics = {
        "acc": float(accuracy_score(y_true01, y_pred01)),
        "macro_f1": float(f1_score(y_true01, y_pred01, average="macro")),
    }
    try:
        metrics["auc"] = float(roc_auc_score(y_true01, all_probs))
    except Exception:
        metrics["auc"] = float("nan")
    return metrics

# ---------------------------
# Vector model (MLP) + Feature extractor for dynamic IW
# ---------------------------
class MLP1D(nn.Module):
    def __init__(self, d_in: int, hidden: int = 25, hidden2: int = 12):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden2)
        self.fc3 = nn.Linear(hidden2, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None: nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = F.relu(self.fc1(x))
        z = F.relu(self.fc2(z))
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        logit = self.fc3(z).squeeze(1)
        return logit

@torch.no_grad()
def infer_feature_dim(model: nn.Module, sample: torch.Tensor) -> int:
    h = extract_features(model, sample[:1])
    return h.shape[1]

def extract_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if isinstance(model, MLP1D):
        return model.encode(x)
    return model(x).unsqueeze(1)

class RHead(nn.Module):
    """
    r(x) ≈ w_α(x) in [0, 1/α].  r(x) = (1/α) * sigmoid(z).
    """
    def __init__(self, in_dim: int, hidden: int = 128, alpha: float = 0.2):
        super().__init__()
        self.alpha = float(alpha)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 1)
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.net(h)
        r = torch.sigmoid(z).squeeze(1) / max(self.alpha, 1e-6)
        return r

def iw_objective_r_square(te_r: torch.Tensor, tr_r: torch.Tensor, alpha: float) -> torch.Tensor:
    term_te = (alpha * te_r.pow(2) - 2.0 * te_r).mean()
    term_tr = ((1.0 - alpha) * tr_r.pow(2)).mean()
    return term_te + term_tr

# ---------------------------
# Dataset views for training loaders
# ---------------------------
class ImagesOnlyView(Dataset):
    def __init__(self, base):
        self.base = base
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x = self.base[idx][0]
        return x

class PositiveOnlyView(Dataset):
    def __init__(self, base_subset):
        self.base = base_subset
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x = self.base[idx][0]
        return (x, torch.tensor(1.0))

# ---------------------------
# Optim helper
# ---------------------------
def build_optim(params, name: str = "adam", lr: float = 1e-3, wd: float = 0.0):
    name = name.lower()
    if name == "adam":
        return Adam(params, lr=lr, weight_decay=wd)
    elif name == "sgd":
        return SGD(params, lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer: {name}")

# ---------------------------
# Train one epoch
# ---------------------------
def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lp, ltru, lteu,
    pi_tr: float,
    pi_te: float,
    device: torch.device,
    risk_name: str = "pucov",
    beta: float = 0.5,
    alpha: float = 0.2,
    r_head: nn.Module = None,
    opt_r: torch.optim.Optimizer = None,
    iw_steps: int = 1
) -> float:
    model.train()
    it_p, it_tru, it_teu = iter(lp), iter(ltru), iter(lteu)
    steps = min(len(lp), len(ltru), len(lteu))
    running = 0.0
    for _ in range(steps):
        bp = next(it_p); btru = next(it_tru); bteu = next(it_teu)
        if isinstance(bp, (list, tuple)):
            xb_p = bp[0]
        else:
            raise ValueError("Positive loader must return (x, +1).")
        xb_tru = btru; xb_teu = bteu
        xb_p   = xb_p.to(device, non_blocking=True)
        xb_tru = xb_tru.to(device, non_blocking=True)
        xb_teu = xb_teu.to(device, non_blocking=True)

        if risk_name == "pucov":
            assert r_head is not None and opt_r is not None, "r_head/opt_r required for pucov"
            # (A) dynamic IW update on r_head (freeze backbone)
            for _step in range(max(1, iw_steps)):
                with torch.no_grad():
                    h_tr = extract_features(model, xb_tru)
                    h_te = extract_features(model, xb_teu)
                r_tr = r_head(h_tr)
                r_te = r_head(h_te)
                iw_loss = iw_objective_r_square(r_te, r_tr, alpha=alpha)
                opt_r.zero_grad(set_to_none=True)
                iw_loss.backward()
                opt_r.step()
            # (B) classifier step with current weights
            with torch.no_grad():
                h_p  = extract_features(model, xb_p)
                h_tr = extract_features(model, xb_tru)
                w_p  = r_head(h_p).detach()
                w_tr = r_head(h_tr).detach()
            optimizer.zero_grad(set_to_none=True)
            loss = pu_auc_covshift_risk(model, xb_p, xb_tru, xb_teu, w_pos=w_p, w_tru=w_tr, beta=beta)
            loss.backward(); optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)
            if risk_name == "purr":
                loss = purr_risk(model, xb_p, xb_tru, xb_teu, pi_tr=pi_tr, pi_te=pi_te)
            else:
                loss = auc_posshift_risk(model, xb_p, xb_tru, xb_teu, pi_tr=pi_tr)
            loss.backward(); optimizer.step()
        running += float(loss.item())
    return running / max(steps, 1)

# ---------------------------
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    # synthetic generation
    parser.add_argument("--n_src_pos", type=int, default=1000)
    parser.add_argument("--n_src_u", type=int, default=5000)
    parser.add_argument("--n_tgt_u", type=int, default=5000)
    parser.add_argument("--src_prior", type=float, default=0.5)
    parser.add_argument("--tgt_prior", type=float, default=0.5)
    parser.add_argument("--d_in", type=int, default=5)
    parser.add_argument("--d_sp", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--sigma_in2", type=float, default=0.05)
    parser.add_argument("--sigma_sp2", type=float, default=1.0)
    parser.add_argument("--noise_std", type=float, default=1e-3)
    parser.add_argument("--same_noise", action="store_true")

    # training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam","sgd"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)

    # model
    parser.add_argument("--hidden", type=int, default=500)
    parser.add_argument("--hidden2", type=int, default=32)

    # risks
    parser.add_argument("--risk", type=str, default="pucov", choices=["pucov","aucps","purr"])
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--iw_hidden", type=int, default=32)
    parser.add_argument("--iw_steps", type=int, default=1)

    # misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="experiments_syn")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # datasets
    src_ds, tgt_ds = make_syn_loaders(
        n_src_pos=args.n_src_pos, n_src_u=args.n_src_u, n_tgt_u=args.n_tgt_u,
        src_prior=args.src_prior, tgt_prior=args.tgt_prior,
        d_in=args.d_in, d_sp=args.d_sp, gamma=args.gamma,
        sigma_in2=args.sigma_in2, sigma_sp2=args.sigma_sp2,
        seed=args.seed, noise_std=args.noise_std, same_noise=args.same_noise
    )

    # split src concat into pos / unl subsets by index
    pos_idx = list(range(args.n_src_pos))
    unl_idx = list(range(args.n_src_pos, args.n_src_pos + args.n_src_u))
    src_pos_subset = Subset(src_ds, pos_idx)
    src_unl_subset = Subset(src_ds, unl_idx)

    # training loaders
    lp   = DataLoader(PositiveOnlyView(src_pos_subset), batch_size=args.batch_size, shuffle=True, drop_last=True)
    ltru = DataLoader(ImagesOnlyView(src_unl_subset),   batch_size=args.batch_size, shuffle=True, drop_last=True)
    lteu = DataLoader(ImagesOnlyView(tgt_ds),           batch_size=args.batch_size, shuffle=True, drop_last=True)

    # evaluation loader
    test_loader = DataLoader(tgt_ds, batch_size=args.batch_size*2, shuffle=False)

    # model
    x0, _, _ = src_ds[0]
    model = MLP1D(d_in=x0.shape[-1], hidden=args.hidden, hidden2=args.hidden2).to(device)
    opt = build_optim(model.parameters(), args.optimizer, args.lr, args.weight_decay)

    best_acc, best_f1, best_auc = -1.0, -1.0, float("nan")
    r_head, opt_r = None, None

    for epoch in range(1, args.epochs + 1):
        if args.risk == "pucov" and (r_head is None or opt_r is None):
            with torch.no_grad():
                sample_x = next(iter(ltru))
            sample_x = sample_x[:2].to(device)
            feat_dim = infer_feature_dim(model, sample_x)
            r_head = RHead(in_dim=feat_dim, hidden=args.iw_hidden, alpha=args.alpha).to(device)
            opt_r = build_optim(r_head.parameters(), args.optimizer, args.lr, args.weight_decay)

        train_loss = train_one_epoch(
            model, opt, lp, ltru, lteu,
            pi_tr=args.src_prior, pi_te=args.tgt_prior, device=device,
            risk_name=args.risk, beta=args.beta, alpha=args.alpha,
            r_head=(r_head if args.risk=="pucov" else None),
            opt_r=(opt_r if args.risk=="pucov" else None),
            iw_steps=args.iw_steps
        )
        metrics = evaluate(model, test_loader, device)
        best_acc = max(best_acc, metrics["acc"])
        best_f1  = max(best_f1, metrics["macro_f1"])
        if not (metrics["auc"] != metrics["auc"]):
            if (best_auc != best_auc) or (metrics["auc"] > best_auc):
                best_auc = metrics["auc"]

        print(f"[Epoch {epoch:03d}] loss={train_loss:.4f} | acc={metrics['acc']:.4f} | "
              f"macro_f1={metrics['macro_f1']:.4f} | auc={metrics['auc']:.4f}")

    run_result = {
        "seed": args.seed,
        "best_acc": float(best_acc),
        "best_macro_f1": float(best_f1),
        "best_auc": (None if (best_auc != best_auc) else float(best_auc))
    }
    with open(os.path.join(args.out_dir, "run_result.json"), "w") as f:
        json.dump(run_result, f, indent=2)
    print(f"RESULT seed={args.seed} acc_max={run_result['best_acc']:.4f} "
          f"f1_max={run_result['best_macro_f1']:.4f} auc_max={run_result['best_auc'] if run_result['best_auc'] is not None else 'NaN'}")

if __name__ == "__main__":
    main()
