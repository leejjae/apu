# main.py
import os
import json
import math
import argparse
import random
import numpy as np
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, SGD
from torch.utils.data import random_split, DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from dataloader import DataManager
from model import build_model
from risk import purr_risk, auc_posshift_risk, pu_auc_covshift_risk


# ---------------------------
# Utils
# ---------------------------

def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 재현성 모드 (필요시 성능 저하 가능)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_val_loss(
    model: nn.Module,
    lp, ltru, lteu,
    risk_name: str,
    pi_tr: float,
    pi_te: float,
    beta: float,
    alpha: float,
    r_head: nn.Module = None
) -> float:
    """Validation loss using the same risk (no grad)."""
    model.eval()
    it_p, it_tru, it_teu = iter(lp), iter(ltru), iter(lteu)
    steps = min(len(lp), len(ltru), len(lteu))
    total = 0.0
    for _ in range(steps):
        bp = next(it_p); btru = next(it_tru); bteu = next(it_teu)
        xb_p  = bp[0] if isinstance(bp, (list, tuple)) else bp
        xb_tr = btru; xb_te = bteu
        dev = next(model.parameters()).device
        xb_p  = xb_p.to(dev, non_blocking=True)
        xb_tr = xb_tr.to(dev, non_blocking=True)
        xb_te = xb_te.to(dev, non_blocking=True)

        if risk_name == "pucov":
            assert r_head is not None, "r_head required for pucov validation"
            h_p  = extract_features(model, xb_p)
            h_tr = extract_features(model, xb_tr)
            w_p  = r_head(h_p)
            w_tr = r_head(h_tr)
            loss = pu_auc_covshift_risk(model, xb_p, xb_tr, xb_te, w_pos=w_p, w_tru=w_tr, beta=beta)
        elif risk_name == "purr":
            loss = purr_risk(model, xb_p, xb_tr, xb_te, pi_tr=pi_tr, pi_te=pi_te)
        else:  # "aucps"
            loss = auc_posshift_risk(model, xb_p, xb_tr, xb_te, pi_tr=pi_tr)
        total += float(loss.item())
    return total / max(steps, 1)



@torch.no_grad()
def evaluate(model: nn.Module, test_loader, device: torch.device) -> dict:
    """
    test_loader는 (img, y_true, y[,_idx]) 형태라고 가정.
    y_true ∈ {+1, -1}. 스코어는 시그모이드 확률로 계산.
    """
    model.eval()
    all_probs = []
    all_logits = []
    all_ytrue = []

    for batch in test_loader:
        # batch tuple 길이 호환: 3 또는 4
        if isinstance(batch, (list, tuple)):
            x, y_true = batch[0], batch[1]
        else:
            # 혹시 (x만)만 나오는 경우는 지원 안 함
            raise ValueError("test_loader must return (x, y_true, y[, ...])")

        x = x.to(device, non_blocking=True)
        logits = model(x).detach()  # (N,)
        probs = torch.sigmoid(logits)

        all_logits.append(logits.cpu())
        all_probs.append(probs.cpu())
        all_ytrue.append(y_true.cpu())

    all_logits = torch.cat(all_logits).numpy()
    all_probs  = torch.cat(all_probs).numpy()
    all_ytrue  = torch.cat(all_ytrue).numpy()

    # 스칼라 라벨 {+1, -1} → {1, 0}
    y_true01 = (all_ytrue == 1).astype(np.int32)
    y_pred01 = (all_probs >= 0.5).astype(np.int32)

    metrics = {}
    metrics["acc"] = float(accuracy_score(y_true01, y_pred01))
    metrics["macro_f1"] = float(f1_score(y_true01, y_pred01, average="macro"))

    # AUC: 양/음성 모두 존재해야 계산 가능
    try:
        # 확률 입력 권장
        metrics["auc"] = float(roc_auc_score(y_true01, all_probs))
    except Exception:
        # 한 클래스만 있거나 등등
        metrics["auc"] = float("nan")

    return metrics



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
    """
    - "pucov": PU-AUC under covariate shift with dynamic IW (Eq.17-20,23)
    - "aucps": AUC under positive distribution shift
    - "purr" : PURR
    """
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

        xb_tru = btru
        xb_teu = bteu

        xb_p   = xb_p.to(device, non_blocking=True)
        xb_tru = xb_tru.to(device, non_blocking=True)
        xb_teu = xb_teu.to(device, non_blocking=True)

        if risk_name == "pucov":
            assert r_head is not None and opt_r is not None, "r_head/opt_r required for pucov"
            # ----- (A) dynamic IW step (Eq.23): update r_head; freeze backbone -----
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

            # ----- (B) classifier step (Eq.20): update model; keep weights fixed -----
            # compute weights on current batch (no grad to r_head)
            with torch.no_grad():
                h_p  = extract_features(model, xb_p)
                h_tr = extract_features(model, xb_tru)
                w_p  = r_head(h_p).detach()
                w_tr = r_head(h_tr).detach()

            optimizer.zero_grad(set_to_none=True)
            loss = pu_auc_covshift_risk(model, xb_p, xb_tru, xb_teu, w_pos=w_p, w_tru=w_tr, beta=beta)
            loss.backward()
            optimizer.step()

        else:
            optimizer.zero_grad(set_to_none=True)
            if risk_name == "purr":
                loss = purr_risk(model, xb_p, xb_tru, xb_teu, pi_tr=pi_tr, pi_te=pi_te)
            else:  # "aucps"
                loss = auc_posshift_risk(model, xb_p, xb_tru, xb_teu, pi_tr=pi_tr)
            loss.backward()
            optimizer.step()

        running += float(loss.item())

    return running / max(steps, 1)



# ---------- Feature extractor helpers (share backbone weights) ----------
from model import LeNet5, CNNcifar, ConvNet28, CifarResNet18

@torch.no_grad()
def infer_feature_dim(model: nn.Module, sample: torch.Tensor) -> int:
    # temporarily switch to eval so BN doesn't require batch>1
    was_training = model.training
    model.eval()
    x = sample
    if x.shape[0] == 1:  # if single example, duplicate to avoid BN error
        reps = [2] + [1] * (x.dim() - 1)
        x = x.repeat(*reps)
    h = extract_features(model, x[:2])
    if was_training:
        model.train()
    return h.shape[1]

def extract_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return the penultimate representation (shared h(x))."""
    # LeNet5
    if isinstance(model, LeNet5):
        z = torch.tanh(model.conv1(x)); z = model.pool(z)
        z = torch.tanh(model.conv2(z)); z = model.pool(z)
        z = torch.flatten(z, 1)
        z = torch.tanh(model.fc1(z))
        z = torch.tanh(model.fc2(z))  # before fc3
        return z
    # ConvNet28
    if isinstance(model, ConvNet28):
        z = model.features(x)
        z = F.adaptive_avg_pool2d(z, 1)
        z = torch.flatten(z, 1)
        return z
    # CIFAR small CNN
    if isinstance(model, CNNcifar):
        z = model.stem(x)
        z = model.stage2(z)
        z = model.stage3(z)
        z = F.adaptive_avg_pool2d(z, 1)
        z = torch.flatten(z, 1)
        return z
    # ResNet18 for CIFAR
    if isinstance(model, CifarResNet18):
        z = model.relu(model.bn1(model.conv1(x)))
        z = model.layer1(z); z = model.layer2(z); z = model.layer3(z); z = model.layer4(z)
        z = F.adaptive_avg_pool2d(z, 1)
        z = torch.flatten(z, 1)
        return z
    # fallback: last-layer input not accessible; use logits as 1-dim "feature"
    return model(x).unsqueeze(1)


class RHead(nn.Module):
    """
    Small MLP to predict relative density ratio r(x) ≈ w_α(x) ∈ [0, 1/α].
    We output r(x) = (1/α) * sigmoid(z).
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
        r = torch.sigmoid(z).squeeze(1) / max(self.alpha, 1e-6)  # (N,)
        return r



def iw_objective_r_square(te_r: torch.Tensor, tr_r: torch.Tensor, alpha: float) -> torch.Tensor:
    term_te = (alpha * te_r.pow(2) - 2.0 * te_r).mean()
    term_tr = ((1.0 - alpha) * tr_r.pow(2)).mean()
    return term_te + term_tr

def build_optim(params, name: str = "adam", lr: float = 1e-3, wd: float = 0.0):
    name = name.lower()
    if name == "adam":
        return Adam(params, lr=lr, weight_decay=wd)
    elif name == "sgd":
        return SGD(params, lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


# ---------------------------
# Main
# ---------------------------

def main():
    parser = argparse.ArgumentParser()
    # 데이터/실험 설정
    parser.add_argument("--train_dataset", type=str, default='cifar',
                        choices=["mnist", "usps", "svhn", "cifar", "cifar10c", "cifarv2", "cinic"])
    parser.add_argument("--test_dataset", type=str, default='cinic',
                        choices=["mnist", "usps", "svhn", "cifar", "cifar10c", "cifarv2", "cinic"])
    parser.add_argument("--num_labeled", type=int, default=1000)
    parser.add_argument("--num_unlabeled", type=int, default=5000)
    parser.add_argument("--src_prior", type=float, default=0.5)
    parser.add_argument("--tgt_prior", type=float, default=0.5)

    # 학습 하이퍼파라미터
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--arch", type=str, default="auto", choices=["auto", "convnet28", "resnet18"])
    parser.add_argument("--risk", type=str, default="pucov", choices=["pucov", "aucps", "purr"])
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--early_stop", action="store_true")
    parser.add_argument("--beta", type=float, default=0.5, help="mixing coef for Eq.(20)")
    parser.add_argument("--alpha", type=float, default=0.2, help="relative density ratio parameter (Eq.21)")
    parser.add_argument("--iw_hidden", type=int, default=128, help="hidden width for r-head")
    parser.add_argument("--iw_steps", type=int, default=1, help="#IW updates per batch")


    # 기타
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="experiments_purr")
    parser.add_argument("--save_best", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # DataManager
    dm = DataManager(
        train_dataset=args.train_dataset,
        test_dataset=args.test_dataset,
        num_labeled=args.num_labeled,
        num_unlabeled=args.num_unlabeled,
        src_prior=args.src_prior,
        tgt_prior=args.tgt_prior
    )

    # 표준 로더(평가용), PURR용 3-로더(학습용)
    train_loader, val_loader, test_loader = dm.get_data()
    lp, ltru, lteu = dm.get_pu_data()
    def _resolve_dataset(dl_or_ds):
    # DataLoader -> dataset, Subset -> 그대로, Dataset -> 그대로
        if hasattr(dl_or_ds, "dataset"):  # DataLoader
            return dl_or_ds.dataset
        return dl_or_ds  # already Dataset/Subset

    # 1) underlying datasets
    _pos_ds = _resolve_dataset(lp)
    _tru_ds = _resolve_dataset(ltru)

    # 2) split sizes (reproducible)
    val_ratio = 0.1
    g_pos = torch.Generator().manual_seed(args.seed + 123)
    g_tru = torch.Generator().manual_seed(args.seed + 456)

    n_val_pos = max(1, int(round(val_ratio * len(_pos_ds))))
    n_tr_pos  = max(1, len(_pos_ds) - n_val_pos)
    # 길이 합 검증
    assert n_tr_pos + n_val_pos == len(_pos_ds), f"pos split mismatch: {n_tr_pos}+{n_val_pos}!={len(_pos_ds)}"

    n_val_tru = max(1, int(round(val_ratio * len(_tru_ds))))
    n_tr_tru  = max(1, len(_tru_ds) - n_val_tru)
    assert n_tr_tru + n_val_tru == len(_tru_ds), f"tru split mismatch: {n_tr_tru}+{n_val_tru}!={len(_tru_ds)}"

    # 3) random split
    _pos_tr, _pos_val = random_split(_pos_ds, [n_tr_pos, n_val_pos], generator=g_pos)
    _tru_tr, _tru_val = random_split(_tru_ds, [n_tr_tru, n_val_tru], generator=g_tru)

    # 4) rebuild loaders: train 이름은 기존과 동일, val은 lp_val / lu_val
    lp    = DataLoader(_pos_tr, batch_size=args.batch_size, shuffle=True,  drop_last=True)
    ltru  = DataLoader(_tru_tr, batch_size=args.batch_size, shuffle=True,  drop_last=True)

    lp_val = DataLoader(_pos_val, batch_size=args.batch_size, shuffle=False)
    lu_val = DataLoader(_tru_val, batch_size=args.batch_size, shuffle=False)


    # 모델 & 옵티마이저
    # 28x28 계열(mnist/usps/svhn)은 ConvNet28, CIFAR 계열은 ResNet18 선택(arch="auto"면 자동)
    model = build_model(args.train_dataset, arch=args.arch)
    model.to(device)
    optimizer = build_optim(model.parameters(), args.optimizer, args.lr, args.weight_decay)

    best_acc, best_f1, best_auc = -1.0, -1.0, -math.inf
    
    best_state = None
    best_epoch = 0
    best_val_loss = float("inf")
    patience_left = args.patience

    r_head, opt_r = None, None
    for epoch in range(1, args.epochs + 1):
        # Build/refresh r_head only once
        if args.risk == 'pucov' and (r_head is None or opt_r is None):
            # get a sample to infer feature dim
            sample_batch = next(iter(ltru))
            x_sample = sample_batch[0] if isinstance(sample_batch, (list, tuple)) else sample_batch
            x_sample = x_sample.to(device)
            if x_sample.shape[0] == 1:
                reps = [2] + [1]*(x_sample.dim()-1)
                x_sample = x_sample.repeat(*reps)

            feat_dim = infer_feature_dim(model, x_sample)
            r_head = RHead(in_dim=feat_dim, hidden=args.iw_hidden, alpha=args.alpha).to(device)
            opt_r = build_optim(r_head.parameters(), name=args.optimizer, lr=args.lr, wd=args.weight_decay)


        train_loss = train_one_epoch(
            model, optimizer, lp, ltru, lteu,
            pi_tr=args.src_prior, pi_te=args.tgt_prior, device=device,
            risk_name=args.risk, beta=args.beta, alpha=args.alpha,
            r_head=(r_head if args.risk=='pucov' else None),
            opt_r=(opt_r if args.risk=='pucov' else None),
            iw_steps=args.iw_steps
        )

        val_loss = compute_val_loss(
            model, lp_val, lu_val, lteu,
            risk_name=args.risk, pi_tr=args.src_prior, pi_te=args.tgt_prior,
            beta=args.beta, alpha=args.alpha, r_head=r_head if args.risk=='pucov' else None
        )


        improved = val_loss < best_val_loss - 1e-8
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1


        metrics = evaluate(model, test_loader, device)
        print(f"[Epoch {epoch:03d}] "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"acc={metrics['acc']:.4f} | "
                f"macro_f1={metrics['macro_f1']:.4f} | "
                f"auc={metrics['auc']:.4f}")
        
        if args.early_stop and patience_left <= 0:
            print(f"[EarlyStop] Stop at epoch {epoch} (best @ {best_epoch})")
            break
        
    if args.early_stop and best_state is not None:
        model.load_state_dict(best_state)

    es_metrics = evaluate(model, test_loader, device)


    # 마지막 모델 저장(옵션)
    run_result = {
    "seed": args.seed,
    "es_acc": float(es_metrics["acc"]),
    "es_macro_f1": float(es_metrics["macro_f1"]),
    "es_auc": (None if (es_metrics["auc"] != es_metrics["auc"]) else float(es_metrics["auc"]))
    }
    with open(os.path.join(args.out_dir, "run_result.json"), "w") as f:
        json.dump(run_result, f, indent=2)

    print(f"RESULT seed={args.seed} acc_es={run_result['es_acc']:.4f} "
      f"f1_es={run_result['es_macro_f1']:.4f} auc_es={run_result['es_auc'] if run_result['es_auc'] is not None else 'NaN'}")




if __name__ == "__main__":
    main()
