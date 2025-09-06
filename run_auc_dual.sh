#!/usr/bin/env bash
set -euo pipefail

# ===== User settings =====
PY=${PY:-python}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-200}
BATCH=${BATCH:-256}
LR=${LR:-1e-4}

# Fixed as requested
SRC_PRIOR=0.5
TGT_PRIOR=0.5

# Risks to evaluate: aucps ([1]) and pucov ([2]+[3])
RISKS=("aucps" "pucov")

# Dynamic IW (used when risk=='pucov')
BETA=${BETA:-0.5}       # mix coef for Eq.(20)
ALPHA=${ALPHA:-0.2}     # relative density ratio param
IW_STEPS=${IW_STEPS:-1} # #IW updates per batch
IW_HIDDEN=${IW_HIDDEN:-128}

# Output root (per risk subfolder will be created inside)
OUT_ROOT=${OUT_ROOT:-experiments_auc}

# Dataset pairs
pairs=(
  "mnist usps"
  "mnist svhn"
  "cifar cifar10c"
  "cifar cifarv2"
  "cifar cinic"
)

# Seeds
seeds=(42 43 44 45 46)

# ===== 1) Run all experiments =====
for RISK in "${RISKS[@]}"; do
  for pair in "${pairs[@]}"; do
    read -r TR TE <<< "${pair}"
    for SEED in "${seeds[@]}"; do
      OUTDIR="${OUT_ROOT}/${RISK}/${TR}_to_${TE}/seed_${SEED}"
      mkdir -p "${OUTDIR}"
      echo ">>> Run: risk=${RISK}, ${TR} -> ${TE}, seed=${SEED}"
      if [[ "${RISK}" == "pucov" ]]; then
        ${PY} main.py \
          --risk "${RISK}" \
          --train_dataset "${TR}" \
          --test_dataset "${TE}" \
          --epochs ${EPOCHS} \
          --batch_size ${BATCH} \
          --lr ${LR} \
          --src_prior ${SRC_PRIOR} \
          --tgt_prior ${TGT_PRIOR} \
          --gpu ${GPU} \
          --seed ${SEED} \
          --beta ${BETA} \
          --alpha ${ALPHA} \
          --iw_steps ${IW_STEPS} \
          --iw_hidden ${IW_HIDDEN} \
          --out_dir "${OUTDIR}"
      else
        ${PY} main.py \
          --risk "${RISK}" \
          --train_dataset "${TR}" \
          --test_dataset "${TE}" \
          --epochs ${EPOCHS} \
          --batch_size ${BATCH} \
          --lr ${LR} \
          --src_prior ${SRC_PRIOR} \
          --tgt_prior ${TGT_PRIOR} \
          --gpu ${GPU} \
          --seed ${SEED} \
          --out_dir "${OUTDIR}"
      fi
    done
  done
done

# ===== 2) Aggregate results (per risk) =====
${PY} - <<'PYCODE'
import os, json, math, numpy as np

OUT_ROOT = os.environ.get("OUT_ROOT", "experiments_auc")
RISKS = ["aucps", "pucov"]
pairs = [
  ("mnist","usps"),
  ("mnist","svhn"),
  ("cifar","cifar10c"),
  ("cifar","cifarv2"),
  ("cifar","cinic"),
]
seeds = [42,43,44,45,46]

def filt(xs):
    return [x for x in xs if (x is not None) and (not (isinstance(x,float) and math.isnan(x)))]

def ms(xs):
    if len(xs)==0: return ("NaN","NaN")
    arr = np.array(xs, dtype=float)
    mean = np.nanmean(arr)
    std  = np.nanstd(arr, ddof=1) if len(arr)>1 else 0.0
    return (f"{mean:.4f}", f"{std:.4f}")

for risk in RISKS:
    lines = []
    lines.append("Pair\tacc_max(mean±std)\tmacro_f1_max(mean±std)\tauc_max(mean±std)")
    for tr, te in pairs:
        accs, f1s, aucs = [], [], []
        for sd in seeds:
            path = os.path.join(OUT_ROOT, risk, f"{tr}_to_{te}", f"seed_{sd}", "run_result.json")
            if not os.path.exists(path): 
                continue
            with open(path, "r") as f:
                d = json.load(f)
            accs.append(d.get("best_acc", None))
            f1s.append(d.get("best_macro_f1", None))
            aucs.append(d.get("best_auc", None))
        acc_m, acc_s = ms(filt(accs))
        f1_m,  f1_s  = ms(filt(f1s))
        auc_m, auc_s = ms(filt(aucs))
        lines.append(f"{tr}->{te}\t{acc_m}±{acc_s}\t{f1_m}±{f1_s}\t{auc_m}±{auc_s}")

    out_dir = os.path.join(OUT_ROOT, risk)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "summary.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n=== {risk} summary ===")
    print("\n".join(lines))
    print(f"[Saved] {out_path}")

# Optional: combined comparison table
lines = ["Pair\tacc_max(aucps)\tacc_max(pucov)\tmacro_f1_max(aucps)\tmacro_f1_max(pucov)\tauc_max(aucps)\tauc_max(pucov)"]
def load_means(root, risk):
    tbl = {}
    for tr, te in pairs:
        accs, f1s, aucs = [], [], []
        for sd in seeds:
            path = os.path.join(root, risk, f"{tr}_to_{te}", f"seed_{sd}", "run_result.json")
            if not os.path.exists(path): continue
            with open(path, "r") as f: d = json.load(f)
            accs.append(d.get("best_acc", None))
            f1s.append(d.get("best_macro_f1", None))
            aucs.append(d.get("best_auc", None))
        acc_m, _ = ms(filt(accs))
        f1_m,  _ = ms(filt(f1s))
        auc_m, _ = ms(filt(aucs))
        tbl[(tr,te)] = (acc_m, f1_m, auc_m)
    return tbl

tbl_aucps = load_means(OUT_ROOT, "aucps")
tbl_pucov = load_means(OUT_ROOT, "pucov")
for tr, te in pairs:
    a1,f1,au1 = tbl_aucps.get((tr,te), ("NaN","NaN","NaN"))
    a2,f2,au2 = tbl_pucov.get((tr,te), ("NaN","NaN","NaN"))
    lines.append(f"{tr}->{te}\t{a1}\t{a2}\t{f1}\t{f2}\t{au1}\t{au2}")

comb = os.path.join(OUT_ROOT, "combined_summary.txt")
with open(comb, "w") as f:
    f.write("\n".join(lines))
print(f"\n[Saved] {comb}")
PYCODE
