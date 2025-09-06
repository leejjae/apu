#!/usr/bin/env bash
set -euo pipefail

# ===== 사용자 설정 =====
PY=python
GPU=0
EPOCHS=200
BATCH=256
LR=1e-4
SRC_PRIOR=0.5
TGT_PRIOR=0.5
OUT_ROOT="experiments_purr"   # ← 실행·집계 모두 이 루트를 사용

pairs=(
  "mnist usps"
  "mnist svhn"
  "cifar cifar10c"
  "cifar cifarv2"
  "cifar cinic"
)
seeds=(42 43 44 45 46)

# ===== 1) 전 실험 실행 =====
for pair in "${pairs[@]}"; do
  read -r TR TE <<< "${pair}"
  for SEED in "${seeds[@]}"; do
    OUTDIR="${OUT_ROOT}/${TR}_to_${TE}/seed_${SEED}"
    mkdir -p "${OUTDIR}"
    echo ">>> Run: ${TR} -> ${TE}, seed=${SEED}"
    ${PY} main.py \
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
  done
done

# ===== 2) 집계 및 summary.txt 생성 =====
# 여기서는 위에서 정의한 ${OUT_ROOT}를 그대로 사용하도록 변수 확장 허용(따옴표 없음)
${PY} - <<PYCODE
import os, json, math, numpy as np
OUT_ROOT = "${OUT_ROOT}"  # 실행 루트와 동일하게!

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

lines = []
lines.append("Pair\tacc_max(mean±std)\tmacro_f1_max(mean±std)\tauc_max(mean±std)")
for tr, te in pairs:
    accs, f1s, aucs = [], [], []
    for sd in seeds:
        path = os.path.join(OUT_ROOT, f"{tr}_to_{te}", f"seed_{sd}", "run_result.json")
        if not os.path.exists(path):
            continue
        with open(path, "r") as f:
            d = json.load(f)
        accs.append(d.get("best_acc", None))
        f1s.append(d.get("best_macro_f1", None))
        aucs.append(d.get("best_auc", None))
    accs = filt(accs); f1s = filt(f1s); aucs = filt(aucs)

    def ms(xs):
        if len(xs)==0: return ("NaN","NaN")
        arr = np.array(xs, dtype=float)
        mean = np.nanmean(arr)
        std  = np.nanstd(arr, ddof=1) if len(arr)>1 else 0.0
        return (f"{mean:.4f}", f"{std:.4f}")

    acc_m, acc_s = ms(accs)
    f1_m,  f1_s  = ms(f1s)
    auc_m, auc_s = ms(aucs)
    lines.append(f"{tr}->{te}\t{acc_m}±{acc_s}\t{f1_m}±{f1_s}\t{auc_m}±{auc_s}")

os.makedirs(OUT_ROOT, exist_ok=True)
with open(os.path.join(OUT_ROOT,"summary.txt"), "w") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
print(f"\n[Saved] {os.path.join(OUT_ROOT,'summary.txt')}")
PYCODE
