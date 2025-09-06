#!/usr/bin/env bash
set -euo pipefail

# ===== User-configurable (env) =====
PY=${PY:-python}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-200}
BATCH=${BATCH:-256}
LR=${LR:-1e-4}
OUT_ROOT=${OUT_ROOT:-experiments_syn_all}

# synthetic generator sizes & knobs
N_SRC_POS=${N_SRC_POS:-1000}
N_SRC_U=${N_SRC_U:-5000}
N_TGT_U=${N_TGT_U:-5000}
D_IN=${D_IN:-5}
D_SP=${D_SP:-20}
GAMMA=${GAMMA:-0.5}
SIGMA_IN2=${SIGMA_IN2:-0.05}
SIGMA_SP2=${SIGMA_SP2:-1.0}
NOISE_STD=${NOISE_STD:-0.001}
SAME_NOISE=${SAME_NOISE:-0}   # 1 to enable

# risks
RISKS=("purr" "aucps" "pucov")

# prior pairs
PRIORS=( "0.5 0.5" "0.3 0.7" "0.7 0.3" )

# seeds
SEEDS=(43 44 45 46 47 48 49 50 51 52)

# dynamic IW for pucov
BETA=${BETA:-0.5}
ALPHA=${ALPHA:-0.2}
IW_STEPS=${IW_STEPS:-1}
IW_HIDDEN=${IW_HIDDEN:-128}

mkdir -p "${OUT_ROOT}"

# ===== 1) Run all experiments =====
for RISK in "${RISKS[@]}"; do
  for PR in "${PRIORS[@]}"; do
    read -r SRC_PRIOR TGT_PRIOR <<< "${PR}"
    for SEED in "${SEEDS[@]}"; do
      OUTDIR="${OUT_ROOT}/${RISK}/pi_${SRC_PRIOR}_${TGT_PRIOR}/seed_${SEED}"
      mkdir -p "${OUTDIR}"
      echo ">>> Run: risk=${RISK}, pi=(${SRC_PRIOR},${TGT_PRIOR}), seed=${SEED}"

      EXTRA=()
      if [[ "${RISK}" == "pucov" ]]; then
        EXTRA+=( --beta ${BETA} --alpha ${ALPHA} --iw_steps ${IW_STEPS} --iw_hidden ${IW_HIDDEN} )
      fi

      ${PY} main_syn.py \
        --risk "${RISK}" \
        --epochs ${EPOCHS} \
        --batch_size ${BATCH} \
        --lr ${LR} \
        --optimizer adam \
        --n_src_pos ${N_SRC_POS} --n_src_u ${N_SRC_U} --n_tgt_u ${N_TGT_U} \
        --d_in ${D_IN} --d_sp ${D_SP} --gamma ${GAMMA} \
        --sigma_in2 ${SIGMA_IN2} --sigma_sp2 ${SIGMA_SP2} \
        --noise_std ${NOISE_STD} $( [[ ${SAME_NOISE} -eq 1 ]] && echo --same_noise || true ) \
        --src_prior ${SRC_PRIOR} --tgt_prior ${TGT_PRIOR} \
        --gpu ${GPU} \
        --seed ${SEED} \
        --out_dir "${OUTDIR}" \
        "${EXTRA[@]}"
    done
  done
done

# ===== 2) Aggregate per risk & prior pair: mean±std over 10 seeds =====
${PY} - <<'PYCODE'
import os, json, math, numpy as np

OUT_ROOT = os.environ.get("OUT_ROOT", "experiments_syn_all")
RISKS = ["purr","aucps","pucov"]
PRIORS = [(0.5,0.5),(0.3,0.7),(0.7,0.3)]
SEEDS = list(range(43,53))

def filt(xs):
    return [x for x in xs if (x is not None) and (not (isinstance(x,float) and math.isnan(x)))]

def mean_std(xs):
    if len(xs)==0: return ("NaN","NaN")
    arr = np.array(xs, dtype=float)
    m = float(np.nanmean(arr))
    s = float(np.nanstd(arr, ddof=1)) if len(arr)>1 else 0.0
    return (f"{m:.4f}", f"{s:.4f}")

for risk in RISKS:
  for (ps,pt) in PRIORS:
    lines = []
    lines.append(f"# risk={risk}, pi_src={ps}, pi_tgt={pt}")
    lines.append("acc_max(mean±std)\tmacro_f1_max(mean±std)\tauc_max(mean±std)")

    accs, f1s, aucs = [], [], []
    root = os.path.join(OUT_ROOT, risk, f"pi_{ps}_{pt}")
    for sd in SEEDS:
        path = os.path.join(root, f"seed_{sd}", "run_result.json")
        if not os.path.exists(path): 
            continue
        with open(path, "r") as f:
            d = json.load(f)
        accs.append(d.get("best_acc", None))
        f1s.append(d.get("best_macro_f1", None))
        aucs.append(d.get("best_auc", None))

    m1,s1 = mean_std(filt(accs))
    m2,s2 = mean_std(filt(f1s))
    m3,s3 = mean_std(filt(aucs))
    lines.append(f"{m1}±{s1}\t{m2}±{s2}\t{m3}±{s3}")

    out_dir = os.path.join(OUT_ROOT, risk)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"summary_pi_{ps}_{pt}.txt")
    with open(out_path, "w") as f:
        f.write("\\n".join(lines))
    print(f"[Saved] {out_path}")
PYCODE
