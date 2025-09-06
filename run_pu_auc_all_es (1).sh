#!/usr/bin/env bash
set -euo pipefail

PY=${PY:-python}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-200}
BATCH=${BATCH:-256}
LR=${LR:-1e-4}
OUT_ROOT=${OUT_ROOT:-experiments_allrisks_es}

RISKS=("purr" "aucps" "pucov")

pairs=(
  "mnist usps"
  "mnist svhn"
  "cifar cifarv2"
  "cifar cifar10c"
  "cifar cinic"
)

priors=(
  "0.5 0.5"
  "0.3 0.7"
  "0.7 0.3"
)

seeds=(42 43 44 45 46)

BETA=${BETA:-0.5}
ALPHA=${ALPHA:-0.2}
IW_STEPS=${IW_STEPS:-1}
IW_HIDDEN=${IW_HIDDEN:-128}

for RISK in "${RISKS[@]}"; do
  for pair in "${pairs[@]}"; do
    read -r TR TE <<< "${pair}"
    for pr in "${priors[@]}"; do
      read -r SRC_PRIOR TGT_PRIOR <<< "${pr}"
      for SEED in "${seeds[@]}"; do
        OUTDIR="${OUT_ROOT}/${RISK}/pi_${SRC_PRIOR}_${TGT_PRIOR}/${TR}_to_${TE}/seed_${SEED}"
        mkdir -p "${OUTDIR}"
        echo ">>> Run: risk=${RISK}, ${TR}->${TE}, pi=(${SRC_PRIOR},${TGT_PRIOR}), seed=${SEED}"
        EXTRA=()
        if [[ "${RISK}" == "pucov" ]]; then
          EXTRA+=( --beta ${BETA} --alpha ${ALPHA} --iw_steps ${IW_STEPS} --iw_hidden ${IW_HIDDEN} )
        fi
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
          --early_stop --patience 5 \
          --out_dir "${OUTDIR}" \
          "${EXTRA[@]}"
      done
    done
  done
done

${PY} - <<'PYCODE'
import os, json, numpy as np, math
OUT_ROOT = os.environ.get("OUT_ROOT","experiments_allrisks_es")
RISKS = ["purr","aucps","pucov"]
pairs = [("mnist","usps"),("mnist","svhn"),("cifar","cifarv2"),("cifar","cifar10c"),("cifar","cinic")]
priors = [(0.5,0.5),(0.3,0.7),(0.7,0.3)]
seeds = [42,43,44,45,46]

def filt(xs): return [x for x in xs if (x is not None) and (not (isinstance(x,float) and math.isnan(x)))]
def ms(xs):
    if not xs: return ("NaN","NaN")
    a=np.array(xs,float); return (f"{np.nanmean(a):.4f}", f"{np.nanstd(a,ddof=1) if len(a)>1 else 0.0:.4f}")

for risk in RISKS:
  for ps,pt in priors:
    lines = []
    lines.append(f"# risk={risk}, pi_src={ps}, pi_tgt={pt}")
    lines.append("Pair\tacc_es(mean±std)\tmacro_f1_es(mean±std)\tauc_es(mean±std)")
    for tr,te in pairs:
      accs, f1s, aucs = [], [], []
      for sd in seeds:
        p=os.path.join(OUT_ROOT,risk,f"pi_{ps}_{pt}",f"{tr}_to_{te}",f"seed_{sd}","run_result.json")
        if not os.path.exists(p): continue
        with open(p) as f: d=json.load(f)
        accs.append(d.get("es_acc")); f1s.append(d.get("es_macro_f1")); aucs.append(d.get("es_auc"))
      m1,s1 = ms(filt(accs)); m2,s2 = ms(filt(f1s)); m3,s3 = ms(filt(aucs))
      lines.append(f"{tr}->{te}\t{m1}±{s1}\t{m2}±{s2}\t{m3}±{s3}")
    out_dir=os.path.join(OUT_ROOT,risk); os.makedirs(out_dir,exist_ok=True)
    out_path=os.path.join(out_dir,f"summary_pi_{ps}_{pt}.txt")
    with open(out_path,"w") as f: f.write("\\n".join(lines))
    print("[Saved]", out_path)
PYCODE
