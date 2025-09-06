import torch
import torch.nn.functional as F

def logistic_loss_pos(logits):
    return F.softplus(-logits)

def logistic_loss_neg(logits):
    return F.softplus(logits)

def R_pos(logits):  # empirical R^+_D(g)
    return logistic_loss_pos(logits).mean()

def R_neg(logits):  # empirical R^-_D(g)
    return logistic_loss_neg(logits).mean()

def purr_risk(
    g, xb_p, xb_tru, xb_teu,
    pi_tr: float, pi_te: float,
    eps: float = 1e-6
):
    logits_trp = g(xb_p)      # from Xp
    logits_tru = g(xb_tru)    # from Xtr-u
    logits_teu = g(xb_teu)    # from Xte-u

    # R_b^+ on each set
    Rplus_teu = R_pos(logits_teu)
    Rplus_tru = R_pos(logits_tru)
    Rplus_trp = R_pos(logits_trp)

    # R_b^- on train sets
    Rminus_tru = R_neg(logits_tru)
    Rminus_trp = R_neg(logits_trp)

    denom = torch.clamp(torch.tensor(1.0 - pi_tr, device=logits_trp.device), min=eps)

    pos_inner = torch.abs((Rplus_tru - pi_tr * Rplus_trp) / denom)   # abs 추가
    neg_inner = torch.abs((Rminus_tru - pi_tr * Rminus_trp) / denom) # 그대로

    term_pos = torch.abs(Rplus_teu - (1.0 - pi_te) * pos_inner)   # | R^+_{te-u} - (1-π_te) R^+_{te-n} |
    term_neg = (1.0 - pi_te) * torch.abs(neg_inner)               # (1-π_te) | R^-_{te-n} |

    R_purr = term_pos + term_neg
    return R_purr



def auc_posshift_risk(
    g, xb_trp_pos, xb_tru_unl, xb_teu_unl, pi_tr: float
) -> torch.Tensor:
    # logits
    s_te  = g(xb_teu_unl)   # (N_te,)
    s_tr  = g(xb_tru_unl)   # (N_tr,)
    s_trp = g(xb_trp_pos)   # (N_p,)

    # pairwise differences; use broadcasting to form all pairs
    # term1: - mean_{x_te, x_tr} sigma( s(x_te) - s(x_tr) )
    diff_te_tr = s_te[:, None] - s_tr[None, :]
    term1 = - torch.sigmoid(diff_te_tr).mean()

    # term2: + pi_tr * mean_{x_te, x_trp} sigma( s(x_te) - s(x_trp) )
    diff_te_trp = s_te[:, None] - s_trp[None, :]
    term2 = pi_tr * torch.sigmoid(diff_te_trp).mean()

    return term1 + term2


# ========= PU-AUC Maximization under Covariate Shift =========
def pu_auc_covshift_loss_from_logits(
    s_pos: torch.Tensor,
    s_tru: torch.Tensor,
    s_teu: torch.Tensor,
    w_pos: torch.Tensor,
    w_tru: torch.Tensor,
    beta: float = 0.5
) -> torch.Tensor:
    
    # pairwise over (pos, tr-unlabeled)
    f1 = torch.sigmoid(-s_pos[:, None] + s_tru[None, :])
    term1 = (w_pos[:, None] * w_tru[None, :] * f1).mean()

    # pairwise over (pos, te-unlabeled)
    f2 = torch.sigmoid(-s_pos[:, None] + s_teu[None, :])
    term2 = (w_pos[:, None] * f2).mean()

    return beta * term1 + (1.0 - beta) * term2


def pu_auc_covshift_risk(
    g, xb_p: torch.Tensor, xb_tru: torch.Tensor, xb_teu: torch.Tensor,
    w_pos: torch.Tensor, w_tru: torch.Tensor, beta: float = 0.5
) -> torch.Tensor:
    s_pos = g(xb_p)
    s_tr  = g(xb_tru)
    s_te  = g(xb_teu)
    return pu_auc_covshift_loss_from_logits(s_pos, s_tr, s_te, w_pos, w_tru, beta=beta)
