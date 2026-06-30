"""
core.metrics — per-horizon classification metrics.

``compute_horizon_metrics`` scores a single horizon head (acc/prec/rec/F1 over the
valid blocks); ``compute_horizon_metrics_multi`` runs it for every head and surfaces
the primary head's metrics under unprefixed keys (to_f1, sub_f1, …) plus per-head
keys (h{i}_to_f1, …). Extracted unchanged from Model2.py.
"""


def compute_horizon_metrics(to_logits, sub_logits, to_targets, sub_targets, mask):
    """Acc, Prec, Rec, F1 for a single horizon head."""
    mb  = mask.bool()
    eps = 1e-8
    to_pred  = to_logits.argmax(dim=-1)
    sub_pred = sub_logits.argmax(dim=-1)
    to_acc   = (to_pred[mb]  == to_targets[mb]).float().mean().item()
    sub_acc  = (sub_pred[mb] == sub_targets[mb]).float().mean().item()
    to_true  = (to_targets  == 1) & mb
    sub_true = (sub_targets == 1) & mb
    to_pp    = (to_pred  == 1) & mb
    sub_pp   = (sub_pred == 1) & mb
    to_TP    = (to_pp  & to_true).sum().float()
    sub_TP   = (sub_pp & sub_true).sum().float()
    to_rec   = (to_TP  / (to_true.sum().float()  + eps)).item()
    sub_rec  = (sub_TP / (sub_true.sum().float() + eps)).item()
    to_prec  = (to_TP  / (to_pp.sum().float()    + eps)).item()
    sub_prec = (sub_TP / (sub_pp.sum().float()   + eps)).item()
    to_f1    = 2 * to_prec  * to_rec  / (to_prec  + to_rec  + eps)
    sub_f1   = 2 * sub_prec * sub_rec / (sub_prec + sub_rec + eps)
    return dict(to_acc=to_acc, sub_acc=sub_acc,
                to_rec=to_rec,  sub_rec=sub_rec,
                to_prec=to_prec, sub_prec=sub_prec,
                to_f1=to_f1,   sub_f1=sub_f1)


def compute_horizon_metrics_multi(to_logits_list, sub_logits_list,
                                  to_targets, sub_targets, mask,
                                  primary_idx=None):
    """
    Returns metrics dict with:
      - primary keys (to_f1, sub_f1, …) for the primary horizon head
      - h{i}_to_f1, h{i}_sub_f1, … for each head
    """
    if primary_idx is None:
        primary_idx = len(to_logits_list) // 2
    out = {}
    for h_i in range(len(to_logits_list)):
        m = compute_horizon_metrics(
            to_logits_list[h_i], sub_logits_list[h_i],
            to_targets[..., h_i], sub_targets[..., h_i], mask,
        )
        for k, v in m.items():
            out[f"h{h_i}_{k}"] = v
        if h_i == primary_idx:
            out.update(m)   # primary metrics without prefix
    return out
