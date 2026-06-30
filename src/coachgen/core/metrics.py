"""
core.metrics — per-horizon substitution classification metrics.

``compute_horizon_metrics`` scores a single horizon head (acc/prec/rec/F1 over the valid
blocks); ``compute_horizon_metrics_multi`` runs it for every head and surfaces the primary
head's metrics under unprefixed ``sub_*`` keys plus per-head ``h{i}_sub_*`` keys.
"""


def compute_horizon_metrics(sub_logits, sub_targets, mask):
    """Acc, Prec, Rec, F1 for a single substitution horizon head."""
    mb  = mask.bool()
    eps = 1e-8
    sub_pred = sub_logits.argmax(dim=-1)
    sub_acc  = (sub_pred[mb] == sub_targets[mb]).float().mean().item()
    sub_true = (sub_targets == 1) & mb
    sub_pp   = (sub_pred == 1) & mb
    sub_TP   = (sub_pp & sub_true).sum().float()
    sub_rec  = (sub_TP / (sub_true.sum().float() + eps)).item()
    sub_prec = (sub_TP / (sub_pp.sum().float()   + eps)).item()
    sub_f1   = 2 * sub_prec * sub_rec / (sub_prec + sub_rec + eps)
    return dict(sub_acc=sub_acc, sub_rec=sub_rec, sub_prec=sub_prec, sub_f1=sub_f1)


def compute_horizon_metrics_multi(sub_logits_list, sub_targets, mask, primary_idx=None):
    """
    Returns a metrics dict with:
      - primary keys (sub_f1, sub_prec, …) for the primary horizon head
      - h{i}_sub_f1, … for each head
    """
    if primary_idx is None:
        primary_idx = len(sub_logits_list) // 2
    out = {}
    for h_i in range(len(sub_logits_list)):
        m = compute_horizon_metrics(sub_logits_list[h_i], sub_targets[..., h_i], mask)
        for k, v in m.items():
            out[f"h{h_i}_{k}"] = v
        if h_i == primary_idx:
            out.update(m)   # primary metrics without prefix
    return out
