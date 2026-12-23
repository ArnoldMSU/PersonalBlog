"""Parameter groups of SampleNet, for per-group weight / gradient norms."""

GROUPS = {"cond": ("fconv", "fdense"), "band_gain": ("band_gain",),
          "gru_a_in": ("gru_a.weight_ih", "gru_a.bias_ih"),
          "gru_a_rec": ("gru_a.weight_hh", "gru_a.bias_hh"),
          "gru_b": ("gru_b",), "head_hidden": ("head.0",), "head_out": ("head.2",)}


def group(name):
    return next((g for g, keys in GROUPS.items() if any(name.startswith(k) for k in keys)), "other")


def group_norms(net, grads=False):
    out = {}
    for n, p in net.named_parameters():
        v = p.grad if grads else p.data
        if v is None:
            continue
        out[group(n)] = out.get(group(n), 0.0) + float(v.detach().float().pow(2).sum())
    return {g: v ** 0.5 for g, v in out.items()}
