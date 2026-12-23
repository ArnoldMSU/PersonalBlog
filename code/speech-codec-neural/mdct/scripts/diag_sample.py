"""Diagnose why a SampleNet's learned correction stays small (CPU).

  --mode stats    per checkpoint: weight norms per layer group, correction size vs the DSP
                  excitation, saturated tanh units / GRU gates, dead hidden units, how much the
                  correction changes when an input group is removed, gradient norm per group.
  --mode overfit  one short batch of real segments, free-running, for --steps steps at --lr:
                  can the model get well below the DSP loss? (a bug or scaling problem if not)
Writes one JSON per call to --out.
"""
import argparse, copy, json, sys, time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features
from features import FS, coder, encode
from nn.losses import multires_stft_loss
from nn.samplenet import SampleNet, preemph, ulaw, deemph_fast, PRE

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["stats", "overfit"], required=True)
ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--clips", nargs="+", required=True)
ap.add_argument("--kbps", nargs="+", type=float, default=[4, 8])
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--frames", type=int, default=4, help="overfit: hops per segment")
ap.add_argument("--segs", type=int, default=8, help="overfit: segments in the batch")
ap.add_argument("--band-gain", action="store_true", help="overfit: add the per-band gain")
ap.add_argument("--fresh-head", action="store_true", help="overfit: re-init the head")
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.manual_seed(0)
torch.set_num_threads(max(1, torch.get_num_threads()))
features.set_version("v2")
N = 320


def load(path, band_gain=False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["cfg"]
    ha, hb, head, cond = (int(v) for v in c["size"].split(","))
    net = SampleNet(c["hop"], c["fs"], ha, hb, head, cond, c.get("lpc", "env"),
                    c.get("sn_out", "regress"), c.get("sn_base", "exc"),
                    band_gain or c.get("band_gain", False), c.get("res_scale", "none"),
                    c.get("cond_norm", False), c.get("sconv", 0),
                        c.get("binconv", False))
    net.load_state_dict(ck["net"], strict=False)
    return net.eval(), ck.get("step")


def clip_feats():
    out = []
    for p in a.clips:
        x, sr = sf.read(p, dtype="float32")
        x = resample_poly(x, FS, sr) if sr != FS else x
        x = (0.5 * x / np.abs(x).max()).astype(np.float64)
        for k in a.kbps:
            f, _ = encode(coder(k), x)
            T = len(f)
            out.append((Path(p).stem, k, torch.from_numpy(f).float()[None],
                        torch.from_numpy(x[: T * N]).float()[None]))
    return out


GROUPS = {"cond (fconv1/2, fdense)": ("fconv", "fdense"), "band_gain": ("band_gain",),
          "gru_a input": ("gru_a.weight_ih", "gru_a.bias_ih"), "gru_a recurrent": ("gru_a.weight_hh", "gru_a.bias_hh"),
          "gru_b": ("gru_b",), "head hidden": ("head.0",), "head out": ("head.2",)}


def group(name):
    return next((g for g, keys in GROUPS.items() if any(name.startswith(k) for k in keys)), "other")


def norms(net, grads=False):
    out = {}
    for n, p in net.named_parameters():
        v = p.grad if grads else p.data
        if v is None:
            continue
        g = group(n)
        out[g] = out.get(g, 0.0) + float(v.float().pow(2).sum())
    return {g: v ** 0.5 for g, v in out.items()}


def gate_stats(gru, x, h_seq):
    """Fractions of saturated reset/update gates and candidate tanh for one GRU layer."""
    W, U = gru.weight_ih_l0, gru.weight_hh_l0
    gi = x @ W.T + gru.bias_ih_l0
    h_prev = torch.cat([torch.zeros_like(h_seq[:, :1]), h_seq[:, :-1]], 1)
    gh = h_prev @ U.T + gru.bias_hh_l0
    ir, iz, inn = gi.chunk(3, -1); hr, hz, hn = gh.chunk(3, -1)
    r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
    n = torch.tanh(inn + r * hn)
    sat = lambda g: float(((g < 0.02) | (g > 0.98)).float().mean())
    return {"reset_sat": sat(r), "update_sat": sat(z), "update_mean": float(z.mean()),
            "cand_sat": float((n.abs() > 0.97).float().mean()),
            "dead_units(std<0.01)": int((h_seq.std(1)[0] < 0.01).sum()), "units": h_seq.shape[-1],
            "preact_rms_in": float(gi.pow(2).mean().sqrt()), "preact_rms_rec": float(gh.pow(2).mean().sqrt())}


def internals(net, feats, target, drop=()):
    """Teacher-forced pass with the model's OWN free-run output as the past (equals the free run).
    drop: input groups to zero ("pulses", "cond", "dsp", "past", "lag")."""
    c, A, d, uw, lag = net.frames(feats)
    s = preemph(target)
    p = net.predict(s, A)
    e = s - p
    s_prev = F.pad(s, (1, 0))[:, :-1]; e_prev = F.pad(e, (1, 0))[:, :-1]
    cs = c.repeat_interleave(net.n, 1)
    sl, el = net._lagged(s, lag), net._lagged(e, lag)
    z = torch.zeros_like
    if "dsp" in drop: d = z(d)
    if "past" in drop: s_prev, p, e_prev = z(s_prev), z(p), z(e_prev)
    if "lag" in drop: sl, el = z(sl), z(el)
    if "pulses" in drop: uw = z(uw)
    if "cond" in drop: cs = z(cs)
    xs = torch.stack([s_prev, p, e_prev, d, sl, el], -1)
    xa = torch.cat([ulaw(xs), uw, cs], -1)
    ha, _ = net.gru_a(xa)
    xb = torch.cat([ha, cs], -1)
    hb, _ = net.gru_b(xb)
    hh = torch.tanh(net.head[0](hb))
    r = net.head[2](hh)[..., 0]
    return dict(r=r, e_dsp=net.e_dsp, e_true=preemph(target) - p, xa=xa, ha=ha, xb=xb, hb=hb,
                hh=hh, uw=uw, c=c, d=d)


def wave_loss(y, t):
    return (y - t).abs().mean() / t.abs().mean() + multires_stft_loss(t, y)


rms = lambda x: float(x.pow(2).mean().sqrt())
res = {"mode": a.mode, "args": vars(a)}
data = clip_feats()

if a.mode == "stats":
    for path in a.ckpt:
        net, step = load(path)
        R = {"step": step, "weight_norm": norms(net),
             "head_out_w": float(net.head[2].weight.norm()), "head_out_b": [float(v) for v in net.head[2].bias]}
        per = []
        for name, k, f, x in data:
            with torch.no_grad():
                y = net.generate(f)                       # free run
                I = internals(net, f, y)
                y_rt = None
                row = {"clip": name, "kbps": k,
                       "r_over_edsp_db": 20 * np.log10(rms(I["r"]) / rms(I["e_dsp"])),
                       "r_rms": rms(I["r"]), "edsp_rms": rms(I["e_dsp"]),
                       "out_rms": rms(y), "uw_rms": rms(I["uw"]), "uw_absmax": float(I["uw"].abs().max()),
                       "logE+logg range": [float(f[..., :N].min() + f[..., 3 * N].min()),
                                           float(f[..., :N].max() + f[..., 3 * N].max())],
                       "cond_tanh_sat": float((I["c"].abs() > 0.97).float().mean()),
                       "head_tanh_sat": float((I["hh"].abs() > 0.97).float().mean()),
                       "gru_a": gate_stats(net.gru_a, I["xa"], I["ha"]),
                       "gru_b": gate_stats(net.gru_b, I["xb"], I["hb"])}
                # how much the correction depends on each input group (TF on the same past)
                for g in ("pulses", "cond", "dsp", "past", "lag"):
                    r2 = internals(net, f, y, drop=(g,))["r"]
                    row[f"change_without_{g}_db"] = 20 * np.log10(rms(r2 - I["r"]) / rms(I["r"]) + 1e-12)
                # does the head use GRU B's state, or only its own bias?
                row["r_time_std_over_rms"] = float(I["r"].std() / (rms(I["r"]) + 1e-12))
            per.append(row)
        # gradient per group on the training loss (free run, 2 hops, real segments)
        net.train(); net.zero_grad()
        segs_f, segs_t = [], []
        for _, _, f, x in data:
            T = 3
            for j in range(0, f.shape[1] - T, 25):
                segs_f.append(f[:, j : j + T]); segs_t.append(x[:, (j + 1) * N : (j + T) * N])
        ff, tt = torch.cat(segs_f[:32]), torch.cat(segs_t[:32])
        loss = wave_loss(net.generate(ff), tt)
        loss.backward()
        gn, wn = norms(net, grads=True), R["weight_norm"]
        R["grad_norm"] = gn
        R["grad_over_weight"] = {g: gn[g] / (wn[g] + 1e-12) for g in gn}
        R["clips"] = per
        res[str(step)] = R
        print(json.dumps({k: v for k, v in R.items() if k != "clips"}, indent=1), flush=True)
        print(json.dumps(per[0], indent=1), flush=True)

else:   # overfit one short batch, free-running
    net, step = load(a.ckpt[0], a.band_gain)
    if a.fresh_head:
        torch.nn.init.zeros_(net.head[2].weight); torch.nn.init.zeros_(net.head[2].bias)
    T = a.frames + 1
    segs_f, segs_t = [], []
    for _, k, f, x in data:
        for j in range(5, f.shape[1] - T, 7):
            segs_f.append(f[:, j : j + T]); segs_t.append(x[:, (j + 1) * N : (j + T) * N])
    idx = np.linspace(0, len(segs_f) - 1, a.segs).astype(int)
    ff, tt = torch.cat([segs_f[i] for i in idx]), torch.cat([segs_t[i] for i in idx])
    # the DSP reference: same model with the correction (and band gain) switched off
    ref = copy.deepcopy(net)
    torch.nn.init.zeros_(ref.head[2].weight); torch.nn.init.zeros_(ref.head[2].bias)
    if ref.band_gain is not None:
        torch.nn.init.zeros_(ref.band_gain.weight); torch.nn.init.zeros_(ref.band_gain.bias)
    with torch.no_grad():
        dsp_loss = float(wave_loss(ref.generate(ff), tt))
    net.train()
    opt = torch.optim.AdamW(net.parameters(), a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    curve, t0 = [], time.time()
    for i in range(a.steps + 1):
        y = net.generate(ff)
        loss = wave_loss(y, tt)
        if i % 10 == 0 or i == a.steps:
            curve.append((i, float(loss), 20 * np.log10(rms((y - ref.generate(ff).detach())) /
                                                         rms(tt) + 1e-12)))
            print(f"step {i} loss {float(loss):.4f} (dsp {dsp_loss:.4f}) corr {curve[-1][2]:.1f} dB "
                  f"{time.time() - t0:.0f}s", flush=True)
        if i == a.steps:
            break
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    res.update(step=step, dsp_loss=dsp_loss, curve=curve,
               final_over_dsp=curve[-1][1] / dsp_loss)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1, default=float))
print("wrote", a.out)
