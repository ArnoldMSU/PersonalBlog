"""Train the sample-by-sample decoder (nn/samplenet.py) on our MDCT-LPC features.

    python train_sample.py --data data/pulses --on-the-fly --out runs/samplenet-1m

Output: one continuous value per sample (regression). Loss: L1 + multi-resolution STFT on the
waveform (+ a likelihood term for the spread with --sn-out spread).
Curriculum, as the rollout ladder (short and easy first, then longer and harder):
  1. teacher-forced (--tf-steps): true past samples with injected noise, the whole segment in one
     cuDNN GRU pass; the loss sees the waveform of one-step predictions.
     --seg-schedule  segment length in 20 ms frames, e.g. "4:2000,8:6000,16"
     --noise         noise on the fed-back past (mu-law levels of 256), ramped 0 -> max
  2. free-running (--free-run "2:N,4:N,8"): the model feeds back its own samples for a rollout
     of a few frames (sequential, one sample per step), the loss is on what it generates.
Validation:
  every --val-every    teacher-forced cross-entropy on held-out clips (fast)
  every --decode-every sampled decode of held-out clips at every bitrate: PESQ-WB, DNSMOS (and
                       segSNR, low by nature for a sampled output), wav files in out/clips/stepN
"""
import argparse, json, math, random, time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from nn.data import Segments
from nn.model import dsp_decode
from nn.samplenet import SampleNet

BANDS_L = 16   # band-level loss: 16 bands of 500 Hz
from train import _pesq, augment_chain, chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--extra-audio", default="")
    ap.add_argument("--kbps", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--on-the-fly", action="store_true")
    ap.add_argument("--pulses", default="v2")
    ap.add_argument("--aug-chain", type=float, default=0.0)
    ap.add_argument("--size", default="448,32,64,128", help="GRU A, GRU B, head, cond")
    ap.add_argument("--lpc", default="env", choices=["env", "none"])
    ap.add_argument("--sn-out", default="regress", choices=["regress", "spread"])
    ap.add_argument("--sn-base", default="exc", choices=["dsp", "exc", "lpc"])
    ap.add_argument("--nll-weight", type=float, default=0.1)
    ap.add_argument("--tf-steps", type=int, default=20000, help="teacher-forced steps")
    ap.add_argument("--free-run", default="", help='after --tf-steps, rollout frames "2:N,4:N,8"')
    ap.add_argument("--fr-batch", type=int, default=32)
    ap.add_argument("--fr-lr", type=float, default=1e-4)
    ap.add_argument("--fr-compile", action="store_true", help="torch.compile the per-sample step")
    ap.add_argument("--kbps-weights", default="",
                    help='sampling weights per training bitrate, e.g. "3:3,4:3,5:2,6:1,7:0.5,8:0.5"')
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seg-schedule", default="8:3000,16:10000,32")
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--noise-ramp", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-min", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--decode-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--val-clips", type=int, default=4)
    ap.add_argument("--val-frames", type=int, default=150)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init", default="", help="weights only (new keys from init), fresh optimizer")
    ap.add_argument("--band-gain", action="store_true", help="learned per-band gain on the DSP spectrum")
    ap.add_argument("--arch", default="samplenet", choices=["samplenet", "blockgru"])
    ap.add_argument("--bg-size", default="256,3", help="BlockGRU width, layers")
    ap.add_argument("--bg-out", default="wave", choices=["wave", "exc"])
    ap.add_argument("--bg-env-res", action="store_true")
    ap.add_argument("--bg-tf", default="", help='BlockGRU teacher forcing "p0:steps" or "p0:hold:steps": '
                    'share of true past blocks fed back, p0 until hold, then linearly to 0 at steps')
    ap.add_argument("--bg-tf-noise", type=float, default=0.3, help="noise on the true past (relative)")
    ap.add_argument("--bg-ortho", action="store_true", help="orthogonal recurrent init, z-gate bias +1")
    ap.add_argument("--bg-h0", action="store_true", help="learned initial hidden states")
    ap.add_argument("--burn-in", type=int, default=0,
                    help="free-running: this many extra frames before each chunk, no loss on them "
                         "(warms up the GRU states and the synthesis filter from real context)")
    ap.add_argument("--bg-noise", action="store_true", help="BlockGRU: white-noise input block")
    # GAN stage (as train.py): LSGAN, STFT (+period) discriminators, feature matching,
    # discriminator-only warm-up, accuracy controller, adversarial ramp
    ap.add_argument("--gan-start", type=int, default=-1, help="step the GAN stage starts (-1 = off)")
    ap.add_argument("--adv-weight", type=float, default=0.1)
    ap.add_argument("--fm-weight", type=float, default=1.0)
    ap.add_argument("--d-scales", default="128:32,256:64,512:128")
    ap.add_argument("--periods", default="2,3,5,7,11")
    ap.add_argument("--d-sn", action="store_true")
    ap.add_argument("--d-lr", type=float, default=2e-4)
    ap.add_argument("--d-warmup", type=int, default=500)
    ap.add_argument("--d-warmup-acc", type=float, default=0.8)
    ap.add_argument("--gan-controller", action="store_true")
    ap.add_argument("--d-acc-lo", type=float, default=0.65)
    ap.add_argument("--d-acc-hi", type=float, default=0.85)
    ap.add_argument("--adv-ramp", type=int, default=500)
    ap.add_argument("--exc-until", type=int, default=0,
                    help="loss on the envelope-LPC residual (excitation domain) until this step")
    ap.add_argument("--deep-sup", type=float, default=0.0,
                    help="BlockGRU: weight of the loss on every layer's waveform estimate")
    ap.add_argument("--sconv", type=int, default=0, help="per-hop conv stack features into GRU A")
    ap.add_argument("--binconv", action="store_true",
                    help="conv stack over the 320-bin envelope + pulse spectrum into the conditioning")
    ap.add_argument("--new-scale", type=float, default=0.1,
                    help="--init into a bigger model: new weights start at init x this")
    ap.add_argument("--res-scale", default="none", choices=["none", "edsp"])
    ap.add_argument("--cond-norm", action="store_true")
    ap.add_argument("--out-init", type=float, default=None,
                    help="re-init the head output (random, non-zero), calibrated so the free-run output "
                         "differs from DSP by this many dB on the val clips")
    ap.add_argument("--eval-at", default="", help='extra decode steps, e.g. "100,200,500"')
    ap.add_argument("--stop-patience", type=int, default=0,
                    help="stop after this many decodes without a new best mean PESQ-WB (0 = off)")
    ap.add_argument("--stft-weight", type=float, default=1.0)
    ap.add_argument("--band-weight", type=float, default=0.0,
                    help="L1 of per-band log level (16 bands, 512 STFT) vs the target")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sched = [(int(t.split(":")[0]), int(t.split(":")[1]) if ":" in t else a.steps)
             for t in a.seg_schedule.split(",")]
    t_max = max(t for t, _ in sched) + 1
    import features
    features.set_version(a.pulses)
    ds = Segments(a.data, t_max, [int(k) for k in a.kbps.split(",")] if a.kbps else None,
                  audio_only=a.on_the_fly,
                  extra_audio=[r for r in a.extra_audio.split(",") if r] if a.on_the_fly else ())
    coder = None
    if a.on_the_fly:
        from gpu_coder import OnTheFlyCoder
        coder = OnTheFlyCoder(ds.kbps, dev)
    N, fs = ds.hop, ds.fs
    ha, hb, emb, cond = (int(v) for v in a.size.split(","))
    if a.arch == "blockgru":
        from nn.blockgru import BlockGRU
        bw, bl = (int(v) for v in a.bg_size.split(","))
        net = BlockGRU(N, fs, bw, bl, out=a.bg_out, env_res=a.bg_env_res, noise_in=a.bg_noise, ortho=a.bg_ortho, learn_h0=a.bg_h0).to(dev)
    else:
      net = SampleNet(N, fs, ha, hb, emb, cond, a.lpc, a.sn_out, a.sn_base, a.band_gain,
                    a.res_scale, a.cond_norm, a.sconv,
                    a.binconv).to(dev)
    if a.fr_compile and a.arch == "samplenet":
        net.compile_core()
    rate_w = None
    if a.kbps_weights:
        w = {int(k): float(v) for k, v in (x.split(":") for x in a.kbps_weights.split(","))}
        rate_w = torch.tensor([w.get(k, 0.0) for k in ds.kbps], device=dev)
        print("bitrate weights", dict(zip(ds.kbps, (rate_w / rate_w.sum()).tolist())), flush=True)
    # "F:until[:lr],..." (an empty until = to the end; lr overrides --fr-lr for that stage)
    def _stage(t):
        f = t.split(":")
        return (int(f[0]), int(f[1]) if len(f) > 1 and f[1] else a.steps,
                float(f[2]) if len(f) > 2 and f[2] else a.fr_lr)
    fr_stages = [_stage(t) for t in a.free_run.split(",")] if a.free_run else []
    fr_sched = [(f, u) for f, u, _ in fr_stages]
    from nn.losses import multires_stft_loss
    scales = ((128, 32), (256, 64), (512, 128), (1024, 256))

    from nn.losses import stft_mag

    def band_loss(y, t, n_fft=512, hop=128):
        """Mean |log band level(y) - log band level(t)| over 16 equal bands (500 Hz), active frames."""
        Y, X = stft_mag(y, n_fft, hop).pow(2), stft_mag(t, n_fft, hop).pow(2)
        k = X.shape[-2] - 1
        Yb = Y[..., :k, :].unflatten(-2, (BANDS_L, k // BANDS_L)).mean(-2)
        Xb = X[..., :k, :].unflatten(-2, (BANDS_L, k // BANDS_L)).mean(-2)
        act = (Xb.sum(-2, keepdim=True) > 1e-3 * Xb.sum(-2).amax(-1)[..., None, None]).float()
        d = (torch.log(Yb + 1e-9) - torch.log(Xb + 1e-9)).abs()
        return 0.5 * (d * act).sum() / (act.sum() * BANDS_L).clamp_min(1)   # 0.5: power -> amp

    def wave_loss(y, t):
        l = (y - t).abs().mean() / t.abs().mean() + a.stft_weight * multires_stft_loss(t, y, scales)
        if a.band_weight:
            l = l + a.band_weight * band_loss(y, t)
        return l
    opt = torch.optim.AdamW(net.parameters(), a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    disc = opt_d = None
    if a.gan_start >= 0:
        from nn.losses import (MultiScaleSTFTDiscriminator, feature_matching, lsgan_d_loss,
                               lsgan_g_loss)
        disc = MultiScaleSTFTDiscriminator(
            tuple(tuple(int(v) for v in sc.split(":")) for sc in a.d_scales.split(",")),
            periods=tuple(int(p) for p in a.periods.split(",")) if a.periods else (),
            sn=a.d_sn).to(dev)
        opt_d = torch.optim.Adam(disc.parameters(), a.d_lr, betas=(0.6, 0.99))
    gan_t0, gan_g0, d_acc, d_warm_left = None, 0, 0.5, a.d_warmup
    d_bad, nonfinite_rows, g_bad = 0, 0, 0
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    elif a.init:      # weights only: new modules keep their (zero) init; step from tf_steps
        ck = torch.load(a.init, map_location=dev)
        extra = [k for k in ck["net"] if k not in net.state_dict()]
        assert not extra, extra
        from nn.samplenet import load_expanding
        new = load_expanding(net, ck["net"], a.new_scale)
        print(f"init from {a.init} (step {ck['step']}), new or grown: {new}", flush=True)
    if a.out_init is not None:   # head hidden ~tanh, 64 wide, rms ~0.5 -> output rms ~4 std
        ref = 1.0 if a.res_scale == "edsp" else 0.003      # e_dsp RMS on real speech ~0.003
        std = 10 ** (a.out_init / 20) * ref / (0.5 * net.head[2].in_features ** 0.5)
        with torch.no_grad():
            net.head[2].weight.normal_(0, std); net.head[2].bias.zero_()
        print(f"head output re-init std {std:.2e}", flush=True)
    eval_at = {int(v) for v in a.eval_at.split(",") if v}
    from scripts.diag_groups import group_norms
    n_par = sum(p.numel() for p in net.parameters())
    cfg = vars(a) | {"params": n_par, "fs": fs, "hop": N, "kbps_list": ds.kbps}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    tb = SummaryWriter(out / "tb", flush_secs=30)
    print(f"samplenet: {n_par:,} params on {dev}", flush=True)

    # held-out clips at every bitrate, coded like the training data
    val = {k: (f.to(dev), x.to(dev)) for k, (f, x) in ds.examples(a.val_clips, a.val_frames).items()}
    if coder is not None:
        val = {k: (coder(x, torch.full((len(x),), k, device=dev))[0], x) for k, (f, x) in val.items()}
    try:
        from torchmetrics.functional.audio.dnsmos import (
            deep_noise_suppression_mean_opinion_score as _dns)
        dnsmos = lambda y: _dns(y.cpu(), fs, False)[..., 3].mean().item()
        dnsmos(torch.zeros(1, fs) + 1e-3)
    except Exception as e:
        print(f"DNSMOS off: {e}", flush=True)
        dnsmos = None

    def smooth_metrics(t, y, n_fft=512, hop=128):
        """vs the original: (1) noise between harmonics = spectral flatness 2-6 kHz in voiced
        frames, ratio net/orig (1 = like the original, >1 noisier); (2) roughness = mean |change
        of log band levels| between 20 ms frames, net minus orig, dB (>0 = rougher)."""
        w = torch.hann_window(n_fft, device=t.device)
        S = lambda v: torch.stft(v.float(), n_fft, hop, window=w, return_complex=True).abs().pow(2)
        X, Y = S(t), S(y)
        f = torch.fft.rfftfreq(n_fft, 1 / fs).to(t.device)
        lo, hi = X[:, f < 1000].sum(1), X[:, f > 3000].sum(1)
        e = X.sum(1)
        voiced = (e > 1e-3 * e.amax(-1, keepdim=True)) & (lo > 3 * hi)
        sel = (f >= 2000) & (f < 6000)
        def flat(M):
            m = M[:, sel] + 1e-10
            return torch.exp(m.log().mean(1)) / m.mean(1)
        fr = (flat(Y)[voiced].mean() / flat(X)[voiced].mean().clamp_min(1e-9)).item()
        k = (n_fft // 2) // 16 * 16
        def bands(M):   # 16 bands, 20 ms frames (hop*? -> pool 2.5 hops ~ 20 ms)
            b = M[:, :k].unflatten(1, (16, -1)).mean(2)
            b = F.avg_pool1d(b, N // hop, N // hop)
            return 10 * torch.log10(b + 1e-10)
        Bx, By = bands(X), bands(Y)
        act = (Bx.amax(1) > Bx.amax((1, 2))[:, None] - 50)[:, 1:] & \
              (Bx.amax(1) > Bx.amax((1, 2))[:, None] - 50)[:, :-1]
        rx = (Bx.diff(dim=2).abs().mean(1))[act].mean()
        ry = (By.diff(dim=2).abs().mean(1))[act].mean()
        return {"hnoise_ratio": fr, "rough_db": (ry - rx).item()}

    def scores(x, y):
        t = x[:, N : N + y.shape[1]]
        e = (t - y).pow(2)
        n = t.shape[1] // N * N
        seg = 10 * torch.log10(t[:, :n].reshape(len(t), -1, N).pow(2).sum(-1)
                               / (e[:, :n].reshape(len(t), -1, N).sum(-1) + 1e-12) + 1e-12)
        m = {"segsnr_db": seg.clamp(-10, 35).mean().item(),
             "pesq_wb": float(np.mean([_pesq(fs, r, d) for r, d in
                                       zip(t.cpu().double().numpy(), y.clamp(-1, 1).cpu().double().numpy())]))}
        if dnsmos:
            m["dnsmos_ovrl"] = dnsmos(y)
        m.update(smooth_metrics(t, y))
        return m

    @torch.no_grad()
    def validate_ce():      # teacher-forced loss on held-out clips (fast)
        net.eval(); ces = []
        for k, (f, x) in val.items():
            T = f.shape[1]
            t = x[:, N : T * N]
            y, _ = net(f, t)
            ce = wave_loss(y.float(), t).item()
            tb.add_scalar(f"val_tf_loss/{k}kbps", ce, step); ces.append(ce)
        net.train()
        tb.add_scalar("val/tf_loss_mean", sum(ces) / len(ces), step)
        return sum(ces) / len(ces)

    @torch.no_grad()
    def validate_decode():
        net.eval()
        ks = list(val)
        f = torch.cat([val[k][0] for k in ks]); x = torch.cat([val[k][1] for k in ks])
        t0 = time.time()
        y = torch.nan_to_num(net.decode(f).float())
        dt = time.time() - t0
        d = dsp_decode(f, net.win, net.C).float()
        tt = x[:, N : N + y.shape[1]]
        fl, dl = wave_loss(y, tt).item(), wave_loss(d[:, : y.shape[1]], tt).item()
        tb.add_scalar("val/free_loss", fl, step); tb.add_scalar("val/free_loss_dsp", dl, step)
        print(f"free-run val loss {fl:.4f} (DSP {dl:.4f})", flush=True)
        res, nc = {}, a.val_clips
        cdir = out / "clips" / f"step{step}"; cdir.mkdir(parents=True, exist_ok=True)
        for i, k in enumerate(ks):
            sl = slice(i * nc, (i + 1) * nc)
            m, md = scores(x[sl], y[sl]), scores(x[sl], d[sl])
            # how far the network moved from the DSP decode, dB (shrinking = drifting back to DSP)
            m["net_minus_dsp_db"] = (10 * torch.log10((y[sl] - d[sl]).pow(2).sum()
                                                       / (d[sl].pow(2).sum() + 1e-12) + 1e-12)).item()
            for name in m:
                tb.add_scalar(f"val_{name}/{k}kbps_network", m[name], step)
                if name in md:
                    tb.add_scalar(f"val_{name}/{k}kbps_dsp_only", md[name], step)
            res[k] = {"net": m, "dsp": md}
            for j in range(nc):
                sf.write(cdir / f"clip{j}_{k}kbps_net.wav", y[sl][j].cpu().numpy(), fs)
                sf.write(cdir / f"clip{j}_{k}kbps_dsp.wav", d[sl][j].cpu().numpy(), fs)
                if i == 0:
                    sf.write(cdir / f"clip{j}_orig.wav", x[sl][j, N : N + y.shape[1]].cpu().numpy(), fs)
        (cdir / "metrics.json").write_text(json.dumps(res, indent=1))
        means = {n: float(np.mean([r["net"][n] for r in res.values()])) for n in next(iter(res.values()))["net"]}
        for n, v in means.items():
            tb.add_scalar(f"val/{n}_mean", v, step)
        net.train()
        print(f"decode {step} ({dt:.0f} s for {y.numel() / fs:.0f} s of audio) "
              + " ".join(f"{n} {v:.3f}" for n, v in means.items()), flush=True)
        return means.get("pesq_wb", float("nan"))

    dl = torch.utils.data.DataLoader(ds, a.batch, num_workers=a.workers, pin_memory=dev == "cuda",
                                     persistent_workers=a.workers > 0,
                                     prefetch_factor=4 if a.workers else None)
    it = iter(dl)
    if a.out_init is not None:   # calibrate: free-run output vs DSP at --out-init dB on val
        ks = list(val)
        f = torch.cat([val[k][0] for k in ks])
        d = dsp_decode(f, net.win, net.C).float()
        for _ in range(3):
            with torch.no_grad():
                y = net.decode(f).float()
                m = 10 * torch.log10((y - d[:, : y.shape[1]]).pow(2).sum() / d.pow(2).sum()).item()
                net.head[2].weight.mul_(10 ** ((a.out_init - m) / 20))
            print(f"out-init calibration: net-DSP {m:.1f} dB -> target {a.out_init} dB", flush=True)
    best_pq, since_best = -1.0, 0
    if step == 0:
        validate_ce(); best_pq = validate_decode()
        best_pq = best_pq if best_pq == best_pq else -1.0
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
    t0 = time.time()
    while step < a.steps:
        if coder is None:
            feats, audio = (v.to(dev, non_blocking=True) for v in next(it))
        else:
            audio = next(it).to(dev, non_blocking=True)
            if a.aug_chain:
                audio = augment_chain(audio, fs, a.aug_chain)
            rates = None
            if rate_w is not None:
                rates = torch.tensor(ds.kbps, device=dev)[torch.multinomial(rate_w, len(audio), True)]
            feats, _ = coder(audio, rates)
        free = step >= a.tf_steps and fr_sched
        if free:
            T = next(t for t, until in fr_sched if step < until) + 1 + a.burn_in
        else:
            T = next(t for t, until in sched if step < until) + 1      # T frames -> T-1 hops
        feats = feats[:, : (feats.shape[1] // T) * T]
        feats, audio = chunks(feats, audio, T, N)
        target = audio[:, N : T * N]
        noise = a.noise * min(1.0, step / max(1, a.noise_ramp))
        warm = min(1.0, (step + 1) / a.warmup)
        if free:      # gentle constant LR for the rollout fine-tune
            lr = next(l for _, until, l in fr_stages if step < until)
            warm = min(1.0, (step - a.tf_steps + 1) / 100)
        else:
            lr = a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * step / a.tf_steps))
        for g in opt.param_groups:
            g["lr"] = lr * warm
        g_frozen = False
        if free:
            i = torch.randperm(len(feats), device=feats.device)[: a.fr_batch]
            feats, target = feats[i], target[i]
            bg = a.arch == "blockgru"
            tfp = 0.0
            if bg and a.bg_tf:
                v = [float(x) for x in a.bg_tf.split(":")]
                p0, hold, ts = (v[0], 0.0, v[1]) if len(v) == 2 else v
                tfp = p0 if step < hold else p0 * max(0.0, 1 - (step - hold) / max(1.0, ts - hold))
            y = (net.generate(feats.float(), keep_aux=bool(a.deep_sup), target=target, tf_p=tfp,
                              tf_noise=a.bg_tf_noise) if bg else net.generate(feats.float()))
            if a.burn_in:     # no loss on the burn-in frames
                y, target = y[:, a.burn_in * N :], target[:, a.burn_in * N :]
            if bg and a.bg_tf and step % a.log_every == 0:
                tb.add_scalar("train/teacher_forcing", tfp, step)
            ok = torch.isfinite(y.detach()).all(1)      # a rare unstable row: drop it,
            if bool(ok.any()) and not bool(ok.all()):  # don't lose the whole step
                y, target = y[ok], target[ok]
            nonfinite_rows += int((~ok).sum())
            exc = step < a.exc_until
            lossf = (lambda u, v: wave_loss(net.residual(u), net.residual(v))) if exc else wave_loss
            loss = lossf(y, target)
            if bg and a.deep_sup:
                loss = loss + a.deep_sup * sum(lossf(z, target) for z in net.aux[:-1]) / max(1, len(net.aux) - 1)
            if disc is not None and step >= a.gan_start:
                if gan_t0 is None:
                    gan_t0 = step
                    print(f"step {step}: GAN stage, discriminator warm-up", flush=True)
                warming = d_warm_left > 0
                if warming:
                    n_d = 1
                elif a.gan_controller:
                    n_d = 2 if d_acc < a.d_acc_lo else (0 if d_acc > a.d_acc_hi else 1)
                else:
                    n_d = 1
                def acc_of(ro, fo):
                    return float(sum(((r.detach() > 0.5).float().mean() + (f_.detach() < 0.5).float().mean()) / 2
                                     for (r, _), (f_, _) in zip(ro, fo)) / len(ro))
                for _ in range(n_d if bool(torch.isfinite(y.detach()).all()) else 0):
                    r_out, f_out = disc(target), disc(y.detach())
                    loss_d = lsgan_d_loss(r_out, f_out)
                    opt_d.zero_grad(set_to_none=True); loss_d.backward()
                    gd = torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
                    if torch.isfinite(loss_d) and torch.isfinite(gd):   # never train D on NaN
                        opt_d.step(); d_bad = 0
                        d_acc = 0.95 * d_acc + 0.05 * acc_of(r_out, f_out)
                    else:
                        d_bad += 1
                if step % a.log_every == 0:
                    tb.add_scalar("gan/d_loss", float(loss_d) if bool(torch.isfinite(y.detach()).all()) else float("nan"), step)
                    tb.add_scalar("gan/nonfinite_rows", nonfinite_rows, step)
                if d_bad >= 20 or not all(torch.isfinite(p_).all() for p_ in disc.parameters()):
                    raise SystemExit(f"stop: discriminator non-finite at step {step} "
                                     f"({d_bad} bad D steps in a row)")
                if step % a.log_every == 0:
                    tb.add_scalar("gan/d_accuracy", d_acc, step); tb.add_scalar("gan/d_steps", n_d, step)
                if warming:
                    d_warm_left -= 1
                    if d_acc >= a.d_warmup_acc and step - gan_t0 >= 200:
                        d_warm_left = 0
                    if d_warm_left == 0:
                        gan_g0 = step + 1
                        print(f"step {step}: D warm-up done, accuracy {d_acc:.2f}", flush=True)
                    loss = loss * 0.0        # generator frozen during the warm-up
                    g_frozen = True
                else:
                    ramp = min(1.0, (step - gan_g0 + 1) / a.adv_ramp) if a.adv_ramp else 1.0
                    d_real, d_fake = disc(target), disc(y)
                    l_adv, l_fm = lsgan_g_loss(d_fake), feature_matching(d_real, d_fake)
                    if n_d == 0:
                        d_acc = 0.95 * d_acc + 0.05 * acc_of(d_real, d_fake)
                    loss = loss + ramp * (a.adv_weight * l_adv + a.fm_weight * l_fm)
                    if step % a.log_every == 0:
                        tb.add_scalar("gan/adv", l_adv.item(), step); tb.add_scalar("gan/fm", l_fm.item(), step)
                        tb.add_scalar("gan/ramp", ramp, step)
        else:
            with torch.autocast(**amp):
                y, (e, mu, ls) = net(feats, target, noise)
            loss = wave_loss(y.float(), target)
            if ls is not None:
                ls = ls.float()
                loss = loss + a.nll_weight * (0.5 * ((e - mu.float()) / ls.exp()).pow(2) + ls).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step % a.log_every == 0:
            for g, v in group_norms(net, grads=True).items():
                tb.add_scalar(f"grad_norm/{g}", v, step)
            for g, v in group_norms(net).items():
                tb.add_scalar(f"weight_norm/{g}", v, step)
            tb.add_scalar("weight_norm/head_out_bias", net.head[2].bias.abs().sum().item(), step)
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(loss) and torch.isfinite(gn) and not g_frozen:
            opt.step()
        g_bad = 0 if (torch.isfinite(loss) and torch.isfinite(gn)) else g_bad + 1
        if g_bad >= 20:
            raise SystemExit(f"stop: loss non-finite for {g_bad} steps in a row at step {step}")
        step += 1
        if step % a.log_every == 0:
            sps = a.log_every / (time.time() - t0); t0 = time.time()
            tb.add_scalar("train/loss_free" if free else "train/loss", loss.item(), step); tb.add_scalar("train/lr", lr * warm, step)
            tb.add_scalar("train/noise_levels", noise, step); tb.add_scalar("train/frames", T - 1, step)
            print(f"step {step} T {T - 1} {'free' if free else 'tf'} loss {loss.item():.4f} noise {noise:.2f} gn {gn:.2f} "
                  f"{sps:.2f} steps/s", flush=True)
        if step % a.val_every == 0:
            print(f"val {step} tf_loss {validate_ce():.4f}", flush=True)
        if step % a.decode_every == 0 or step == a.steps or step in eval_at:
            pq = validate_decode()
            if pq == pq and pq > best_pq:
                best_pq, since_best = pq, 0
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step,
                            "cfg": cfg, "arch": a.arch}, out / "best.pt")
            else:
                since_best += 1
            tb.add_scalar("val/best_pesq_wb", best_pq, step)
            if a.stop_patience and since_best >= a.stop_patience:
                print(f"stop: {since_best} decodes without a new best (best {best_pq:.3f})", flush=True)
                a.steps = step
        if step % a.ckpt_every == 0 or step == a.steps or step in eval_at:
            ck = {"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg,
                  "arch": a.arch}
            if disc is not None:
                ck["disc"] = disc.state_dict()
            torch.save(ck, out / "last.pt")
            if step % a.decode_every == 0 or step == a.steps or step in eval_at:
                torch.save(ck, out / f"ckpt-{step}.pt")


if __name__ == "__main__":
    main()
