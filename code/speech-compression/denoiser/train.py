"""Train the streaming denoiser.

Phase 1, supervised, with the rollout ladder (segment length grows: the GRU learns slow noise
tracking on long segments). Phase 2, GAN fine-tune (--init a phase-1 checkpoint, --gan):
discriminator warm-up with G frozen, then joint training with the accuracy-band controller.

    python train.py --data /vol/denoise --out runs/M --size M --steps 60000 \
        --ladder 1:4000,2:12000,4:30000,8
    python train.py --data /vol/denoise --out runs/M-gan --init runs/M/last.pt --gan \
        --ladder 8 --steps 20000 --lr 1e-4
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import augment
import data
import dsp
import gan
import losses
import model


def ladder(spec):
    """"1:4000,2:12000,4" -> [(1.0, 4000), (2.0, 12000), (4.0, inf)] (seconds until step)."""
    out = []
    for part in spec.split(","):
        sec, _, until = part.partition(":")
        out.append((float(sec), int(until) if until else math.inf))
    return out


def seconds_at(lad, step):
    return next(s for s, u in lad if step < u)


def rate_mask(rates):
    """(B,) rates -> (B, 1, F) bool, True below each Nyquist."""
    k = torch.tensor([dsp.n_bins(int(r)) for r in rates], device=rates.device)
    return (torch.arange(dsp.BINS, device=rates.device)[None] < k[:, None])[:, None]


def prepare(batch, aug, g, dev, rate_p):
    speech, noises, rir_s, rir_n, echo = (b.to(dev, non_blocking=True) for b in batch)
    noisy, target = augment.mix(speech, noises, rir_s, rir_n, echo, aug, g)
    B = noisy.shape[0]
    rates = torch.tensor(dsp.RATES, device=dev)[torch.multinomial(
        torch.tensor(rate_p, device=dev), B, replacement=True, generator=g)]
    m = rate_mask(rates)
    X = dsp.stft(noisy) * m
    S = dsp.stft(target) * m
    return X, dsp.istft(S, target.shape[-1]), rates, noisy


def pesq_score(ref, deg, rate):
    from pesq import pesq
    from scipy.signal import resample_poly
    fs, mode = (8000, "nb") if rate == 8000 else (16000, "wb")
    r = lambda v: resample_poly(v, fs // 1000, 24)
    try:
        return pesq(fs, r(ref), r(deg), mode)
    except Exception:
        return float("nan")


class Validator:
    """Fixed held-out mixtures (val shards), every rate. Logs PESQ, SI-SDR gain, high-band
    retention on clean input, and audio."""

    def __init__(self, root, dev, n=16, seconds=4.0):
        it = iter(data.loader(root, seconds, n, workers=0, val=True, seed=123))
        g = torch.Generator(device=dev).manual_seed(7)
        self.batch = [b.to(dev) for b in next(it)]
        self.aug = augment.Aug()
        speech, noises, rs, rn, echo = self.batch
        self.noisy, self.target = augment.mix(speech, noises, rs, rn, echo, self.aug, g)
        a0 = augment.Aug(p_clean=1.0, p_reverb=0.0, p_echo=0.0, p_eq=0.0, p_lowpass=0.0, p_clip=0.0)
        self.clean_in, _ = augment.mix(speech, noises, rs, rn, echo, a0, g)
        self.dev = dev

    @torch.no_grad()
    def __call__(self, net, tb, step):
        net.eval()
        out = {}
        for r in dsp.RATES:
            m = rate_mask(torch.full((self.noisy.shape[0],), r, device=self.dev))
            X = dsp.stft(self.noisy) * m
            tgt = dsp.istft(dsp.stft(self.target) * m, self.target.shape[-1])
            noisy = dsp.istft(X, self.noisy.shape[-1])
            y = dsp.istft(net(X, rate=r)[0], noisy.shape[-1])
            sdr_in = -losses.si_sdr(noisy, tgt).item()
            sdr_out = -losses.si_sdr(y, tgt).item()
            T, Y, N = (v.cpu().double().numpy() for v in (tgt, y, noisy))
            p_out = np.nanmean([pesq_score(a, b, r) for a, b in zip(T, Y)])
            p_in = np.nanmean([pesq_score(a, b, r) for a, b in zip(T, N)])
            out[r] = (p_in, p_out, sdr_in, sdr_out)
            tb.add_scalar(f"val_{r // 1000}k/pesq", p_out, step)
            tb.add_scalar(f"val_{r // 1000}k/pesq_gain", p_out - p_in, step)
            tb.add_scalar(f"val_{r // 1000}k/si_sdr", sdr_out, step)
            tb.add_scalar(f"val_{r // 1000}k/si_sdr_gain", sdr_out - sdr_in, step)
            if r == 24000:
                for i in range(4):
                    for name, v in (("noisy", noisy), ("denoised", y), ("target", tgt)):
                        tb.add_audio(f"audio_{i}/{name}", v[i:i + 1].clamp(-1, 1).cpu(), step, dsp.SR)
        # do-no-harm: clean speech in, how much survives above 4 kHz (dB, 0 = all of it)
        C = dsp.stft(self.clean_in)
        Yc = net(C)[0]
        hb = slice(80, dsp.BINS)
        loss_db = 10 * torch.log10((Yc[..., hb].abs() ** 2).sum() / (C[..., hb].abs() ** 2).sum())
        lb = 10 * torch.log10((Yc[..., :80].abs() ** 2).sum() / (C[..., :80].abs() ** 2).sum())
        tb.add_scalar("clean_in/high_band_db", loss_db.item(), step)
        tb.add_scalar("clean_in/low_band_db", lb.item(), step)
        net.train()
        msg = " ".join(f"{r // 1000}k pesq {a:.2f}->{b:.2f} sisdr {c:.1f}->{d:.1f}" for r, (a, b, c, d) in out.items())
        print(f"step {step} VAL {msg} clean-in HF {loss_db.item():+.2f} dB LF {lb.item():+.2f} dB", flush=True)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="M", choices=list(model.SIZES))
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=64, help="at 2 s segments; scaled for others")
    ap.add_argument("--ladder", default="1:4000,2:12000,4:30000,8")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--rate-p", default="0.2,0.3,0.5", help="probabilities of 8/16/24 kHz")
    ap.add_argument("--w-sisdr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--init", default="", help="start from these weights (fresh optimizer)")
    ap.add_argument("--gan", action="store_true")
    ap.add_argument("--d-warmup", type=int, default=2000)
    ap.add_argument("--d-warmup-acc", type=float, default=0.8)
    ap.add_argument("--d-acc-lo", type=float, default=0.65)
    ap.add_argument("--d-acc-hi", type=float, default=0.85)
    ap.add_argument("--adv", type=float, default=1.0)
    ap.add_argument("--fm", type=float, default=2.0)
    ap.add_argument("--rec", type=float, default=1.0)
    ap.add_argument("--adv-ramp", type=int, default=2000)
    ap.add_argument("--cond-d", action="store_true", help="discriminator also sees the noisy input")
    ap.add_argument("--d-lr", type=float, default=2e-4)
    ap.add_argument("--d-ch", type=int, default=32, help="discriminator width (64 = ~4x params)")
    ap.add_argument("--d-max-steps", type=int, default=2, help="D steps per G step when D is behind")
    ap.add_argument("--max-hours", type=float, default=0)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = SummaryWriter(out / "tb")
    net = model.Denoiser(a.size).to(dev)
    print(f"denoiser {a.size}: {model.n_params(net) / 1e6:.2f}M params on {dev}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), a.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    D = gan.MultiScaleSTFTDiscriminator(scales=((256, 64), (512, 128), (1024, 256)),
                                        periods=(2, 3, 5, 7, 11), cond=a.cond_d,
                                        ch=a.d_ch).to(dev) if a.gan else None
    opt_d = torch.optim.AdamW(D.parameters(), a.d_lr, betas=(0.8, 0.99)) if a.gan else None
    if D is not None:
        print(f"discriminator: {model.n_params(D) / 1e6:.2f}M params, conditional={a.cond_d}", flush=True)
    step = 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        net.load_state_dict(ck["net"]), opt.load_state_dict(ck["opt"])
        if D is not None and "D" in ck:
            D.load_state_dict(ck["D"]), opt_d.load_state_dict(ck["opt_d"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    elif a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev)["net"])
        print(f"init from {a.init}", flush=True)

    lad = ladder(a.ladder)
    rate_p = [float(v) for v in a.rate_p.split(",")]
    aug = augment.Aug()
    g = torch.Generator(device=dev).manual_seed(step + 1)
    val = Validator(a.data, dev)
    cur_sec, it = None, None
    d_acc, d_warm_left, g_start = 0.5, (a.d_warmup if a.gan and step == 0 else 0), None
    t0, t_start = time.time(), time.time()

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = min(1.0, (s - a.warmup) / max(1, a.steps - a.warmup))
        return 1e-6 + (a.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * p))

    if step == 0:
        val(net, tb, 0)
    while step < a.steps:
        sec = seconds_at(lad, step)
        if sec != cur_sec:
            cur_sec = sec
            bs = max(8, int(a.batch * 2.0 / sec)) if sec > 2 else a.batch
            it = iter(data.loader(a.data, sec, bs, workers=a.workers, seed=step))
            print(f"step {step}: segments {sec:g} s, batch {bs}", flush=True)
        X, tgt, rates, noisy = prepare(next(it), aug, g, dev, rate_p)
        cnd = dsp.istft(X, tgt.shape[-1]) if a.cond_d else None      # band-limited noisy input
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        logs = {}
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            Y, _, gains = net(X, rate=rates)
        y = dsp.istft(Y.to(torch.complex64), tgt.shape[-1])
        rec = losses.spectral(y, tgt) + a.w_sisdr * losses.si_sdr(y, tgt)
        logs["loss/spectral_total"] = rec.detach()

        if a.gan:
            n_d = 1 if d_warm_left > 0 else (a.d_max_steps if d_acc < a.d_acc_lo else (0 if d_acc > a.d_acc_hi else 1))
            for _ in range(n_d):
                ro, fo = D(tgt, cnd), D(y.detach(), cnd)
                ld = gan.lsgan_d_loss(ro, fo)
                opt_d.zero_grad(set_to_none=True)
                ld.backward()
                opt_d.step()
                acc_r = sum((r.detach() > 0.5).float().mean() for r, _ in ro) / len(ro)
                acc_f = sum((f.detach() < 0.5).float().mean() for f, _ in fo) / len(fo)
                d_acc = 0.95 * d_acc + 0.05 * float((acc_r + acc_f) / 2)
                logs["gan/d_loss"] = ld.detach()
                logs["gan/d_acc_real"], logs["gan/d_acc_fake"] = acc_r, acc_f
            logs["gan/d_accuracy"] = torch.tensor(d_acc)
            logs["gan/d_steps"] = torch.tensor(float(n_d))
            if d_warm_left > 0:
                d_warm_left -= 1
                if d_acc >= a.d_warmup_acc and a.d_warmup - d_warm_left >= 200:
                    d_warm_left = 0
                if d_warm_left == 0:
                    print(f"step {step}: D warm-up done, accuracy {d_acc:.2f}", flush=True)
                step += 1
                if step % 50 == 0:
                    for k, v in logs.items():
                        tb.add_scalar(k, float(v), step)
                continue                                            # G frozen during warm-up
            g_start = step if g_start is None else g_start
            ramp = min(1.0, (step - g_start + 1) / a.adv_ramp) if a.adv_ramp else 1.0
            ro, fo = D(tgt, cnd), D(y, cnd)
            adv, fm = gan.lsgan_g_loss(fo), gan.feature_matching(ro, fo)
            loss = a.rec * rec + ramp * (a.adv * adv + a.fm * fm)
            logs["gan/adv"], logs["gan/fm"] = adv.detach(), fm.detach()
        else:
            loss = rec

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            logs["train/grad_norm"], logs["train/lr"] = gn, torch.tensor(lr_at(step))
            logs["train/mean_gain"] = gains.float().mean().detach()
            for k, v in logs.items():
                tb.add_scalar(k, float(v), step)
        if step % 200 == 0:
            dt = time.time() - t0
            t0 = time.time()
            print(f"step {step} loss {float(rec):.4f} gn {float(gn):.2f} gain std {float(gains.float().std()):.3f} {200 / dt:.1f} it/s", flush=True)
        if step % a.val_every == 0 or step == a.steps:
            val(net, tb, step)
        if step % 1000 == 0 or step == a.steps:
            ck = {"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "size": a.size}
            if D is not None:
                ck["D"], ck["opt_d"] = D.state_dict(), opt_d.state_dict()
            torch.save(ck, out / "last.pt.tmp")
            (out / "last.pt.tmp").replace(out / "last.pt")
            if step % 10000 == 0:
                torch.save({"net": net.state_dict(), "step": step, "size": a.size}, out / f"step{step}.pt")
        if a.max_hours and time.time() - t_start > a.max_hours * 3600:
            print(f"time cap at step {step}", flush=True)
            break
    tb.flush()


if __name__ == "__main__":
    main()
