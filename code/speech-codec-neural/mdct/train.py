"""Train the streaming excitation network (+ mastering) on MDCT-LPC features.

    python train.py --data data/6k --arch gru --out runs/gru-6k
    python train.py --data data/6k --arch retention --out runs/ret-6k

Rollout curriculum (--seg-schedule "T:until_step,...,T_last", T in 20 ms frames): short
rollouts of the recurrent state first, then longer; GAN only once the rollout is long.
"""
import argparse, json, random, time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from nn.data import Segments
from nn.losses import (MultiScaleSTFTDiscriminator, feature_matching, lsgan_d_loss,
                       lsgan_g_loss, multires_stft_loss)
from nn.model import ExcitationNet, count_params, dsp_decode

STFT_8K = ((64, 16), (128, 32), (256, 64), (512, 128))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="gru", help="gru, gru-M, gru-L, retention, retention-M, retention-L")
    ap.add_argument("--no-mastering", action="store_true")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--gan-start", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32, help="segments of the longest rollout")
    ap.add_argument("--seg-schedule", default="4:3000,8:6000,16:10000,32:15000,64:20000,128")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--resume", default="")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sched_T = [(int(t.split(":")[0]), int(t.split(":")[1]) if ":" in t else a.steps)
               for t in a.seg_schedule.split(",")]
    t_max = max(t for t, _ in sched_T)

    ds = Segments(a.data, t_max)
    N, fs = ds.hop, ds.cfg["fs"]
    net = ExcitationNet(a.arch, not a.no_mastering, N, ds.bands).to(dev)
    scales = tuple((n * fs // 8000, h * fs // 8000) for n, h in STFT_8K)
    disc = MultiScaleSTFTDiscriminator().to(dev)
    opt_g = torch.optim.AdamW(net.parameters(), a.lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), a.lr, betas=(0.8, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, a.steps, eta_min=a.lr / 20)
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        net.load_state_dict(ck["net"]); disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"]); step = ck["step"]
        for _ in range(step):
            sched.step()
    dl = torch.utils.data.DataLoader(ds, a.batch, num_workers=a.workers,
                                     persistent_workers=a.workers > 0)
    tb = SummaryWriter(out / "tb")
    (out / "config.json").write_text(json.dumps(vars(a) | {"params": count_params(net)}, indent=1))
    print(f"{a.arch}: {count_params(net):,} params on {dev}", flush=True)
    t0, it = time.time(), iter(dl)
    while step < a.steps:
        feats, audio = (v.to(dev, non_blocking=True) for v in next(it))
        T = next(t for t, until in sched_T if step < until)
        if T < t_max:   # cut into short rollouts: same audio per batch, shorter recurrence
            k = t_max // T
            feats = feats.reshape(-1, k, T, feats.shape[-1]).reshape(-1, T, feats.shape[-1])
            audio = audio.reshape(-1, k, T * N)[..., : (T - 1) * N].reshape(-1, (T - 1) * N)
        else:
            audio = audio[:, : (T - 1) * N]
        y = net(feats)
        gan = step >= a.gan_start
        if gan:
            loss_d = lsgan_d_loss(disc(audio), disc(y.detach()))
            opt_d.zero_grad(set_to_none=True); loss_d.backward(); opt_d.step()
        loss_rec = multires_stft_loss(audio, y, scales) + (audio - y).abs().mean()
        loss = 45 * loss_rec if gan else loss_rec
        if gan:
            d_real, d_fake = disc(audio), disc(y)
            loss = loss + lsgan_g_loss(d_fake) + 2 * feature_matching(d_real, d_fake)
        opt_g.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt_g.step(); sched.step(); step += 1
        if step % a.log_every == 0:
            sps = a.log_every / (time.time() - t0); t0 = time.time()
            with torch.no_grad():
                base = multires_stft_loss(audio, dsp_decode(feats, net.win, net.C, bands=ds.bands), scales).item()
            tb.add_scalar("loss/rec", loss_rec.item(), step); tb.add_scalar("loss/dsp_baseline", base, step)
            tb.add_scalar("curriculum/rollout_frames", T, step); tb.add_scalar("speed/steps_per_s", sps, step)
            if gan:
                tb.add_scalar("loss/d", loss_d.item(), step)
            print(f"step {step} T {T} rec {loss_rec.item():.4f} (dsp {base:.4f}) "
                  f"{'gan ' if gan else ''}{sps:.2f} steps/s", flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(dict(net=net.state_dict(), disc=disc.state_dict(), opt_g=opt_g.state_dict(),
                            opt_d=opt_d.state_dict(), step=step, arch=a.arch, cfg=ds.cfg,
                            mastering=not a.no_mastering), out / "last.pt")


if __name__ == "__main__":
    main()
