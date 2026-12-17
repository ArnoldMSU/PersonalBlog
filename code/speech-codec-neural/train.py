"""Train the recurrent decoder on a frozen DCT-LPC encoder.

Phase 1 (regression): multi-resolution STFT loss + L1.
Phase 2 (GAN): + LSGAN multi-scale STFT discriminator + feature matching.
Each batch draws a random pulse config (G, P, b) so one model covers the bitrate ladder.
"""
import argparse, json, random, time
from pathlib import Path
import torch
from torch.utils.tensorboard import SummaryWriter
from codec.dsp import DCTLPCEncoder, band_envelope
from codec.model import RNNDecoder, count_params
from codec.losses import (multires_stft_loss, MultiScaleSTFTDiscriminator,
                          lsgan_d_loss, lsgan_g_loss, feature_matching)
from codec.data import SegmentDataset

PULSE_CONFIGS = [(2, 2, 1), (4, 2, 1), (4, 2, 2), (4, 3, 2), (4, 4, 3), (4, 4, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='cache .npy from prep_data.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', default='M')
    ap.add_argument('--steps', type=int, default=200000)
    ap.add_argument('--gan-start', type=int, default=50000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--seg-frames', type=int, default=40)
    ap.add_argument('--seg-schedule', default='',
                    help='rollout curriculum "T:until_step,...,T_last", e.g. 2:2000,4:4000,8:6000,16:8000,32:10000,64. '
                         'Short RNN rollouts first, then longer; overrides --seg-frames')
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--vq', default='', help='envelope VQ state (prep_data.py); empty = unquantized')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--ckpt-every', type=int, default=5000)
    ap.add_argument('--resume', default='')
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    enc = DCTLPCEncoder().to(dev)
    if a.vq:
        enc.vq.load_state_dict(torch.load(a.vq, map_location=dev))
    dec = RNNDecoder(a.size).to(dev)
    disc = MultiScaleSTFTDiscriminator().to(dev)
    opt_g = torch.optim.AdamW(dec.parameters(), a.lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), a.lr, betas=(0.8, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, a.steps, eta_min=a.lr / 20)
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        dec.load_state_dict(ck['dec']); disc.load_state_dict(ck['disc'])
        opt_g.load_state_dict(ck['opt_g']); opt_d.load_state_dict(ck['opt_d']); step = ck['step']
        for _ in range(step): sched.step()
    sched_T = [(int(t.split(':')[0]), int(t.split(':')[1]) if ':' in t else a.steps)
               for t in a.seg_schedule.split(',')] if a.seg_schedule else [(a.seg_frames, a.steps)]
    t_max = max(t for t, _ in sched_T)
    seg_len = lambda T: (T - 1) * enc.hop + enc.n
    seg = seg_len(t_max)
    ds = SegmentDataset(a.data, seg, items_per_epoch=a.steps * a.batch)
    dl = torch.utils.data.DataLoader(ds, a.batch, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0)
    tb = SummaryWriter(out / 'tb')
    (out / 'config.json').write_text(json.dumps(vars(a) | {'params': count_params(dec)}, indent=1))
    print(f'decoder {a.size}: {count_params(dec):,} params on {dev}', flush=True)
    t0, it = time.time(), iter(dl)
    while step < a.steps:
        x = next(it).to(dev, non_blocking=True)
        T = next(t for t, until in sched_T if step < until)
        if T < t_max:   # cut each long segment into short rollouts: same audio per batch, shorter BPTT
            x = x.unfold(1, seg_len(T), T * enc.hop).reshape(-1, seg_len(T))
        cur = seg_len(T)
        G, P, b = random.choice(PULSE_CONFIGS)
        p = enc(x, G, P, b)
        y, _ = dec(p)
        y, x = y[:, :cur], x[:, :cur]
        gan = step >= a.gan_start
        if gan:
            d_real, d_fake = disc(x), disc(y.detach())
            loss_d = lsgan_d_loss(d_real, d_fake)
            opt_d.zero_grad(set_to_none=True); loss_d.backward(); opt_d.step()
        loss_rec = multires_stft_loss(x, y) + (x - y).abs().mean()
        loss = 45 * loss_rec if gan else loss_rec
        if gan:
            d_real, d_fake = disc(x), disc(y)
            loss = loss + lsgan_g_loss(d_fake) + 2 * feature_matching(d_real, d_fake)
        opt_g.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
        opt_g.step(); sched.step(); step += 1
        if step % a.log_every == 0:
            sps = a.log_every / (time.time() - t0); t0 = time.time()
            tb.add_scalar('loss/rec', loss_rec.item(), step); tb.add_scalar('speed/steps_per_s', sps, step)
            if gan: tb.add_scalar('loss/d', loss_d.item(), step)
            tb.add_scalar('curriculum/rollout_frames', T, step)
            print(f'step {step} T {T} rec {loss_rec.item():.4f} {"gan " if gan else ""}{sps:.2f} steps/s', flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(dict(dec=dec.state_dict(), disc=disc.state_dict(), opt_g=opt_g.state_dict(),
                            opt_d=opt_d.state_dict(), step=step, size=a.size, vq=a.vq), out / 'last.pt')
            torch.save(dict(dec=dec.state_dict(), size=a.size), out / f'dec_{step}.pt')


if __name__ == '__main__':
    main()
