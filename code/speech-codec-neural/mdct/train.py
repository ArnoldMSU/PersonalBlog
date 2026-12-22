import random
import copy
"""Train the streaming excitation network (+ mastering, optional post-net) on MDCT-LPC features.

    python train.py --data data/wb8k,data/wb16k,data/wb24k --arch gru --out runs/gru
    python train.py --data ... --arch transformer --out runs/transformer --compile

Recipe (taken from the 2023 codec's training, plus the rollout curriculum):
  1. excitation pretraining   MSE between predicted and true flat spectrum V = X/(gE) (supervised)
  2. regression               multi-resolution STFT (linear + log) + L1 on the waveform
  3. GAN fine-tuning          LSGAN, multi-scale complex-STFT discriminator, feature matching,
                              adversarial weight 0.1, FM 0.1, 2 generator steps per D step
  LR: cyclic cosine 1e-5 .. 8e-4 (period 2000 steps), then 5e-5, then 1e-5 for the last 10 %.
  Rollout curriculum (--seg-schedule "T:until,...,T_last", T in 20 ms frames): 2, 5, 10, 25,
  50, 100, then 200 frames (4 s); validation runs at every stage end on 5 s held-out clips,
  longer than any training rollout, so the board shows whether longer rollouts still help.
  GAN only once the rollout is long.
  Bitrates: every segment comes from a random bitrate folder, so one model learns to fill
  in the excitation at every rate.
"""
import argparse, json, math, time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from nn.data import Segments
from nn.losses import (MultiScaleSTFTDiscriminator, feature_matching, lsgan_d_loss,
                       lsgan_g_loss, multires_stft_loss)
from nn.bindec import BinConvDecoder
from nn.waxdec import BandSplitDecoder
from nn.lpcrnn import LPCRNNDecoder
from nn.hybrid import HybridDecoder
from nn.losses import wavelet_loss
from nn.model import ExcitationNet, count_params, dsp_decode, mdct

STFT_8K = ((64, 16), (128, 32), (256, 64), (512, 128))


def _pesq(fs, ref, deg):
    from pesq import pesq
    try:
        return float(pesq(fs, ref, deg, "wb"))
    except Exception:     # e.g. a clip with no speech detected
        return float("nan")


def augment(x, p_noise, p_reverb, fs):
    """Coder-input degradations (the decoder learns to clean up): white noise at 10-40 dB SNR,
    and reverb from an exponentially decaying noise impulse response (RT60 0.15-0.6 s)."""
    B, L = x.shape
    dev = x.device
    if p_reverb:
        n = int(0.6 * fs)
        rt = 0.15 + 0.45 * torch.rand(B, 1, device=dev)
        t = torch.arange(n, device=dev)[None] / fs
        h = torch.randn(B, n, device=dev) * torch.exp(-6.9 * t / rt)
        h[:, 0] = 1.0
        h = h / h.norm(dim=1, keepdim=True)
        Lf = 1 << (L + n).bit_length()
        y = torch.fft.irfft(torch.fft.rfft(x, Lf) * torch.fft.rfft(h, Lf), Lf)[:, :L]
        y = y * (x.norm(dim=1, keepdim=True) / (y.norm(dim=1, keepdim=True) + 1e-8))
        x = torch.where(torch.rand(B, 1, device=dev) < p_reverb, y, x)
    if p_noise:
        snr = 10 + 30 * torch.rand(B, 1, device=dev)
        noise = torch.randn_like(x) * x.pow(2).mean(1, keepdim=True).sqrt() * 10 ** (-snr / 20)
        x = torch.where(torch.rand(B, 1, device=dev) < p_noise, x + noise, x)
    return x


def augment_chain(x, fs, p=0.5):
    """Real-world input for codec robustness, applied to the clean audio in recording order:
    gain -> mic/EQ coloration -> room reverb -> background noise -> band-limit. The result is
    both the coder input and the target (the codec reproduces what it gets). Each step is
    applied to a random half of the segments (p)."""
    B, L = x.shape
    dev = x.device
    pick = lambda: torch.rand(B, 1, device=dev) < p
    # gain: -12..+6 dB, peak-limited to 0.99
    x = torch.where(pick(), x * 10 ** ((torch.rand(B, 1, device=dev) * 18 - 12) / 20), x)
    # EQ: smooth random log-spectral tilt + one bump, +-6 dB
    Lf = 1 << (L - 1).bit_length()
    f = torch.linspace(0, 1, Lf // 2 + 1, device=dev)[None]
    tilt = (torch.rand(B, 1, device=dev) * 2 - 1) * 6 * (f - 0.5)
    c, w = torch.rand(B, 1, device=dev) * 0.8 + 0.05, 0.03 + 0.1 * torch.rand(B, 1, device=dev)
    bump = (torch.rand(B, 1, device=dev) * 2 - 1) * 6 * torch.exp(-0.5 * ((f - c) / w) ** 2)
    eq = 10 ** ((tilt + bump) / 20)
    y = torch.fft.irfft(torch.fft.rfft(x, Lf) * eq, Lf)[:, :L]
    x = torch.where(pick(), y, x)
    # reverb and white/colored noise as before (reverb first)
    x = augment(x, 0.0, p * 0.6, fs)                       # reverb only (p_noise=0)
    snr = 15 + 30 * torch.rand(B, 1, device=dev)
    n = torch.randn_like(x)
    pink = torch.fft.irfft(torch.fft.rfft(n, Lf) / torch.sqrt(1 + 40 * f), Lf)[:, :L]
    n = torch.where(torch.rand(B, 1, device=dev) < 0.5, pink, n)
    n = n / (n.pow(2).mean(1, keepdim=True).sqrt() + 1e-9)
    x = torch.where(pick(), x + n * x.pow(2).mean(1, keepdim=True).sqrt() * 10 ** (-snr / 20), x)
    # band-limit: low-pass at 3.5-7.5 kHz (narrowband / cheap mics), 30% of segments
    cut = (3500 + 4000 * torch.rand(B, 1, device=dev)) / (fs / 2)
    lp = torch.fft.irfft(torch.fft.rfft(x, Lf) * torch.sigmoid((cut - f) * 200), Lf)[:, :L]
    x = torch.where(torch.rand(B, 1, device=dev) < 0.3, lp, x)
    peak = x.abs().amax(1, keepdim=True)
    return torch.where(peak > 0.99, x * 0.99 / peak, x)


class Validator:
    """Held-out clips at every training bitrate. Per bitrate: reconstruction loss, PESQ-WB and
    DNSMOS (overall, P.835) of the network, each next to the same number for the DSP-only decoder
    (computed once) so the board shows how far the network is above the classical decoder."""

    def __init__(self, ds, net, scales, dev, clips=8, frames=250, coder=None):
        self.val = {k: (f.to(dev), x.to(dev)) for k, (f, x) in ds.examples(clips, frames).items()}
        if coder is not None:    # recode with the training coder (stored features are v1)
            self.val = {k: (coder(x, torch.full((len(x),), k, device=x.device))[0], x)
                        for k, (f, x) in self.val.items()}
        self.scales, self.N, self.fs = scales, ds.hop, ds.fs
        try:
            from torchmetrics.functional.audio.dnsmos import (
                deep_noise_suppression_mean_opinion_score as dnsmos)
            self.dnsmos = lambda y: dnsmos(y.cpu(), self.fs, False)[..., 3].mean().item()
            self.dnsmos(torch.zeros(1, self.fs) + 1e-3)        # downloads the ONNX models
        except Exception as e:
            print(f"DNSMOS off: {e}", flush=True)
            self.dnsmos = None
        self.ref = {k: self.metrics(x, dsp_decode(f, net.win, net.C).float())
                    for k, (f, x) in self.val.items()}
        x0 = next(iter(self.val.values()))[1]
        self.orig_dnsmos = self.dnsmos(x0[:, self.N : -2 * self.N]) if self.dnsmos else None

    def metrics(self, audio, y):
        t = audio[:, self.N : self.N + y.shape[1]]
        m = {"rec": (multires_stft_loss(t, y, self.scales) + (t - y).abs().mean()).item()}
        e = (t - y).pow(2)
        m["snr_db"] = (10 * torch.log10(t.pow(2).sum(1) / (e.sum(1) + 1e-12))).mean().item()
        n = self.N   # segmental SNR: 20 ms frames, each clamped to [-10, 35] dB
        tf, ef = t[:, : t.shape[1] // n * n].reshape(len(t), -1, n), e[:, : t.shape[1] // n * n].reshape(len(t), -1, n)
        seg = 10 * torch.log10(tf.pow(2).sum(-1) / (ef.sum(-1) + 1e-12) + 1e-12)
        m["segsnr_db"] = seg.clamp(-10, 35).mean().item()
        t_np, y_np = t.cpu().double().numpy(), y.clamp(-1, 1).cpu().double().numpy()
        m["pesq_wb"] = float(sum(_pesq(self.fs, a, b) for a, b in zip(t_np, y_np)) / len(t_np))
        if self.dnsmos:
            m["dnsmos_ovrl"] = self.dnsmos(y)
        return m

    @torch.no_grad()
    def __call__(self, net, tb, step):
        net.eval()
        means = {}
        for k, (f, x) in self.val.items():
            y = torch.nan_to_num(net(f)[1].float(), 0.0, 0.0, 0.0)
            m = self.metrics(x, y)
            # how far the network moved away from the DSP decode (pass-through check), dB
            d = dsp_decode(f, net.win, net.C).float()[:, : y.shape[1]]
            m["net_minus_dsp_db"] = max(-60.0, (10 * torch.log10((y - d).pow(2).sum() / d.pow(2).sum() + 1e-12)).item())
            for name, v in m.items():
                tb.add_scalar(f"val_{name}/{k}kbps_network", v, step)
                if name in self.ref[k]:
                    tb.add_scalar(f"val_{name}/{k}kbps_dsp_only", self.ref[k][name], step)
                means.setdefault(name, []).append(v)
        if self.orig_dnsmos is not None:
            tb.add_scalar("val_dnsmos_ovrl/original", self.orig_dnsmos, step)
        net.train()
        means = {n: sum(v) / len(v) for n, v in means.items()}
        for n, v in means.items():
            tb.add_scalar(f"val/{n}_mean", v, step)
        print(f"val {step} " + " ".join(f"{n} {v:.3f}" for n, v in means.items()), flush=True)
        return means


def lr_factor(step, steps, lo=1e-5, hi=8e-4, period=2000, kind="cyclic", warmup=500):
    """LR as a multiple of hi. "cyclic": the 2023 schedule. "cosine": warmup, then cosine to lo."""
    if kind == "cosine":
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, steps - warmup)
        return (lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * min(t, 1.0)))) / hi
    if step < 0.8 * steps:
        return (lo + 0.5 * (hi - lo) * (1 + math.cos(2 * math.pi * step / period))) / hi
    return (5e-5 if step < 0.9 * steps else 1e-5) / hi


def chunks(feats, audio, T, N):
    """Cut (B, Tmax) segments into (B·Tmax/T, T) rollouts; audio keeps one frame either side."""
    B, Tm, Fd = feats.shape
    if T == Tm:
        return feats, audio
    feats = feats.reshape(B * (Tm // T), T, Fd)
    audio = audio.unfold(1, (T + 2) * N, T * N).reshape(-1, (T + 2) * N)
    return feats, audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with one sub-folder per bitrate (prep.py)")
    ap.add_argument("--kbps", default="", help="bitrates to train on, e.g. 3,4,6,8 (default: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="gru", help="gru, gru-M, gru-L, transformer, transformer-M, transformer-L")
    ap.add_argument("--no-mastering", action="store_true")
    ap.add_argument("--postnet", action="store_true")
    ap.add_argument("--head", default="linear", choices=["linear", "conv"],
                    help="conv: upsampling conv decoder per frame, sees the pulses")
    ap.add_argument("--periods", default="", help="HiFi-GAN period discriminators, e.g. 2,3,5,7,11")
    ap.add_argument("--adv-weight", type=float, default=0.1)
    ap.add_argument("--sparse-target", action="store_true",
                    help="pretrain on the true excitation with its smaller half zeroed (2023)")
    ap.add_argument("--wavelet-weight", type=float, default=0.0,
                    help="weight of the wavelet perceptual loss (2023 codec: 1.0)")
    ap.add_argument("--aug-noise", type=float, default=0.0,
                    help="probability of noise on the coder input (target stays clean)")
    ap.add_argument("--aug-reverb", type=float, default=0.0,
                    help="probability of reverb on the coder input (target stays clean)")
    ap.add_argument("--d-scales", default="128:32,256:64,512:128",
                    help="STFT discriminator n_fft:hop list")
    ap.add_argument("--d-sn", action="store_true", help="spectral norm in the discriminators")
    ap.add_argument("--fm-weight", type=float, default=0.1)
    ap.add_argument("--switch-warmup", type=int, default=1000,
                    help="LR warmup steps after the pretraining -> waveform loss switch")
    ap.add_argument("--fb-handover", type=int, default=3000,
                    help="steps after pretraining over which the feedback gradient ramps 0 -> 1")
    ap.add_argument("--feedback", action="store_true",
                    help="previous frame's predicted excitation goes back in (frame-by-frame "
                         "training; detached during pretraining, full backprop after)")
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--pretrain-steps", type=int, default=5000)
    ap.add_argument("--gan-start", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=32, help="segments of the longest rollout")
    ap.add_argument("--seg-schedule",
                    default="2:3000,5:8000,10:15000,25:25000,50:35000,100:50000,200",
                    help="rollout T:until_step,...; every T must divide the last one")
    ap.add_argument("--workers", type=int, default=12, help="CPU workers coding on the fly")
    ap.add_argument("--compile", action="store_true", help="torch.compile the generator and D")
    ap.add_argument("--compile-mode", default="default",
                    help="default (fast to compile) or max-autotune-no-cudagraphs (minutes per shape)")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--audio-every", type=int, default=1000)
    ap.add_argument("--audio-kbps", default="3,4,6,8", help="bitrates written to TensorBoard")
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-clips", type=int, default=8)
    ap.add_argument("--extra-audio", default="",
                    help="comma-separated audio-only shard folders (prep.py --audio-only), "
                         "added to the training pool with --on-the-fly")
    ap.add_argument("--on-the-fly", action="store_true",
                    help="code the pulses on the GPU in the training loop (random bitrate per segment)")
    ap.add_argument("--resume", default="")
    ap.add_argument("--init", default="", help="load net (+disc) weights only; fresh optimizers, step 0")
    ap.add_argument("--no-init-disc", action="store_true")
    ap.add_argument("--aug-chain", type=float, default=0.0,
                    help="p of each step of gain/EQ/reverb/noise/band-limit on input AND target")
    ap.add_argument("--noise-in", action="store_true", help="bindec: white-noise input channel")
    ap.add_argument("--bd-attn", default="",
                    help='bindec: causal attention over past frames, "ctx,d,layers,heads" '
                         '(e.g. "32,256,2,4" = last 640 ms)')
    ap.add_argument("--lpcrnn", default="512,32", help="lpcrnn: GRU sizes H1,H2")
    ap.add_argument("--lpcrnn-conv", default="",
                    help='lpcrnn: conv layers "front,ch,inner,blocks" (e.g. "256,96,192,3"; '
                         'front=0 or blocks=0 leaves that part out)')
    ap.add_argument("--lpcrnn-noise", default="",
                    help='lpcrnn with --lpcrnn-conv: "in", "synth" or "in,synth" (zero at init)')
    ap.add_argument("--conv-lr-scale", type=float, default=1.0,
                    help="hybrid: LR factor for the conv stage (0 = frozen, GRU stage only)")
    ap.add_argument("--bd-gru", default="",
                    help='bindec: GRU memory across frames, "vec,H,layers" (pooled frame -> '
                         'GRU cells) or "conv,H,layers" (convolutional GRU along the bins)')
    ap.add_argument("--noise-synth", action="store_true",
                    help="bindec: add learned per-bin noise to the synthesized excitation "
                         "(starts small, more at high frequencies; gated per frame)")
    ap.add_argument("--pulses", default="v1", choices=["v1", "v2"],
                    help="pulse coder: v1 (first runs) or v2 (published: companding, folded, Bark)")
    ap.add_argument("--stage-plateau", type=int, default=0,
                    help="end a rollout stage early after this many validations without a 0.5%% "
                         "gain in val rec (later stages move earlier by the steps saved)")
    ap.add_argument("--stage-min", type=int, default=1000, help="minimum steps per stage")
    ap.add_argument("--bd-size", default="64,128,5", help="bindec channels,inner,blocks (0.76M default; 160,320,6 = 4.9M)")
    ap.add_argument("--d-warmup", type=int, default=0,
                    help="GAN phase starts with up to this many discriminator-only steps (generator frozen)")
    ap.add_argument("--d-warmup-acc", type=float, default=0.8,
                    help="warm-up ends early once D accuracy (EMA) reaches this")
    ap.add_argument("--gan-controller", action="store_true",
                    help="keep D accuracy in [--d-acc-lo, --d-acc-hi]: more D steps below, skip D above")
    ap.add_argument("--d-acc-lo", type=float, default=0.65)
    ap.add_argument("--d-acc-hi", type=float, default=0.85)
    ap.add_argument("--adv-ramp", type=int, default=0, help="adversarial weights ramp in over this many steps")
    ap.add_argument("--d-every", type=int, default=2, help="generator steps per discriminator step")
    ap.add_argument("--rec-weight", type=float, default=1.0, help="weight of the reconstruction loss once GAN is on")
    ap.add_argument("--lr", type=float, default=8e-4, help="peak learning rate")
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--stage-restart", type=float, default=0.0,
                    help="at each rollout stage switch, warm-restart the LR (200 steps) to this "
                         "fraction of --lr, then cosine to --lr-min within the stage")
    ap.add_argument("--seg-mix", type=float, default=0.0,
                    help="with this probability a batch uses a random shorter rollout from the "
                         "ladder instead of the current one (mixed rollout lengths)")
    ap.add_argument("--stage-lr-decay", type=float, default=1.0,
                    help="with --stage-restart, multiply the restart peak by this per "
                         "stage (0.7: 2e-4 -> 1.4e-4 -> 1e-4 -> 7e-5 as the rollout grows)")
    ap.add_argument("--nan-rollback", type=float, default=0.0,
                    help="on a non-finite loss/grad, restore the last good snapshot (taken at "
                         "every validation) and scale the LR by this factor (0 = skip the batch)")
    ap.add_argument("--lr-schedule", default="cyclic", choices=["cyclic", "cosine"])
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sched_T = [(int(t.split(":")[0]), int(t.split(":")[1]) if ":" in t else a.steps)
               for t in a.seg_schedule.split(",")]
    t_max = max(t for t, _ in sched_T)
    assert all(t_max % t == 0 for t, _ in sched_T), "every rollout length must divide the longest"

    import features
    features.set_version(a.pulses)
    assert a.pulses == "v1" or a.on_the_fly, "v2 pulses need --on-the-fly (stored features are v1)"
    if a.on_the_fly:     # float64 coder (= reference bits); only the train ranking is float32
        from gpu_coder import OnTheFlyCoder
    ds = Segments(a.data, t_max, [int(k) for k in a.kbps.split(",")] if a.kbps else None,
                  audio_only=a.on_the_fly,
                  extra_audio=[r for r in a.extra_audio.split(",") if r] if a.on_the_fly else ())
    coder = OnTheFlyCoder(ds.kbps, dev) if a.on_the_fly else None
    N, fs = ds.hop, ds.fs
    scales = tuple((n * fs // 8000, h * fs // 8000) for n, h in STFT_8K)
    if a.arch == "bindec":   # per-bin conv decoder (the 2023 design on our features)
        ch, inner, nb = (int(v) for v in a.bd_size.split(","))
        net = BinConvDecoder(N, ch=ch, inner=inner, blocks=nb, mastering=not a.no_mastering,
                             postnet=a.postnet, noise=a.noise_in,
                             noise_synth=a.noise_synth, attn=a.bd_attn,
                             gru=a.bd_gru).to(dev)
    elif a.arch == "hybrid":   # per-bin conv decoder + GRU stage over 1 ms blocks
        ch, inner, nb = (int(v) for v in a.bd_size.split(","))
        h1, h2 = (int(v) for v in a.lpcrnn.split(","))
        net = HybridDecoder(N, ch, inner, nb, h1, h2, mastering=not a.no_mastering,
                            postnet=a.postnet, noise=a.noise_in,
                            noise_synth=a.noise_synth).to(dev)
    elif a.arch == "lpcrnn":   # LPCNet-style GRUs over 1 ms blocks (2023 design, ported)
        h1, h2 = (int(v) for v in a.lpcrnn.split(","))
        net = LPCRNNDecoder(N, h1=h1, h2=h2, mastering=not a.no_mastering,
                            postnet=a.postnet, conv=a.lpcrnn_conv,
                            noise=a.lpcrnn_noise).to(dev)
    elif a.arch == "waxdec":   # octave bands decoded coarse to fine (2023 WAX design)
        net = BandSplitDecoder(N, mastering=not a.no_mastering, postnet=a.postnet).to(dev)
    else:
        net = ExcitationNet(a.arch, not a.no_mastering, N, a.postnet, a.feedback, a.head).to(dev)
    disc = MultiScaleSTFTDiscriminator(
        tuple(tuple(int(v) for v in sc.split(":")) for sc in a.d_scales.split(",")),
        periods=tuple(int(p) for p in a.periods.split(",")) if a.periods else (),
        sn=a.d_sn).to(dev)
    gen_fwd, disc_fwd = net, disc
    if a.compile:   # static shapes: one graph per rollout length (6 compiles in total)
        torch._dynamo.config.cache_size_limit = 64     # default 8 is hit by the curriculum
        if a.feedback:   # the frame loop stays in Python; one compiled graph per frame
            net._frame_compiled = torch.compile(net.frame, dynamic=False, mode=a.compile_mode)
        else:
            gen_fwd = torch.compile(net, dynamic=False, mode=a.compile_mode)
        disc_fwd = torch.compile(disc, dynamic=False)
    if a.arch == "hybrid" and a.conv_lr_scale != 1.0:   # protect the trained conv stage
        if a.conv_lr_scale == 0:
            for p in net.conv.parameters():
                p.requires_grad_(False)
        groups = [dict(params=[p for n_, p in net.named_parameters()
                               if not n_.startswith("conv.")], mult=1.0)]
        if a.conv_lr_scale > 0:
            groups.append(dict(params=list(net.conv.parameters()), mult=a.conv_lr_scale))
        opt_g = torch.optim.Adam(groups, a.lr, weight_decay=1e-7)
    else:
        opt_g = torch.optim.Adam(net.parameters(), a.lr, weight_decay=1e-7)
    opt_d = torch.optim.Adam(disc.parameters(), a.lr, betas=(0.6, 0.99), weight_decay=1e-6)
    f = lambda s: lr_factor(s, a.steps, a.lr_min, a.lr, kind=a.lr_schedule)
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, f)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, f)
    step = 0
    gan_t0, gan_g0, d_acc, d_warm_left = None, 0, 0.5, a.d_warmup
    stage_best, stage_bad, stage_t0 = float("inf"), 0, 0
    lr_scale, rollbacks, snap = 1.0, 0, None
    if a.init:                           # fine-tune: weights only
        ck = torch.load(a.init, map_location=dev)
        if hasattr(net, "load_expanding"):
            net.load_expanding(ck["net"])
        else:
            net.load_state_dict(ck["net"])
        if "disc" in ck and not a.no_init_disc:
            try:
                disc.load_state_dict(ck["disc"])
            except RuntimeError as e:    # different discriminator layout: start it fresh
                print(f"discriminator not loaded ({str(e)[:80]}...)", flush=True)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        net.load_state_dict(ck["net"]); disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"]); step = ck["step"]
        sch_g.last_epoch = sch_d.last_epoch = step - 1; sch_g.step(); sch_d.step()
        if "sched_T" in ck:              # plateau switches and LR cuts survive a restart
            sched_T = [tuple(x) for x in ck["sched_T"]]
            sched_T[-1] = (sched_T[-1][0], a.steps)   # the last stage runs to --steps
            stage_best, stage_bad, stage_t0 = ck["stage_state"]
            lr_scale, rollbacks = ck.get("lr_scale", 1.0), ck.get("rollbacks", 0)
            print(f"resumed at step {step}: rollout schedule {sched_T}, lr x{lr_scale}", flush=True)
    dl = torch.utils.data.DataLoader(ds, a.batch, num_workers=a.workers, pin_memory=dev == "cuda",
                                     persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    tb = SummaryWriter(out / "tb", flush_secs=30)
    cfg = vars(a) | {"params": count_params(net), "fs": fs, "hop": N, "kbps_list": ds.kbps}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    tb.add_text("config", f"```\n{json.dumps(cfg, indent=1)}\n```")
    print(f"{a.arch}: {count_params(net):,} params on {dev}", flush=True)

    it = iter(dl)
    # listening examples: the same 2 clips (3 s) at several bitrates, written to TensorBoard
    ex = {k: (f.to(dev), x.to(dev)) for k, (f, x) in ds.examples(2, 150).items()
          if str(k) in a.audio_kbps.split(",")}
    validate = Validator(ds, net, scales, dev, a.val_clips, coder=coder if a.pulses == "v2" else None)
    if step == 0:
        validate(net, tb, 0)
    if step == 0:
        k0 = next(iter(ex))
        for i in range(2):
            tb.add_audio(f"clip{i}/original", ex[k0][1][i, N : 150 * N, None].cpu(), 0, fs)
            for k, (f, _) in ex.items():
                tb.add_audio(f"clip{i}/{k}kbps_dsp_only", dsp_decode(f[i : i + 1], net.win, net.C)[0, :, None].cpu(), 0, fs)

    t0, t_code, skipped = time.time(), 0.0, 0
    last_d = torch.zeros(())
    while step < a.steps:
        if coder is None:
            feats, audio = (v.to(dev, non_blocking=True) for v in next(it))
        else:
            audio = next(it).to(dev, non_blocking=True)
            if dev == "cuda":
                torch.cuda.synchronize()
            tc = time.time()
            if a.aug_chain:      # degraded input = target: robustness, not denoising
                audio = augment_chain(audio, fs, a.aug_chain)
            feats, _ = coder(augment(audio, a.aug_noise, a.aug_reverb, fs) if a.aug_noise or a.aug_reverb
                             else audio)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_code += time.time() - tc
        T = next(t for t, until in sched_T if step < until)
        if a.seg_mix and random.random() < a.seg_mix:
            shorter = sorted({t for t, _ in sched_T if t < T})
            if shorter:
                T = random.choice(shorter)
        if step == a.pretrain_steps and step > 0 and not a.resume:
            # pretraining gradients are ~1000x smaller than the waveform loss's: Adam's
            # second moments would make the first post-switch steps far too big. Reset them.
            opt_g.state.clear()
            print(f"step {step}: optimizer state reset at the loss switch", flush=True)
        warm = min(1.0, (step - a.pretrain_steps + 1) / a.switch_warmup) if step >= a.pretrain_steps else 1.0
        for g in opt_g.param_groups:
            g["lr"] = sch_g.get_last_lr()[0] * warm
        if a.stage_restart:              # warm restart at each rollout stage switch
            i = next(i for i, (_, until) in enumerate(sched_T) if step < until)
            if i > 0:
                s0, s1 = sched_T[i - 1][1], sched_T[i][1]
                hi = a.lr * a.stage_restart * a.stage_lr_decay ** i
                u = min(1.0, (step - s0) / max(1, s1 - s0))
                lr = a.lr_min + 0.5 * (hi - a.lr_min) * (1 + math.cos(math.pi * u))
                lr *= min(1.0, (step - s0 + 1) / 200)
                for g in opt_g.param_groups:
                    g["lr"] = lr
        if lr_scale != 1.0:
            for g in opt_g.param_groups:
                g["lr"] *= lr_scale
        for g in opt_g.param_groups:     # per-group LR factor (hybrid: conv stage)
            g["lr"] *= g.get("mult", 1.0)
        feats, audio = chunks(feats, audio, T, N)
        target = audio[:, N : T * N]
        logGE = net.split(feats)[0]
        with torch.autocast(**amp):
            if a.arch in ("bindec", "waxdec", "lpcrnn", "hybrid"):   # feedback detached in pretraining
                U, y = gen_fwd(feats, detach_feedback=step < a.pretrain_steps)
            elif a.feedback:   # detached in pretraining, then the gradient ramps in
                ramp = (step - a.pretrain_steps) / max(1, a.fb_handover)
                U, y = gen_fwd(feats, detach_feedback=True if ramp <= 0 else
                               (False if ramp >= 1 else 1.0 - ramp))
            else:
                U, y = gen_fwd(feats)
        U, y = U.float(), y.float()
        logs = {}
        if step < a.pretrain_steps:      # 1. supervised: true whitened excitation of each frame
            V_true = mdct(audio[:, : (T + 1) * N], net.win, net.C) / torch.exp(logGE)
            V_true = V_true.clamp(-20, 20)
            if a.sparse_target:      # only the larger half of each frame's excitation
                thr = V_true.abs().quantile(0.5, dim=-1, keepdim=True)
                V_true = torch.where(V_true.abs() < thr, torch.zeros_like(V_true), V_true)
            U = U.float()
            loss = torch.nn.functional.mse_loss(U, V_true.expand_as(U))   # every block
            logs["loss/excitation_mse"] = loss
        else:                            # 2. regression, 3. + GAN
            gan = step >= a.gan_start
            loss_rec = multires_stft_loss(target, y, scales) + (target - y).abs().mean()
            if a.wavelet_weight:
                loss_rec = loss_rec + a.wavelet_weight * wavelet_loss(y, target)
            loss = loss_rec
            logs["loss/rec"] = loss_rec
            if gan:
                if gan_t0 is None:
                    gan_t0 = step
                warming = d_warm_left > 0
                # how many D updates this step: warm-up every step; controller keeps D
                # accuracy inside [lo, hi]; else the fixed ratio
                if warming:
                    n_d = 1
                elif a.gan_controller:
                    n_d = 2 if d_acc < a.d_acc_lo else (0 if d_acc > a.d_acc_hi else 1)
                else:
                    n_d = int(step % a.d_every == 0)
                y_d = y.detach()
                for _ in range(n_d):
                    with torch.autocast(**amp):
                        r_out, f_out = disc_fwd(target), disc_fwd(y_d)
                        loss_d = lsgan_d_loss(r_out, f_out)
                    opt_d.zero_grad(set_to_none=True); loss_d.backward(); opt_d.step()
                    last_d = loss_d.detach()
                    acc = sum(((r.detach() > 0.5).float().mean() + (f.detach() < 0.5).float().mean()) / 2
                              for (r, _), (f, _) in zip(r_out, f_out)) / len(r_out)
                    d_acc = 0.95 * d_acc + 0.05 * float(acc)
                logs["loss/d"] = last_d
                logs["gan/d_accuracy"] = torch.tensor(d_acc)
                logs["gan/d_steps"] = torch.tensor(float(n_d))
                if warming:
                    d_warm_left -= 1
                    if d_acc >= a.d_warmup_acc and step - gan_t0 >= 200:
                        d_warm_left = 0
                    if d_warm_left == 0:
                        gan_g0 = step + 1
                        print(f"step {step}: D warm-up done, accuracy {d_acc:.2f}", flush=True)
                    loss = None          # generator frozen
                else:
                    ramp = min(1.0, (step - gan_g0 + 1) / a.adv_ramp) if a.adv_ramp else 1.0
                    with torch.autocast(**amp):
                        d_real, d_fake = disc_fwd(target), disc_fwd(y)
                    loss_adv, loss_fm = lsgan_g_loss(d_fake), feature_matching(d_real, d_fake)
                    if n_d == 0:         # D skipped: still track its accuracy (free, from the G
                        # pass), else the controller would freeze D forever at a high estimate
                        acc = sum(((r.detach() > 0.5).float().mean() + (f.detach() < 0.5).float().mean()) / 2
                                  for (r, _), (f, _) in zip(d_real, d_fake)) / len(d_real)
                        d_acc = 0.95 * d_acc + 0.05 * float(acc)
                        logs["gan/d_accuracy"] = torch.tensor(d_acc)
                    loss = (a.rec_weight * loss_rec
                            + ramp * (a.adv_weight * loss_adv + a.fm_weight * loss_fm))
                    logs["loss/g_adv"], logs["loss/fm"] = loss_adv, loss_fm
                    logs["gan/adv_ramp"] = torch.tensor(ramp)
        if loss is None:                 # D warm-up: no generator update
            sch_g.step(); sch_d.step(); step += 1
            if step % a.log_every == 0:
                for k, v in logs.items():
                    tb.add_scalar(k, v.item(), step)
                print(f"step {step} D warm-up d {float(last_d):.4f} acc {d_acc:.3f}", flush=True)
            continue
        opt_g.zero_grad(set_to_none=True); loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(loss) and torch.isfinite(gnorm):
            opt_g.step()
        elif a.nan_rollback and snap is not None:   # back to the last good weights, smaller LR
            net.load_state_dict(snap["net"]); opt_g.load_state_dict(snap["opt_g"])
            opt_g.zero_grad(set_to_none=True)
            lr_scale *= a.nan_rollback; rollbacks += 1; skipped += 1
            print(f"step {step}: non-finite loss/grad, restored step {snap['step']} weights, "
                  f"lr x{lr_scale:.3g} (rollback {rollbacks})", flush=True)
            tb.add_scalar("train/lr_scale", lr_scale, step)
            if rollbacks > 6:
                raise RuntimeError("too many rollbacks")
        else:                            # skip a bad batch instead of poisoning the weights
            skipped += 1
            print(f"step {step}: non-finite loss/grad, skipped ({skipped} so far)", flush=True)
            if skipped > 200:
                raise RuntimeError("too many non-finite steps")
        sch_g.step(); sch_d.step(); step += 1

        if step % a.log_every == 0:
            sps = a.log_every / (time.time() - t0); t0 = time.time()
            with torch.no_grad():
                base = multires_stft_loss(target, dsp_decode(feats, net.win, net.C), scales)
            for k, v in logs.items():
                tb.add_scalar(k, v.item(), step)
            tb.add_scalar("loss/rec_dsp_baseline", base.item(), step)
            tb.add_scalar("curriculum/rollout_frames", T, step)
            tb.add_scalar("speed/steps_per_s", sps, step)
            tb.add_scalar("speed/audio_s_per_s", sps * feats.shape[0] * T * N / fs, step)
            if coder is not None:
                tb.add_scalar("speed/coding_ms_per_batch", 1000 * t_code / a.log_every, step)
                t_code = 0.0
            tb.add_scalar("lr", opt_g.param_groups[0]["lr"], step)
            tb.add_scalar("train/grad_norm", gnorm.item(), step)
            tb.add_scalar("train/skipped_steps", skipped, step)
            print(f"step {step} T {T} " + " ".join(f"{k.split('/')[-1]} {v.item():.4f}" for k, v in logs.items())
                  + f" (dsp {base.item():.4f}) {sps:.2f} steps/s", flush=True)
            tb.flush()
        stage_end = any(step == until for _, until in sched_T)
        if step % a.val_every == 0 or step == a.steps or stage_end:   # + quality at every stage end
            vm = validate(net, tb, step)
            if a.nan_rollback and math.isfinite(float(vm.get("rec", float("nan")))):
                snap = dict(step=step, net=copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()}),
                            opt_g=copy.deepcopy(opt_g.state_dict()))
            if stage_end:
                stage_best, stage_bad, stage_t0 = float("inf"), 0, step
            elif a.stage_plateau and "rec" in vm:
                if vm["rec"] < stage_best * 0.995:
                    stage_best, stage_bad = vm["rec"], 0
                else:
                    stage_bad += 1
                i = next(i for i, (t, until) in enumerate(sched_T) if step < until)
                if (stage_bad >= a.stage_plateau and step - stage_t0 >= a.stage_min
                        and i < len(sched_T) - 1):
                    saved = sched_T[i][1] - step
                    sched_T = [(t, u - saved if j >= i and j < len(sched_T) - 1 else u)
                               for j, (t, u) in enumerate(sched_T)]
                    print(f"step {step}: rollout {sched_T[i][0]} plateaued, next stage now "
                          f"(saved {saved} steps)", flush=True)
                    tb.add_scalar("curriculum/stage_switch", sched_T[i + 1][0], step)
                    stage_best, stage_bad, stage_t0 = float("inf"), 0, step
        if step % a.audio_every == 0 or step == a.steps:
            net.eval()
            for k, (f, _) in ex.items():
                with torch.no_grad():
                    y_ex = net(f)[1].float()
                for i in range(2):
                    tb.add_audio(f"clip{i}/{k}kbps_network", y_ex[i, :, None].clamp(-1, 1).cpu(), step, fs)
            net.train()
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(dict(net=net.state_dict(), disc=disc.state_dict(), opt_g=opt_g.state_dict(),
                            opt_d=opt_d.state_dict(), step=step, sched_T=sched_T,
                            stage_state=(stage_best, stage_bad, stage_t0), lr_scale=lr_scale,
                            rollbacks=rollbacks, arch=a.arch, bd_size=a.bd_size, pulses=a.pulses, noise_in=a.noise_in, noise_synth=a.noise_synth, attn=a.bd_attn, gru=a.bd_gru, lpcrnn=a.lpcrnn, lpcrnn_conv=a.lpcrnn_conv, lpcrnn_noise=a.lpcrnn_noise, cfg=dict(fs=fs, hop=N, kbps=ds.kbps),
                            mastering=not a.no_mastering, postnet=a.postnet,
                            feedback=a.feedback, head=a.head, periods=a.periods), out / "last.pt")
            tb.flush()


if __name__ == "__main__":
    main()
