"""Sample-by-sample excitation decoder on our MDCT-LPC features (LPCNet-style, ~1M params).

One GRU step makes ONE output sample, a continuous value (regression), fed back at the next
step. Trained with L1 + multi-resolution STFT loss on the waveform. Option --sn-out spread:
the net predicts a mean and a spread per sample and outputs mean + spread·z (z ~ N(0, 1),
differentiable), with a likelihood term keeping the spread honest; for when S/T/F come out
muffled.

Inputs are only what our decoder already has (nothing extra on the wire):
  frame rate   the decoded envelope g·E (pooled to 20 bands), log gain, bitrate
  sample rate  d_t  the DSP decoder's own output sample (IMDCT of g·E·B·p),
               u    the flat pulse excitation (IMDCT of B·p), a window u_{t-7} .. u_{t+8}:
                    the decoded pulses just before AND just ahead of the sample. Ahead stops at
                    the end of the current 20 ms hop, whose pulses are already decoded, so this
                    adds no delay
  pitch        a lag L per hop, found from the pulses alone (best normalised correlation of
               the hop's pulse excitation with its past, lag 40..400); the network gets its own
               output sample and residual one pitch period back, s_{t-L} and e_{t-L}
  prediction   p_t = -sum_k a_k s_{t-k}: a 16th-order predictor computed in the decoder from the
               decoded MDCT envelope (power spectrum -> autocorrelation -> Levinson); it is
               derived from our envelope, nothing like reflection coefficients is sent.
               --sn-lpc none drops it (p_t = 0, the net predicts the sample itself).
The network predicts the residual e_t = s_t - p_t; s_t = p_t + e_t.

Everything runs on the pre-emphasised signal (1 - 0.85 z^-1); output is de-emphasised.

Training, as the rollout ladder: first teacher-forced (true past samples with injected noise, all
samples in one cuDNN GRU pass; the one-step predictions form a waveform the L1 + STFT loss sees),
then free-running rollouts of a few frames where the model feeds back its own samples and the
loss is on what it really generates (sequential, run(..., grad)).
Inputs enter as continuous mu-law-companded values (no classes, no tables).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import imdct_ola, mdct_mats

Q, MU = 256, 255.0
ORDER, PRE = 16, 0.85
BANDS = 20
WIN_PAST, WIN_AHEAD = 7, 8          # pulse window around the sample: u_{t-7} .. u_{t+8}
LAG_MIN, LAG_MAX = 40, 400          # pitch lag range (40 Hz .. 400 Hz at 16 kHz)
SLOTS = 6                           # sample inputs: s_{t-1}, p_t, e_{t-1}, d_t, s_{t-L}, e_{t-L}


def ulaw(x):
    return torch.sign(x) * torch.log1p(MU * x.abs().clamp(max=1.0)) / math.log1p(MU)


def ulaw_inv(u):
    return torch.sign(u) * ((1 + MU) ** u.abs() - 1) / MU


def q(x):
    return ((ulaw(x) + 1) * 0.5 * (Q - 1)).round().long().clamp(0, Q - 1)


def dq(i):
    return ulaw_inv(i.float() / (Q - 1) * 2 - 1)


def preemph(x, prev=None):
    x0 = torch.zeros_like(x[:, :1]) if prev is None else prev
    return x - PRE * torch.cat([x0, x[:, :-1]], 1)


def deemph(x, state=None):
    """y_t = x_t + PRE·y_{t-1} (sequential IIR; done in float64 blocks via a scan)."""
    y = torch.empty_like(x)
    s = torch.zeros_like(x[:, 0]) if state is None else state
    for t in range(x.shape[1]):
        s = x[:, t] + PRE * s
        y[:, t] = s
    return y


def deemph_fast(x):
    """Same as deemph from zero state, as a long FIR (PRE^k decays below 1e-7 by k=100)."""
    k = torch.arange(100, device=x.device, dtype=x.dtype)
    h = (PRE ** k).flip(0)[None, None]
    return F.conv1d(F.pad(x[:, None], (99, 0)), h)[:, 0]


def levinson(r, order=ORDER):
    """r (B, order+1) autocorrelation -> a (B, order), A(z) = 1 + sum a_k z^-k."""
    r = r.double()
    a = torch.zeros(r.shape[0], order, dtype=r.dtype, device=r.device)
    err = r[:, 0].clone()
    for i in range(order):
        acc = r[:, i + 1] + (a[:, :i] * r[:, 1 : i + 1].flip(1)).sum(1)
        k = -acc / err.clamp_min(1e-12)
        a_new = a.clone()
        a_new[:, i] = k
        if i:
            a_new[:, :i] = a[:, :i] + k[:, None] * a[:, :i].flip(1)
        a = a_new
        err = err * (1 - k * k).clamp_min(1e-6)
    return a.float()


class SampleNet(nn.Module):
    def __init__(self, n=320, fs=16000, h_a=448, h_b=32, head=64, cond=128, lpc="env",
                 out="regress", base="dsp", band_gain=False, res_scale="none", cond_norm=False, sconv=0, binconv=False):
        super().__init__()
        # res_scale="edsp": the head's output is RELATIVE: r_t = head * (RMS of e_dsp over the
        # hop), so the net works at O(1) whatever the loudness (e_dsp RMS is ~0.003 and moves
        # ~35x between hops; an absolute output needs ~1e-3 weights that Adam steps of 3e-4 shake).
        # cond_norm: centre/scale log levels before the conditioning convs (tanh stays linear).
        self.res_scale, self.cond_norm = res_scale, cond_norm
        # sconv=C: a conv stack over the hop's decoded signals (pulse excitation u, DSP decode d,
        # DSP excitation e_dsp, the last two relative to the hop's e_dsp level), run once per hop
        # on the hop plus 64 past samples, zero past the hop end (no look-ahead beyond what the
        # decoder already has); C features per sample go into GRU A next to the other inputs.
        self.n_sconv = sconv
        # binconv: a conv stack over the full-resolution frame (320 bins: log envelope and the
        # decoded pulse spectrum in our MDCT domain), added to the frame conditioning.
        # band_gain: a learned per-frame gain on 20 bands of the DSP spectrum (log, zero at
        # init, bounded to +-2), so the model can lift or cut whole bands of the coded excitation
        # (e.g. the coder noise between harmonics, too-weak fricatives) instead of only adding.
        self.n, self.fs, self.h_a, self.h_b, self.lpc, self.out = n, fs, h_a, h_b, lpc, out
        # base="dsp": output sample = DSP decoder sample + learned correction, so the model starts
        # exactly at the DSP decoder and running on its own output cannot collapse to silence.
        # base="exc": excitation domain. e_dsp = the DSP decode's own residual w.r.t. the envelope
        # predictor; output s_t = prediction from the model's OWN past + e_dsp_t + r_t, so the
        # learned r is a residual to our excitation, shaped by our envelope. r = 0 gives DSP.
        # base="lpc": output = envelope LPC prediction + learned residual (LPCNet-like).
        self.base = base
        win, C = mdct_mats(n)
        self.register_buffer("win", win); self.register_buffer("C", C)
        self.register_buffer("B", C * win)
        # envelope -> autocorrelation of the pre-emphasised signal (bins at w_k = pi(k+.5)/n)
        w = math.pi * (torch.arange(n) + 0.5) / n
        pe = 1 - 2 * PRE * torch.cos(w) + PRE * PRE
        lag = torch.arange(ORDER + 1)
        lagwin = torch.exp(-0.5 * (2 * math.pi * 60.0 * lag / fs) ** 2)
        self.register_buffer("acf", pe[:, None] * torch.cos(w[:, None] * lag[None]) * lagwin)
        # frame-rate conditioning: 20 bands of log(gE), log g, bitrate -> causal convs
        self.fconv1 = nn.Conv1d(BANDS + 2, cond, 3)
        self.fconv2 = nn.Conv1d(cond, cond, 3)
        self.fdense = nn.Linear(cond, cond)
        self.band_gain = nn.Linear(cond, BANDS) if band_gain else None
        if band_gain:
            nn.init.zeros_(self.band_gain.weight); nn.init.zeros_(self.band_gain.bias)
        # sample-rate network: continuous inputs straight into GRU A
        self.n_win = WIN_PAST + 1 + WIN_AHEAD
        self.binconv = None
        if binconv:
            self.binconv = nn.Sequential(
                nn.Conv1d(2, 16, 5, padding=2), nn.GELU(),
                nn.Conv1d(16, 16, 5, stride=4, padding=2), nn.GELU(),     # 320 -> 80
                nn.Conv1d(16, 16, 5, stride=4, padding=2), nn.GELU(),     # 80 -> 20
                nn.Flatten(), nn.Linear(16 * (n // 16), cond))
            with torch.no_grad():       # starts as a small, non-zero addition
                self.binconv[-1].weight.mul_(0.1); self.binconv[-1].bias.zero_()
        if sconv:
            ch = 32
            self.sconv = nn.Sequential(
                nn.Conv1d(3, ch, 5, padding=2), nn.GELU(),
                nn.Conv1d(ch, ch, 5, padding=4, dilation=2), nn.GELU(),
                nn.Conv1d(ch, ch, 5, padding=8, dilation=4), nn.GELU(),
                nn.Conv1d(ch, sconv, 1), nn.Tanh())
        self.gru_a = nn.GRU(SLOTS + self.n_win + cond + sconv, h_a, batch_first=True)
        self.gru_b = nn.GRU(h_a + cond, h_b, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h_b, head), nn.Tanh(),
                                  nn.Linear(head, 2 if out == "spread" else 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        if out == "spread":      # log spread starts small: -5 -> 0.007 (residual RMS ~0.03)
            self.head[-1].bias.data[1] = -5.0

    # ------------------------------------------------------------------ per frame
    def frames(self, feats):
        """feats (B, T, 3N+2) -> per output hop (T-1 hops): cond (B, H, C), lpc (B, H, 16),
        per sample: d (DSP output, pre-emphasised) and the pulse window (B, L, 16); lag (B, H)."""
        n = self.n
        logE, p, logg, kb = feats.split([n, 2 * n, 1, 1], -1)
        Vp = p @ self.B.T
        u = imdct_ola(Vp, self.win, self.C)
        lge = logE + logg
        bl, lg = F.avg_pool1d(lge, n // BANDS), logg
        if self.cond_norm:
            bl, lg = (bl + 4.0) / 3.0, (lg + 5.0) / 2.0
        x = torch.cat([bl, lg, kb], -1).transpose(1, 2)
        h = torch.tanh(self.fconv1(F.pad(x, (2, 0))))
        h = torch.tanh(self.fconv2(F.pad(h, (2, 0))))
        pre = self.fdense(h.transpose(1, 2))
        if self.binconv is not None:     # frame t from frame t only
            Bn, T = lge.shape[:2]
            vr = Vp / Vp.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt()
            xb = torch.stack([(lge + 4.0) / 3.0, vr.clamp(-6, 6)], 2).reshape(Bn * T, 2, n)
            pre = pre + self.binconv(xb).reshape(Bn, T, -1)
        cf = torch.tanh(pre)                                          # per frame, causal
        c = cf[:, 1:]                                                # hop j uses frames <= j+1
        G = torch.exp(logE + logg)
        if self.band_gain is not None:   # frame t's band gains from frames <= t
            gb = 2.0 * torch.tanh(self.band_gain(cf) / 2.0)           # (B, T, BANDS), log
            G = G * torch.exp(gb.repeat_interleave(n // BANDS, -1))
        d = imdct_ola(G * Vp, self.win, self.C)
        if self.lpc == "env":   # power of hop j ~ mean of frames j and j+1; fp32 (bf16 breaks Levinson)
            with torch.autocast(lge.device.type, enabled=False):
                P = torch.exp(2 * lge.float())
                P = 0.5 * (P[:, :-1] + P[:, 1:])
                r = P @ self.acf.float()
                r = r / r[..., :1].clamp_min(1e-12)
                r[..., 0] = r[..., 0] * 1.0001
                a = levinson(r.reshape(-1, ORDER + 1)).reshape(*r.shape[:2], ORDER)
        else:
            a = torch.zeros(*c.shape[:2], ORDER, device=c.device)
        self.d_wave = d                     # the DSP decode itself (waveform), base="dsp"
        d_pe = preemph(d)
        self.e_dsp = d_pe - self.predict(d_pe, a)   # the DSP decode's excitation, base="exc"
        L = self.e_dsp.shape[1]
        if self.res_scale == "edsp":    # per-hop RMS of the DSP excitation, per sample
            e = F.pad(self.e_dsp, (0, (-L) % n)).detach()
            lv = e.unflatten(1, (-1, n)).pow(2).mean(-1).add(1e-10).sqrt()
            self.scale = lv.repeat_interleave(n, 1)[:, :L]
        else:
            self.scale = torch.ones_like(self.e_dsp)
        self.conv_f = self.conv_feats(u, d_pe, self.e_dsp) if self.n_sconv else None
        return c, a, d_pe, self.pulse_window(u), self.lags(u)

    SCONV_CTX = 64

    def conv_feats(self, u, d, e):
        """(B, L) signals -> (B, L, C): the conv stack per hop (hop + SCONV_CTX past samples)."""
        n, ctx = self.n, self.SCONV_CTX
        B, L = d.shape
        H = -(-L // n)
        pad = H * n - L
        ep = F.pad(e, (0, pad)).detach()
        lv = ep.unflatten(1, (H, n)).pow(2).mean(-1).add(1e-10).sqrt().repeat_interleave(n, 1)
        x = torch.stack([F.pad(u, (0, pad)), F.pad(d, (0, pad)) / lv, ep / lv], 1).clamp(-10, 10)
        w = F.pad(x, (ctx, 0)).unfold(2, n + ctx, n)                 # (B, 3, H, n + ctx)
        h = self.sconv(w.permute(0, 2, 1, 3).reshape(B * H, 3, n + ctx))[..., ctx:]
        return h.reshape(B, H, -1, n).permute(0, 1, 3, 2).reshape(B, H * n, -1)[:, :L]

    def _static_in(self, uw, cs):
        return torch.cat([uw, cs] + ([self.conv_f] if self.n_sconv else []), -1)

    def pulse_window(self, u):
        """(B, L) -> (B, L, 16): u_{t-7} .. u_{t+8}, entries past the end of the hop zeroed."""
        n, L = self.n, u.shape[1]
        w = F.pad(u, (WIN_PAST, WIN_AHEAD)).unfold(1, self.n_win, 1)[:, :L]
        pos = torch.arange(L, device=u.device) % n
        off = torch.arange(-WIN_PAST, WIN_AHEAD + 1, device=u.device)
        return w * ((pos[:, None] + off[None]) < n).to(w.dtype)

    def lags(self, u):
        """Pitch lag per hop from the pulses: (B, H) ints in [LAG_MIN, LAG_MAX]."""
        n = self.n
        H = u.shape[1] // n
        up = F.pad(u, (LAG_MAX, 0))
        out = []
        for j in range(H):
            cur = u[:, j * n : (j + 1) * n]
            win = up[:, j * n : j * n + LAG_MAX + n].unfold(1, n, 1)   # offset o = lag LAG_MAX-o
            win = win[:, : LAG_MAX - LAG_MIN + 1]
            corr = (win * cur[:, None]).sum(-1) / (win.pow(2).sum(-1).sqrt() + 1e-6)
            out.append(LAG_MAX - corr.argmax(1))
        return torch.stack(out, 1)

    def predict(self, s_past, a):
        """p_t = -sum_k a_k s_{t-k} for a whole sequence (s_{t-1} at index t-1); a (B, H, 16)."""
        B, L = s_past.shape
        x = F.pad(s_past, (ORDER, 0)).unfold(1, ORDER, 1)[:, :L].flip(-1)   # s_{t-1..t-16}
        a_s = a.repeat_interleave(self.n, 1)[:, :L]
        return -(x * a_s).sum(-1)

    def _lagged(self, x, lag):
        """x_{t-L} for each sample (L per hop), zero before the start."""
        B, L = x.shape
        t = torch.arange(L, device=x.device)[None] - lag.repeat_interleave(self.n, 1)[:, :L]
        return torch.where(t >= 0, x.gather(1, t.clamp_min(0)), torch.zeros_like(x))

    def _residual(self, hb):
        """Head output -> (e_hat, mu, log_sigma); e_hat = mu (+ sigma z in spread mode)."""
        o = self.head(hb)
        mu = o[..., 0]
        if self.out != "spread":
            return mu, mu, None
        ls = o[..., 1].clamp(-9, 1)
        return mu + torch.exp(ls) * torch.randn_like(mu), mu, ls

    # ------------------------------------------------------------------ training
    def forward(self, feats, target, noise=0.0):
        """Teacher-forced one-step predictions. target (B, (T-1)N) the true signal; noise = mu-law
        levels (of 256) of noise injected into the fed-back past. Returns y_hat (B, L), the
        one-step waveform predictions, and (e_true, mu, log_sigma) for the likelihood term."""
        c, a, d, uw, lag = self.frames(feats)
        s = preemph(target)
        if noise > 0:   # past samples as the decoder might have made them
            z = torch.distributions.Laplace(0.0, 1.0).sample(s.shape).to(s.device)
            s_in = ulaw_inv((ulaw(s) + noise * 2.0 / (Q - 1) * z).clamp(-1, 1))
        else:
            s_in = s
        p = self.predict(s_in, a)
        e_in = s_in - p                                   # past residuals, as fed back
        s_prev = F.pad(s_in, (1, 0))[:, :-1]
        e_prev = F.pad(e_in, (1, 0))[:, :-1]
        cs = c.repeat_interleave(self.n, 1)
        xs = torch.stack([s_prev, p, e_prev, d, self._lagged(s_in, lag), self._lagged(e_in, lag)], -1)
        ha, _ = self.gru_a(torch.cat([ulaw(xs), self._static_in(uw, cs)], -1))
        hb, _ = self.gru_b(torch.cat([ha, cs], -1))
        e_hat, mu, ls = self._residual(hb)
        e_hat = e_hat * self.scale
        if self.base == "dsp":
            return self.d_wave + e_hat, (target - self.d_wave, mu, ls)
        if self.base == "exc":
            e_hat = self.e_dsp + e_hat
        # one-step waveform prediction: undo the pre-emphasis with the (noisy) past sample
        x_in = deemph_fast(s_in)
        y_hat = (p + e_hat) + PRE * F.pad(x_in, (1, 0))[:, :-1]
        return y_hat, (s - p - (self.e_dsp if self.base == "exc" else 0), mu, ls)

    # ------------------------------------------------------------------ decoding
    def init_state(self, B=1, device="cpu"):
        return {"ha": torch.zeros(1, B, self.h_a, device=device),
                "hb": torch.zeros(1, B, self.h_b, device=device),
                "hist": torch.zeros(B, LAG_MAX, device=device),     # s_{t-1} first
                "ehist": torch.zeros(B, LAG_MAX, device=device),    # e_{t-1} first
                "x": torch.zeros(B, device=device)}                 # last waveform sample

    def _core(self, gi, gb, a_t, ed_t, sc_t, slag, elag, h16, e_prev, ha, hb, xw,
              W_dyn_T, bih_a, Whh_a, bhh_a, Wib_b_T, Whh_b, bhh_b):
        """One sample (base exc / lpc), free-running: pure tensor function, so it can be
        compiled (torch.compile fuses its ~40 small kernels into a few)."""
        p = -(h16 * a_t).sum(-1)
        dyn = ulaw(torch.stack([h16[:, 0], p, e_prev, slag, elag], -1))
        gi = gi + dyn @ W_dyn_T + bih_a
        gh = ha @ Whh_a.T + bhh_a
        ir, iz, inn = gi.chunk(3, -1); hr, hz, hn = gh.chunk(3, -1)
        r = torch.sigmoid(ir + hr); z = torch.sigmoid(iz + hz)
        ha = (1 - z) * torch.tanh(inn + r * hn) + z * ha
        gi_b = ha @ Wib_b_T + gb
        gh_b = hb @ Whh_b.T + bhh_b
        ir, iz, inn = gi_b.chunk(3, -1); hr, hz, hn = gh_b.chunk(3, -1)
        r = torch.sigmoid(ir + hr); z = torch.sigmoid(iz + hz)
        hb = (1 - z) * torch.tanh(inn + r * hn) + z * hb
        e_hat = self._residual(hb)[0] * sc_t + ed_t
        xw_new = (p + e_hat + PRE * xw).clamp(-1, 1)
        s = xw_new - PRE * xw
        e = s - p
        h16 = torch.cat([s[:, None], h16[:, :-1]], 1)
        return h16, e, ha, hb, xw_new, s

    def compile_core(self, mode="max-autotune-no-cudagraphs"):
        """Use torch.compile for the per-sample step of run() (free-running training/decoding)."""
        self._core_c = torch.compile(self._core, mode=mode, dynamic=False, fullgraph=True)

    def run(self, c, a, d, uw, lag, st, force=None):
        """Generate (B, L) waveform samples, feeding back its own output; updates st.
        Differentiable when grad is on (free-running rollouts); the pitch-lag inputs s_{t-L},
        e_{t-L} are read from a detached buffer (no gradient through that path), which keeps each
        step O(16) instead of copying a 400-sample history. force (B, L): feed these back
        instead (test: equals forward)."""
        B, L = d.shape
        cs = c.repeat_interleave(self.n, 1)
        a_s = a.repeat_interleave(self.n, 1)
        lag_s = lag.repeat_interleave(self.n, 1)[:, :L]
        bi = torch.arange(B, device=d.device)
        Wih = self.gru_a.weight_ih_l0
        # the input-side work of GRU A that does not depend on the fed-back samples
        gi_static = ulaw(d)[..., None] * Wih[:, 3] + self._static_in(uw, cs) @ Wih[:, SLOTS:].T
        W_dyn = torch.cat([Wih[:, :3], Wih[:, 4:6]], 1)          # s_{t-1}, p_t, e_{t-1}, s/e_{t-L}
        gb_static = cs @ self.gru_b.weight_ih_l0[:, self.h_a :].T + self.gru_b.bias_ih_l0
        ha, hb, hist, ehist, xw = st["ha"][0], st["hb"][0], st["hist"], st["ehist"], st["x"]
        dw, ed = self.d_wave, self.e_dsp
        Whh_a, bhh_a, bih_a = self.gru_a.weight_hh_l0, self.gru_a.bias_hh_l0, self.gru_a.bias_ih_l0
        Wib_b = self.gru_b.weight_ih_l0[:, : self.h_a]
        Whh_b, bhh_b = self.gru_b.weight_hh_l0, self.gru_b.bias_hh_l0

        def cell(gi, h, Whh, bhh):
            gh = h @ Whh.T + bhh
            ir, iz, inn = gi.chunk(3, -1); hr, hz, hn = gh.chunk(3, -1)
            r = torch.sigmoid(ir + hr); z = torch.sigmoid(iz + hz)
            return (1 - z) * torch.tanh(inn + r * hn) + z * h

        outs = []
        self.last_y = [] if force is not None else None
        h16, e_prev = hist[:, :ORDER], ehist[:, 0]
        with torch.no_grad():   # past samples and residuals, oldest first, written as we go
            buf_s = torch.cat([hist.detach().flip(1), torch.zeros_like(d)], 1)
            buf_e = torch.cat([ehist.detach().flip(1), torch.zeros_like(d)], 1)
            lag_idx = LAG_MAX - lag_s + torch.arange(L, device=d.device)[None]
        W_dyn_T = W_dyn.T
        # per-step slices of tensors that need grad: unbind once (a slice x[:, t] would make
        # autograd build a full-size zero gradient per step: quadratic in the rollout length)
        gi_t, gb_t = gi_static.unbind(1), gb_static.unbind(1)
        core = getattr(self, "_core_c", None)
        if core is not None and force is None and self.base in ("exc", "lpc"):
            zero = torch.zeros_like(d[:, 0])
            ed_l = ed.unbind(1) if self.base == "exc" else [zero] * L
            a_l = a_s.unbind(1)
            sc_l = self.scale.unbind(1)
            Wib_b_T = Wib_b.T
            for t in range(L):
                li = lag_idx[:, t]
                h16, e_prev, ha, hb, xw, s = core(gi_t[t], gb_t[t], a_l[t], ed_l[t], sc_l[t], buf_s[bi, li],
                                                  buf_e[bi, li], h16, e_prev, ha, hb, xw, W_dyn_T,
                                                  bih_a, Whh_a, bhh_a, Wib_b_T, Whh_b, bhh_b)
                outs.append(xw)
                buf_s[:, LAG_MAX + t] = s.detach(); buf_e[:, LAG_MAX + t] = e_prev.detach()
            L = 0
        for t in range(L):
            p = -(h16 * a_s[:, t]).sum(-1)
            li = lag_idx[:, t]
            dyn = ulaw(torch.stack([h16[:, 0], p, e_prev, buf_s[bi, li], buf_e[bi, li]], -1))
            ha = cell(gi_t[t] + dyn @ W_dyn_T + bih_a, ha, Whh_a, bhh_a)
            hb = cell(ha @ Wib_b.T + gb_t[t], hb, Whh_b, bhh_b)
            e_hat = self._residual(hb)[0] * self.scale[:, t]
            if self.base == "dsp":         # waveform sample = DSP + correction
                xw_new = (dw[:, t] + e_hat).clamp(-1, 1)
                s = xw_new - PRE * xw
            else:
                if self.base == "exc":     # own-past prediction + DSP excitation + residual
                    e_hat = ed[:, t] + e_hat
                xw_new = (p + e_hat + PRE * xw).clamp(-1, 1)
                s = xw_new - PRE * xw
            if force is not None:
                self.last_y.append(xw_new)          # one-step waveform prediction
                s = force[:, t]
                xw_new = s + PRE * xw
            e = s - p
            xw = xw_new
            outs.append(xw)
            h16 = torch.cat([s[:, None], h16[:, :-1]], 1)
            e_prev = e
            buf_s[:, LAG_MAX + t] = s.detach(); buf_e[:, LAG_MAX + t] = e.detach()
        hist = torch.cat([h16, buf_s[:, -LAG_MAX:].flip(1)[:, ORDER:]], 1)
        ehist = torch.cat([e_prev[:, None], buf_e[:, -LAG_MAX:].flip(1)[:, 1:]], 1)
        st.update(ha=ha[None], hb=hb[None], hist=hist, ehist=ehist, x=xw)
        return torch.stack(outs, 1)

    def generate(self, feats, st=None):
        """Free-running waveform for whole segments: feats (B, T, F) -> (B, (T-1)N)."""
        c, a, d, uw, lag = self.frames(feats)
        st = st or self.init_state(len(feats), feats.device)
        return self.run(c, a, d, uw, lag, st)

    @torch.no_grad()
    def decode(self, feats):
        return self.generate(feats)


def load_expanding(net, sd, new_scale=0.1):
    """Load a smaller SampleNet's weights into a wider one: matching tensors are copied; a
    tensor that grew keeps the old values in its leading slice (per gate block for GRU
    tensors) and its init x new_scale elsewhere; keys missing in sd keep their init.
    Returns the keys that were new or grown."""
    own, changed = net.state_dict(), []
    for k, cur in own.items():
        if k not in sd:
            changed.append(k)
            continue
        old = sd[k].to(cur.device, cur.dtype)
        if old.shape == cur.shape:
            cur.copy_(old)
            continue
        changed.append(k)
        t = cur * new_scale
        if k.startswith("gru") and "_l0" in k:        # (3h, ...) -> gate blocks (3, h, ...)
            t3, o3 = t.unflatten(0, (3, -1)), old.unflatten(0, (3, -1))
            t3[(slice(None),) + tuple(slice(0, s) for s in o3.shape[1:])] = o3
            t = t3.flatten(0, 1)
        else:
            t[tuple(slice(0, s) for s in old.shape)] = old
        cur.copy_(t)
    return changed
