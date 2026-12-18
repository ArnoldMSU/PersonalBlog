"""CPU checks: perfect reconstruction, causality, streaming == whole-segment. python test_denoiser.py"""
import torch

import dsp
import model

torch.manual_seed(0)


def test_reconstruction():
    x = torch.randn(2, dsp.SR)
    y = dsp.istft(dsp.stft(x), x.shape[-1])
    err = (y - x)[:, :-dsp.HOP].abs().max().item()
    assert err < 1e-5, err


def test_causal_and_streaming():
    net = model.Denoiser("S").eval()
    for p in net.parameters():                      # make every path non-trivial
        p.data.normal_(0, 0.05)
    x = torch.randn(1, dsp.SR // 2) * 0.1
    X = dsp.stft(x)
    with torch.no_grad():
        Y, _, _ = net(X)
        # streaming, one frame at a time
        st, ys = None, []
        for t in range(X.shape[1]):
            y, st, _ = net(X[:, t:t + 1], st)
            ys.append(y)
        Ys = torch.cat(ys, 1)
        assert (Ys - Y).abs().max() < 1e-4, (Ys - Y).abs().max()
        # causality: changing the future does not change the past
        X2 = X.clone()
        X2[:, 30:] = torch.randn_like(X2[:, 30:])
        Y2, _, _ = net(X2)
        assert (Y2[:, :30] - Y[:, :30]).abs().max() == 0


def test_identity_start():
    """A fresh net is close to pass-through on the gain path (bias 3 -> g = 0.95)."""
    net = model.Denoiser("S")
    x = torch.randn(1, dsp.SR) * 0.1
    with torch.no_grad():
        _, _, g = net(dsp.stft(x))
    assert g.mean() > 0.6


def test_rates():
    """8/16/24 kHz: same net, bins above Nyquist stay zero, output length = input length."""
    net = model.Denoiser("S").eval()
    for r in dsp.RATES:
        x = torch.randn(2, r) * 0.1
        with torch.no_grad():
            y = net.denoise(x, r)
            Y, _, _ = net(dsp.stft_at(x, r), rate=r)
        assert y.shape == x.shape
        assert r == 24000 or Y[..., dsp.n_bins(r):].abs().max() == 0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
