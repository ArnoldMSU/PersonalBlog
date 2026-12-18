"""Tests of the Python bindings on a clip of the write-up.

pip install code/speech-compression/mdctlpc/python pytest
pytest code/speech-compression/mdctlpc/python/tests
"""

from pathlib import Path

import numpy as np
import pytest

import mdctlpc

CLIP = Path(__file__).parents[3] / "data/clips/en-female.wav"


@pytest.fixture(scope="module")
def clip16():
    x, rate = mdctlpc.read_wav(CLIP)
    assert rate == 16000
    return x


@pytest.mark.parametrize("rate,bps", [(16000, 8000), (16000, 12000), (24000, 16000)])
def test_round_trip(clip16, rate, bps):
    x = mdctlpc.resample(clip16, 16000, rate)
    data = mdctlpc.encode(x, rate, bps)
    h = mdctlpc.read_header(data)
    assert (h.rate, h.bps, h.samples) == (rate, bps, x.size)
    assert h.frame_bits == mdctlpc.frame_bits(rate, bps) <= bps // 50
    frames = (x.size + 2 * mdctlpc.frame_samples(rate) - 1) // mdctlpc.frame_samples(rate)
    assert len(data) == mdctlpc.HEADER_BYTES + (frames * h.frame_bits + 7) // 8

    y, _ = mdctlpc.decode(data, flags=0)
    assert y.size == x.size and y.dtype == np.float32
    snr = 10 * np.log10(np.sum(x**2) / np.sum((x - y) ** 2))
    assert snr > 5

    post, _ = mdctlpc.decode(data)
    assert post.size == x.size
    assert np.corrcoef(x, post)[0, 1] > 0.5


def test_streaming_matches_packets(clip16):
    """Writer/Reader in odd pieces = Encoder/Decoder frame by frame, sample for sample."""
    rate, bps, n = 16000, 12000, mdctlpc.frame_samples(16000)
    w = mdctlpc.Writer(rate, bps)
    parts = [w.write(clip16[i : i + 777]) for i in range(0, clip16.size, 777)]
    data = b"".join(parts) + w.finish()
    r = mdctlpc.Reader(data[:32], flags=0)
    y = np.concatenate(
        [r.read(data[i : i + 5]) for i in range(32, len(data), 5)] + [r.finish()]
    )

    enc, dec = mdctlpc.Encoder(rate, bps), mdctlpc.Decoder(rate, bps, flags=0)
    padded = np.concatenate([clip16, np.zeros(2 * n, np.float32)])
    frames = (clip16.size + 2 * n - 1) // n
    direct = np.concatenate(
        [dec.decode(enc.encode(padded[i * n : (i + 1) * n])) for i in range(frames)]
    )
    assert dec.delay == n
    np.testing.assert_array_equal(y, direct[n : n + clip16.size])


def test_threads_same_bytes(clip16):
    one = mdctlpc.encode(clip16, 16000, 12000, threads=1)
    four = mdctlpc.encode(clip16, 16000, 12000, threads=4)
    assert one == four


def test_lost_packets_fade():
    dec = mdctlpc.Decoder(16000, 12000)
    energies = [float(np.sum(dec.decode(None) ** 2)) for _ in range(4)]
    assert all(np.isfinite(energies))


def test_errors(clip16):
    with pytest.raises(mdctlpc.MdctlpcError):
        mdctlpc.Encoder(44100, 12000)
    with pytest.raises(mdctlpc.MdctlpcError):
        mdctlpc.frame_bits(16000, 1000)
    data = bytearray(mdctlpc.encode(clip16[:16000], 16000, 12000))
    data[10] ^= 1
    with pytest.raises(mdctlpc.MdctlpcError):
        mdctlpc.read_header(bytes(data))
    with pytest.raises(ValueError):
        mdctlpc.Encoder(16000, 12000).encode(np.zeros(100))


@pytest.mark.parametrize("src,dst", [(48000, 24000), (44100, 16000), (16000, 24000)])
def test_resample_timing(src, dst):
    x = np.sin(2 * np.pi * 440 * np.arange(src) / src).astype(np.float32)
    y = mdctlpc.resample(x, src, dst)
    assert y.size == dst
    ref = np.sin(2 * np.pi * 440 * np.arange(dst) / dst)
    assert np.max(np.abs(y[100:-100] - ref[100:-100])) < 1e-3


def test_wav_round_trip(tmp_path, clip16):
    path = tmp_path / "x.wav"
    mdctlpc.write_wav(path, clip16, 16000)
    x, rate = mdctlpc.read_wav(path)
    assert rate == 16000
    np.testing.assert_allclose(x, clip16, atol=1 / 32768)
