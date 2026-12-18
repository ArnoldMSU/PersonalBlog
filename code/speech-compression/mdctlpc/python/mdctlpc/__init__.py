"""Python bindings for mdctlpc, the MDCT-LPC speech codec of the write-up.

The C library (../include/mdctlpc.h) is compiled into this package when it is
installed and called through ctypes; NumPy arrays go in and out.

    import mdctlpc

    data = mdctlpc.encode(x, rate=24000, bps=16000)   # float32 at 24 kHz -> .mlpc bytes
    y, header = mdctlpc.decode(data)                   # -> float32 at 24 kHz, Header

    x, rate = mdctlpc.read_wav("talk.wav")
    x = mdctlpc.resample(x, rate, 24000)

For long recordings use Writer and Reader (any block sizes, constant memory); for one
20 ms packet at a time (a call) use Encoder and Decoder.
"""

import ctypes
import math
import importlib.machinery
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "POST_FILTER",
    "MASTER",
    "POST",
    "HEADER_BYTES",
    "Header",
    "Encoder",
    "Decoder",
    "Writer",
    "Reader",
    "MdctlpcError",
    "frame_samples",
    "frame_bits",
    "read_header",
    "encode",
    "decode",
    "resample",
    "read_wav",
    "write_wav",
]

POST_FILTER = 1  # AMR-style formant and pitch post-filter
MASTER = 2  # speech mastering: spectral smoothing, gentle low-pass, limiter
POST = POST_FILTER | MASTER  # what the call demo plays (the default)
HEADER_BYTES = 32
MAX_PACKET_BYTES = 80


class MdctlpcError(ValueError):
    """A bad rate or bitrate, or a damaged or unknown .mlpc file."""


# --------------------------------------------------------------------------------------
# The shared library
# --------------------------------------------------------------------------------------
def _load() -> ctypes.CDLL:
    here = Path(__file__).parent
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = here / f"_lib{suffix}"
        if path.exists():
            return ctypes.CDLL(str(path))
    raise ImportError(f"mdctlpc: no compiled library in {here}; install with pip")


_c = _load()
_P = ctypes.c_void_p
_F = ctypes.POINTER(ctypes.c_float)
_B = ctypes.POINTER(ctypes.c_uint8)
_I = ctypes.c_int
_S = ctypes.c_size_t
_IP = ctypes.POINTER(ctypes.c_int)


class _CHeader(ctypes.Structure):
    _fields_ = [
        ("format_version", _I),
        ("codec", _I),
        ("frame_bits", _I),
        ("rate", _I),
        ("bps", _I),
        ("source_rate", _I),
        ("samples", ctypes.c_uint64),
    ]


for name, res, args in [
    ("mdctlpc_error_text", ctypes.c_char_p, [_I]),
    ("mdctlpc_frame_samples", _I, [_I]),
    ("mdctlpc_frame_bits", _I, [_I, _I]),
    ("mdctlpc_encoder_create", _P, [_I, _I, _IP]),
    ("mdctlpc_encoder_destroy", None, [_P]),
    ("mdctlpc_encode", _I, [_P, _F, _B]),
    ("mdctlpc_decoder_create", _P, [_I, _I, _I, _IP]),
    ("mdctlpc_decoder_destroy", None, [_P]),
    ("mdctlpc_decode", None, [_P, _B, _I, _F]),
    ("mdctlpc_decoder_delay", _I, [_P]),
    ("mdctlpc_header_parse", _I, [_B, ctypes.POINTER(_CHeader)]),
    ("mdctlpc_writer_create", _P, [_I, _I, _IP]),
    ("mdctlpc_writer_destroy", None, [_P]),
    ("mdctlpc_writer_set_threads", _I, [_P, _I]),
    ("mdctlpc_writer_set_source_rate", None, [_P, _I]),
    ("mdctlpc_writer_bound", _S, [_P, _S]),
    ("mdctlpc_writer_write", _S, [_P, _F, _S, _B]),
    ("mdctlpc_writer_finish", _S, [_P, _B]),
    ("mdctlpc_writer_header", None, [_P, _B]),
    ("mdctlpc_reader_create", _P, [_B, _I, _IP]),
    ("mdctlpc_reader_destroy", None, [_P]),
    ("mdctlpc_reader_bound", _S, [_P, _S]),
    ("mdctlpc_reader_read", _S, [_P, _B, _S, _F]),
    ("mdctlpc_reader_finish", _S, [_P, _F]),
    ("resampler_create", _P, [_I, _I]),
    ("resampler_destroy", None, [_P]),
    ("resampler_run", _I, [_P, _F, _I, _F]),
]:
    fn = getattr(_c, name)
    fn.restype, fn.argtypes = res, args


def _check(error: int) -> int:
    if error < 0:
        raise MdctlpcError(_c.mdctlpc_error_text(error).decode())
    return error


def _floats(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32).reshape(-1)


def _fp(a: np.ndarray):
    return a.ctypes.data_as(_F)


def _bp(a):
    return a.ctypes.data_as(_B)


def _bytes_array(data) -> np.ndarray:
    return np.frombuffer(bytes(data), dtype=np.uint8)


# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Header:
    """The 32-byte header of an .mlpc file."""

    format_version: int
    codec: int
    frame_bits: int
    rate: int
    bps: int
    source_rate: int
    samples: int

    @property
    def kbps(self) -> float:
        """The real bitrate: frame_bits bits every 20 ms."""
        return self.frame_bits * 50 / 1000

    @property
    def seconds(self) -> float:
        return self.samples / self.rate


def frame_samples(rate: int) -> int:
    """Samples per 20 ms frame: 320 at 16 kHz, 480 at 24 kHz."""
    n = _c.mdctlpc_frame_samples(rate)
    if not n:
        _check(-1)
    return n


def frame_bits(rate: int, bps: int) -> int:
    """Bits per frame at this rate and bitrate (the real rate is frame_bits * 50)."""
    return _check(_c.mdctlpc_frame_bits(rate, bps))


def read_header(data: bytes) -> Header:
    """Parses and checks (CRC-32, version, rate) the first 32 bytes of an .mlpc file."""
    if len(data) < HEADER_BYTES:
        raise MdctlpcError("too short for an .mlpc file")
    raw = _bytes_array(data[:HEADER_BYTES])
    h = _CHeader()
    _check(_c.mdctlpc_header_parse(_bp(raw), ctypes.byref(h)))
    return Header(*(getattr(h, f) for f, _ in _CHeader._fields_))


# --------------------------------------------------------------------------------------
# Packets
# --------------------------------------------------------------------------------------
class Encoder:
    """One 20 ms frame of float32 samples -> one packet (bytes)."""

    def __init__(self, rate: int = 16000, bps: int = 12000):
        err = _I(0)
        self.__h = _c.mdctlpc_encoder_create(rate, bps, ctypes.byref(err))
        _check(err.value)
        self.frame_samples = frame_samples(rate)
        self.__out = np.zeros(MAX_PACKET_BYTES, np.uint8)

    def encode(self, frame) -> bytes:
        x = _floats(frame)
        if x.size != self.frame_samples:
            raise ValueError(f"a frame has {self.frame_samples} samples, got {x.size}")
        n = _c.mdctlpc_encode(self.__h, _fp(x), _bp(self.__out))
        return self.__out[:n].tobytes()

    def __del__(self):
        if getattr(self, "_Encoder__h", None):
            _c.mdctlpc_encoder_destroy(self.__h)


class Decoder:
    """One packet (or None when it was lost) -> one 20 ms frame of float32 samples.

    The output lags the encoder's input by `delay` samples.
    """

    def __init__(self, rate: int = 16000, bps: int = 12000, flags: int = POST):
        err = _I(0)
        self.__h = _c.mdctlpc_decoder_create(rate, bps, flags, ctypes.byref(err))
        _check(err.value)
        self.frame_samples = frame_samples(rate)
        self.delay = _c.mdctlpc_decoder_delay(self.__h)

    def decode(self, packet: bytes | None) -> np.ndarray:
        out = np.zeros(self.frame_samples, np.float32)
        data = _bytes_array(packet or b"\0")
        _c.mdctlpc_decode(self.__h, _bp(data), len(packet or b""), _fp(out))
        return out

    def __del__(self):
        if getattr(self, "_Decoder__h", None):
            _c.mdctlpc_decoder_destroy(self.__h)


# --------------------------------------------------------------------------------------
# .mlpc files, streaming
# --------------------------------------------------------------------------------------
class Writer:
    """Samples in, .mlpc bytes out, in any block sizes.

    The first write() returns the header (length 0) and the first frames. After
    finish(), header() gives the header with the final length, to put over the first
    32 bytes when the output can seek. threads > 1 codes blocks of frames in parallel;
    the bytes are the same as with one thread.
    """

    def __init__(
        self, rate: int = 16000, bps: int = 12000, threads: int = 1, source_rate: int = 0
    ):
        err = _I(0)
        self.__h = _c.mdctlpc_writer_create(rate, bps, ctypes.byref(err))
        _check(err.value)
        self.threads = _c.mdctlpc_writer_set_threads(self.__h, threads)
        if source_rate:
            _c.mdctlpc_writer_set_source_rate(self.__h, source_rate)

    def write(self, pcm) -> bytes:
        x = _floats(pcm)
        out = np.empty(_c.mdctlpc_writer_bound(self.__h, x.size), np.uint8)
        n = _c.mdctlpc_writer_write(self.__h, _fp(x), x.size, _bp(out))
        return out[:n].tobytes()

    def finish(self) -> bytes:
        out = np.empty(_c.mdctlpc_writer_bound(self.__h, 0), np.uint8)
        return out[: _c.mdctlpc_writer_finish(self.__h, _bp(out))].tobytes()

    def header(self) -> bytes:
        out = np.empty(HEADER_BYTES, np.uint8)
        _c.mdctlpc_writer_header(self.__h, _bp(out))
        return out.tobytes()

    def __del__(self):
        if getattr(self, "_Writer__h", None):
            _c.mdctlpc_writer_destroy(self.__h)


class Reader:
    """.mlpc bytes in (after the 32-byte header), samples out, in any pieces.

    The output lines up with the writer's input and has its length.
    """

    def __init__(self, header: bytes, flags: int = POST):
        self.header = read_header(header)
        raw = _bytes_array(header[:HEADER_BYTES])
        err = _I(0)
        self.__h = _c.mdctlpc_reader_create(_bp(raw), flags, ctypes.byref(err))
        _check(err.value)

    def read(self, data: bytes) -> np.ndarray:
        raw = _bytes_array(data)
        out = np.empty(_c.mdctlpc_reader_bound(self.__h, raw.size), np.float32)
        n = _c.mdctlpc_reader_read(self.__h, _bp(raw), raw.size, _fp(out))
        return out[:n].copy()

    def finish(self) -> np.ndarray:
        out = np.empty(_c.mdctlpc_reader_bound(self.__h, 0), np.float32)
        return out[: _c.mdctlpc_reader_finish(self.__h, _fp(out))].copy()

    def __del__(self):
        if getattr(self, "_Reader__h", None):
            _c.mdctlpc_reader_destroy(self.__h)


# --------------------------------------------------------------------------------------
# Whole signals
# --------------------------------------------------------------------------------------
def encode(
    pcm, rate: int = 16000, bps: int = 12000, threads: int = 1, source_rate: int = 0
) -> bytes:
    """A whole signal (mono, float, at `rate`) -> a whole .mlpc file."""
    w = Writer(rate, bps, threads, source_rate)
    data = bytearray(w.write(pcm) + w.finish())
    data[:HEADER_BYTES] = w.header()
    return bytes(data)


def decode(data: bytes, flags: int = POST) -> tuple[np.ndarray, Header]:
    """A whole .mlpc file -> (float32 samples at its rate, its header)."""
    r = Reader(data[:HEADER_BYTES], flags)
    y = np.concatenate([r.read(data[HEADER_BYTES:]), r.finish()])
    return y, r.header


def resample(x, from_rate: int, to_rate: int) -> np.ndarray:
    """Kaiser-windowed sinc resampling (the library's own, 32 taps), same timing.

    The result has round(len(x) * to_rate / from_rate) samples, lined up with x.
    """
    x = _floats(x)
    if from_rate == to_rate:
        return x.copy()
    # The filter is 17 input samples late. Leading zeros make the delay a whole number
    # of output samples, which are then dropped: output i is at input time i / to_rate.
    step = from_rate // math.gcd(from_rate, to_rate)
    lead = -17 % step
    lag = (17 + lead) * to_rate // from_rate
    padded = np.concatenate([np.zeros(lead, np.float32), x, np.zeros(64, np.float32)])
    out = np.empty(int(padded.size * to_rate / from_rate) + 8, np.float32)
    r = _c.resampler_create(from_rate, to_rate)
    try:
        n = _c.resampler_run(r, _fp(padded), padded.size, _fp(out))
    finally:
        _c.resampler_destroy(r)
    return out[lag:n][: round(x.size * to_rate / from_rate)].copy()


# --------------------------------------------------------------------------------------
# WAV files (integer PCM, with the standard library's wave module)
# --------------------------------------------------------------------------------------
def read_wav(path) -> tuple[np.ndarray, int]:
    """8/16/24/32-bit integer PCM WAV -> (mono float32 in [-1, 1], sample rate)."""
    with wave.open(str(path), "rb") as f:
        width, channels, rate = f.getsampwidth(), f.getnchannels(), f.getframerate()
        raw = np.frombuffer(f.readframes(f.getnframes()), np.uint8)
    if width == 1:
        x = (raw.astype(np.float32) - 128) / 128
    else:
        # left-align each sample in 32 bits, so the sign comes for free
        b = raw.reshape(-1, width).astype(np.uint32)
        v = sum(b[:, i] << (8 * (4 - width + i)) for i in range(width))
        x = v.astype(np.uint32).view(np.int32) / 2.0**31
    return x.reshape(-1, channels).mean(axis=1).astype(np.float32), rate


def write_wav(path, pcm, rate: int) -> None:
    """Mono float samples -> 16-bit PCM WAV."""
    x = np.clip(np.round(_floats(pcm) * 32768), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(x.tobytes())
