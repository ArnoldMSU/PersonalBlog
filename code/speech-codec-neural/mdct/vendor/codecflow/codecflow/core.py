"""Core of codecflow: a codec is a chain of stages that share named streams.

Encoding runs the stages left to right. Every stage reads streams from a shared context
and writes new ones; stages that put something on the wire declare it as a `Param` with a
quantizer, and those params form the bitstream. Decoding starts from the dequantized
params alone and runs the stages' `synthesize` right to left.

    codec = (Frames(180) >> LPC(10, quant=LAR(...)) >> Pitch(quant=...)
             >> Gain(...) >> Excitation())
    out = codec(x, rate=8000)
    print(out.kbps, out.table())

Each stage declares named inputs and outputs and the bit size of every stream it sends;
the decoder is built from the encoder.

Everything is PyTorch: streams are float64 tensors on `device()`, the GPU when there is
one, else the CPU. A codec takes a tensor, a NumPy array or a list, and returns a tensor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

import os as _os

# float64 by default (exact reference); CODECFLOW_FP32=1 for fast GPU encoding in training
DTYPE = torch.float32 if _os.environ.get("CODECFLOW_FP32") else torch.float64


def device() -> torch.device:
    """The GPU when one is available, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tensor(x, dtype=DTYPE) -> torch.Tensor:
    """Any array-like as a tensor of `dtype` on `device()`."""
    return torch.as_tensor(x, dtype=dtype, device=device())


class Quantizer:
    """Maps real values to integer indices and back. `bits` is per value."""

    bits: int = 0

    def encode(self, v: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decode(self, idx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


@dataclass
class Param:
    """A stream that goes on the wire: one value (or vector) per frame, with its
    quantizer.
    """

    name: str
    quant: Quantizer | None  # None = sent as is (used for "ideal" baselines)
    bits_per_frame: int = 0


class Context(dict):
    """Named streams shared by stages (signal, frames, coefficients, ...). Also carries
    settings.
    """

    def __init__(self, rate: int, **kw):
        super().__init__(**kw)
        self.rate = rate


class Stage:
    """One step of a codec.

    analyze(ctx):    encoder side, reads streams, writes streams (some of them Params).
    synthesize(ctx): decoder side, rebuilds streams from what later stages produced.
    params():        which streams this stage sends, with their quantizers.
    """

    name: str = ""

    def params(self) -> list[Param]:
        return []

    def analyze(self, ctx: Context) -> None:
        pass

    def synthesize(self, ctx: Context) -> None:
        pass

    def __rshift__(self, other: Stage) -> Codec:
        return Codec([self]) >> other

    def __call__(self, x, rate: int) -> Result:  # a single stage is a codec too
        return Codec([self])(x, rate)

    def __repr__(self):
        args = ", ".join(
            f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_")
        )
        return f"{type(self).__name__}({args})"


@dataclass
class Result:
    audio: torch.Tensor
    rate: int
    bits: dict[str, int]  # bits per frame for every param
    frames: int
    seconds: float
    streams: Context = field(repr=False)  # encoder-side streams, handy for plots

    @property
    def bps(self) -> float:
        return sum(self.bits.values()) * self.frames / self.seconds

    @property
    def kbps(self) -> float:
        return self.bps / 1000

    def table(self) -> str:
        per_frame = sum(self.bits.values())
        rows = [f"{'stream':<12}{'bits/frame':>11}{'bps':>9}"]
        for k, b in self.bits.items():
            rows.append(f"{k:<12}{b:>11}{b * self.frames / self.seconds:>9.0f}")
        rows.append(f"{'total':<12}{per_frame:>11}{self.bps:>9.0f}")
        return "\n".join(rows)


class Codec:
    """Stages in a chain. Build: `>>` or Codec([...]); swap one: .replace()."""

    def __init__(self, stages: list[Stage], name: str = ""):
        self.stages = list(stages)
        self.name = name

    def __rshift__(self, other: Stage) -> Codec:
        return Codec(self.stages + [other], self.name)

    def named(self, name: str) -> Codec:
        return Codec(self.stages, name)

    def replace(self, kind: type, new: Stage) -> Codec:
        """Same codec with the first stage of type `kind` replaced, e.g. a different
        excitation.
        """
        stages = list(self.stages)
        i = next(i for i, s in enumerate(stages) if isinstance(s, kind))
        stages[i] = new
        return Codec(stages, self.name)

    def params(self) -> list[Param]:
        return [p for s in self.stages for p in s.params()]

    # -- the two halves ------------------------------------------------------------------
    def encode(self, x, rate: int) -> tuple[dict[str, torch.Tensor], Context]:
        ctx = Context(rate, signal=tensor(x))
        for stage in self.stages:
            stage.analyze(ctx)
        wire = {}
        for p in self.params():
            v = tensor(ctx[p.name])
            wire[p.name] = p.quant.encode(v) if p.quant else v
        return wire, ctx

    def decode(self, wire: dict[str, torch.Tensor], rate: int, n_samples: int):
        return self.decode_streams(wire, rate, n_samples)["signal"]

    def decode_streams(
        self, wire: dict[str, torch.Tensor], rate: int, n_samples: int
    ) -> Context:
        """Like decode, but returns every decoder-side stream (excitation, frames)."""
        ctx = Context(rate, n_samples=n_samples)
        for p in self.params():
            ctx[p.name] = p.quant.decode(wire[p.name]) if p.quant else wire[p.name]
        for stage in reversed(self.stages):
            stage.synthesize(ctx)
        return ctx

    def __call__(self, x, rate: int) -> Result:
        wire, streams = self.encode(x, rate)
        y = self.decode(wire, rate, len(x))
        frames = len(next(iter(wire.values()))) if wire else 0
        bits = {}
        for p in self.params():
            q = p.quant
            per = tensor(streams[p.name]).reshape(frames, -1).shape[1] if frames else 0
            stage = next(
                s
                for s in self.stages
                if p in s.params() or any(pp.name == p.name for pp in s.params())
            )
            if hasattr(stage, "wire_bits"):
                bits[p.name] = stage.wire_bits(p.name, streams)
            else:
                bits[p.name] = p.bits_per_frame or (
                    q.total_bits(per)
                    if q and hasattr(q, "total_bits")
                    else (q.bits * per if q else 32 * per)
                )
        return Result(y, rate, bits, frames, len(x) / rate, streams)

    def __repr__(self):
        title = f"Codec {self.name!r}" if self.name else "Codec"
        lines = [title] + [f"  {i}. {s!r}" for i, s in enumerate(self.stages, 1)]
        return "\n".join(lines)
