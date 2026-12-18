"""The public interface: encode at any bitrate in [2, 8] kbps, decode offline or streaming.

    from codec import NeuralSpeechCodec
    c = NeuralSpeechCodec.load("runs/gru/last.pt", device="cuda")
    bits = c.encode(x16k, kbps=4)              # pulses + envelope + gain per 20 ms frame
    y = c.decode(bits)                         # whole utterance, 16 kHz
    dec = c.streaming(cuda_graph=True)         # 20 ms in, 20 ms out, 40 ms total latency
    for frame in c.frames(bits):
        out = dec.push(frame)                  # 320 samples (the previous frame, overlap-added)
"""
import torch

import features
from nn.model import ExcitationNet


class NeuralSpeechCodec:
    RATES = features.KBPS     # 3, 4, 5, 6, 7, 8 kbps

    def __init__(self, net: ExcitationNet, device="cpu"):
        self.net, self.device = net.to(device).eval(), device

    @classmethod
    def load(cls, ckpt, device="cpu"):
        ck = torch.load(ckpt, map_location="cpu")
        cfg = ck["cfg"]
        net = ExcitationNet(ck["arch"], ck["mastering"], cfg["hop"], ck.get("postnet", False),
                            ck.get("feedback", False), ck.get("head", "linear"))
        net.load_state_dict(ck["net"])
        return cls(net, device)

    # ------------------------------------------------------------------ bitstream
    def encode(self, x, kbps: float):
        """x: 16 kHz mono float. Returns the decoder-side features (what the bits decode to)."""
        assert kbps in self.RATES
        f, _ = features.encode(features.coder(kbps), x, decode=False)
        return {"feats": torch.from_numpy(f), "kbps": kbps, "n": len(x)}

    def frames(self, bits):
        return bits["feats"].to(self.device)[:, None, None]   # (T, 1, 1, F)

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def decode(self, bits):
        y = self.net(bits["feats"][None].to(self.device))[1][0]
        return y[: bits["n"]].cpu()

    def streaming(self, cuda_graph=False):
        return StreamingDecoder(self.net, self.device, cuda_graph)


class StreamingDecoder:
    """One 20 ms frame of features in, 20 ms of audio out. All state has fixed shape and is
    updated in place, so one step can be captured as a CUDA Graph and replayed per frame."""

    def __init__(self, net, device, cuda_graph=False):
        self.net, n = net, net.n
        self.state = net.init_state(1, device)
        self.feat = torch.zeros(1, 1, 3 * n + 2, device=device)
        self.tail = torch.zeros(1, n, device=device)          # second half of the last frame
        self.fir_mem = torch.zeros(1, 64 - 1, device=device)   # mastering FIR history
        self.post_mem = net.post.init_cache(1, device) if net.post is not None else None
        self.graph = None
        if cuda_graph and device == "cuda":
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._step()                               # warm-up (also fills lazy kernels)
            torch.cuda.current_stream().wait_stream(s)
            self.state = net.init_state(1, device)             # fresh state, same storage below
            self.tail.zero_(); self.fir_mem.zero_()
            for m in self.post_mem or []:
                m.zero_()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self._step()

    @torch.no_grad()
    def _step(self):
        X = self.net.step(self.feat, self.state)                       # (1, 1, n)
        fr = (X[:, 0] @ self.net.C) * self.net.win                     # (1, 2n)
        n = self.net.n
        y = self.tail + fr[:, :n]
        self.tail.copy_(fr[:, n:])
        if self.net.post is not None:
            y = self.net.post.stream(y, self.post_mem)
        if self.net.master is not None:
            k = self.net.master.fir
            buf = torch.cat([self.fir_mem, y], 1)
            y = torch.nn.functional.conv1d(buf[:, None], k.flip(0)[None, None])[:, 0]
            self.fir_mem.copy_(buf[:, -(len(k) - 1):])
        return y

    def push(self, frame_feat):
        self.feat.copy_(frame_feat)
        if self.graph is not None:
            self.graph.replay()
            return self.out.clone()
        return self._step()
