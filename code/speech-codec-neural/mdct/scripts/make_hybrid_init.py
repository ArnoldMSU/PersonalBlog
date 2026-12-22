"""Build a hybrid-decoder start checkpoint from a trained conv decoder and a trained GRU
decoder. The GRU stage's last layer is zeroed, so the hybrid starts exactly as the conv one.

    python scripts/make_hybrid_init.py CONV.pt LPCRNN.pt OUT.pt
"""

import sys

import torch

sys.path.insert(0, ".")
from nn.hybrid import HybridDecoder  # noqa: E402


def main(conv_path, rnn_path, out):
    cc = torch.load(conv_path, map_location="cpu", weights_only=False)
    rc = torch.load(rnn_path, map_location="cpu", weights_only=False)
    ch, inner, nb = (int(v) for v in cc.get("bd_size", "160,320,6").split(","))
    h1, h2 = (int(v) for v in rc.get("lpcrnn", "1024,32").split(","))
    net = HybridDecoder(cc["cfg"]["hop"], ch, inner, nb, h1, h2, mastering=cc["mastering"],
                        postnet=cc.get("postnet", False), noise=cc.get("noise_in", False),
                        noise_synth=cc.get("noise_synth", False))
    rnn_sd = {k: v for k, v in rc["net"].items() if not k.startswith(("master.", "post."))}
    net.rnn.load_state_dict(rnn_sd, strict=False)
    net.load_parts(conv_sd=cc["net"])
    torch.save(dict(net=net.state_dict(), disc=cc.get("disc", {}), step=0, arch="hybrid",
                    bd_size=cc.get("bd_size"), lpcrnn=rc.get("lpcrnn"),
                    noise_in=cc.get("noise_in", False), noise_synth=cc.get("noise_synth", False),
                    pulses=cc.get("pulses"), cfg=cc["cfg"], mastering=cc["mastering"],
                    postnet=cc.get("postnet", False)), out)
    print(f"saved {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
