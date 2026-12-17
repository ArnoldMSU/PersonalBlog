"""Every tunable coder on one grid of bitrates, so the write-up compares them at equal
kbps, and the wavelet coder with three ways to split its bits between the bands.

    python make_ladder.py        # after fetch_clips.py; a few minutes

8 kHz grid: 32, 24, 16, 12 kbps. 16 kHz grid: 64, 48, 32, 24 kbps. Rates are the
steady-state rates (bits per frame times frames per second); the last, padded frame of
a clip is not counted. Writes src/content/writing/speech-compression/data/ladder.json.
"""

import json

import numpy as np
from make_assets import DATA, SR, load, numpy, quality, transform
from make_coders import NAMES, dct_lpc_codec
from make_coders import wavelet_codec as wavelet
from make_wideband import WB, dct_lpc_wb, mdct_wb, quality_wb

from codecflow import ADPCM, Frames

NB_GRID = [32, 24, 16, 12]
WB_GRID = [64, 48, 32, 24]

# hand-picked bits per band (low band first) that land on the grid:
# kbps = b1 + b2 + 2 b3 + 4 b4 + 1 (scales)
FIXED = {32: (6, 5, 4, 3), 24: (5, 4, 3, 2), 16: (4, 3, 2, 1), 12: (3, 2, 1, 1)}


def steady_kbps(out, rate, hop):
    return sum(out.bits.values()) * rate / hop / 1000


def mean_q(codec, rate=SR, hop=160):
    rows, kb = [], 0.0
    for n in NAMES:
        x = load(n, rate)
        out = codec(x, rate)
        y = numpy(out.audio)[: len(x)]
        rows.append(quality(x, y) if rate == SR else quality_wb(x, y))
        kb = steady_kbps(out, rate, hop)
    q = {
        k: round(float(np.mean([r[k] for r in rows])), 2 if k == "pesq" else 3)
        for k in rows[0]
    }
    return {"kbps": round(kb, 1), **q}


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------
def wavelet_split_table():
    rows = []
    for kb in NB_GRID:
        row = {"kbps": kb, "bits": list(FIXED[kb])}
        row["fixed"] = mean_q(wavelet(FIXED[kb]))
        row["delta"] = mean_q(wavelet(FIXED[kb], low="delta"))
        row["adaptive"] = mean_q(wavelet(kbps=kb))
        rows.append(row)
        print("wavelet", row, flush=True)
    uniform = []
    for b in (4, 3, 2):
        u = mean_q(wavelet((b,) * 4))
        a = mean_q(wavelet(kbps=u["kbps"]))
        uniform.append({"bits": b, "uniform": u, "adaptive": a})
        print("uniform", uniform[-1], flush=True)
    return {"rows": rows, "uniform": uniform}


def nb_grid():
    rows = [
        {
            "codec": "ADPCM (IMA)",
            "cells": {32: mean_q(Frames(180) >> ADPCM(4), hop=180)},
        },
        {
            "codec": "Wavelet, adaptive bits",
            "cells": {kb: mean_q(wavelet(kbps=kb)) for kb in NB_GRID},
        },
        {
            "codec": "MDCT transform coder",
            "cells": {kb: mean_q(transform(kb)) for kb in NB_GRID},
        },
        {
            "codec": "MDCT-domain LPC",
            "cells": {kb: mean_q(dct_lpc_codec(kb)) for kb in NB_GRID},
        },
        {
            "codec": "Block-DCT LPC",
            "cells": {kb: mean_q(dct_lpc_codec(kb, "dct")) for kb in NB_GRID},
        },
    ]
    for r in rows:
        print("nb", r, flush=True)
    return {"points": NB_GRID, "rows": rows}


def wb_grid():
    def wb(codec, hop=320):
        return mean_q(codec, rate=WB, hop=hop)

    rows = [
        {"codec": "ADPCM (IMA)", "cells": {64: wb(Frames(320) >> ADPCM(4))}},
        {
            "codec": "Wavelet, adaptive bits",
            "cells": {kb: wb(wavelet(kbps=kb, levels=4, frame=320)) for kb in WB_GRID},
        },
        {
            "codec": "MDCT transform coder",
            "cells": {kb: wb(mdct_wb(kb)) for kb in WB_GRID},
        },
        {
            "codec": "MDCT-domain LPC",
            "cells": {kb: wb(dct_lpc_wb(kb)) for kb in WB_GRID},
        },
        {
            "codec": "Block-DCT LPC",
            "cells": {kb: wb(dct_lpc_wb(kb, "dct")) for kb in WB_GRID},
        },
    ]
    for r in rows:
        print("wb", r, flush=True)
    return {"points": WB_GRID, "rows": rows}


def main():
    data = {
        "wavelet": wavelet_split_table(),
        "nb": nb_grid(),
        "wb": wb_grid(),
    }
    (DATA / "ladder.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
