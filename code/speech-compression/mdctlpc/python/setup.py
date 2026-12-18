"""Builds the C library into the package (mdctlpc/_lib.*), loaded with ctypes.

The sources are the library's (../src) and the codec's (../../call/codec), so build
from a checkout of the repository:

    pip install code/speech-compression/mdctlpc/python
"""

import shutil
import sys
from pathlib import Path

from setuptools import Extension, setup

HERE = Path(__file__).parent
LIB = HERE.parent
CODEC = LIB.parent / "call/codec"
CODEC_FILES = ["bits", "fft", "lpc", "envelope", "pulses", "post", "resample", "tables"]

# Copied next to this file first: setuptools wants sources inside the project.
COPIES = [LIB / "src/mdctlpc.c", LIB / "src/family.c", LIB / "include/mdctlpc.h"]
COPIES += [CODEC / f"{name}.c" for name in CODEC_FILES]
COPIES += sorted(CODEC.glob("*.h"))
missing = [str(p) for p in COPIES if not p.exists()]
if missing:
    sys.exit(f"mdctlpc: build from a checkout of the repository; missing {missing}")
CSRC = HERE / "_csrc"
CSRC.mkdir(exist_ok=True)
for path in COPIES:
    shutil.copy2(path, CSRC / path.name)
sources = [f"_csrc/{p.name}" for p in COPIES if p.suffix == ".c"] + ["mdctlpc/_stub.c"]

windows = sys.platform == "win32"
setup(
    ext_modules=[
        Extension(
            "mdctlpc._lib",
            sources=sources,
            include_dirs=["_csrc"],
            define_macros=[("MDCTLPC_NO_THREADS", "1")] if windows else [],
            extra_compile_args=[] if windows else ["-O2", "-pthread"],
            extra_link_args=[] if windows else ["-pthread"],
            libraries=[] if windows else ["m"],
        )
    ],
)
