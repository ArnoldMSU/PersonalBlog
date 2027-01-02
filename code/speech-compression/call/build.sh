#!/usr/bin/env bash
# Builds the codecs: a native command-line tool for the parity checks, and the
# WebAssembly module the call page loads (web/codecs.wasm, served at /call/codecs.wasm).
#
#     ./build.sh            # needs a C compiler; the .wasm also needs Emscripten (emcc)
#
# libopus (the reference codec) and speexdsp (echo canceller, noise suppression) are fetched
# at fixed releases.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build

OURS="codec/bits.c codec/fft.c codec/lpc.c codec/envelope.c codec/mulaw.c codec/wax.c codec/pulses.c codec/neural.c codec/network.c codec/bins.c codec/post.c
      codec/resample.c codec/codec.c codec/tables.c"

SPEEX=build/speexdsp
if [ ! -d "$SPEEX" ]; then
    git clone -q --depth 1 --branch SpeexDSP-1.2.1 https://github.com/xiph/speexdsp.git "$SPEEX"
fi
sed -e 's/@INCLUDE_STDINT@/#include <stdint.h>/' -e 's/@SIZE16@/int16_t/' -e 's/@USIZE16@/uint16_t/' \
    -e 's/@SIZE32@/int32_t/' -e 's/@USIZE32@/uint32_t/' \
    "$SPEEX/include/speex/speexdsp_config_types.h.in" >"$SPEEX/include/speex/speexdsp_config_types.h"
CLEAN="codec/aec.c $(printf "$SPEEX/libspeexdsp/%s.c " mdf preprocess filterbank fftwrap smallft)"
CLEAN_FLAGS="-DFLOATING_POINT -DUSE_SMALLFT -DEXPORT= -I$SPEEX/include"

# native tools (no Opus): build/codec_cli, build/aec_cli
cc -O3 -Wall -Icodec tools/codec_cli.c $OURS -lm -o build/codec_cli
cc -O2 -Icodec $CLEAN_FLAGS tools/aec_cli.c $CLEAN -lm -o build/aec_cli
echo "built build/codec_cli build/aec_cli"

command -v emcc >/dev/null || { echo "no emcc: skipping the WebAssembly build"; exit 0; }

OPUS=build/opus
if [ ! -f "$OPUS/build-wasm/libopus.a" ]; then
    git clone -q --depth 1 --branch v1.5.2 https://github.com/xiph/opus.git "$OPUS"
    (cd "$OPUS" && mkdir -p build-wasm && cd build-wasm &&
        emcmake cmake .. -DCMAKE_BUILD_TYPE=Release -DOPUS_BUILD_PROGRAMS=OFF \
            -DOPUS_BUILD_TESTING=OFF -DOPUS_DISABLE_INTRINSICS=ON \
            -DOPUS_STACK_PROTECTOR=OFF -DOPUS_FORTIFY_SOURCE=OFF >/dev/null &&
        emmake make -j8 opus >/dev/null)
fi

OUT=web/codecs.wasm
emcc -O3 -DWITH_OPUS -DNO_NEURAL -Icodec -I"$OPUS/include" $CLEAN_FLAGS codec/api.c codec/opus.c ${OURS/codec\/neural.c codec\/network.c/} $CLEAN \
    "$OPUS/build-wasm/libopus.a" \
    --no-entry -sSTANDALONE_WASM -sFILESYSTEM=0 -sALLOW_MEMORY_GROWTH=1 \
    -sINITIAL_MEMORY=33554432 -sSTACK_SIZE=1048576 -o "$OUT"
echo "built $OUT ($(wc -c <"$OUT") bytes)"

# the neural codec: modules of its own, fetched only when it is picked; the relaxed SIMD one
# multiplies faster, where the browser has it
for KIND in "neural -msimd128" "neural-relaxed -msimd128 -mrelaxed-simd" ${EXTRA_NEURAL:+"$EXTRA_NEURAL"}; do
    set -- $KIND
    OUT=web/$1.wasm
    shift
    emcc -O3 -ffp-contract=off "$@" -DNEURAL_ONLY -Icodec codec/neural_api.c codec/neural.c codec/network.c codec/pulses.c \
        codec/envelope.c codec/lpc.c codec/fft.c codec/bits.c codec/codec.c codec/tables.c \
        --no-entry -sSTANDALONE_WASM -sFILESYSTEM=0 -sALLOW_MEMORY_GROWTH=1 \
        -sINITIAL_MEMORY=33554432 -sSTACK_SIZE=1048576 -o "$OUT"
    echo "built $OUT ($(wc -c <"$OUT") bytes)"
done
