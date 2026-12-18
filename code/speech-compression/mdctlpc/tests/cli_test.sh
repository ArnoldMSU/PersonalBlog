#!/bin/sh
# The command-line tool on a clip of the write-up: encode, info, decode, batch into a
# directory, threads, standard input and output, and a 48 kHz stereo input.
set -eu
cd "$(dirname "$0")/.."
BIN=build/mdctlpc
CLIP=../data/clips/en-female.wav
T=build/cli-test
mkdir -p "$T"

$BIN encode -q -r 16000 -b 12 "$CLIP" -o "$T/a.mlpc"
$BIN info "$T/a.mlpc" | grep -q "16000 Hz"
$BIN decode -q "$T/a.mlpc" -o "$T/a.wav"
$BIN decode -q --raw --float "$T/a.mlpc" -o "$T/a-raw.wav"

# threads and pipes give the same bytes (a pipe cannot seek: its header has no length)
$BIN encode -q -r 16000 -b 12 -j 4 "$CLIP" -o "$T/a4.mlpc"
cmp "$T/a.mlpc" "$T/a4.mlpc"
$BIN encode -q -r 16000 -b 12 - -o - <"$CLIP" >"$T/pipe.mlpc"
cmp -s "$T/a.mlpc" "$T/pipe.mlpc" && { echo "pipe header should differ (no length)"; exit 1; }
[ "$(tail -c +33 "$T/a.mlpc" | cksum)" = "$(tail -c +33 "$T/pipe.mlpc" | cksum)" ]
$BIN decode -q - -o - <"$T/a.mlpc" >"$T/pipe.wav"
[ "$(tail -c +45 "$T/a.wav" | cksum)" = "$(tail -c +45 "$T/pipe.wav" | cksum)" ]

# a 48 kHz stereo file: coded at 24 kHz, back at 48 kHz with --rate source
python3 - "$CLIP" "$T/stereo48.wav" <<'EOF'
import sys, wave, array
src = wave.open(sys.argv[1]); x = array.array('h', src.readframes(src.getnframes()))
y = array.array('h')
for i in range(3 * len(x)):  # 16 -> 48 kHz by holding samples: crude, enough for a test
    v = x[i // 3]; y.extend((v, v // 2))
out = wave.open(sys.argv[2], 'wb'); out.setnchannels(2); out.setsampwidth(2); out.setframerate(48000)
out.writeframes(y.tobytes())
EOF
$BIN encode -q -d "$T/batch" "$CLIP" "$T/stereo48.wav"
$BIN info "$T/batch/stereo48.mlpc" | grep -q "24000 Hz.*original at 48000 Hz"
$BIN decode -q --rate source -d "$T/batch" "$T/batch/en-female.mlpc" "$T/batch/stereo48.mlpc"
python3 - "$CLIP" "$T/a.wav" "$T/stereo48.wav" "$T/batch/stereo48.dec.wav" <<'EOF'
import sys, wave
def info(p):
    w = wave.open(p); return w.getframerate(), w.getnchannels(), w.getnframes()
src, dec, s48, d48 = map(info, sys.argv[1:])
assert dec == src, (dec, src)
assert d48[0] == 48000 and d48[1] == 1 and abs(d48[2] - s48[2]) <= 4, (d48, s48)
EOF

# errors
$BIN encode -q -r 44100 "$CLIP" -o "$T/bad.mlpc" 2>/dev/null && exit 1
$BIN decode -q "$CLIP" -o "$T/bad.wav" 2>/dev/null && exit 1
echo "cli: all checks passed"
