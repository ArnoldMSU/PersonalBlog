# mdctlpc for Python

Python bindings for [mdctlpc](../README.md), the MDCT-LPC speech codec of the write-up
[Speech compression, part 1](https://solodskikh.dev/writing/speech-compression/). The
C library is compiled into the package when you install it, and NumPy arrays go in and
come out. Files written from Python are byte for byte those of the command-line tool and
of the [browser demo](https://solodskikh.dev/codec/).

```bash
pip install "git+https://github.com/ArnoldMSU/PersonalBlog#subdirectory=code/speech-compression/mdctlpc/python"
# or, from a checkout:
pip install code/speech-compression/mdctlpc/python
```

It needs a C compiler and NumPy, and it builds from the repository because the codec
sources live next to it (`../src`, `../../call/codec`).

## Use

```python
import mdctlpc

x, rate = mdctlpc.read_wav("talk.wav")          # mono float32
x = mdctlpc.resample(x, rate, 24000)            # the codec runs at 16 or 24 kHz

data = mdctlpc.encode(x, rate=24000, bps=16000)  # -> .mlpc bytes
y, header = mdctlpc.decode(data)                 # post-filter and mastering on
print(header.kbps, header.seconds, len(data))    # 15.75 kbps, ..., ~2 kB per second
mdctlpc.write_wav("talk.decoded.wav", y, header.rate)
```

`decode(data, flags=0)` turns post-processing off, and `flags=mdctlpc.POST_FILTER` keeps
the post-filter without mastering. The decoded signal has the input's length and lines
up with it sample for sample.

| | |
|---|---|
| `encode(x, rate, bps, threads=1, source_rate=0)`, `decode(data, flags=POST)` | whole signals and files |
| `Writer(rate, bps, threads)`, `.write(x)`, `.finish()`, `.header()` | streaming encoder to `.mlpc` bytes, any block sizes |
| `Reader(header_bytes, flags)`, `.read(data)`, `.finish()` | streaming decoder, any pieces |
| `Encoder(rate, bps)`, `.encode(frame)` | one 20 ms frame -> one packet |
| `Decoder(rate, bps, flags)`, `.decode(packet or None)`, `.delay` | one packet (None if lost) -> one frame |
| `read_header(data)`, `frame_bits(rate, bps)`, `frame_samples(rate)` | the file header and the frame sizes |
| `resample(x, from_rate, to_rate)` | the library's windowed-sinc resampler, same timing |
| `read_wav(path)`, `write_wav(path, x, rate)` | integer PCM WAV through the standard library |

`threads > 1` codes blocks of frames in parallel and gives the same bytes as one thread.
Bad rates or bitrates and damaged files raise `mdctlpc.MdctlpcError`.

## Examples

| File | What it does |
|---|---|
| [`examples/compress_wav.py`](examples/compress_wav.py) | a WAV file to `.mlpc` and back, with the sizes |
| [`examples/batch_folder.py`](examples/batch_folder.py) | every WAV in a folder, on all cores |
| [`examples/stream_decode.py`](examples/stream_decode.py) | a large `.mlpc` to WAV in constant memory |
| [`examples/lossy_call.py`](examples/lossy_call.py) | a call simulated packet by packet, with 5 % of the packets lost |

```bash
python examples/compress_wav.py ../../data/clips/en-male.wav
# 6.0 s at 24000 Hz, 15.75 kbps: 11806 bytes, 24x smaller than 16-bit PCM
```

## Tests

```bash
pip install pytest && pytest tests
```
