# Speech compression, part 2 — code

Code for the post [Speech compression, part 2](https://solodskikh.dev/writing/neural-speech-codecs/).

| File | What it does |
|---|---|
| `run_codecs.py` | Runs 24 kHz clips through the released EnCodec, Mimi and Qwen3-TTS 12 Hz models, through their real indices, and prints the bitrate |
| `score.py` | Mean PESQ, STOI, level and delay of decoded clips against the originals |

```bash
pip install -r requirements.txt
python run_codecs.py encodec mimi --clips clips --out out
python score.py --clips clips --out out
```

The Qwen tokenizer needs `pip install qwen-tts`, best in its own environment.

The six test sentences are from LibriTTS-R test-clean: 1221_135766_000026_000005, 7729_102255_000010_000016,
1188_133604_000040_000003, 1089_134691_000042_000001, 2300_131720_000016_000005, 4970_29093_000020_000002.

The comparison on 24 sentences uses these six and
3570_5694_000014_000019, 4446_2273_000006_000002, 8555_292519_000022_000000,
1320_122612_000039_000004, 7176_88083_000023_000004, 260_123288_000003_000001,
2830_3980_000018_000001, 237_134500_000035_000003, 7127_75946_000058_000001,
1995_1826_000045_000001, 8463_294828_000024_000002, 121_121726_000025_000001,
4992_41806_000017_000001, 6829_68769_000071_000001, 1580_141083_000123_000001,
5105_28241_000019_000004, 7021_79730_000059_000001, 5142_36600_000012_000003.
Opus there is `ffmpeg -i clip.wav -ar 16000 -c:a libopus -application voip -b:a 6k` (8k, 12k), with the
bitrate counted from the packets.
