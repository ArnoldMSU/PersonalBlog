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
