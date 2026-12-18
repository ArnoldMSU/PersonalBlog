# Experiments

The scripts behind every number, table, figure and sound clip in
[Speech compression, part 1](https://solodskikh.dev/writing/speech-compression/). They
write JSON for the figures into `src/content/writing/speech-compression/data/` and audio
into `public/audio/speech-compression/`, so rerunning one regenerates exactly what the
post shows.

```bash
pip install -r ../requirements.txt   # once
python fetch_clips.py                # test sentences -> ../data/clips (LibriTTS-R, CC BY 4.0)
python fetch_train.py                # training speech -> ../data/train (only for make_lsf, make_blur, make_*_post)
python make_assets.py                # then any make_*.py
```

Most scripts take a few minutes on a laptop CPU and run faster on a GPU. Scripts import
helpers from each other (`make_assets.py` holds the shared loading and quality code), so
run them from this folder.

## Data

| Script | What it does |
|---|---|
| [`fetch_clips.py`](fetch_clips.py) | downloads the test sentences of the post |
| [`fetch_train.py`](fetch_train.py) | downloads LibriTTS-R train-clean-100 utterances for training codebooks and filters (no test speaker is in it) |
| [`dnsmos.py`](dnsmos.py) | DNSMOS P.835, a no-reference naturalness score (downloads the ONNX model on first use) |

## Section by section

| Script | What it produces |
|---|---|
| [`make_assets.py`](make_assets.py) | figures and sounds of the opening sections; also the shared loading and quality helpers |
| [`make_mulaw_view.py`](make_mulaw_view.py) | where 8 bits of uniform vs μ-law PCM put their noise |
| [`make_coders.py`](make_coders.py) | adaptive quantization on wavelet bands (WAX) and the LPC envelope in the MDCT domain |
| [`make_ladder.py`](make_ladder.py) | every tunable coder on one grid of bitrates, and three ways to split WAX's bits |
| [`make_visuals.py`](make_visuals.py) | data for the explanatory figures: wavelet split, quantizer close-up, transform frames, spectrograms |
| [`make_idea.py`](make_idea.py) | the idealized figure behind the DCT-domain envelope coder |
| [`make_dctmdct.py`](make_dctmdct.py) | the DCT vs MDCT figure |
| [`make_lsf.py`](make_lsf.py) | trains the split-VQ LSF codebooks (`../codebooks/lsf-*.pt`) and compares them with scalar LARs |
| [`make_blur.py`](make_blur.py) | envelope from a blurred transform vs the LPC envelope, at equal bits (`../codebooks/blur-*.pt`) |
| [`make_rd.py`](make_rd.py) | bit allocation as an optimization problem |
| [`make_wideband.py`](make_wideband.py) | 16 kHz versions of the coders |
| [`make_pulses.py`](make_pulses.py) | sparse pulses vs coding every bin, at equal bitrate |
| [`make_pulses_v2.py`](make_pulses_v2.py) | the three changes of pulse coder v2, each kept only if it raised PESQ on held-out speakers |
| [`make_grid.py`](make_grid.py) | pulses vs bins at 16, 12 and 8 kbps, 8 and 16 kHz, with and without the post chain |
| [`make_compand.py`](make_compand.py) | ear-shaped quantization: μ-law levels and masking-weighted bit allocation |
| [`make_lowrate.py`](make_lowrate.py) | the envelope chosen by analysis by synthesis, from 16 down to 6 kbps |
| [`make_post.py`](make_post.py) | AMR-style post-processing at no extra bits |
| [`make_fixed_post.py`](make_fixed_post.py) | one learned post-filter shared by every clip (`../filters/`) |
| [`make_learned_post.py`](make_learned_post.py) | the AMR-style post chain with a small learned correction (`../filters/`) |
| [`make_master.py`](make_master.py) | mastering after the post chain: EQ, compressor, limiter |
| [`make_pulse_pipeline.py`](make_pulse_pipeline.py) | the pulse coder stage by stage (Fig. 12), with audio after each stage |
| [`make_board.py`](make_board.py) | the listening boards: one clip through every codec, against Opus, G.722 and AMR (needs ffmpeg with libopus; AMR needs the reference encoders, see `make_learned_post.py`) |
| [`make_cover.py`](make_cover.py) | the post's cover image |
