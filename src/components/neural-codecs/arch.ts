/**
 * The codecs of the post as lists of stages, drawn by Arch.astro. Sources: the released code and
 * configs of EnCodec, Mimi, Qwen3-TTS 12 Hz, Phonon and NeuCodec, the C sources of Opus for FARGAN and
 * NoLACE, the papers for LPCNet and the 25 Hz tokenizer.
 */
export interface Stage {
  t: string;
  s?: string;
  /** steps per second after the stage; several values draw one thin bar per layer */
  r: number | number[];
  /** learned from data, fixed formula (default), fixed formula with learned coefficients, the sound itself */
  k?: 'learned' | 'fixed' | 'steered' | 'wave' | 'hidden';
  /** marks the place where randomness enters */
  noise?: string;
  /** feeds its own past output back */
  loop?: boolean;
  /** not fed by the stage above (a parallel branch) */
  cut?: boolean;
}
export interface Link { from: number; to: number; track: 0 | 1 | 2; dotted?: boolean }
export interface Codec { name: string; size?: string; enc: Stage[]; bits: [string, string]; dec: Stage[]; encLinks?: Link[]; decLinks?: Link[] }

const wave = (khz: number): Stage => ({ t: 'Speech', s: `${khz} kHz`, r: khz * 1000, k: 'wave' });
const mimiEnc = (q: string): Stage[] => [
  wave(24),
  { t: 'Convolution blocks', s: 'stride 4, 5, 6, 8\nwidth 64 to 1024', r: [6000, 1200, 200, 25], k: 'learned' },
  { t: 'Attention, 8 layers', s: 'width 512, over the last 10 s', r: 25, k: 'learned' },
  { t: 'Convolution', s: 'stride 2', r: 12.5, k: 'learned' },
  { t: 'Split residual quantizer', s: q, r: 12.5, k: 'learned' },
];

export const codecs: Record<string, Codec> = {
  lpcnet: {
    name: 'LPCNet',
    enc: [
      wave(16),
      { t: 'Cepstrum and pitch', s: '18 band energies, period and correlation, every 10 ms', r: 100 },
      { t: 'Vector quantizer', s: 'four frames in one packet', r: 25 },
    ],
    bits: ['1.6 kbps', '64 bits per 40 ms'],
    dec: [
      { t: 'Frame network', s: '2 convolutions and 2 dense layers, width 128', r: 100, k: 'learned' },
      { t: 'Sample network', s: 'sparse GRU 384 and GRU 16\nreads its last sample, last excitation and the prediction', r: 16000, k: 'learned', loop: true },
      { t: 'Excitation sample', s: 'one of 256 levels', r: 16000, noise: 'random draw' },
      { t: 'LPC filter, order 16', s: 'from the decoded envelope', r: 16000 },
      wave(16),
    ],
  },
  fargan: {
    name: 'FARGAN',
    size: '0.82 M parameters',
    enc: [
      wave(16),
      { t: 'Cepstrum and pitch', s: '18 band energies, period and voicing, every 10 ms', r: 100 },
    ],
    bits: ['20 features', 'per 10 ms, no quantizer of its own'],
    dec: [
      { t: 'Conditioning network', s: 'dense, convolution, dense', r: 100, k: 'learned' },
      { t: 'Convolution, width 192', s: 'reads the output one pitch period back', r: 400, k: 'learned' },
      { t: '3 GRUs: 160, 128, 128', s: 'each reads the same past output again, through a gate', r: 400, k: 'learned', loop: true },
      { t: 'Dense layers', s: '40 samples at once, times a gain', r: 16000, k: 'learned' },
      wave(16),
    ],
    decLinks: [{ from: 4, to: 1, track: 0 }],
  },
  nolace: {
    name: 'NoLACE',
    size: '0.84 M parameters',
    enc: [
      wave(16),
      { t: 'Opus encoder', s: 'LPC and pulses per 20 ms\npitch and gains per 5 ms', r: 200 },
    ],
    bits: ['Opus bitstream', 'unchanged, from 6 kbps'],
    dec: [
      { t: 'Opus decoder', s: 'gives the signal and its parameters', r: 16000 },
      { t: 'Feature encoder', s: 'convolutions and a GRU 160\nreads spectrum, pitch and bitrate', r: 200, k: 'learned' },
      { t: '2 pitch filters', s: '16 coefficients each, new every 5 ms', r: 16000, k: 'steered' },
      { t: '4 spectral filters', s: '16 coefficients, two channels inside', r: 16000, k: 'steered' },
      { t: 'Gains per sample', s: 'on one channel, between the spectral filters', r: 16000, k: 'steered' },
      wave(16),
    ],
    decLinks: [{ from: 0, to: 2, track: 1 }],
  },
  encodec: {
    name: 'EnCodec',
    size: '23 M parameters',
    enc: [
      wave(24),
      { t: 'Convolution blocks', s: 'stride 2, 4, 5, 8\nwidth 32 to 512', r: [12000, 3000, 600, 75], k: 'learned' },
      { t: 'LSTM, 2 layers', s: 'width 512', r: 75, k: 'learned' },
      { t: 'Residual quantizer', s: '2 to 32 codebooks of 1024 vectors', r: 75, k: 'learned' },
    ],
    bits: ['1.5 to 24 kbps', '75 frames/s × 20 to 320 bits'],
    dec: [
      { t: 'Sum of codebook vectors', s: '128 numbers per frame', r: 75, k: 'learned' },
      { t: 'LSTM, 2 layers', s: 'width 512', r: 75, k: 'learned' },
      { t: 'Convolution blocks', s: 'stride 8, 5, 4, 2\nwidth 512 to 32', r: [600, 3000, 12000, 24000], k: 'learned' },
      wave(24),
    ],
  },
  mimi: {
    name: 'Mimi',
    size: '96 M parameters',
    enc: mimiEnc('1 semantic and 7 acoustic codebooks of 2048 vectors'),
    bits: ['1.1 kbps', '12.5 frames/s × 8 × 11 bits'],
    dec: [
      { t: 'Sum of codebook vectors', s: '256 numbers each, projected to 512', r: 12.5, k: 'learned' },
      { t: 'Convolution', s: 'stride 2', r: 25, k: 'learned' },
      { t: 'Attention, 8 layers', s: 'width 512, over the last 10 s', r: 25, k: 'learned' },
      { t: 'Convolution blocks', s: 'stride 8, 6, 5, 4\nwidth 1024 to 64', r: [200, 1200, 6000, 24000], k: 'learned' },
      wave(24),
    ],
  },
  qwen12: {
    name: 'Qwen 12 Hz',
    size: '171 M parameters',
    enc: mimiEnc('1 semantic and 15 acoustic codebooks of 2048 vectors'),
    bits: ['2.2 kbps', '12.5 frames/s × 16 × 11 bits'],
    dec: [
      { t: 'Sum of codebook vectors', s: '256 numbers each, projected to 512', r: 12.5, k: 'learned' },
      { t: 'Attention, 8 layers', s: 'over the last 72 frames', r: 12.5, k: 'learned' },
      { t: 'Upsampling blocks', s: 'stride 2, 2\nwidth 1024', r: [25, 50], k: 'learned' },
      { t: 'Convolution blocks', s: 'stride 8, 5, 4, 3\nwidth 1536 to 96', r: [400, 2000, 8000, 24000], k: 'learned' },
      wave(24),
    ],
  },
  qwen25: {
    name: 'Qwen 25 Hz',
    enc: [
      wave(24),
      { t: 'Mel-spectrogram', r: 100 },
      { t: 'Attention layers', s: 'from Qwen2-Audio, trained on speech recognition', r: 50, k: 'learned' },
      { t: 'Vector quantizer', s: 'one codebook of 32768 vectors', r: 25, k: 'learned' },
    ],
    bits: ['0.38 kbps', '25 frames/s × 15 bits'],
    dec: [
      { t: 'Diffusion transformer', s: 'bits and a reference voice to a mel-spectrogram, block by block', r: 100, k: 'learned', noise: 'starts from noise' },
      { t: 'BigVGAN vocoder', s: 'convolution blocks', r: [500, 1500, 3000, 6000, 12000, 24000], k: 'learned' },
      wave(24),
    ],
  },
  neucodec: {
    name: 'NeuCodec',
    size: 'encoder 635 M parameters',
    enc: [
      wave(16),
      { t: 'Convolution blocks', s: 'the sound\nstride 2, 2, 4, 4, 5', r: [8000, 4000, 1000, 250, 50], k: 'learned' },
      { t: 'Wav2Vec2-BERT, layer 16', s: 'the content\npretrained and frozen', r: 50, k: 'learned', cut: true },
      { t: 'Scalar quantizer', s: 'both joined, then 8 coordinates rounded to 4 levels', r: 50, k: 'learned' },
    ],
    bits: ['0.8 kbps', '50 frames/s × 16 bits'],
    dec: [
      { t: 'Attention, 12 layers', s: 'width 1024, convolutions before and after', r: 50, k: 'learned' },
      { t: 'Magnitude and phase', s: 'one dense layer, 4 frames overlap', r: 50, k: 'learned' },
      { t: 'Inverse STFT', r: 24000 },
      wave(24),
    ],
    encLinks: [{ from: 0, to: 2, track: 0 }, { from: 1, to: 3, track: 2 }],
  },
  phonon: {
    name: 'Phonon',
    size: 'decoder 10.3 M parameters',
    enc: [
      wave(24),
      { t: 'Encoder', s: 'used in training only, not released', r: [4000, 200, 12.5], k: 'hidden' },
      { t: 'Text-to-speech model', s: 'takes its place in use', r: 12.5, k: 'learned', cut: true, noise: 'starts from noise' },
    ],
    bits: ['no bitrate', '12.5 frames/s × 32 real numbers'],
    dec: [
      { t: 'Convolution', s: 'stride 16', r: 200, k: 'learned' },
      { t: 'Attention, 2 layers', s: 'width 512, over the last 250 steps', r: 200, k: 'learned' },
      { t: 'Convolution blocks', s: 'stride 6, 5, 4\nwidth 512 to 64', r: [1200, 6000, 24000], k: 'learned' },
      wave(24),
    ],
    encLinks: [{ from: 1, to: 3, track: 0, dotted: true }],
  },
  ours: {
    name: 'Our codec',
    size: '9.9 M parameters',
    enc: [
      wave(16),
      { t: 'Envelope and gain', s: 'LPC, line spectral frequencies, fixed codebooks', r: 50 },
      { t: 'Pitch train and pulses', s: 'searched on the MDCT spectrum', r: 50 },
    ],
    bits: ['2 to 7.8 kbps', '50 frames/s × 40 to 156 bits'],
    dec: [
      { t: 'Part 1 decoder', s: 'pulses, excitation and a first version of the speech', r: 16000 },
      { t: '2 convolution blocks', s: '1 ms steps, width 128', r: 1000, k: 'learned', noise: 'noise input' },
      { t: 'Attention, 1 layer', s: '5 ms steps, width 256\nover the last 400 ms', r: 200, k: 'learned' },
      { t: 'Attention, 2 layers', s: '20 ms steps, width 512\nover the last 5 s', r: 50, k: 'learned' },
      { t: 'Attention, 1 layer', s: '5 ms steps, width 256', r: 200, k: 'learned' },
      { t: '2 convolution blocks', s: '1 ms steps, width 128', r: 1000, k: 'learned' },
      { t: 'Add to the excitation', s: '16 corrected samples per 1 ms', r: 16000 },
      { t: 'Synthesis filter', s: '16 coefficients, from the envelope', r: 16000 },
      wave(16),
    ],
    decLinks: [{ from: 0, to: 6, track: 0 }, { from: 1, to: 5, track: 1, dotted: true }, { from: 2, to: 4, track: 2, dotted: true }],
  },
};
