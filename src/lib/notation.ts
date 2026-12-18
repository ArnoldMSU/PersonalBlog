/**
 * Notation cards for the speech-compression series. One entry per symbol or operation;
 * posts reference them with <T id="f0" /> and the reader taps the symbol to see the card.
 * `tex` is how the symbol is written, `name` a short title, `text` one or two plain sentences.
 */
export interface Note { tex: string; name: string; text: string; unit?: string }

export const notation: Record<string, Note> = {
  fs: { tex: 'f_s', name: 'Sample rate', unit: 'Hz', text: 'How many samples per second. Telephone speech uses 8000, wideband 16000. Nothing above f_s/2 can be represented.' },
  xn: { tex: 'x_n', name: 'Signal sample', text: 'The n-th number in the recording: air pressure at the microphone at time n/f_s.' },
  f0: { tex: 'F_0', name: 'Fundamental frequency (pitch)', unit: 'Hz', text: 'How many times per second the vocal folds open and close. Roughly 85–180 Hz for men, 165–255 Hz for women.' },
  T0: { tex: 'T_0', name: 'Pitch period', unit: 'samples', text: 'Distance between two glottal pulses, T₀ = f_s / F₀.' },
  harm: { tex: 'kF_0', name: 'Harmonics', text: 'A periodic source has energy only at whole multiples of F₀. They are the evenly spaced lines in a vowel\'s spectrum.' },
  formant: { tex: 'F_1, F_2, F_3', name: 'Formants', unit: 'Hz', text: 'Resonances of the vocal tract: the peaks of the spectral envelope. Their positions tell an /a/ from an /i/.' },
  bw: { tex: 'B_i', name: 'Formant bandwidth', unit: 'Hz', text: 'Width of a resonance peak. From an LPC pole at radius ρ: B = −(f_s/π)·ln ρ.' },
  voiced: { tex: '\\text{voiced}', name: 'Voiced sound', text: 'Vocal folds vibrate: the source is a pulse train. Vowels, /m/, /n/, /z/.' },
  unvoiced: { tex: '\\text{unvoiced}', name: 'Unvoiced sound', text: 'Folds are open, air rushes through a narrow gap: the source is noise. /s/, /f/, /sh/.' },
  window: { tex: 'w_n', name: 'Window', text: 'A smooth bump (here Hann) that fades a frame in and out before a transform, so its edges do not create fake high frequencies.' },
  dft: { tex: 'X_k', name: 'Discrete Fourier transform', text: 'X_k = Σ w_n x_n e^{−2πikn/N}: how much of frequency k·f_s/N the frame contains, with phase.' },
  dct: { tex: 'C_k', name: 'Discrete cosine transform', text: 'Like the DFT but with real cosines only. Packs a frame\'s energy into few coefficients: the workhorse of transform coding.' },
  ak: { tex: 'a_k', name: 'Prediction coefficients', text: 'Weights of linear prediction: the next sample is guessed as Σ a_k x_{n−k}. They describe the vocal tract.' },
  p: { tex: 'p', name: 'Prediction order', text: 'How many past samples the predictor uses. Rule of thumb: f_s/1000 + 2, so 10 at 8 kHz.' },
  Az: { tex: 'A(z)', name: 'Inverse filter', text: 'A(z) = 1 − Σ a_k z^{−k}. Applied to speech it removes the vocal tract and leaves the excitation; 1/A(z) puts it back.' },
  en: { tex: 'e_n', name: 'Excitation / residual', text: 'What linear prediction cannot guess: the source. Pulses for voiced speech, noise for unvoiced.' },
  G: { tex: 'G', name: 'Gain', text: 'Loudness of the excitation in a frame (its RMS).' },
  ki: { tex: 'k_i', name: 'Reflection coefficients', text: 'An equivalent form of a_k from the Levinson–Durbin recursion. |k_i| < 1 guarantees a stable filter, so they survive quantization.' },
  lar: { tex: 'g_i', name: 'Log-area ratio', text: 'g = ln((1+k)/(1−k)). Spreads k near ±1, where the ear is most sensitive, before uniform quantization.' },
  rtau: { tex: 'r_\\tau', name: 'Autocorrelation', text: 'r_τ = Σ x_n x_{n+τ}: how similar the frame is to itself shifted by τ samples. Peaks at the pitch period.' },
  zinv: { tex: 'z^{-1}', name: 'One-sample delay', text: 'In z-transform notation multiplying by z^{−1} means “the previous sample”.' },
  frame: { tex: 'N', name: 'Frame', text: 'A short block of samples (20–40 ms) treated as stationary. Codecs send parameters once per frame.' },
  kbps: { tex: '\\text{kbps}', name: 'Bitrate', text: 'Thousands of bits per second. CD audio: 1411. Phone line: 64. An LPC vocoder: 2.4.' },
  snr: { tex: '\\text{SNR}', name: 'Signal-to-noise ratio', unit: 'dB', text: '10·log₁₀(Σx² / Σ(x−x̂)²). Compares waveforms sample by sample, so it punishes any phase change, even inaudible ones.' },
  segsnr: { tex: '\\text{segSNR}', name: 'Segmental SNR', unit: 'dB', text: 'SNR per 32 ms frame, clipped to [−10, 35] dB and averaged. Loud and quiet parts count equally.' },
  lsd: { tex: '\\text{LSD}', name: 'Log-spectral distance', unit: 'dB', text: 'RMS difference between log spectra of original and decoded frames. Ignores phase, so it is fair to vocoders. Lower is better.' },
  mulaw: { tex: '\\mu\\text{-law}', name: 'μ-law companding', text: 'Compress amplitudes with ln(1+μ|x|) before quantizing, so quiet sounds get finer steps. The 64 kbps phone standard G.711.' },
  mdct: { tex: 'X[k]', name: 'MDCT', text: 'Modified DCT: frames overlap by half and the overlaps cancel each other on the way back, so frame edges leave no clicks. Used by AAC, Opus and our transform coder.' },
  adpcm: { tex: 'd[n]', name: 'ADPCM', text: 'Adaptive differential PCM: send the difference between a sample and its prediction, with a step size that grows in loud parts and shrinks in quiet ones.' },
  stoi: { tex: '\\text{STOI}', name: 'Short-time objective intelligibility', text: 'From 0 to 1: how well the words survive, from correlations of short spectral envelopes. Above 0.95 is easy to follow.' },
  pesq: { tex: '\\text{PESQ}', name: 'Perceptual quality (ITU-T P.862)', text: 'A model of a listening test, from 1 (bad) to about 4.5 (no audible change). Telephone G.711 scores about 4.1.' },
  ltp: { tex: '\\beta\\, e_{n-T}', name: 'Pitch predictor', text: 'Voiced excitation repeats every pitch period T, so most of it can be copied from one period back, scaled by β. Only the remainder is quantized.' },
  delta: { tex: '\\Delta', name: 'Quantization step', text: 'Distance between two neighbouring levels. The error of a uniform quantizer is at most Δ/2.' },
};
