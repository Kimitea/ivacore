# bandiva (provisional name, not released)

Blind source separation with **M microphones** (M >= 2) for M sources or fewer, batch and block-online.
Core in Rust, with a NumPy reference implementation that gives the same results; the only
Python dependency is NumPy.

```python
import bandiva
y = bandiva.separate(x, fs)          # x: (samples, M) -> y: (samples, M)
y = bandiva.separate(x, fs, n_src=2) # more microphones than sources -> y: (samples, 2)

s = bandiva.OnlineSeparator(fs=16000, channels=2)
out = [s.process(chunk) for chunk in chunks] + [s.flush()]
```

Command line (needs `bandiva[io]`): `bandiva mix.wav out [--online] [--sources N]`

Both versions have the same methods and options. `backend="rust"` (default when built) or
`backend="numpy"`; `bandiva.set_backend(...)` or the environment variable `BANDIVA_BACKEND`
sets the default. `normalize=False` (`--no-normalize`) turns off the per-iteration rescaling.

Building from source needs a Rust toolchain (https://rustup.rs). The Rust core can also be used
on its own (`rust/bandiva-core`). A C ABI and WASM are designed for but not implemented.

## Methods
Proposed here: the **band-wise refinement** stage, in two combinations.

| name | what it is |
|---|---|
| `ss-band-tvg` (default, proposed) | subband splitting, then band-wise time-varying variance refinement |
| `ss-band-tvg-fast` | the same with 6 instead of 20 subband sweeps; about 3-4 times faster |
| `tvg-band` (proposed, variant) | TVG-ISS, then the same refinement |
| `ss-tvg` | subband splitting with TVG-ISS (existing) |
| `tvg-iss`, `laplace-iss` | ISS (existing) |
| `auxiva` | plain AuxIVA (iterative projection, Laplace; existing) |

How the band stage works, with figures and related work: [docs/method.md](docs/method.md)
([日本語](docs/method.ja.md)).

## More microphones than sources
Give the number of sources (`n_src`, `--sources`). Each frequency bin is projected onto its n_src principal
components, expressed in the coordinates of the first n_src microphones, and then separated with the chosen
method; outputs are scaled to microphone 0 as usual. `W` is `(freqs, n_src, M)`. With noise at SNR 20 dB and
3 or 4 sources at 4 to 8 microphones, this with `ss-band-tvg` was above OverIVA on 12 development scenes
([docs/verification.md](docs/verification.md)). The number of sources is not estimated.

## Results
On 1440 mixtures (2-4 speakers, measured and simulated rooms, as many microphones as speakers), `ss-band-tvg`
had the highest mean SI-SDR improvement in every speaker/noise condition against SS-TVG, TVG-ISS, AuxIVA and
ILRMA: 13.5-16.6 dB without added noise, but only 2.4-3.7 dB with 3-4 speakers and noise, where all methods
struggle. `tvg-band` was also above the existing methods without noise (level with SS-TVG for 4 speakers), but
with noise it was not above `ss-tvg`. Full tables, conditions and limits: [docs/evaluation.md](docs/evaluation.md).

## STFT domain
`estimate(X, method)` takes `(freqs, M, frames)` and returns `W` `(freqs, M, M)`;
`project_back(W, X)` gives the source images at microphone 0. It fits all outputs jointly by
least squares, which equals the inverse of `W` where that exists and stays bounded where `W` is
singular. `project_back(W, X, per_output=True)` fits each output on its own, as
`pyroomacoustics.bss.projection_back` does; on our 108 MIRD and simulated scenes this lost
0.4-3.3 dB on average (up to 15 dB on one scene).

## Limitations
- No more sources than microphones. The number of sources is not estimated. No noise suppression, no
  moving sources.
- With noise (SNR 20 dB) and 3 or 4 sources, `ss-band-tvg-fast` was worse than `tvg-iss`;
  use the default there.
- Online mode loses more with 3-4 sources; its real-room check is small (12 scenes, 12 s clips).
- Evaluated at 16 kHz. At 10 dB SNR the band refinement gave almost no gain.
- Online mode is **not low latency**: 512 ms window and nothing before the first estimate
  (4 s). Estimation runs inside `process()`; keep it off the audio thread.
- Output order of the sources is arbitrary.
- The `ss-*` methods can fail when the frequency bands of a source get louder and quieter
  independently of each other: on such synthetic signals the **subband-splitting (SS) stage**
  swapped the source order between bands. The band refinement was not the cause (started from
  `tvg-iss` it improved the result). Real speech has not shown this in our 96 test scenes.

## Related work
Details: [docs/method.md](docs/method.md). Subband splitting: Matsumoto & Yatabe, arXiv:2409.09294. Band-wise variance models and
subband IVA have prior work (e.g. Ikeshita et al., EUSIPCO 2017); no novelty is claimed.

## Development
    pip install -e ".[test]" && pytest
License: Apache-2.0.
