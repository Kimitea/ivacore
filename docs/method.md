# 🎛️ Band-wise refinement: the method and why it works

[日本語](ja/method.md)

## 💡 In one paragraph
IVA decides which output belongs to which speaker by letting **all frequency bins share one time-varying variance**.
That shared variance is also its weakness: it says that a speaker is loud or quiet in all frequencies at once,
which speech is not. The proposed stage starts from a solution in which the outputs are already assigned
consistently, then **splits the shared variance into bands, 16 → 64 → 256**, re-optimising the same demixing
matrices at each step. **SS-Band-TVG** (default) obtains the starting solution by subband splitting;
**TVG→Band** obtains it with plain IVA.

## 📐 Model
STFT bin `f`, frame `t`; demixing `y_ft = W_f x_ft`. The bins are partitioned into bands `b` of `|b|` bins.
Output `k` is modelled as zero-mean complex Gaussian with one variance per band and frame, `λ_kbt`.
With the maximum-likelihood value `λ_kbt = r_kbt / |b|`, `r_kbt = Σ_(f∈b) |y_kft|²`, the negative
log-likelihood to minimise is, up to a constant,

    J_B(W) = Σ_k Σ_b |b| · mean_t log r_kbt − 2 Σ_f log |det W_f|

One band gives IVA with a time-varying Gaussian model (TVG). One bin per band gives frequency-wise ICA with a
time-varying variance, which has the permutation problem. The number of bands moves between the two.

## 🔄 Update
Because `log` is concave, `log r ≤ r / r₀ + log r₀ − 1`, so `J_B` is bounded by a quadratic in the demixing
filters with weights `φ_kft = |b(f)| / r_kbt` (the previous estimate). Each bin then has the weighted covariance
`V_kf = mean_t φ_kft x_ft x_ftᴴ`, and one iterative-source-steering (ISS) sweep lowers the bound without matrix
inversion. The only difference from IVA-TVG is `φ`: it depends on the band.

A (band, frame) value below a floor (silence) is left out of the average. When that happens, the descent is no
longer guaranteed: on 60 scenes the value of `J_B` (logarithms clipped at the floor) rose in 46 of
1080 iterations.

## 🪜 The stages
![which bins share a variance at each step](images/method_grouping.png)

Blue marks the bins that share one variance and are being updated.

1. **First stage: assign outputs to speakers.**
   SS: overlapping subbands of width F/4 (shift F/16), processed from high to low frequency, 20 sweeps each, each
   starting from what the previous one left in the shared bins. TVG: all bins together, 160 sweeps.
2. **Band refinement:** 16, 64 and 256 bands, 3 sweeps each, always starting from the previous result.

What the variance looks like at each number of bands (same signal in every panel):

![variance model at 1, 16, 64, 256 bands](images/method_variance.png)

With one group, a frame gets a single weight from its total energy, which the low frequencies dominate. With
more bands the weight follows where the speaker's energy actually is, so frames that matter for one region are
no longer judged by another region.

## 🎚️ What happens to each frequency
One example: 3 speakers in a measured room (dEchorate, RT60 about 0.16 s), the median scene of its condition.
The top panels show, for each bin (vertical) and step (horizontal), how much better the output is than the
microphone signal. A bin not yet visited by SS still holds its initial (identity) filter.

![improvement per frequency along the optimisation](images/method_progress.png)

The same, averaged over 60 scenes (dEchorate, 3 speakers, no added noise):

| | first stage | 16 bands | 64 bands | 256 bands |
|---|---|---|---|---|
| SS → Band: improvement per bin (dB) | 15.6 | 16.0 | 16.1 | 16.2 |
| SS → Band: bins given to the wrong source (%) | 3.5 | 3.3 | 3.2 | 3.3 |
| TVG → Band: improvement per bin (dB) | 14.3 | 15.5 | 15.7 | 15.8 |
| TVG → Band: bins given to the wrong source (%) | 9.0 | 7.8 | 7.7 | 7.8 |
| TVG → Band: improvement, 0-1 kHz (dB) | 10.0 | 12.2 | 12.8 | 13.4 |
| TVG → Band: wrong bins, 4-8 kHz (%) | 6.3 | 7.8 | 7.9 | 9.7 |

*Wrong source*: the bin's best output order, judged against the references, differs from the order that is best
overall. These per-bin values are not comparable with the SI-SDR values in [evaluation.md](evaluation.md).

**Reading.** The assignment is largely decided by the first stage. The band stage improved the per-bin value in
all 60 scenes and mostly **sharpens separation within bins**, most at low frequencies. Overall it removes only a
small part of the wrong bins, and at high frequencies it can add some (TVG→Band, 4-8 kHz).

## ❓ Why the order matters
- Starting the band models from the identity matrix fails (on development scenes: at most 9 dB, about 0 dB with
  16 or more bands): narrow bands cannot line up the speakers across frequency by themselves.
- A global-variance solution removes most of that ambiguity, and each finer level only has to adjust it.
- Subband splitting gives a better start than plain IVA (fewer wrong bins above), which is why SS-Band-TVG is
  the main method.
- On development scenes, 4→16→64→256 and 16→64→256 were equivalent, 3 sweeps per level matched 12, and 1024
  bands was slightly worse than 256.
- Limit: if the frequency regions of a speaker get louder and quieter independently, the SS stage can swap
  speakers between regions (seen on synthetic signals, not on our real speech).

## 📚 Relation to earlier work
The parts are not new. We did not find the whole recipe, in a web search that was **not exhaustive**.

| work | what it does | difference | read |
|---|---|---|---|
| IVA (Kim et al. 2006; Hiroe 2006), AuxIVA (Ono 2011) | one variance over all bins | no bands | known |
| ISS (Scheibler & Ono, ICASSP 2020) | the update used here | a solver, not a source model | known |
| Lee & Jang, EURASIP JASP 2012 | IVA with 2-16 overlapping cliques (equal or inverse-mel widths), natural gradient | cliques fixed during optimisation; one weight per clique norm, no estimated variance; no coarse-to-fine | full text |
| Ikeshita et al. (Fujita), EUSIPCO 2017 | **disjoint bands, weights per band and frame**, activity states, EM with permutation alignment | fixed 1-4 bands from the identity; no coarse-to-fine | full text |
| Shin & Park, IEEE Access 2020 | **fixed cliques (7 half-overlapping subbands, 39 harmonic sets) with time-varying variances**, direct or NMF, adjustable exponents | from the identity, one set of cliques iterated to convergence; no refinement schedule, no earlier stage | full text, via a summary |
| ILRMA (Kitamura et al. 2016) | a variance per bin and frame, low-rank (NMF) | low-rank model instead of bands | known |
| Subband splitting (Matsumoto & Yatabe, arXiv:2409.09294) | subbands one after another | our first stage (their downward order); no refinement afterwards | text of the preprint |
| Switching IVA (Nakatani et al., arXiv:2111.10574) | "coarse" model for W, "fine" model for other parameters | not a schedule of bands | searched passages |

So what can be said: band-wise time-varying variances are **prior work**. The candidate contribution is the
recipe *settle the assignment first, then raise the number of bands, warm-started, with the same likelihood and
update*, together with its measured behaviour. Before calling it new in a publication, a literature database
and patent search is still needed.

Lee & Jang also report that with more than 8 equal cliques, optimised directly, the separation got clearly
worse. This fits what we see when many bands are started from the identity matrix.

Figures use LibriSpeech (CC BY 4.0) and dEchorate (CC BY 4.0) recordings.
