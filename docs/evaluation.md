# 📊 Separation results

[Listening samples](samples/README.md) | [Reproducing these results](reproduce-evaluation.md)

Measured 2026-12-20/21. All values are improvements over microphone 0 of the mixture, averaged over speakers.
References are the reverberant source images at microphone 0.

## 🧪 Setup
- **1440 mixtures** of 12 s at 16 kHz: 12 rooms x 2/3/4 speakers (as many microphones) x no added noise / white
  sensor noise at SNR 20 dB, 20 random mixtures each.
- Rooms: MIRD (measured; 1 m and 2 m; RT60 0.16, 0.36, 0.61 s), dEchorate (measured; about 0.16, 0.24, 0.6 s),
  simulated shoebox rooms (pyroomacoustics; 0.15, 0.3, 0.5 s).
- Speech: LibriSpeech test-clean, which was not used to choose any setting. MIRD and simulated rooms *were* used
  while developing the method (with other speakers); **dEchorate was not**, and is also reported on its own below.
- **Proposed methods** (marked *): the element proposed here is the band-wise refinement stage. **SS-Band-TVG**
  (`ss-band-tvg`; `ss-band-tvg-fast` is the same with fewer sweeps) applies it after subband splitting and is the
  main method; **TVG→Band** (`tvg-band`) applies it after plain TVG-ISS and is its variant.
- **Existing methods** compared against: SS-TVG (`ss-tvg`), TVG-ISS (`tvg-iss`), and AuxIVA (Laplace) and ILRMA
  (2 bases) from pyroomacoustics, 100 iterations. STFT: Hann, 8192 samples, hop 1/4. On separate development scenes 8192 was the best or
  within 0.2 dB of the best length for each method; AuxIVA was slightly better at 4096, so both are shown.
- Every method's outputs are scaled back to microphone 0 by the same least-squares projection back.
- The number of speakers is given to every method.

## 📈 SI-SDR improvement (dB), mean and 95% confidence interval
| speakers, noise | SS-Band-TVG* | SS-Band-TVG fast* | TVG→Band* | SS-TVG | TVG-ISS | ILRMA | AuxIVA 8192 | AuxIVA 4096 |
|---|---|---|---|---|---|---|---|---|
| 2, none | 16.6 [15.9, 17.4] | 15.6 [14.7, 16.5] | 15.6 [14.7, 16.5] | 14.2 [13.5, 14.8] | 11.4 [10.7, 12.1] | 11.5 [10.7, 12.3] | 7.8 [7.2, 8.5] | 7.0 [6.4, 7.7] |
| 2, 20 dB | 10.3 [9.8, 10.7] | 7.2 [6.5, 7.9] | 8.3 [7.7, 8.9] | 8.9 [8.4, 9.3] | 5.9 [5.4, 6.4] | 5.4 [4.8, 6.0] | 4.4 [3.9, 4.9] | 4.5 [4.0, 5.0] |
| 3, none | 15.0 [14.4, 15.7] | 13.5 [12.7, 14.2] | 13.5 [12.8, 14.3] | 12.5 [11.9, 13.1] | 9.5 [9.0, 10.1] | 8.0 [7.4, 8.6] | 5.9 [5.4, 6.5] | 6.0 [5.4, 6.5] |
| 3, 20 dB | 3.7 [3.2, 4.1] | -0.8 [-1.2, -0.4] | 3.1 [2.7, 3.4] | 3.1 [2.7, 3.5] | 2.7 [2.3, 3.0] | 1.1 [0.7, 1.4] | 0.9 [0.6, 1.3] | 1.7 [1.3, 2.0] |
| 4, none | 13.5 [12.9, 14.1] | 10.9 [10.2, 11.5] | 11.1 [10.4, 11.8] | 10.9 [10.4, 11.5] | 7.3 [6.7, 7.9] | 2.9 [2.3, 3.5] | 3.5 [3.1, 3.9] | 4.4 [4.0, 4.9] |
| 4, 20 dB | 2.4 [2.0, 2.7] | -2.1 [-2.5, -1.8] | 1.4 [1.0, 1.7] | 1.8 [1.5, 2.1] | 0.9 [0.6, 1.2] | -0.0 [-0.3, 0.3] | -0.5 [-0.7, -0.2] | 0.1 [-0.1, 0.4] |

![distribution over mixtures](images/evaluation_distribution.png)

## 🆚 Proposed against existing methods
SI-SDR improvement of the proposed method minus that of the existing one (dB, paired, 95% interval) / share of
mixtures where the proposed method is higher.

### ⭐ SS-Band-TVG (main)
| speakers, noise | SS-TVG | TVG-ISS | ILRMA | AuxIVA 8192 | AuxIVA 4096 |
|---|---|---|---|---|---|
| 2, none | +2.4 [+2.1, +2.8] / 94% | +5.3 [+4.7, +5.9] / 96% | +5.1 [+4.3, +6.0] / 92% | +8.8 [+8.0, +9.6] / 98% | +9.6 [+8.9, +10.3] / 99% |
| 2, 20 dB | +1.4 [+1.1, +1.8] / 77% | +4.4 [+3.9, +4.9] / 93% | +4.9 [+4.3, +5.5] / 89% | +5.9 [+5.3, +6.4] / 95% | +5.8 [+5.2, +6.3] / 96% |
| 3, none | +2.5 [+2.3, +2.8] / 95% | +5.5 [+5.1, +6.0] / 98% | +7.0 [+6.2, +7.8] / 96% | +9.1 [+8.5, +9.8] / 100% | +9.1 [+8.5, +9.6] / 100% |
| 3, 20 dB | +0.6 [+0.2, +0.9] / 54% | +1.0 [+0.6, +1.4] / 58% | +2.6 [+2.2, +3.0] / 74% | +2.7 [+2.3, +3.1] / 78% | +2.0 [+1.6, +2.4] / 70% |
| 4, none | +2.5 [+2.3, +2.8] / 95% | +6.2 [+5.6, +6.8] / 99% | +10.6 [+9.8, +11.4] / 99% | +10.0 [+9.5, +10.5] / 100% | +9.1 [+8.6, +9.5] / 99% |
| 4, 20 dB | +0.6 [+0.3, +0.8] / 55% | +1.5 [+1.2, +1.9] / 70% | +2.4 [+2.0, +2.8] / 80% | +2.9 [+2.5, +3.2] / 83% | +2.2 [+1.9, +2.6] / 79% |

### 🔀 TVG→Band (variant)
| speakers, noise | SS-TVG | TVG-ISS | ILRMA | AuxIVA 8192 | AuxIVA 4096 |
|---|---|---|---|---|---|
| 2, none | +1.4 [+0.9, +1.9] / 84% | +4.2 [+3.8, +4.7] / 98% | +4.1 [+3.3, +4.9] / 89% | +7.8 [+7.0, +8.5] / 98% | +8.5 [+7.8, +9.3] / 96% |
| 2, 20 dB | -0.6 [-1.0, -0.1] / 51% | +2.4 [+2.1, +2.7] / 89% | +2.9 [+2.4, +3.5] / 79% | +3.9 [+3.3, +4.4] / 91% | +3.8 [+3.2, +4.3] / 88% |
| 3, none | +1.0 [+0.6, +1.5] / 73% | +4.0 [+3.7, +4.3] / 98% | +5.5 [+4.8, +6.3] / 87% | +7.6 [+7.0, +8.2] / 98% | +7.6 [+7.0, +8.1] / 97% |
| 3, 20 dB | -0.0 [-0.4, +0.4] / 49% | +0.4 [+0.2, +0.6] / 59% | +2.0 [+1.6, +2.4] / 75% | +2.1 [+1.8, +2.4] / 80% | +1.4 [+1.0, +1.7] / 69% |
| 4, none | +0.1 [-0.3, +0.6] / 55% | +3.7 [+3.3, +4.3] / 98% | +8.1 [+7.4, +9.0] / 95% | +7.6 [+7.0, +8.1] / 98% | +6.6 [+6.1, +7.1] / 96% |
| 4, 20 dB | -0.4 [-0.7, -0.1] / 46% | +0.5 [+0.4, +0.6] / 72% | +1.4 [+1.1, +1.7] / 74% | +1.9 [+1.6, +2.1] / 78% | +1.2 [+0.9, +1.5] / 72% |

Without added noise TVG→Band is above every existing method with 2 and 3 speakers and level with SS-TVG with 4.
**With noise it is not above SS-TVG** (level with 3 speakers, 0.4-0.6 dB below with 2 and 4). It is above TVG-ISS
everywhere, which is what the band stage adds; it does not have the help of subband splitting.

### ⚖️ Between the two proposed methods (dB, paired)
| speakers, noise | SS-Band-TVG minus TVG→Band |
|---|---|
| 2, none | +1.0 [+0.6, +1.5] |
| 2, 20 dB | +2.0 [+1.5, +2.5] |
| 3, none | +1.5 [+1.1, +2.0] |
| 3, 20 dB | +0.6 [+0.2, +1.0] |
| 4, none | +2.4 [+2.0, +2.8] |
| 4, 20 dB | +1.0 [+0.7, +1.4] |

## 🏠 dEchorate only (rooms never used in development), SI-SDR improvement (dB)
| speakers, noise | SS-Band-TVG* | SS-Band-TVG fast* | TVG→Band* | SS-TVG | TVG-ISS | ILRMA | AuxIVA 8192 | AuxIVA 4096 |
|---|---|---|---|---|---|---|---|---|
| 2, none | 14.5 | 14.0 | 13.8 | 12.5 | 9.4 | 11.7 | 7.3 | 6.6 |
| 2, 20 dB | 8.8 | 7.0 | 8.1 | 7.5 | 5.9 | 5.5 | 4.4 | 4.6 |
| 3, none | 15.0 | 13.9 | 13.8 | 11.9 | 9.0 | 9.0 | 5.2 | 5.2 |
| 3, 20 dB | 3.4 | -0.7 | 2.9 | 2.9 | 2.6 | 1.2 | 0.9 | 1.5 |
| 4, none | 13.9 | 12.3 | 11.8 | 11.2 | 7.1 | 5.1 | 4.0 | 4.9 |
| 4, 20 dB | 3.9 | -0.4 | 2.3 | 3.2 | 1.4 | 1.1 | 0.5 | 1.1 |

## 📉 SDR improvement (dB, BSS Eval, 512-tap)
| speakers, noise | SS-Band-TVG* | SS-Band-TVG fast* | TVG→Band* | SS-TVG | TVG-ISS | ILRMA | AuxIVA 8192 | AuxIVA 4096 |
|---|---|---|---|---|---|---|---|---|
| 2, none | 17.1 | 16.2 | 16.2 | 14.7 | 12.0 | 12.3 | 8.7 | 8.0 |
| 2, 20 dB | 11.1 | 8.6 | 9.4 | 9.5 | 6.8 | 6.4 | 5.4 | 5.6 |
| 3, none | 15.9 | 14.6 | 14.6 | 13.3 | 10.4 | 9.2 | 7.1 | 7.3 |
| 3, 20 dB | 6.3 | 3.2 | 5.6 | 4.8 | 4.0 | 2.9 | 2.4 | 3.3 |
| 4, none | 14.5 | 12.3 | 12.4 | 11.9 | 8.5 | 5.0 | 5.0 | 6.1 |
| 4, 20 dB | 5.5 | 2.3 | 4.2 | 3.8 | 2.6 | 2.0 | 1.3 | 2.2 |

## 🎯 SIR improvement (dB)
| speakers, noise | SS-Band-TVG* | SS-Band-TVG fast* | TVG→Band* | SS-TVG | TVG-ISS | ILRMA | AuxIVA 8192 | AuxIVA 4096 |
|---|---|---|---|---|---|---|---|---|
| 2, none | 26.5 | 25.1 | 25.1 | 23.4 | 19.8 | 19.9 | 15.2 | 13.8 |
| 2, 20 dB | 18.5 | 15.1 | 15.7 | 17.5 | 13.5 | 12.6 | 11.4 | 11.1 |
| 3, none | 23.0 | 21.1 | 21.2 | 20.4 | 16.9 | 15.3 | 12.5 | 12.1 |
| 3, 20 dB | 11.3 | 7.9 | 9.9 | 10.4 | 9.3 | 7.6 | 7.2 | 7.9 |
| 4, none | 21.2 | 18.1 | 18.3 | 18.6 | 14.6 | 10.7 | 9.8 | 10.4 |
| 4, 20 dB | 10.6 | 7.1 | 8.3 | 9.4 | 7.5 | 6.7 | 5.9 | 6.6 |

## 🗣️ STOI improvement
| speakers, noise | SS-Band-TVG* | SS-Band-TVG fast* | TVG→Band* | SS-TVG | TVG-ISS | ILRMA | AuxIVA 8192 | AuxIVA 4096 |
|---|---|---|---|---|---|---|---|---|
| 2, none | 0.258 | 0.248 | 0.246 | 0.244 | 0.216 | 0.212 | 0.170 | 0.157 |
| 2, 20 dB | 0.184 | 0.132 | 0.157 | 0.164 | 0.124 | 0.107 | 0.092 | 0.096 |
| 3, none | 0.344 | 0.320 | 0.322 | 0.322 | 0.270 | 0.254 | 0.194 | 0.186 |
| 3, 20 dB | 0.129 | 0.034 | 0.107 | 0.107 | 0.086 | 0.047 | 0.035 | 0.060 |
| 4, none | 0.378 | 0.324 | 0.325 | 0.341 | 0.259 | 0.188 | 0.151 | 0.171 |
| 4, 20 dB | 0.121 | 0.025 | 0.080 | 0.100 | 0.055 | 0.040 | 0.014 | 0.043 |

## 🚪 By room, SI-SDR improvement (dB), all speaker counts and noise conditions
| room, RT60 (s) | SS-Band-TVG* | SS-Band-TVG fast* | TVG→Band* | SS-TVG | TVG-ISS | ILRMA | AuxIVA 8192 | AuxIVA 4096 |
|---|---|---|---|---|---|---|---|---|
| dEchorate, 0.16 | 11.0 | 9.3 | 10.2 | 9.0 | 6.5 | 6.3 | 4.4 | 5.4 |
| dEchorate, 0.24 | 10.2 | 8.3 | 8.9 | 8.5 | 6.2 | 5.8 | 3.8 | 4.3 |
| dEchorate, 0.6 | 8.5 | 5.5 | 7.2 | 7.2 | 5.1 | 4.7 | 3.0 | 2.3 |
| MIRD 1 m, 0.16 | 12.3 | 9.4 | 10.4 | 10.6 | 8.0 | 5.7 | 4.6 | 5.5 |
| MIRD 1 m, 0.36 | 10.4 | 7.7 | 9.0 | 9.0 | 6.8 | 5.9 | 4.3 | 4.5 |
| MIRD 1 m, 0.61 | 7.3 | 4.0 | 5.7 | 6.1 | 4.1 | 3.8 | 2.2 | 2.6 |
| MIRD 2 m, 0.16 | 11.5 | 8.6 | 10.4 | 9.5 | 7.8 | 6.1 | 4.6 | 4.2 |
| MIRD 2 m, 0.36 | 9.9 | 7.0 | 8.4 | 8.6 | 6.3 | 4.8 | 3.8 | 4.0 |
| MIRD 2 m, 0.61 | 7.3 | 4.1 | 5.7 | 6.1 | 4.0 | 3.6 | 1.8 | 1.7 |
| simulated, 0.15 | 16.1 | 12.7 | 14.0 | 13.1 | 9.5 | 5.3 | 5.2 | 6.6 |
| simulated, 0.3 | 10.7 | 7.3 | 9.7 | 8.6 | 6.7 | 3.4 | 4.2 | 4.4 |
| simulated, 0.5 | 7.6 | 4.6 | 6.1 | 6.4 | 4.3 | 2.3 | 2.3 | 2.1 |

## ⏱️ Run time (median seconds for a 12 s mixture, one thread, aarch64)
This library's methods run in its Rust core; AuxIVA and ILRMA are pyroomacoustics (NumPy), so the times compare
implementations as well as algorithms.

| speakers | SS-Band-TVG* | SS-Band-TVG fast* | TVG→Band* | SS-TVG | TVG-ISS | ILRMA | AuxIVA 8192 | AuxIVA 4096 |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.80 | 0.23 | 1.71 | 0.42 | 1.62 | 4.65 | 2.58 | 2.22 |
| 3 | 1.71 | 0.49 | 3.73 | 0.89 | 3.53 | 9.25 | 6.00 | 5.32 |
| 4 | 2.92 | 0.82 | 6.45 | 1.50 | 6.10 | 13.84 | 9.27 | 7.88 |

## 🔴 Online processing
216 mixtures of 30 s: 6 rooms x 2/3/4 speakers x two noise conditions x 6. Library methods only (first
estimate after 4 s, update every 2 s, 8 s buffer). SI-SDR improvement (dB) over the whole 30 s:

| speakers, noise | ss-band-tvg causal | ss-band-tvg lookahead | ss-band-tvg-fast causal | tvg-band causal | ss-tvg causal | tvg-iss causal | auxiva causal |
|---|---|---|---|---|---|---|---|
| 2, none | 12.9 | 13.5 | 11.7 | 11.6 | 8.4 | 6.9 | 2.6 |
| 2, 20 dB | 6.4 | 7.5 | 4.8 | 4.4 | 3.7 | 2.8 | 1.9 |
| 3, none | 11.2 | 12.1 | 9.2 | 8.4 | 5.6 | 4.7 | 1.2 |
| 3, 20 dB | 1.7 | 2.6 | 0.7 | 0.2 | 0.9 | -0.0 | -0.2 |
| 4, none | 8.6 | 10.2 | 7.3 | 3.5 | 3.9 | 2.7 | 0.0 |
| 4, 20 dB | 0.5 | 1.5 | -0.3 | -0.4 | -0.5 | -1.0 | -1.5 |

After the first 8 s:

| speakers, noise | ss-band-tvg causal | ss-band-tvg lookahead | ss-band-tvg-fast causal | tvg-band causal | ss-tvg causal | tvg-iss causal | auxiva causal |
|---|---|---|---|---|---|---|---|
| 2, none | 14.6 | 15.1 | 14.5 | 13.6 | 9.8 | 9.4 | 5.1 |
| 2, 20 dB | 7.6 | 8.8 | 6.5 | 6.0 | 4.6 | 4.4 | 3.2 |
| 3, none | 12.4 | 13.7 | 11.3 | 10.9 | 6.9 | 6.7 | 2.7 |
| 3, 20 dB | 2.5 | 3.6 | 1.7 | 1.2 | 1.6 | 1.3 | 0.7 |
| 4, none | 10.1 | 12.0 | 8.9 | 8.4 | 4.6 | 4.5 | 1.1 |
| 4, 20 dB | 1.4 | 2.4 | 0.6 | 0.6 | 0.2 | 0.0 | -0.8 |

Online, `tvg-band` is above `tvg-iss` in every condition. Against `ss-tvg` over the whole clip it is below with
3 speakers and noise and with 4 speakers without noise, and above in the other four.

Processing time (median seconds for 30 s of audio, one thread; `tvg-band` was timed in a separate run, partly
with other load on the machine):

| speakers | ss-band-tvg causal | ss-band-tvg lookahead | ss-band-tvg-fast causal | tvg-band causal | ss-tvg causal | tvg-iss causal | auxiva causal |
|---|---|---|---|---|---|---|---|
| 2 | 1.4 | 1.5 | 1.2 | 1.7 | 2.0 | 2.1 | 3.8 |
| 3 | 2.8 | 3.0 | 2.4 | 3.6 | 4.2 | 4.3 | 9.9 |
| 4 | 5.0 | 5.2 | 4.2 | 6.2 | 7.5 | 7.8 | 19.7 |

## 🔙 The projection back matters
pyroomacoustics' own `projection_back` fits each output separately. Gain of the joint fit over it, for the same
demixing matrices (SI-SDR, dB):

| method | 2, none | 3, none | 4, none |
|---|---|---|---|
| ILRMA | +1.3 | +0.1 | -1.0 |
| AuxIVA | +0.2 | +0.1 | +0.0 |

## 🔍 What these results do not show
- They hold for the conditions above. They are not a proof of superiority elsewhere.
- **With noise and 3 or 4 speakers every method does poorly** (a few dB at most); the advantage there is small.
- All speakers talk during the whole clip at similar levels; nobody moves; noise is white and uncorrelated.
- No dereverberation front ends or exhaustively tuned ILRMA variants were compared.
- "Improvement" numbers are not comparable with papers that use other references or data.
