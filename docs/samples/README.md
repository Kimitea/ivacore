# Listening samples

12 s at 16 kHz with as many microphones as speakers. For each condition the scene is the one with the
**median** `ss-band-tvg` score among 20 random mixtures. The number is the SI-SDR improvement, averaged over
speakers. GitHub does not play audio inside a page: a link opens the file, from which it can be downloaded.

## Two speakers, measured room, RT60 about 0.16 s

Mixture (microphone 1): [listen](2spk_short/mixture.mp3)

| | speaker 1 | speaker 2 | SI-SDR improvement |
|---|---|---|---|
| Reference | [listen](2spk_short/reference_1.mp3) | [listen](2spk_short/reference_2.mp3) |  |
| `ss-band-tvg` (default) | [listen](2spk_short/ss-band-tvg_1.mp3) | [listen](2spk_short/ss-band-tvg_2.mp3) | 19.7 dB |
| AuxIVA (pyroomacoustics) | [listen](2spk_short/auxiva_1.mp3) | [listen](2spk_short/auxiva_2.mp3) | 12.4 dB |

![spectrograms](2spk_short/spectrograms.png)

The spectrograms also show `tvg-band` and `tvg-iss`.

## Three speakers, measured room, RT60 about 0.16 s

Mixture (microphone 1): [listen](3spk_short/mixture.mp3)

| | speaker 1 | speaker 2 | speaker 3 | SI-SDR improvement |
|---|---|---|---|---|
| Reference | [listen](3spk_short/reference_1.mp3) | [listen](3spk_short/reference_2.mp3) | [listen](3spk_short/reference_3.mp3) |  |
| `ss-band-tvg` (default) | [listen](3spk_short/ss-band-tvg_1.mp3) | [listen](3spk_short/ss-band-tvg_2.mp3) | [listen](3spk_short/ss-band-tvg_3.mp3) | 17.8 dB |
| AuxIVA (pyroomacoustics) | [listen](3spk_short/auxiva_1.mp3) | [listen](3spk_short/auxiva_2.mp3) | [listen](3spk_short/auxiva_3.mp3) | 3.6 dB |

![spectrograms](3spk_short/spectrograms.png)

The spectrograms also show `tvg-band` and `tvg-iss`.

## Four speakers, measured room, RT60 about 0.6 s

Mixture (microphone 1): [listen](4spk_long/mixture.mp3)

| | speaker 1 | speaker 2 | speaker 3 | speaker 4 | SI-SDR improvement |
|---|---|---|---|---|---|
| Reference | [listen](4spk_long/reference_1.mp3) | [listen](4spk_long/reference_2.mp3) | [listen](4spk_long/reference_3.mp3) | [listen](4spk_long/reference_4.mp3) |  |
| `ss-band-tvg` (default) | [listen](4spk_long/ss-band-tvg_1.mp3) | [listen](4spk_long/ss-band-tvg_2.mp3) | [listen](4spk_long/ss-band-tvg_3.mp3) | [listen](4spk_long/ss-band-tvg_4.mp3) | 11.3 dB |
| AuxIVA (pyroomacoustics) | [listen](4spk_long/auxiva_1.mp3) | [listen](4spk_long/auxiva_2.mp3) | [listen](4spk_long/auxiva_3.mp3) | [listen](4spk_long/auxiva_4.mp3) | 2.7 dB |

![spectrograms](4spk_long/spectrograms.png)

The spectrograms also show `tvg-band` and `tvg-iss`.

## A weak case: four speakers, simulated room (RT60 0.3 s), noise at SNR 20 dB

Mixture (microphone 1): [listen](weak_case_4spk_noisy/mixture.mp3)

| | speaker 1 | speaker 2 | speaker 3 | speaker 4 | SI-SDR improvement |
|---|---|---|---|---|---|
| Reference | [listen](weak_case_4spk_noisy/reference_1.mp3) | [listen](weak_case_4spk_noisy/reference_2.mp3) | [listen](weak_case_4spk_noisy/reference_3.mp3) | [listen](weak_case_4spk_noisy/reference_4.mp3) |  |
| `ss-band-tvg` (default) | [listen](weak_case_4spk_noisy/ss-band-tvg_1.mp3) | [listen](weak_case_4spk_noisy/ss-band-tvg_2.mp3) | [listen](weak_case_4spk_noisy/ss-band-tvg_3.mp3) | [listen](weak_case_4spk_noisy/ss-band-tvg_4.mp3) | 2.1 dB |
| AuxIVA (pyroomacoustics) | [listen](weak_case_4spk_noisy/auxiva_1.mp3) | [listen](weak_case_4spk_noisy/auxiva_2.mp3) | [listen](weak_case_4spk_noisy/auxiva_3.mp3) | [listen](weak_case_4spk_noisy/auxiva_4.mp3) | -0.8 dB |

![spectrograms](weak_case_4spk_noisy/spectrograms.png)

The spectrograms also show `tvg-band` and `tvg-iss`.

## Credits and licence

Speech: LibriSpeech test-clean (V. Panayotov, G. Chen, D. Povey, S. Khudanpur, ICASSP 2015), CC BY 4.0, https://openslr.org/12  
Room impulse responses: dEchorate v1.0 (D. Di Carlo, P. Tandeitnik, C. Foy, N. Bertin, A. Deleforge, S. Gannot, 2021), CC BY 4.0, https://zenodo.org/records/5562386  
Changes: utterances joined and peak-normalised, convolved with the room responses, mixed, resampled to 16 kHz, separated, encoded as MP3.  
These audio files are provided under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/  
