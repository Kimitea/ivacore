"""Where the evaluation finds its source data. Nothing here downloads anything: every user fetches the
datasets from the official sources (docs/reproduce-evaluation.md) and stores them under one data root:

    <root>/LibriSpeech/test-clean/<speaker>/<chapter>/*.flac
    <root>/MIRD/r0.160/*.mat   r0.360/   r0.610/        (the three zip files of MIRD, unzipped)
    <root>/dEchorate/dechorate_rir_processed.hdf5       (made by convert_dechorate.py; needed for the dEchorate rooms)
"""
import pathlib

FS = 16000                    # every signal is used at 16 kHz
N = 12 * FS                   # 12 s per mixture
MIRD_RT = (0.16, 0.36, 0.61)


class DataRoot:
    def __init__(self, root):
        self.root = pathlib.Path(root).expanduser()

    @property
    def librispeech(self):
        return self.root / "LibriSpeech" / "test-clean"

    def mird(self, rt):
        return self.root / "MIRD" / f"r{rt:.3f}"

    @property
    def dechorate(self):
        return self.root / "dEchorate" / "dechorate_rir_processed.hdf5"

    def has_dechorate(self):
        return self.dechorate.exists()
