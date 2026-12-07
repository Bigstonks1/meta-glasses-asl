"""Paths, ASL Citizen split CSVs, the vocabulary file, and the training dataset.

Default data layout under ASL_DATA_ROOT (default <repo>/data):
    asl_citizen/splits/{train,val,test}.csv    official signer-disjoint splits
    asl_citizen/videos/*.mp4
    kaggle_islr/train.csv, kaggle_islr/sign_to_prediction_index_map.json
    landmarks/asl_citizen/<condition>/<video stem>.npz   (written by asl_ml.extract)
Artifacts go under ASL_ARTIFACTS_ROOT (default <repo>/artifacts).
"""

import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from asl_ml.landmarks import Landmarks, load_frame_size, load_npz
from asl_ml.preprocess import KeypointSet, correct_aspect, finalize, select

REPO_ROOT = Path(__file__).resolve().parents[3]


def data_root(override: str | Path | None = None) -> Path:
    return Path(override or os.environ.get("ASL_DATA_ROOT") or REPO_ROOT / "data")


def artifacts_root(override: str | Path | None = None) -> Path:
    return Path(override or os.environ.get("ASL_ARTIFACTS_ROOT") or REPO_ROOT / "artifacts")


# --- split CSVs -----------------------------------------------------------------------------

# Header in the official files: "Participant ID,Video file,Gloss,ASL-LEX Code". Matched loosely.
_COLUMNS = {
    "signer": ("participant", "signer", "user"),
    "video": ("video", "file", "filename"),
    "gloss": ("gloss", "sign", "label"),
}


@dataclass(frozen=True)
class Clip:
    signer: str
    video: str  # file name as in the CSV, e.g. 1512781787144335-SAIL.mp4
    gloss: str  # ASL Citizen gloss, e.g. SAIL1

    @property
    def stem(self) -> str:
        return Path(self.video.replace("\\", "/")).stem


def _find_column(header: list[str], kind: str) -> int:
    norm = [re.sub(r"[^a-z]", "", h.lower()) for h in header]
    for key in _COLUMNS[kind]:
        for i, h in enumerate(norm):
            if h.startswith(key):
                return i
    raise ValueError(f"no {kind} column in header {header}")


def read_split(path: str | Path) -> list[Clip]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    header, body = rows[0], rows[1:]
    cols = {k: _find_column(header, k) for k in _COLUMNS}
    return [
        Clip(
            signer=r[cols["signer"]].strip(),
            video=r[cols["video"]].strip(),
            gloss=r[cols["gloss"]].strip(),
        )
        for r in body
    ]


# --- vocabulary -----------------------------------------------------------------------------


def load_vocab(path: str | Path) -> list[dict]:
    """Entries with id, gloss, english, asl_citizen_glosses (see asl_ml.vocab)."""
    vocab = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = vocab["glosses"] if isinstance(vocab, dict) else vocab
    if [e["id"] for e in entries] != list(range(len(entries))):
        raise ValueError(f"{path}: ids must be 0..N-1 in order")
    return entries


def gloss_to_label(entries: list[dict]) -> dict[str, int]:
    out = {}
    for e in entries:
        for g in e.get("asl_citizen_glosses") or [e["gloss"]]:
            if g in out:
                raise ValueError(f"ASL Citizen gloss {g!r} is mapped to two vocab entries")
            out[g] = e["id"]
    return out


def labels_json(entries: list[dict]) -> list[dict]:
    """labels.json content for a model artifact (Gloss schema)."""
    return [{"id": e["id"], "gloss": e["gloss"], "english": e["english"]} for e in entries]


@dataclass(frozen=True)
class Item:
    path: Path
    label: int
    signer: str


def build_items(
    clips: list[Clip], landmarks_dir: str | Path, g2l: dict[str, int]
) -> tuple[list[Item], int]:
    """Clips in the vocabulary that have a cached landmarks file. Returns (items, n_missing)."""
    landmarks_dir = Path(landmarks_dir)
    items, missing = [], 0
    for c in clips:
        if c.gloss not in g2l:
            continue
        p = landmarks_dir / f"{c.stem}.npz"
        if p.is_file():
            items.append(Item(p, g2l[c.gloss], c.signer))
        else:
            missing += 1
    return items, missing


# --- dataset --------------------------------------------------------------------------------


def load_landmarks(path: Path, aspect_ref: float | None = None) -> Landmarks:
    lm = load_npz(path)[0]
    size = load_frame_size(path) if aspect_ref else None
    return correct_aspect(lm, *size, aspect_ref) if size else lm


class LandmarkDataset:
    """torch-style Dataset: (x (num_frames, K, 2) float32, label). Clips are loaded once and
    kept in memory as selected, normalized keypoints (~40 KB per clip).

    Video-level augmentation (E3): with alternate_dirs (landmark caches of degraded versions of
    the same clips, from asl_ml.degrade), each sample is, with probability p_alternate, replaced
    by one of the degraded versions that exist for that clip, chosen uniformly. Alternates are
    kept as float16 to halve their memory.

    With aspect_ref (width / height), a clip whose cache records frame_size is given that frame
    shape first (preprocess.correct_aspect, as the server does with ASL_ASPECT_REF); clips
    without frame_size are used as they are. fill is preprocess.finalize's fill."""

    def __init__(
        self,
        items: list[Item],
        kps: KeypointSet,
        normalization: str,
        num_frames: int,
        augment=None,
        alternate_dirs: list[Path] | None = None,
        p_alternate: float = 0.0,
        seed: int | None = None,
        aspect_ref: float | None = None,
        fill: str = "zero",
    ):
        self.items, self.kps, self.num_frames, self.augment = items, kps, num_frames, augment
        self.fill = fill
        with_z = augment is not None and augment.needs_z

        def load(path: Path) -> np.ndarray:
            return select(load_landmarks(path, aspect_ref), kps, normalization, with_z)

        self.clips = [load(it.path) for it in items]
        self.labels = np.array([it.label for it in items], np.int64)
        self.p_alternate = p_alternate
        self.rng = np.random.default_rng(seed)
        self.alternates = [
            [
                load(p).astype(np.float16)
                for d in alternate_dirs or []
                if (p := Path(d) / it.path.name).is_file()
            ]
            for it in items
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        x = self.clips[i]
        alts = self.alternates[i]
        if alts and self.p_alternate and self.rng.random() < self.p_alternate:
            x = alts[self.rng.integers(len(alts))].astype(np.float32)
        if self.augment is not None:
            x = self.augment(x, self.kps)
        return finalize(x, self.num_frames, self.fill), self.labels[i]
