"""Glasses test set: opt-in landmark store, recorder session, and evaluate's aspect= option."""

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from helpers import FIXTURE_MODEL, meta_part
from PIL import Image

from asl_ml import glasses, landmarks
from asl_ml.data import build_items, gloss_to_label, read_split
from asl_ml.evaluate import load_clip
from asl_ml.landmarks import load_frame_size, save_npz
from asl_ml.preprocess import correct_aspect
from asl_server.main import create_app


def _client(tmp_path, store):
    return TestClient(
        create_app(
            model_dir=str(FIXTURE_MODEL),
            api_key="",
            telemetry_log=tmp_path / "t" / "latency.jsonl",
            landmarks="stub",
            landmark_store=store,
        )
    )


def _post(client, store_landmarks, w=36, h=64, n=10):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 80, 40)).save(buf, format="JPEG")
    files = [
        *meta_part(client_request_id="c-1", store_landmarks=store_landmarks).items(),
        *[("frames", (f"f{i}.jpg", buf.getvalue(), "image/jpeg")) for i in range(n)],
    ]
    r = client.post("/v1/recognize/frames", files=files)
    assert r.status_code == 200
    return r.json()


def test_store_writes_landmarks_and_index_never_frames(tmp_path):
    store = tmp_path / "store"
    body = _post(_client(tmp_path, str(store)), store_landmarks=True)
    rid = body["request_id"]
    assert sorted(p.name for p in store.iterdir()) == [f"{rid}.npz", "index.jsonl"]
    lm, fps = landmarks.load_npz(store / f"{rid}.npz")
    assert len(lm) == 10 and fps == 15
    assert load_frame_size(store / f"{rid}.npz") == (36, 64)
    (entry,) = [json.loads(line) for line in (store / "index.jsonl").read_text().splitlines()]
    assert entry["request_id"] == rid and entry["client_request_id"] == "c-1"
    assert (entry["width"], entry["height"], entry["n_frames"]) == (36, 64, 10)
    assert not {"predictions", "status", "speak_text"} & entry.keys()  # recorder stays blind


def test_store_needs_both_opt_ins(tmp_path, monkeypatch):
    monkeypatch.delenv("ASL_LANDMARK_STORE", raising=False)
    store = tmp_path / "store"
    _post(_client(tmp_path, str(store)), store_landmarks=False)
    assert not store.exists()
    _post(_client(tmp_path, None), store_landmarks=True)  # answered, not stored
    assert not store.exists()


def test_frame_size_is_optional_in_the_cache(tmp_path):
    lm = landmarks.empty(3)
    save_npz(tmp_path / "a.npz", lm, 15)
    assert load_frame_size(tmp_path / "a.npz") is None
    save_npz(tmp_path / "b.npz", lm, 15, (360, 640))
    assert load_frame_size(tmp_path / "b.npz") == (360, 640)


def test_evaluate_aspect_option_matches_the_server(tmp_path):
    lm = landmarks.empty(2)
    lm.xyz[:, :, :2] = 0.5
    save_npz(tmp_path / "g.npz", lm, 15, (360, 640))
    np.testing.assert_array_equal(load_clip(tmp_path / "g.npz").xyz, lm.xyz)
    expected = correct_aspect(lm, 360, 640, 4 / 3).xyz
    np.testing.assert_array_equal(load_clip(tmp_path / "g.npz", 4 / 3).xyz, expected)
    save_npz(tmp_path / "old.npz", lm, 15)
    with pytest.raises(SystemExit):
        load_clip(tmp_path / "old.npz", 4 / 3)


VOCAB = [
    {"id": 0, "gloss": "APPLE", "english": "apple"},
    {"id": 1, "gloss": "DUCK", "english": "duck", "asl_citizen_glosses": ["DUCK2", "DUCK1"]},
    {"id": 2, "gloss": "HELLO", "english": "hello"},
]


def test_prompts_are_seeded_per_session_and_take_ordered():
    a = glasses.prompts(VOCAB, 2, 0, "S1", "bright")
    assert a == glasses.prompts(VOCAB, 2, 0, "S1", "bright")
    assert [p.take for p in a] == [1, 1, 1, 2, 2, 2]
    assert sorted(p.gloss for p in a[:3]) == ["APPLE", "DUCK2", "HELLO"]  # ASL Citizen gloss
    others = [glasses.prompts(VOCAB, 2, 0, s, "dim") for s in ("S1", "S2", "S3", "S4")]
    assert any([p.gloss for p in o] != [p.gloss for p in a] for o in others)


def test_pick_signs_is_a_seeded_sample():
    vocab = [{"id": i, "gloss": f"G{i}", "english": f"g{i}"} for i in range(250)]
    a = glasses.pick_signs(vocab, 50, 0)
    assert a == glasses.pick_signs(vocab, 50, 0) and len({e["id"] for e in a}) == 50
    assert a != glasses.pick_signs(vocab, 50, 1)


def _fake_server(store):
    """Each wait() 'stores' one new request, as the server would after a tap."""
    n = 0

    def wait(_store, seen):
        nonlocal n
        n += 1
        entry = {
            "request_id": f"r{n}",
            "n_frames": 36,
            "fps": 14.2,
            "width": 360,
            "height": 640,
            "source": "glasses",
            "stored_at": "t",
        }
        with open(store / glasses.INDEX, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry, seen + 1

    return wait


def test_record_keeps_redoes_skips_and_resumes(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    answers = iter(["", "r", "signed the wrong sign", "", "s", "signer doesn't know it", "q"])
    kept = glasses.record(
        store,
        VOCAB,
        "S1",
        "bright",
        reps=2,
        ask=lambda _: next(answers),
        say=lambda _: None,
        wait=_fake_server(store),
    )
    assert kept == 2
    rows = glasses.read_rows(store / "labels.csv")
    assert [r["Video file"] for r in rows] == ["r1.npz", "r3.npz"]
    decisions = [r["Decision"] for r in glasses.read_rows(store / "attempts.csv")]
    assert decisions == ["keep", "redo", "keep", "skip", "quit"]

    # Resume: the two kept prompts are not asked again; 6 - 2 = 4 remain.
    said = []
    answers = iter(["q"])
    glasses.record(
        store,
        VOCAB,
        "S1",
        "bright",
        reps=2,
        ask=lambda _: next(answers),
        say=said.append,
        wait=_fake_server(store),
    )
    assert "4 prompts left of 6" in said[0]

    # labels.csv is a split CSV that evaluate reads, and its glosses map to the vocab.
    for r in rows:
        save_npz(store / r["Video file"], landmarks.empty(2), 15, (360, 640))
    items, missing = build_items(read_split(store / "labels.csv"), store, gloss_to_label(VOCAB))
    assert (len(items), missing) == (2, 0)
