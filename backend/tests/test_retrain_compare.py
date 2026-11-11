import pytest

from asl_ml import retrain_compare as rc


def test_compare_pairs_on_common_clips_and_reports_ext_minus_ours():
    ext = {"a": (True, True), "b": (True, True), "c": (False, True), "x": (True, True)}
    ours = {"a": (True, True), "b": (False, True), "c": (False, False), "y": (False, False)}
    r = rc.compare(ext, ours)
    assert r["n"] == 3  # x and y are not in both
    assert r["ext_top1"] == pytest.approx(2 / 3) and r["ours_top1"] == pytest.approx(1 / 3)
    assert r["d_top1"][0] == pytest.approx(1 / 3)  # ext - ours
    assert r["d_top5"][0] == pytest.approx(1 / 3)
    lo, hi = r["ext_top1_ci"]
    assert lo <= r["ext_top1"] <= hi


def test_per_clip_cache_round_trip(tmp_path):
    per_clip = {"clean": {"a": (True, False), "b": (False, False)}, "glasses_like": {}}
    path = tmp_path / "per_clip" / "m.csv"
    rc.save_per_clip(path, per_clip)
    assert rc.load_per_clip(path) == {"clean": per_clip["clean"]}


def test_init_source_and_batching_labels():
    manifest = {
        "openhands-wlasl-slgcn": {"wlasl_trained": True},
        "kaggle-islr-1st": {},
        "asl-citizen-i3d": {},
    }
    assert rc.init_source({"arch": "i3d"}, manifest) == "scratch"
    assert rc.init_source({"init": "openhands-wlasl-slgcn"}, manifest) == "WLASL weights"
    assert rc.init_source({"init": "kaggle-islr-1st"}, manifest) == "Kaggle ISLR weights"
    assert rc.init_source({"init": "asl-citizen-i3d"}, manifest) == "ASL Citizen released weights"
    assert rc.batching({"batch_size": 64}) == "batch 64"
    assert rc.batching({"batch_size": 32, "max_frames_per_batch": 4800}) == (
        "batch 32; max 4800 frames/batch, length-grouped"
    )
    assert rc.batching({"batch_size": 6, "val_batch_size": 6}) == "batch 6; eval batch 6"


def test_read_tau_from_results_md(tmp_path):
    md = tmp_path / "results.md"
    md.write_text(
        "Top-k ... tau = 0.8045 selected on val (n=949) for precision >= 0.95: "
        "val precision 0.9510, coverage 0.8166.\n",
        encoding="utf-8",
    )
    assert rc.read_tau(md) == (0.8045, 0.951, 0.8166)
    md.write_text(
        "tau = 1.0000 selected on val (n=9) for precision >= 0.95: "
        "val precision nan, coverage 0.0000.",
        encoding="utf-8",
    )
    tau, prec, cov = rc.read_tau(md)
    assert tau == 1.0 and prec != prec and cov == 0.0


def test_recompute_check_flags_mismatch():
    per_clip = {"clean": {"a": (True, True), "b": (False, True)}}
    assert "match" in rc.recompute_check(per_clip, {"clean": 0.5})["clean"]
    assert "MISMATCH" in rc.recompute_check(per_clip, {"clean": 0.75})["clean"]
