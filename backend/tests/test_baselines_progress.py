from asl_ml.baselines_progress import label, parse_log, status

LOG = """=== m1 (Sun, Nov  8, 2026  6:22:22 PM) ===
INFO: noise
  clean: 200/3184
clean: n=2710 ext top-1 0.8103 | ours (transformer-hpl-v1) top-1 0.8269
  glasses_like: 400/3184
# m1 (WLASL-trained) vs ours
| clean | 2710 | 81.03 |
=== m2 (Sun, Nov  8, 2026  6:41:22 PM) ===
  clean: 1200/3184
=== m3 (Sun, Nov  8, 2026  7:00:00 PM) ===
FAILED baseline m3
"""


def test_parse_log_tracks_results_progress_and_failures():
    runs = parse_log(LOG)
    assert runs["m1"].results["clean"] == (2710, 0.8103, 0.8269)
    assert runs["m1"].finished and runs["m1"].current is None and runs["m1"].minutes == 19
    assert runs["m2"].current == ("clean", 1200, 3184) and not runs["m2"].finished
    assert runs["m3"].failed and status(runs["m3"]) == "FAILED"
    assert status(None) == "waiting" and status(runs["m1"]) == "done (19 min)"


def test_wlasl_trained_models_are_labeled():
    assert label("openhands-wlasl-stgcn").endswith("[WLASL-trained]")
    assert label("kaggle-islr-1st") == "kaggle-islr-1st"
