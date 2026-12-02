"""asl_ml.fetch_full without the network: member reads from a local zip, and planning."""

import zipfile

import pytest

from asl_ml import fetch_full


def _zip(tmp_path, members: dict[str, bytes], method=zipfile.ZIP_STORED):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", compression=method) as z:
        for name, data in members.items():
            z.writestr(f"ASL_Citizen/videos/{name}", data)
    return path


def _index(path):
    with zipfile.ZipFile(path) as z:
        return {
            i.filename.rsplit("/", 1)[-1]: {
                "offset": i.header_offset,
                "csize": i.compress_size,
                "size": i.file_size,
                "crc": i.CRC,
                "method": i.compress_type,
                "name_len": len(i.filename.encode()),
            }
            for i in z.infolist()
        }


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_read_member_from_byte_ranges(tmp_path, monkeypatch, method):
    members = {"1-APPLE.mp4": b"a" * 1000, "2-TOY 3.mp4": bytes(range(256)) * 7}
    path = _zip(tmp_path, members, method)
    blob = path.read_bytes()
    monkeypatch.setattr(fetch_full, "get_range", lambda url, s, e: blob[s : e + 1])
    index = _index(path)
    for name, data in members.items():
        assert fetch_full.read_member(index[name], "x") == data
    bad = {**index["1-APPLE.mp4"], "crc": 0}
    with pytest.raises(OSError, match="CRC"):
        fetch_full.read_member(bad, "x")


def test_plan_prefers_local_videos_and_skips_done(tmp_path):
    splits, videos, out = tmp_path / "s", tmp_path / "v", tmp_path / "o"
    for d in (splits, videos, out):
        d.mkdir()
    (splits / "train.csv").write_text(
        "Participant ID,Video file,Gloss,ASL-LEX Code\n"
        "P1,1-APPLE.mp4,APPLE,x\nP1,2-TOY 3.mp4,TOY 3,x\nP1,3-ADD.mp4,ADD,x\nP2,4-GONE.mp4,GONE,x\n"
    )
    (videos / "1-APPLE.mp4").write_bytes(b"v")
    (out / "3-ADD.npz").write_bytes(b"done")
    index = {"1-APPLE.mp4": {}, "2-TOY 3.mp4": {"offset": 5}, "3-ADD.mp4": {}}
    todo, total, missing = fetch_full.plan(splits, videos, out, index, ["train"])
    assert total == 4 and missing == ["4-GONE.mp4"]
    assert [(n, loc is not None, info) for n, loc, info, _ in todo] == [
        ("1-APPLE.mp4", True, None),
        ("2-TOY 3.mp4", False, {"offset": 5}),
    ]
    assert todo[1][3] == out / "2-TOY 3.npz"
