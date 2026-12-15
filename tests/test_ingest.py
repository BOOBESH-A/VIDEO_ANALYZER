import tempfile

from app.ingest.service import IngestError, ingest_many
from app.schemas import VideoStatus
from app.storage import JsonStore


def fake_probe(path):  # stands in for ffprobe so the test needs no FFmpeg
    return 12.5


def bad_probe(path):
    raise IngestError("file is not a readable video")


def test_ingest_variants():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        up = f"{d}/uploads"
        ok, bad_ext, empty = ingest_many(
            [("a.mp4", b"x" * 10), ("notes.txt", b"hi"), ("b.mp4", b"")],
            store,
            up,
            probe=fake_probe,
        )
        assert ok.status == VideoStatus.UPLOADED and ok.duration == 12.5 and ok.sha256
        assert bad_ext.status == VideoStatus.FAILED and "extension" in bad_ext.error
        assert empty.status == VideoStatus.FAILED and "empty" in empty.error
        assert len(store.list_videos()) == 3  # failures are recorded too
        assert store.load_video(ok.id).path.endswith(".mp4")

        (corrupt,) = ingest_many([("c.mp4", b"junk")], store, up, probe=bad_probe)
        assert corrupt.status == VideoStatus.FAILED and "readable" in corrupt.error


if __name__ == "__main__":
    test_ingest_variants()
    print("ok")

