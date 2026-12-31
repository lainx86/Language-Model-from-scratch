import os
import tempfile
import unittest
from pathlib import Path

from indolm.data import clean, database, download, ingest, rows, split

article = (
    "Indonesia adalah negara yang memiliki banyak pulau dan beragam budaya. "
    + " ".join("kata" + chr(97 + i) for i in range(25))
    + " Masyarakat Indonesia menggunakan bahasa Indonesia sebagai bahasa persatuan dalam kehidupan sehari-hari di berbagai wilayah dan juga dalam kegiatan resmi pemerintahan di seluruh Indonesia."
)


class Data(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch

        self.enterContext(patch("indolm.data.guard"))
        self.tmp = tempfile.TemporaryDirectory(dir=".")
        old = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(os.chdir, old)

    def test_clean(self):
        out = clean(
            article + " Hubungi 081234567890 atau a@b.com. <b>Hai</b>[2]", "wiki"
        )
        self.assertIn("[PHONE]", out)
        self.assertIn("[EMAIL]", out)
        self.assertNotIn("<b>", out)
        self.assertFalse(
            clean("English sentence without any matching words", "tatoeba")
        )
        self.assertTrue(clean("Saya tinggal di Indonesia.", "tatoeba"))

    def test_resume(self):
        db = database()
        self.addCleanup(db.close)
        for _ in range(2):
            ingest(db, "wiki", [(str(i), article, "url") for i in range(4)], set())
        self.assertEqual(db.execute("select count(*) from docs").fetchone()[0], 1)
        self.assertEqual(
            sum(len(list(rows(db, s))) for s in ["train", "validation", "test"]), 1
        )

    def test_split(self):
        a = [split(str(i)) for i in range(10000)]
        self.assertEqual(set(a), {"train", "validation", "test"})
        self.assertEqual(
            a.count("train"), sum(split(str(i)) == "train" for i in range(10000))
        )

    def test_bad_checksum(self):
        f = Path("file")
        f.write_bytes(b"abc")
        with self.assertRaises(ValueError):
            download("unused", f, 3, "bad")

    def test_partial_download(self):
        import hashlib
        import sys
        import types
        from unittest.mock import MagicMock, patch

        path = Path("source")
        Path("source.part").write_bytes(b"abc")
        response = MagicMock()
        response.status_code = 206
        response.headers = {"Content-Range": "bytes 3-5/6"}
        response.iter_content.return_value = [b"def"]
        get = MagicMock()
        get.return_value.__enter__.return_value = response
        with patch.dict(sys.modules, requests=types.SimpleNamespace(get=get)):
            download("local", path, 6, hashlib.sha256(b"abcdef").hexdigest())
        self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=3-")
        self.assertEqual(path.read_bytes(), b"abcdef")

    def test_contamination(self):
        db = database()
        self.addCleanup(db.close)
        ingest(db, "wiki", [("a", article, "url")], {"indonesia adalah negara yang"})
        self.assertEqual(db.execute("select count(*) from docs").fetchone()[0], 0)
