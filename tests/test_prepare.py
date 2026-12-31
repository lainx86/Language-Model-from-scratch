"""Offline integration test. Explicit opt-in because this fits a tiny BPE."""

import bz2
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from indolm import data, tokenization


@unittest.skipUnless(
    os.environ.get("TEST_BPE") == "1", "Set TEST_BPE=1 for synthetic BPE"
)
class Prepare(unittest.TestCase):
    def test_pipeline(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.dict(data.CFG, vocab=320),
            patch("indolm.data.guard"),
            patch("indolm.tokenization.guard"),
        ):
            old = Path.cwd()
            os.chdir(tmp)
            try:
                raw = data.RAW
                raw.mkdir(parents=True)
                rng = random.Random(42)
                words = "hujan ada di desa dan saya pergi ke kota bersama ibu yang sedang membawa buah dari pasar baru atau pulang dengan sepeda pada hari ini untuk mencari bunga rumah kebun dalam buku halaman kecil".split()
                for i in range(3):
                    docs = [
                        dict(
                            id=str(i * 100 + j),
                            url="fixture",
                            text=" ".join(rng.choices(words, k=400)),
                        )
                        for j in range(100)
                    ]
                    pq.write_table(
                        pa.Table.from_pylist(docs + [dict(docs[0], id=f"dup{i}")]),
                        raw / f"wikipedia-{i}.parquet",
                    )
                for s, n in [("validation", 100), ("test", 500)]:
                    pq.write_table(
                        pa.Table.from_pylist(
                            [
                                dict(
                                    premise="Air laut tampak surut.",
                                    choice1="Perahu terdampar dekat pantai.",
                                    choice2="Ombak naik sangat tinggi.",
                                )
                            ]
                            * n
                        ),
                        raw / f"xcopa-{s}-0.parquet",
                    )
                (raw / "ind.bz2").write_bytes(
                    bz2.compress(b"1\tind\tSaya ingin makan nasi.\tuser\n")
                )
                data.atomic(
                    raw / "manifest.json",
                    {p.name: dict(sha=data.digest(p)) for p in raw.iterdir()},
                )
                for _ in range(2):
                    data.prepare()
                    tokenization.train()
                    tokenization.pack()
                    tokenization.validate()
                    self.assertEqual(
                        sum(
                            json.loads((data.ROOT / "clean.json").read_text())[
                                "counts"
                            ].values()
                        ),
                        301,
                    )
            finally:
                os.chdir(old)
