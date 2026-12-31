"""Disk-backed, deterministic corpus processing."""

import bz2
import hashlib
import html
import json
import re
import shutil
import sqlite3
import time
import unicodedata
from itertools import islice
from pathlib import Path

CFG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/local.json").read_text()
)
ROOT = Path("data")
RAW = ROOT / "raw"
TOK = ROOT / "tokenized"
SPLITS = ("train", "validation", "test")
G = 2**30


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def guard(limit=5):
    if shutil.disk_usage(".").free < CFG["disk_floor"] * G:
        raise RuntimeError("Disk di bawah cadangan")
    if Path("/proc/meminfo").exists():
        avail = int(
            re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]
        )
        rss = int(
            re.search(r"VmRSS:\s+(\d+)", Path("/proc/self/status").read_text())[1]
        )
        if avail < 2 * 1024**2 or rss > limit * 1024**2:
            raise MemoryError("Batas RAM")


def download(url, path, size, sha):
    if path.exists():
        if path.stat().st_size != size or digest(path) != sha:
            raise ValueError(f"Checksum {path}")
        return
    import requests
    from tqdm import tqdm

    part = Path(str(path) + ".part")
    meter = ROOT / "bytes.json"
    for attempt in range(5):
        guard()
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            if offset == size and (not sha or digest(part) == sha):
                break
            part.replace(Path(str(part) + ".bad"))
            offset = 0
        used = json.loads(meter.read_text()) if meter.exists() else 0
        try:
            with requests.get(
                url,
                stream=True,
                timeout=60,
                headers={"Range": f"bytes={offset}-", "Accept-Encoding": "identity"},
            ) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if not r.headers["Content-Range"].startswith(f"bytes {offset}-"):
                        raise ValueError("Range tidak cocok")
                else:
                    offset = 0
                if used + size - offset > CFG["download_gib"] * G:
                    raise RuntimeError("Kuota dataset")
                with (
                    part.open("ab" if offset else "wb") as f,
                    tqdm(
                        total=size,
                        initial=offset,
                        unit="B",
                        unit_scale=True,
                        desc=path.name,
                        disable=None,
                    ) as bar,
                ):
                    for chunk in r.iter_content(2**20):
                        used += len(chunk)
                        atomic(meter, used)
                        if f.tell() + len(chunk) > size:
                            raise ValueError("Ukuran berubah")
                        f.write(chunk)
                        bar.update(len(chunk))
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    if part.stat().st_size != size or (sha and digest(part) != sha):
        raise ValueError(f"Verifikasi gagal {part}")
    part.replace(path)


def acquire():
    import requests
    from huggingface_hub import HfApi

    RAW.mkdir(parents=True, exist_ok=True)
    manifest = RAW / "manifest.json"
    if manifest.exists():
        files = json.loads(manifest.read_text())
    else:
        files = {}
        for repo, rev, prefix, lic in [
            (
                "wikimedia/wikipedia",
                CFG["wiki_revision"],
                "20231101.id/",
                "CC BY-SA 3.0 / GFDL, lihat Wikimedia Terms of Use",
            ),
            ("cambridgeltl/xcopa", None, "id/", "CC BY 4.0"),
        ]:
            info = HfApi().dataset_info(repo, revision=rev, files_metadata=True)
            for f in info.siblings:
                if f.rfilename.startswith(prefix) and f.rfilename.endswith(".parquet"):
                    name = repo.split("/")[1] + "-" + Path(f.rfilename).name
                    files[name] = dict(
                        url=f"https://huggingface.co/datasets/{repo}/resolve/{info.sha}/{f.rfilename}",
                        size=f.size,
                        sha=f.lfs.sha256 if f.lfs else None,
                        license=lic,
                    )
        if sum(n.startswith("wiki") for n in files) != 3 or not all(
            any(n.startswith("xcopa-" + s) for n in files) for s in SPLITS[1:]
        ):
            raise ValueError("Periksa layout sumber HF")
        url = "https://downloads.tatoeba.org/exports/per_language/ind/ind_sentences_detailed.tsv.bz2"
        r = requests.head(url, timeout=30, allow_redirects=True)
        r.raise_for_status()
        files["ind.bz2"] = dict(
            url=url,
            size=int(r.headers["Content-Length"]),
            sha=None,
            license="CC BY 2.0 FR",
        )
        atomic(manifest, files)
    for name, item in files.items():
        path = RAW / name
        if path.exists() and not item["sha"]:
            path.replace(Path(str(path) + ".part"))
        download(item["url"], path, item["size"], item["sha"])
        if not item["sha"]:
            item.update(sha=digest(path), timestamp=time.time())
            atomic(manifest, files)


def batches(iterator, n=512):
    it = iter(iterator)
    while batch := list(islice(it, n)):
        yield batch


def parquet(path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(512, use_threads=False):
        yield from batch.to_pylist()


def xcopa(s):
    for name in sorted(json.loads((RAW / "manifest.json").read_text())):
        if not name.startswith(f"xcopa-{s}"):
            continue
        path = RAW / name
        yield from parquet(path)


PII = {
    "EMAIL": r"\b[\w.+-]+@[\w.-]+\.\w+",
    "ID": r"(?<!\d)\d{16}(?!\d)",
    "PHONE": r"(?<!\d)(?:\+?62|0)8(?:[ -]?\d){7,12}(?!\d)",
    "PRIVATE": r"(?:alamat rumah|rekening|password|api[_ -]?key)\s*[:=]?[^\n]{1,150}|(?<!\d)(?:\d[ -]?){13,19}(?!\d)",
}
WORDS = set(
    "di ke dari dan atau yang dengan oleh untuk sebagai ini itu adalah merupakan dalam saya aku kamu tidak sudah akan juga pada ada karena sebuah dari dia kami mereka kita bisa telah tentang sangat seperti saja lebih ketika".split()
)


def clean(text, src):
    text = unicodedata.normalize("NFC", html.unescape(text))
    text = re.sub(
        r"<[^>]{1,300}>|\[\d+\]|\{\{[^{}]*\}\}|[\x00-\x09\x0b-\x1f]", " ", text
    )
    text = "\n".join(
        dict.fromkeys(" ".join(x.split()) for x in text.splitlines() if x.strip())
    )
    if re.search(
        r"judi online|slot gacor|video porno|bunuh semua|seks anak", text, re.I
    ):
        return ""
    redactions = 0
    for key, pattern in PII.items():
        text, n = re.subn(pattern, f"[{key}]", text, flags=re.I)
        redactions += n
    words = text.casefold().split()
    wiki = src == "wiki"
    if (
        redactions > 3
        or len(words) < (50 if wiki else 4)
        or (not wiki and len(words) > 100)
    ):
        return ""
    if sum(w in WORDS for w in words) < max(1, len(words) * 0.045):
        return ""
    if sum(c.isalpha() for c in text) < len(text) * (0.60 if wiki else 0.55) or sum(
        c.isdigit() for c in text
    ) > 0.25 * len(text):
        return ""
    if sum(map(len, re.findall(r"https?://\S+", text))) > 0.05 * len(text):
        return ""
    if wiki and len(set(zip(words, words[1:], words[2:]))) < len(words) * 0.55:
        return ""
    return text


def key(s):
    return hashlib.blake2b(s.encode(), digest_size=16).hexdigest()


def split(uid):
    n = int(key(str(CFG["seed"]) + uid), 16) % 10000
    return SPLITS[0 if n < 9800 else 1 if n < 9900 else 2]


def database():
    ROOT.mkdir(exist_ok=True)
    db = sqlite3.connect(ROOT / "pipeline.sqlite")
    db.executescript("""
    pragma cache_size=-131072;
    create table if not exists docs(id integer primary key, uid unique, hash unique, part, text, attribution);
    create table if not exists bands(b blob, doc integer,primary key(b,doc)) without rowid;
    create table if not exists progress(src primary key,n);
    """)
    return db


def grams(text, n):
    words = text.casefold().split()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def similar(db, text):
    from datasketch import MinHash

    g = grams(text, 5)
    m = MinHash(num_perm=64, seed=42)
    for batch in batches(sorted(g)):
        m.update_batch([w.encode() for w in batch])
    bands = [bytes([i]) + m.hashvalues[i : i + 4].tobytes() for i in range(0, 64, 4)]
    for (other,) in db.execute(
        "select text from docs where id in (select doc from bands where b in ("
        + ",".join("?" * 16)
        + "))",
        bands,
    ):
        h = grams(other, 5)
        if len(g & h) >= 0.85 * len(g | h):
            return None
    return bands


def ingest(db, src, items, blocked, near=False):
    start = (
        db.execute("select n from progress where src=?", (src,)).fetchone() or [0]
    )[0]
    from tqdm import tqdm

    progress = tqdm(
        islice(items, start, None),
        initial=start,
        total=665622 if src == "wiki" else None,
        desc=src,
        unit="doc",
        disable=None,
    )
    for batch in batches(progress):
        guard()
        with db:
            for uid, raw, credit in batch:
                text = clean(raw, src)
                if not text or (
                    blocked and any(grams(text, n) & blocked for n in (4, 8))
                ):
                    continue
                h = key(" ".join(text.casefold().split()))
                if db.execute("select 1 from docs where hash=?", (h,)).fetchone():
                    continue
                bands = similar(db, text) if near and src == "wiki" else []
                if bands is None:
                    continue
                i = db.execute(
                    "insert into docs(uid,hash,part,text,attribution) values(?,?,?,?,?)",
                    (src + uid, h, split(h), text, credit),
                ).lastrowid
                db.executemany("insert into bands values(?,?)", [(b, i) for b in bands])
            start += len(batch)
            db.execute("insert or replace into progress values(?,?)", (src, start))


def rows(db, s):
    for uid, text in db.execute(
        "select uid,text from docs where part=? order by hash", (s,)
    ):
        yield uid, text


def source_signature():
    return key(digest(RAW / "manifest.json") + digest(Path(__file__)) + str(CFG))


def prepare():
    manifest = RAW / "manifest.json"
    files = json.loads(manifest.read_text())
    if sum(n.startswith("wikipedia-") for n in files) != 3:
        raise ValueError("Manifest")
    for name, item in files.items():
        if digest(RAW / name) != item["sha"]:
            raise ValueError(name)
    db = database()
    signature = source_signature()
    with db:
        db.execute("create table if not exists version(signature primary key)")
        if db.execute(
            "select 1 from version where signature!=?", (signature,)
        ).fetchone():
            raise RuntimeError(
                "Input berubah. Arsipkan data/pipeline.sqlite sebelum membangun ulang"
            )
        db.execute("insert or ignore into version values(?)", (signature,))
    if any(
        sum(1 for x in xcopa(s)) != n for s, n in [("test", 500), ("validation", 100)]
    ):
        raise ValueError("XCOPA tidak lengkap")
    blocked = set()
    for s in SPLITS[1:]:
        for x in xcopa(s):
            for field in ("premise", "choice1", "choice2"):
                blocked.update(grams(x[field], 8 if len(x[field].split()) >= 8 else 4))
    wiki = (
        (str(x["id"]), x["text"], x["url"])
        for p in (RAW / n for n in sorted(files) if n.startswith("wikipedia-"))
        for x in parquet(p)
    )
    ingest(db, "wiki", wiki, blocked, True)
    with bz2.open(RAW / "ind.bz2", "rt") as f:
        ingest(
            db,
            "tatoeba",
            (
                (a[0], a[2], a[3])
                for a in (line.split("\t") for line in f)
                if len(a) >= 4
            ),
            blocked,
        )
    atomic(
        ROOT / "clean.json",
        dict(
            signature=signature,
            read=dict(db.execute("select src,n from progress")),
            accepted=dict(
                db.execute(
                    "select case when uid like 'wiki%' then 'wiki' else 'tatoeba' end src,count(*) from docs group by src"
                )
            ),
            counts=dict(db.execute("select part,count(*) from docs group by part")),
        ),
    )
    db.close()
