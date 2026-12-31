import json

from .data import CFG, ROOT, SPLITS, TOK, atomic, database, digest, guard, rows

FILE = ROOT / "tokenizer.json"
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>", "<|user|>", "<|assistant|>"]


def load():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(FILE))


def texts(db):
    left = CFG["sample_mib"] * 2**20
    for i, (_, text) in enumerate(rows(db, "train")):
        if i % 512 == 0:
            guard()
        left -= len(text.encode())
        if left < 0:
            break
        yield text


def train():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    import sqlite3

    # Tokenizers may consume the iterator on a worker. Only this iterator
    # reads the connection, and the database is opened in read-only mode.
    db = sqlite3.connect(
        "file:data/pipeline.sqlite?mode=ro", uri=True, check_same_thread=False
    )
    source = digest(ROOT / "clean.json")
    marker = ROOT / "bpe.json"
    if (
        marker.exists()
        and FILE.exists()
        and json.loads(marker.read_text()) == dict(source=source, sha=digest(FILE))
    ):
        db.close()
        return evaluate()
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(
        texts(db),
        trainer=trainers.BpeTrainer(
            vocab_size=CFG["vocab"],
            min_frequency=5,
            special_tokens=SPECIAL,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    if t.get_vocab_size() != CFG["vocab"]:
        raise ValueError("Vocabulary kurang")
    tmp = FILE.with_suffix(".part")
    t.save(str(tmp))
    tmp.replace(FILE)
    db.close()
    atomic(ROOT / "bpe.json", dict(source=source, sha=digest(FILE)))
    evaluate()


def evaluate():
    t = load()
    db = database()
    n = w = b = 0
    for _, text in rows(db, "validation"):
        ids = t.encode(text).ids
        if t.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("Round trip")
        n += len(ids)
        b += len(text.encode())
        w += len(text.split())
    db.close()
    atomic(ROOT / "fertility.json", dict(tokens_per_word=n / w, bytes_per_token=b / n))


def pack():
    import numpy as np

    t = load()
    db = database()
    sig = dict(source=digest(ROOT / "clean.json"), sha=digest(FILE))
    if sig != json.loads((ROOT / "bpe.json").read_text()):
        raise ValueError("Tokenizer usang")
    TOK.mkdir(exist_ok=True)
    for s in SPLITS:
        path = TOK / (s + ".json")
        state = (
            json.loads(path.read_text())
            if path.exists()
            else dict(sig=sig, docs=0, tokens=0, bytes=0, files={})
        )
        if state["sig"] != sig:
            raise ValueError("Arsipkan data/tokenized sebelum membangun ulang")
        from itertools import islice

        stream = islice(rows(db, s), state["docs"], None)
        while True:
            guard()
            name = f"{s}-{len(state['files']):05d}"
            count = 0
            with (
                (TOK / (name + ".bin")).open("wb") as out,
                (TOK / (name + ".idx")).open("wb") as idx,
            ):
                for uid, text in stream:
                    ids = [1] + t.encode(text).ids + [2]
                    idx.write(state["tokens"].to_bytes(8, "little"))
                    out.write(np.asarray(ids, dtype="<u2").tobytes())
                    state["docs"] += 1
                    state["bytes"] += len(text.encode())
                    state["tokens"] += len(ids)
                    count += len(ids)
                    if count >= 2**25:
                        break
            if not count:
                for ext in (".bin", ".idx"):
                    (TOK / (name + ext)).unlink()
                break
            state["files"][name] = [
                digest(TOK / (name + ext)) for ext in (".bin", ".idx")
            ]
            atomic(path, state)
    db.close()


def validate():
    import numpy as np

    for s in SPLITS:
        info = json.loads((TOK / (s + ".json")).read_text())
        if info["sig"] != dict(source=digest(ROOT / "clean.json"), sha=digest(FILE)):
            raise ValueError("Dataset usang")
        total = docs = 0
        for name, hashes in info["files"].items():
            p, i = [TOK / (name + ext) for ext in (".bin", ".idx")]
            if [digest(p), digest(i)] != hashes:
                raise ValueError(name)
            ids = np.memmap(p, dtype="<u2", mode="r")
            offsets = np.fromfile(i, dtype="<u8")
            if (
                ids.max() >= CFG["vocab"]
                or not (ids[offsets - total] == 1).all()
                or ids[-1] != 2
            ):
                raise ValueError(name)
            total += len(ids)
            docs += len(offsets)
        if (
            docs != json.loads((ROOT / "clean.json").read_text())["counts"][s]
            or total != info["tokens"]
            or docs != info["docs"]
            or total < 513
        ):
            raise ValueError(s)
        print(s, docs, total)
    from .data import source_signature

    if json.loads((ROOT / "clean.json").read_text())["signature"] != source_signature():
        raise ValueError("Korpus usang")
