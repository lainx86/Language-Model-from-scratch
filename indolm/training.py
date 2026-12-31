import gc
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import CFG, TOK, G, atomic, digest, guard
from .model import LM
from .report import sensors
from .tokenization import FILE, validate

RUN = Path("runs")
B = CFG["batch_tokens"]
T = CFG["context"]


class Corpus:
    def __init__(self, s):
        self.info = json.loads((TOK / (s + ".json")).read_text())
        self.shards = [
            np.memmap(TOK / (n + ".bin"), mode="r", dtype="<u2")
            for n in self.info["files"]
        ]
        self.ends = np.cumsum([len(a) for a in self.shards])
        self.blocks = (int(self.ends[-1]) - 1) // T
        self.epoch = None

    def batch(self, start, n, shuffle=True, device="cuda"):
        out = []
        for block in range(start, start + n):
            epoch, i = divmod(block, self.blocks)
            if shuffle:
                if epoch != self.epoch:
                    self.order = np.random.default_rng(CFG["seed"] + epoch).permutation(
                        self.blocks
                    )
                    self.epoch = epoch
                i = int(self.order[i])
            pos = i * T
            j = int(self.ends.searchsorted(pos, side="right"))
            a = self.shards[j]
            offset = pos + len(a) - int(self.ends[j])
            seq = a[offset : offset + T + 1]
            if len(seq) < T + 1:
                seq = np.concatenate([seq, self.shards[j + 1][: T + 1 - len(seq)]])
            out.append(seq)
        x = torch.as_tensor(np.stack(out).astype("int64"), device=device)
        return x[:, :-1], x[:, 1:]


def precision():
    return (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )


def loss(model, pair):
    x, y = pair
    with torch.autocast("cuda", dtype=precision(), enabled=x.is_cuda):
        logits, _ = model(x)
        return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.no_grad()
def score(model, corpus, micro, limit=None, device="cuda", clock=None):
    model.eval()
    n = min(limit or corpus.blocks, corpus.blocks)
    result = 0.0
    for i in range(0, n, micro):
        if clock and i % 64 == 0:
            clock.check()
        size = min(micro, n - i)
        result += loss(model, corpus.batch(i, size, False, device)).item() * size
    model.train()
    return result / n


class Clock:
    def __init__(self, stage, limit):
        self.path = RUN / "hours.json"
        self.used = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.stage = stage
        self.limit = limit
        self.start = time.monotonic()
        self.written = 0

    def check(self, force=False):
        delta = time.monotonic() - self.start
        h = self.used.get(self.stage, 0) + delta / 3600
        total = sum(self.used.values()) + delta / 3600
        if force or delta - self.written >= 10:
            self.written = delta
            atomic(self.path, {**self.used, self.stage: h})
        if not force and (h >= self.limit or total >= CFG["gpu_hours"]):
            raise TimeoutError("Anggaran GPU habis")
        if not force:
            guard(6)
            if (
                torch.cuda.is_available()
                and torch.cuda.mem_get_info()[0] < CFG["reserve_gib"] * G
            ):
                raise torch.cuda.OutOfMemoryError("Cadangan VRAM")


def engine(name):
    torch.manual_seed(CFG["seed"])
    m = LM(name, CFG["vocab"]).cuda()
    params = [
        dict(
            params=[p for p in m.parameters() if (p.ndim > 1) == decay],
            weight_decay=0.1 if decay else 0.0,
        )
        for decay in (True, False)
    ]
    opt = torch.optim.AdamW(params, lr=CFG["lr"], betas=(0.9, 0.95), fused=True)
    return m, opt, torch.amp.GradScaler("cuda", enabled=precision() == torch.float16)


def update(m, opt, scaler, data, micro, step):
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device="cuda")
    for i in range(0, B // T, micro):
        value = loss(m, data.batch(step * (B // T) + i, micro)) * (micro * T / B)
        total += value.detach()
        scaler.scale(value).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if not torch.isfinite(total) or (
        not scaler.is_enabled() and not torch.isfinite(norm)
    ):
        raise FloatingPointError("Loss/gradient")
    scaler.step(opt)
    scaler.update()
    return total.item(), norm.item()


def trial(name, micro, data, clock, pilot=False):
    print(
        "Pilot 30 menit" if pilot else "Uji singkat",
        name,
        "micro-batch",
        micro,
        precision(),
        flush=True,
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m, opt, scaler = engine(name)
    for step in range(10):
        clock.check()
        update(m, opt, scaler, data, micro, step)
    torch.cuda.synchronize()
    start = time.monotonic()
    i = 0
    last_log = start
    while i < 30 or (pilot and time.monotonic() - start < 1790):
        clock.check()
        value, norm = update(m, opt, scaler, data, micro, 10 + i)
        i += 1
        if pilot and (i == 1 or time.monotonic() - last_log >= 30):
            last_log = time.monotonic()
            sample = dict(
                name=name,
                micro=micro,
                step=i,
                seconds=round(last_log - start, 1),
                tps=round(B * i / (last_log - start)),
                loss=value,
                norm=norm,
                peak_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                **sensors(),
            )
            print(sample, flush=True)
            with (RUN / "thermal.jsonl").open("a") as f:
                print(json.dumps(sample), file=f)
        free, _ = torch.cuda.mem_get_info()
        if free < CFG["reserve_gib"] * G:
            raise torch.cuda.OutOfMemoryError("Cadangan VRAM")
    torch.cuda.synchronize()
    rate = B * i / (time.monotonic() - start)
    result = dict(
        name=name,
        dtype=str(precision()),
        micro=micro,
        tps=rate,
        loss=value,
        norm=norm,
        peak=torch.cuda.max_memory_reserved(),
        allocated=torch.cuda.max_memory_allocated(),
    )
    if pilot:
        result["validation"] = score(m, Corpus("validation"), micro, 512, clock=clock)
    return result


def signature():
    return [
        digest(FILE),
        digest(Path(__file__)),
        digest(Path(__file__).with_name("model.py")),
        CFG,
    ] + [digest(TOK / (s + ".json")) for s in ("train", "validation", "test")]


def benchmark():
    (RUN / "recommendation.json").unlink(missing_ok=True)
    validate()
    data = Corpus("train")
    RUN.mkdir(parents=True, exist_ok=True)
    clock = Clock("benchmark", 2)
    stats = []
    try:
        for name, minimum, target, options in [
            ("42m", 200, 800, [2, 4, 8]),
            ("21m", 100, 400, [2, 4, 8, 16]),
            ("13m", 0, 250, [4, 8]),
        ]:
            if data.blocks * T < minimum * 10**6:
                continue
            candidates = []
            for micro in options:
                gc.collect()
                try:
                    r = trial(name, micro, data, clock)
                except torch.cuda.OutOfMemoryError:
                    print("Batas VRAM", name, micro, flush=True)
                    break
                print(r, flush=True)
                candidates.append(r)
                stats.append(r)
                atomic(RUN / "trials.json", stats)
            if not candidates:
                continue
            best = max(x["tps"] for x in candidates)
            pick = min(
                (x for x in candidates if x["tps"] >= 0.97 * best),
                key=lambda x: x["peak"],
            )
            target = min(target * 10**6, CFG["epochs"] * data.blocks * T)
            if best * 83 * 3600 < target and name != "13m":
                continue
            r = trial(name, pick["micro"], data, clock, True)
            capacity = int(r["tps"] * 83 * 3600)
            if capacity < target and name != "13m":
                continue
            r.update(steps=min(capacity, target) // B, signature=signature())
            atomic(RUN / "recommendation.json", r)
            print(r)
            return
        raise RuntimeError("Tidak ada kandidat stabil")
    finally:
        clock.check(True)


def lr(i, n):
    warm = max(1, int(0.03 * n))
    return CFG["lr"] * (
        (i + 1) / warm
        if i < warm
        else 0.1 + 0.45 * (1 + math.cos(math.pi * (i - warm) / max(1, n - warm - 1)))
    )


def checkpoint(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if path.name == "latest.pt" and path.exists():
        path.replace(path.with_name("previous.pt"))
    tmp.replace(path)


def train(resume):
    validate()
    plan = json.loads((RUN / "recommendation.json").read_text())
    if signature() != plan["signature"]:
        raise ValueError("Benchmark usang")
    clock = Clock("train", 95)
    name, micro, n = plan["name"], plan["micro"], plan["steps"]
    data, val = Corpus("train"), Corpus("validation")
    m, opt, scaler = engine(name)
    i = stale = 0
    best = best_sample = float("inf")
    latest = RUN / "latest.pt"
    if resume:
        state = torch.load(
            RUN / (resume + ".pt"), map_location="cpu", weights_only=True
        )
        if state["plan"] != plan:
            raise ValueError("Checkpoint tidak cocok")
        for obj, k in [(m, "model"), (opt, "optimizer"), (scaler, "scaler")]:
            obj.load_state_dict(state[k])
        i, best, stale, best_sample = [
            state[k] for k in ("step", "best", "stale", "best_sample")
        ]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        del state
        if resume == "previous" and latest.exists():
            latest.replace(RUN / "superseded.pt")
    elif latest.exists():
        raise FileExistsError("Gunakan --resume latest")

    def save(path):
        checkpoint(
            path,
            dict(
                plan=plan,
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                step=i,
                tokens=i * B,
                best=best,
                stale=stale,
                best_sample=best_sample,
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
        )

    stop = False

    def interrupt(*args):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    saved = start = time.monotonic()
    initial = i
    try:
        while i < n and not stop:
            clock.check()
            for g in opt.param_groups:
                g["lr"] = lr(i, n)
            value, norm = update(m, opt, scaler, data, micro, i)
            i += 1
            log = dict(
                step=i,
                tokens=i * B,
                train_loss=value,
                norm=norm,
                lr=g["lr"],
                tps=(i - initial) * B / (time.monotonic() - start),
                vram=torch.cuda.max_memory_reserved(),
            )
            if i % 500 == 0:
                v = score(m, val, micro, 512, clock=clock)
                log["validation"] = v
                stale = 0 if v < best_sample - 0.002 else stale + 1
                best_sample = min(best_sample, v)
            epoch = data.blocks * T
            if i == n or i * B // epoch != (i - 1) * B // epoch or stale >= 5:
                full = score(m, val, micro, clock=clock)
                log["full"] = full
                if full < best:
                    best = full
                    stale = 0
                    save(RUN / "best.pt")
                elif stale >= 5:
                    stop = True
            if i % 10 == 0 or "full" in log:
                log.update(sensors())
                log.update(eta_seconds=(n - i) * B / log["tps"])
                print(log, flush=True)
                with (RUN / "train.jsonl").open("a") as f:
                    print(json.dumps(log), file=f)
            if time.monotonic() - saved >= 1800:
                save(latest)
                saved = time.monotonic()
    except (TimeoutError, MemoryError, torch.cuda.OutOfMemoryError):
        save(latest)
        raise
    finally:
        clock.check(True)
    save(latest)
