import argparse
import importlib.metadata
import json
import os
import shutil
import sys
from pathlib import Path

from . import data


def doctor():
    ok = True
    print(sys.version, shutil.disk_usage(".").free / data.G, "GiB kosong")
    for line in Path("requirements.in").read_text().splitlines():
        name, version = line.split("==")
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        print(name, actual)
        ok &= actual.split("+")[0] == version
    if not ok:
        raise SystemExit("Jalankan make setup")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("GPU tidak tersedia")
    print(torch.cuda.get_device_name(), torch.version.cuda, torch.cuda.mem_get_info())
    x = torch.randn(128, 128, device="cuda", requires_grad=True)
    (x @ x.T).mean().backward()
    assert torch.isfinite(x.grad).all()
    data.guard()


def main():
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    p = argparse.ArgumentParser()
    p.add_argument(
        "command",
        choices="doctor plan data tokenizer benchmark train evaluate export generate".split(),
    )
    p.add_argument("action", nargs="?")
    p.add_argument(
        "--checkpoint", choices=["best", "latest", "previous", "export"], default="best"
    )
    p.add_argument("--resume", choices=["latest", "previous"])
    p.add_argument("--prompt")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    cmd = args.command
    if cmd == "plan":
        print(json.dumps(data.CFG, indent=2))
        return
    if cmd == "doctor":
        return doctor()
    import fcntl

    lock = open(".pipeline.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from . import tokenization as tok

    if cmd in ("data", "tokenizer"):
        actions = {
            "data": {
                "download": data.acquire,
                "prepare": data.prepare,
                "tokenize": tok.pack,
                "validate": tok.validate,
            },
            "tokenizer": {"train": tok.train, "evaluate": tok.evaluate},
        }
        if args.action not in actions[cmd]:
            p.error(str(list(actions[cmd])))
        data.guard()
        return actions[cmd][args.action]()
    import torch

    from . import inference, training

    torch.manual_seed(data.CFG["seed"])
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if cmd in ("benchmark", "train"):
        if device != "cuda":
            p.error("GPU diperlukan")
        data.guard(6)
        return (
            training.benchmark() if cmd == "benchmark" else training.train(args.resume)
        )
    if cmd == "export":
        return inference.export(args.checkpoint)
    if cmd == "evaluate":
        return inference.evaluate(args.checkpoint, device)
    m, t, _ = inference.restore(args.checkpoint, device)
    while True:
        prompt = args.prompt if args.prompt is not None else input("> ")
        if not prompt:
            break
        print(inference.generate(m, t, prompt, args.temperature, args.max_new_tokens))
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()
