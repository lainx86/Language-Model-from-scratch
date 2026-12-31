import csv
import json
import subprocess
from pathlib import Path


def sensors():
    import psutil

    stats = dict(ram=psutil.Process().memory_info().rss)
    try:
        values = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            text=True,
            timeout=3,
        )
        for k, v in zip(("temperature", "watts", "utilization"), values.split(",")):
            if v.strip().replace(".", "").isdigit():
                stats[k] = float(v)
    except (OSError, subprocess.SubprocessError):
        pass
    return stats


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(x) for x in Path("runs/train.jsonl").read_text().splitlines()]
    dest = Path("reports")
    dest.mkdir(exist_ok=True)
    with (dest / "training.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=sorted(set().union(*(r.keys() for r in rows)))
        )
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(4, 2, figsize=(12, 12))
    for ax, key in zip(
        axes.flat,
        (
            "train_loss",
            "validation",
            "lr",
            "norm",
            "tps",
            "vram",
            "temperature",
            "tokens",
        ),
    ):
        values = [(r["step"], r[key]) for r in rows if key in r]
        if values:
            ax.plot(*zip(*values))
        ax.set_title(key)
    fig.tight_layout()
    fig.savefig(dest / "training.png")
