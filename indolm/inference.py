import json
import math
import shutil
from pathlib import Path

import torch

from .data import CFG, atomic, xcopa
from .model import LM
from .tokenization import FILE, load
from .training import RUN, Clock, Corpus, score, signature

DEST = Path("artifacts/exports")
DEFAULT = dict(
    temperature=0.8, top_k=50, top_p=0.9, repetition_penalty=1.1, max_new_tokens=128
)


def restore(checkpoint, device):
    if checkpoint == "export":
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        name = json.loads((DEST / "config.json").read_text())["name"]
        weights = load_file(DEST / "model.safetensors")
        t = Tokenizer.from_file(str(DEST / "tokenizer.json"))
    else:
        obj = torch.load(
            RUN / (checkpoint + ".pt"), weights_only=True, map_location="cpu"
        )
        if signature() != obj["plan"]["signature"]:
            raise ValueError("Checkpoint tidak cocok")
        name = obj["plan"]["name"]
        weights = obj["model"]
        t = load()
    m = LM(name, t.get_vocab_size())
    m.load_state_dict(weights)
    return m.to(device).eval(), t, name


def export(checkpoint):
    from safetensors.torch import save_file

    m, t, name = restore(checkpoint, "cpu")
    DEST.mkdir(parents=True, exist_ok=True)
    save_file(m.state_dict(), DEST / "model.safetensors")
    shutil.copy(FILE, DEST / "tokenizer.json")
    atomic(
        DEST / "config.json",
        dict(
            name=name,
            dimensions=CFG["models"][name],
            context=CFG["context"],
            vocab=t.get_vocab_size(),
        ),
    )
    atomic(DEST / "generation_config.json", DEFAULT)
    (DEST / "model_card.md").write_text(
        f"# IndoLM {name}\nModel dasar pribadi. Wikipedia Indonesia dan Tatoeba. Dapat menghasilkan informasi salah. Lihat data/raw/manifest.json untuk sumber dan lisensi.\n"
    )
    if (RUN / "evaluation.json").exists():
        shutil.copy(RUN / "evaluation.json", DEST / "evaluation_report.json")


@torch.inference_mode()
def generate(m, t, prompt, temperature=0.8, max_new_tokens=128):
    ids = [1] + t.encode(prompt).ids
    if len(ids) >= CFG["context"] or temperature < 0:
        raise ValueError("Prompt atau temperatur tidak valid")
    device = next(m.parameters()).device
    x = torch.tensor([ids], device=device)
    cache = None
    for _ in range(min(max_new_tokens, CFG["context"] - len(ids))):
        logits, cache = m(x, cache)
        z = logits[0, -1]
        z[[0, 1, 3, 4, 5]] = -torch.inf
        seen = list(set(ids))
        z[seen] = torch.where(z[seen] > 0, z[seen] / 1.1, z[seen] * 1.1)
        if temperature:
            top, idx = z.topk(50)
            prob = (top / temperature).softmax(0)
            prob[prob.cumsum(0) - prob >= 0.9] = 0
            token = idx[torch.multinomial(prob, 1)].item()
        else:
            token = z.argmax().item()
        if token == 2:
            break
        ids.append(token)
        x = torch.tensor([[token]], device=device)
    return t.decode(ids)


@torch.inference_mode()
def evaluate(checkpoint, device):
    clock = Clock("evaluation", 3) if device == "cuda" else None
    m, t, name = restore(checkpoint, device)
    corpus = Corpus("test")
    value = score(m, corpus, 2, device=device, clock=clock)
    m.eval()
    correct = total = 0

    def likelihood(prefix, choice):
        p = [1] + t.encode(prefix).ids
        y = t.encode(" " + choice).ids
        x = torch.tensor([p + y], device=device)
        scores = m(x[:, :-1])[0][0, len(p) - 1 :]
        return -torch.nn.functional.cross_entropy(scores, x[0, len(p) :]).item()

    for row in xcopa("test"):
        if clock:
            clock.check()
        prefix = row["premise"].rstrip(".") + (
            " karena" if row["question"] == "cause" else " sehingga"
        )
        pred = int(
            likelihood(prefix, row["choice2"]) > likelihood(prefix, row["choice1"])
        )
        correct += pred == row["label"]
        total += 1
    if total != 500:
        raise ValueError("XCOPA tidak lengkap")
    p = correct / total
    margin = 1.96 * math.sqrt(p * (1 - p) / total)
    report = dict(
        name=name,
        loss=value,
        perplexity=math.exp(value),
        approx_bpb=value
        * corpus.blocks
        * CFG["context"]
        / corpus.info["bytes"]
        / math.log(2),
        xcopa=p,
        ci95=[max(0, p - margin), min(1, p + margin)],
    )
    from .probes import pairs, prompts

    grammar = []
    for prefix, good, bad in pairs():
        if clock:
            clock.check()
        grammar.append(likelihood(prefix, good) > likelihood(prefix, bad))
    report["grammar"] = sum(grammar) / len(grammar)
    samples = []
    for prompt in prompts():
        if clock:
            clock.check()
        result = generate(m, t, prompt, max_new_tokens=64)
        words = result[len(prompt) :].split()
        diversity = {}
        for n in (2, 3):
            grams = list(zip(*(words[i:] for i in range(n))))
            diversity[str(n)] = len(set(grams)) / max(1, len(grams))
        samples.append(
            dict(
                prompt=prompt,
                result=result,
                distinct=diversity,
                repeated_trigrams=1 - diversity["3"] if len(words) > 2 else 0,
            )
        )
    atomic(RUN / "samples.json", samples)
    atomic(RUN / "evaluation.json", report)
    print(report)
    if clock:
        clock.check(True)
