import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch diperlukan")
class ModelTest(unittest.TestCase):
    def test_model(self):
        import torch

        from indolm.model import LM

        torch.set_num_threads(1)
        m = LM("21m").eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 20848512)
        x = torch.arange(8)[None]
        with torch.no_grad():
            y, _ = m(x)
            first, cache = m(x[:, :5])
            last, _ = m(x[:, 5:], cache)
            torch.testing.assert_close(y[:, :5], first, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(y[:, 5:], last, atol=1e-5, rtol=1e-4)

    def test_checkpoint_and_shards(self):
        import json
        import os
        import tempfile
        from pathlib import Path

        import numpy as np
        import torch

        from indolm.data import TOK, digest
        from indolm.tokenization import validate
        from indolm.training import Corpus, checkpoint

        with tempfile.TemporaryDirectory(dir=".") as tmp:
            old = os.getcwd()
            os.chdir(tmp)
            try:
                p = Path("latest.pt")
                checkpoint(p, dict(step=1))
                checkpoint(p, dict(step=2))
                self.assertEqual(
                    torch.load("previous.pt", weights_only=True)["step"], 1
                )
                TOK.mkdir(parents=True)
                clean = TOK.parent / "clean.json"
                clean.write_text(json.dumps(dict(counts=dict(train=3))))
                file = TOK.parent / "tokenizer.json"
                file.write_text("{}")
                info = dict(
                    sig=dict(source=digest(clean), sha=digest(file)),
                    files={},
                    docs=2,
                    tokens=1200,
                )
                for i in range(2):
                    name = str(i)
                    a, b = TOK / (name + ".bin"), TOK / (name + ".idx")
                    np.array([1] + [i + 3] * 598 + [2], dtype="<u2").tofile(a)
                    np.array([600 * i], dtype="<u8").tofile(b)
                    info["files"][name] = [digest(a), digest(b)]
                (TOK / "train.json").write_text(json.dumps(info))
                x, y = Corpus("train").batch(1, 1, False, "cpu")
                self.assertEqual(x[0, 87:90].tolist(), [2, 1, 4])
                self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
                with self.assertRaises(ValueError):
                    validate()
            finally:
                os.chdir(old)
