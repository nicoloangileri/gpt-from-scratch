"""The HL-Gauss loss and the two-arm run that tests it."""
import struct

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.chess_data import (ACTION_OFFSET, PROB_SCALE, prepare_chessbench, win_prob_to_bucket)
from src.train_chess import ActionValueStream, hl_gauss_loss, hl_gauss_targets
from tests.test_resume import _fake_packed_dataset, _train


def _centres(k=64):
    return (torch.arange(k) + 0.5) / k


def test_targets_are_distributions_centred_on_the_value():
    p = torch.tensor([0.0, 0.003, 0.25, 0.5, 0.777, 1.0])
    q = hl_gauss_targets(p, 64, 0.75)
    assert torch.allclose(q.sum(-1), torch.ones(len(p)), atol=1e-5) and (q >= 0).all()
    inside = slice(2, 5)                  # away from the edges the mean is the value itself
    assert torch.allclose((q @ _centres())[inside], p[inside], atol=1e-3)
    assert q.argmax(-1).tolist()[0] == 0 and q.argmax(-1).tolist()[-1] == 63


def test_a_narrow_normal_is_the_one_hot_loss():
    """As sigma goes to zero the target is the bucket, and the loss is cross-entropy."""
    torch.manual_seed(0)
    logits = torch.randn(200, 64)
    p = (torch.randint(0, 64, (200,)) + 0.3) / 64
    y = torch.from_numpy(win_prob_to_bucket(p.double().numpy(), 64).astype(np.int64))
    assert hl_gauss_loss(logits, p, 1e-3).item() == pytest.approx(
        F.cross_entropy(logits, y).item(), abs=1e-5)


def test_a_near_miss_costs_less_than_a_far_one():
    p = torch.tensor([32.5 / 64])
    def guess(bucket):
        logits = torch.zeros(1, 64)
        logits[0, bucket] = 6.0
        return hl_gauss_loss(logits, p, 0.75).item()
    assert guess(32) < guess(33) < guess(34) < guess(45)
    assert guess(45) == pytest.approx(guess(10), abs=1e-5)


def _bag(path, records):
    body = b""
    for fen, move, prob in records:
        body += bytes([len(fen)]) + fen.encode() + bytes([len(move)]) + move.encode()
        body += struct.pack(">d", prob)
    path.write_bytes(body + struct.pack("<Q", len(body)))


def test_packed_probs_match_their_rows(tmp_path):
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    probs = [0.0, 0.123456, 0.5, 0.987654, 1.0]
    _bag(tmp_path / "a.bag", [(fen, m, p) for m, p in
                              zip(("e2e4", "d2d4", "g1f3", "a2a3", "h2h4"), probs)])
    prepare_chessbench([tmp_path / "a.bag"], tmp_path / "p", val_records=0, keep_probs=True)
    stored = np.fromfile(tmp_path / "p" / "train_probs.bin", dtype=np.uint16) / PROB_SCALE
    assert np.allclose(stored, probs, atol=1 / PROB_SCALE)
    prepare_chessbench([tmp_path / "a.bag"], tmp_path / "q", val_records=0)
    assert not (tmp_path / "q" / "train_probs.bin").exists()      # off unless asked for


def _with_probs(d):
    for split in ("train", "val"):
        b = np.fromfile(d / f"{split}_buckets.bin", dtype=np.uint8)
        np.rint((b + 0.5) / 64 * PROB_SCALE).astype(np.uint16).tofile(d / f"{split}_probs.bin")


@pytest.mark.parametrize("parts", [1, 2])
def test_both_losses_see_the_same_batches(tmp_path, parts):
    for i in range(parts):
        (tmp_path / f"s{i}").mkdir()
        _fake_packed_dataset(tmp_path / f"s{i}")
        _with_probs(tmp_path / f"s{i}")
    batches = []
    for probs in (False, True):
        torch.manual_seed(5)
        batches.append(ActionValueStream(tmp_path, "train", probs=probs).batch(64, "cpu"))
    (x, y), (x2, y2, p) = batches
    assert torch.equal(x, x2) and torch.equal(y, y2) and (x[:, -1] >= ACTION_OFFSET).all()
    assert torch.equal((p * 64).long(), y)                        # each p belongs to its row


def test_the_loss_option_changes_training_and_nothing_before_it(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _fake_packed_dataset(data)
    _with_probs(data)
    ce = _train(data, tmp_path / "ce").stdout
    hl = _train(data, tmp_path / "hl", "--loss", "hl_gauss").stdout
    default = torch.load(tmp_path / "ce" / "last.pt", weights_only=False)
    other = torch.load(tmp_path / "hl" / "last.pt", weights_only=False)
    assert "HL-Gauss loss, sigma 0.75" in hl and "HL-Gauss" not in ce
    line = lambda t: next(l for l in t.splitlines() if l.startswith("step      0")).rsplit("|", 1)[0]  # noqa: E731
    assert line(ce) == line(hl)                                   # same weights, same batches
    assert torch.equal(default["rng"], other["rng"])
    assert any(not torch.equal(v, other["model"][k]) for k, v in default["model"].items())
