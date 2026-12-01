"""Tests of the revision baselines: partial LoRA sharing, FlexLoRA aggregation, cross-session split."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedpeft.data.store import WindowStore  # noqa: E402
from fedpeft.federated.aggregation import LoRAAccumulator  # noqa: E402
from fedpeft.federated.methods import METHODS  # noqa: E402


def _factors(r=4, d_out=6, d_in=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(r, d_in, generator=g), torch.randn(d_out, r, generator=g)


def test_ffa_lora_averages_only_B_and_is_exact():
    A0, B0 = _factors()
    acc = LoRAAccumulator("lora_naive", A0, B0, scaling=2.0)
    Bs = [_factors(seed=s)[1] for s in (1, 2, 3)]
    for B in Bs:
        acc.add(None, B, 1.0)
    A, B, residual, err = acc.result()
    assert torch.equal(A, A0) and residual is None and err is None
    assert torch.allclose(B, sum(Bs) / 3)
    # with a shared, frozen A the average of the products is exactly avg(B) A
    assert torch.allclose(B @ A, sum(b @ A0 for b in Bs) / 3, atol=1e-5)


def test_fedsa_lora_averages_only_A():
    A0, B0 = _factors()
    acc = LoRAAccumulator("lora_naive", A0, B0, scaling=2.0)
    As = [_factors(seed=s)[0] for s in (4, 5)]
    acc.add(As[0], None, 1.0)
    acc.add(As[1], None, 3.0)
    A, B, residual, _ = acc.result()
    assert torch.equal(B, B0) and residual is None
    assert torch.allclose(A, (As[0] + 3 * As[1]) / 4)


def test_flexlora_is_the_truncated_mean_product_without_residual():
    A0, B0 = _factors(r=4)
    acc = LoRAAccumulator("flexlora", A0, B0, scaling=2.0)
    prods = []
    for s, r in ((1, 2), (2, 4)):                   # heterogeneous ranks 2 and 4
        A, B = _factors(r=r, seed=s)
        acc.add(A, B, 1.0)
        prods.append(B @ A)
    A, B, residual, _ = acc.result()
    assert residual is None and A.shape == (4, 5) and B.shape == (6, 4)
    mean = sum(prods) / 2
    U, S, Vh = torch.linalg.svd(mean)
    best = (U[:, :4] * S[:4]) @ Vh[:4]
    assert torch.allclose(B @ A, best, atol=1e-4)    # the best rank-4 approximation, nothing folded into W0


def test_revision_methods_are_well_formed():
    for name in ("v5_full", "v5_frozen", "fedbn", "fedrep", "fedproto", "flexlora", "v5_flexlora",
                 "fedsa_lora", "ffa_lora", "v0_q8", "v0_topk", "v0_last", "v1_norm"):
        m = METHODS[name]
        assert m.federated <= m.trainable | {"norm_stats"}, name
        assert not (m.federated & m.local), name     # a role is either shared or kept on the device


def _store(y, t, seg, spacing=1000.0):
    st = WindowStore.__new__(WindowStore)
    st.y = torch.as_tensor(y)
    st.t_ms = np.asarray(t, dtype=np.int64)
    st.seg = np.asarray(seg)
    st.spacing_ms = spacing
    st.slices = {"u": (0, len(y))}
    st.device = torch.device("cpu")
    return st


def test_bout_split_holds_out_whole_later_bouts():
    # class 0 in two bouts (rows 0-3, 8-11), class 1 in one bout (rows 4-7)
    y = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]
    t = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 60000, 61000, 62000, 63000]
    st = _store(y, t, [0] * 12)
    bouts = st.bouts("u")
    assert len(set(bouts[:4])) == 1 and bouts[8] != bouts[0]
    train, test = st.user_class_bout_split("u", 0.2)
    assert test.tolist() == [8, 9, 10, 11]                # the whole second bout of class 0
    assert sorted(train.tolist()) == [0, 1, 2, 3, 4, 5, 6, 7]   # class 1 (one bout) trains only
    # no test window shares a bout with a training window
    assert not set(bouts[test.numpy()]) & set(bouts[train.numpy()])
