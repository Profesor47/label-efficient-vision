import numpy as np
import pytest
import torch
import torch.nn.functional as F

from levision.cnn import SmallResNet, augment, n_steps
from levision.data import sample_per_class
from levision.probe import LinearProbe, WeightedKNN, budget_subset, train_val_split

LABELS = np.repeat(np.arange(10), 60)


def test_sample_per_class_is_balanced_and_deterministic():
    a = sample_per_class(LABELS, 7, seed=1)
    assert np.bincount(LABELS[a]).tolist() == [7] * 10
    assert np.array_equal(a, sample_per_class(LABELS, 7, seed=1))
    assert not np.array_equal(a, sample_per_class(LABELS, 7, seed=2))
    with pytest.raises(ValueError):
        sample_per_class(LABELS, 61, seed=0)


def test_labelled_subsets_never_touch_the_validation_split():
    pool, val = train_val_split(LABELS, val_per_class=20, seed=0)
    assert len(np.intersect1d(pool, val)) == 0 and len(pool) + len(val) == len(LABELS)
    for k in (1, 10, 40):
        idx = budget_subset(LABELS, pool, k, seed=3)
        assert np.isin(idx, pool).all()
        assert np.bincount(LABELS[idx]).tolist() == [k] * 10


def _blobs(n_per=30, d=16, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(10, d)) * 5
    y = np.repeat(np.arange(10), n_per)
    return centres[y] + rng.normal(size=(len(y), d)), y


def test_probes_separate_clean_clusters():
    x, y = _blobs()
    xt, yt = _blobs(seed=1)
    xt = xt - xt.mean(0) + x.mean(0)
    assert (LinearProbe(1.0).fit(x, y).predict(x) == y).mean() == 1.0
    assert (WeightedKNN(5).fit(x, y).predict(x) == y).mean() == 1.0


def test_knn_handles_fewer_examples_than_k():
    x, y = _blobs(n_per=1)
    pred = WeightedKNN(20).fit(x, y).predict(x)
    assert (pred == y).all()


def test_knn_neighbours_are_sorted_by_similarity():
    x, y = _blobs()
    nn, sim = WeightedKNN().fit(x, y).neighbours(x[:4], k=5)
    assert (np.diff(sim, axis=1) <= 1e-6).all()
    assert (nn[:, 0] == np.arange(4)).all()  # each point is its own nearest neighbour


def test_augment_returns_shifted_or_flipped_crops():
    x = torch.randn(8, 3, 32, 32)
    out = augment(x, torch.Generator().manual_seed(0))
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    for n in range(8):
        windows = [xp[n, :, i:i + 32, j:j + 32] for i in range(9) for j in range(9)]
        assert any(torch.equal(out[n], w) or torch.equal(out[n], w.flip(2)) for w in windows)


def test_resnet_shapes_and_step_schedule():
    m = SmallResNet()
    assert m(torch.randn(2, 3, 32, 32)).shape == (2, 10)
    assert n_steps(10, 10) == 400            # floor for tiny subsets
    assert n_steps(45000, 128) == 6000       # cap for the full set
    assert n_steps(5000, 128) == 50 * 40
