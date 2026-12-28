"""Checks of the evaluation pipeline. Run with `pytest tests`; no dataset is needed."""
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from src import dataset, models  # noqa: E402
from src.quantum import VQCClassifier  # noqa: E402

TARGETS = np.repeat(np.arange(10), [300, 300, 300, 250, 250, 200, 250, 300, 250, 300])


class FakeEuroSAT(torch.utils.data.Dataset):
    def __init__(self, root, download, transform):
        self.transform, self.targets = transform, TARGETS.tolist()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        pixels = np.random.RandomState(i).randint(0, 256, (64, 64, 3), dtype=np.uint8)
        return self.transform(Image.fromarray(pixels)), self.targets[i]


@pytest.fixture
def hybrid(tmp_path, monkeypatch):
    path = tmp_path / 'backbone.pth'
    torch.save(models.StrongCNN().state_dict(), path)
    monkeypatch.setattr(models, 'CHECKPOINT_PATH', str(path))
    return models.HybridModel(n_qubits=4)


def test_split_is_a_stratified_partition():
    parts = dataset.split_indices(TARGETS)
    assert sorted(sum(parts, [])) == list(range(len(TARGETS)))
    for part, share in zip(parts, (0.70, 0.15, 0.15)):
        counts = np.bincount(TARGETS[part], minlength=10)
        assert np.all(np.abs(counts - share * np.bincount(TARGETS)) <= 1.5)


def test_split_ignores_global_random_state():
    torch.manual_seed(0); np.random.seed(0)
    a = dataset.split_indices(TARGETS)
    models.StrongCNN(); np.random.rand(7)
    assert a == dataset.split_indices(TARGETS)


def test_split_matches_experiments():
    sys.path.insert(0, os.path.join(ROOT, 'experiments', '4class'))
    import common
    expected = common.split_indices(torch.from_numpy(TARGETS))
    for a, b in zip(dataset.split_indices(TARGETS), expected):
        assert a == b.tolist()


def test_only_training_images_are_augmented(monkeypatch):
    monkeypatch.setattr(dataset.datasets, 'EuroSAT', FakeEuroSAT)
    train, val, test = dataset.get_datasets(augment=True)
    plain = FakeEuroSAT(None, None, dataset.get_transforms(augment=False))
    for part in (val, test):
        for k in range(20):
            assert torch.equal(part[k][0], plain[part.indices[k]][0])
    assert not all(torch.equal(train[k][0], plain[train.indices[k]][0]) for k in range(20))


def test_training_leaves_the_frozen_backbone_unchanged(hybrid):
    before = {k: v.clone() for k, v in hybrid.state_dict().items()}
    opt = torch.optim.Adam(hybrid.parameters(), lr=0.01)
    hybrid.train()
    hybrid(torch.randn(8, 3, 64, 64)).sum().backward()
    opt.step()
    after = hybrid.state_dict()
    for k in before:
        if k.startswith(('features', 'fc')):
            assert torch.equal(before[k], after[k]), k
    assert not torch.equal(before['vqc.qlayer.weights'], after['vqc.qlayer.weights'])


def test_missing_backbone_is_reported(monkeypatch):
    monkeypatch.setattr(models, 'CHECKPOINT_PATH', '/nonexistent.pth')
    with pytest.raises(FileNotFoundError, match='02_strong_cnn'):
        models.HybridModel()


@pytest.mark.parametrize('n_qubits, entangler', [(4, 'cnot'), (8, 'cnot'), (16, 'cz')])
def test_batched_circuit_matches_one_image_at_a_time(n_qubits, entangler):
    head = VQCClassifier(n_qubits=n_qubits, entangler=entangler).eval()
    x = torch.randn(6, 256)
    singly = torch.cat([head(x[i:i + 1]) for i in range(6)])
    assert torch.allclose(head(x), singly, atol=1e-6)
