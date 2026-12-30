import cv2
import numpy as np
import pytest
import torch
from torch import nn
import training
from geometry_gap import analyse_image, compute_symmetry_profile
from evaluate import split_memberships


def test_symmetry_does_not_depend_on_integer_arithmetic():
    image = np.random.default_rng(42).integers(0, 256, (40, 100), dtype=np.uint8)
    np.testing.assert_allclose(compute_symmetry_profile(image), compute_symmetry_profile(image.astype(float)))


def test_blank_image_abstains_instead_of_claiming_open(tmp_path):
    path = tmp_path/'blank.png'
    cv2.imwrite(str(path), np.full((100, 100, 3), 127, dtype=np.uint8))
    result = analyse_image(path, tmp_path/'visuals', None, save_visuals=False)
    assert result.decision == 'ambiguous'
    assert not (tmp_path/'visuals').exists()


def test_personal_photos_remain_external_even_with_only_one_class():
    assert split_memberships(['open', 'open'], 'personal') == {0: 'external', 1: 'external'}


@pytest.mark.parametrize('first_accuracy', [1., 0.])
def test_best_epoch_weights_do_not_drift_after_later_updates(monkeypatch, first_accuracy):
    model = nn.Linear(1, 1, bias=False)
    epoch = 0
    def fake_epoch(model, loader, criterion, optimizer=None):
        nonlocal epoch
        if optimizer is not None:
            epoch += 1
            with torch.no_grad(): model.weight.fill_(epoch)
        return training.EpochMetrics(loss=1., accuracy=first_accuracy if epoch == 1 else 0.)
    monkeypatch.setattr(training, 'run_epoch', fake_epoch)
    scheduler = type('Scheduler', (), {'step': lambda self: None})()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    restored, _, best = training.train_model(model, {'train':None,'val':None}, None, optimizer, scheduler,
                                             num_epochs=3, patience=2)
    assert restored.weight.item() == 1.
    assert best == first_accuracy
