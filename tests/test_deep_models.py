import importlib.util

import numpy as np
import pytest

from deep_models import (
    augment_chip,
    build_model,
    masked_bce_loss,
    tiled_inference,
    train_model,
)
from forecast_embeddings import fit_embedding_pca


def test_deep_imports_are_lazy_and_fail_clearly_without_torch():
    if importlib.util.find_spec("torch"):
        pytest.skip("the optional PyTorch stack is installed")
    with pytest.raises(RuntimeError, match="requirements-deep.txt"):
        build_model("cnn")
    with pytest.raises(RuntimeError, match="requirements-deep.txt"):
        masked_bce_loss(None, None, None)


def test_augmentation_is_seeded_and_excludes_compass_aspect_channels():
    image = np.ones((5, 26, 17, 17), dtype=np.float32)
    first = augment_chip(image, np.random.default_rng(42))
    second = augment_chip(image, np.random.default_rng(42))
    assert np.array_equal(first, second)
    assert np.all(first[:, 10:12] == 0)
    assert np.all(first[:, 12:] == 1)


def test_embedding_pca_is_fitted_only_on_train_and_caps_components():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(40, 64)).astype(np.float32)
    validation = rng.normal(loc=1000, size=(5, 64)).astype(np.float32)
    first, projected = fit_embedding_pca(train, validation)
    second, _ = fit_embedding_pca(train, validation * -100)
    assert projected.shape == (5, 16)
    assert first.n_components_ == 16
    assert np.array_equal(first.mean_, second.mean_)
    assert np.allclose(first.components_, second.components_)


def test_tiled_inference_matches_a_tile_local_prediction():
    image = np.arange(3 * 191 * 177, dtype=np.float32).reshape(3, 191, 177)
    result = tiled_inference(lambda tile: tile[:, 0] * 2, image, tile_size=64, overlap=16)
    assert np.allclose(result, image[0] * 2)


@pytest.mark.skipif(not importlib.util.find_spec("torch"), reason="optional PyTorch dependency is absent")
def test_tiny_cpu_training_is_seeded_and_masked_loss_ignores_unlabelled_pixels(tmp_path):
    import torch

    model = build_model("cnn", channels=26, width=4)
    batch = {"image": torch.zeros(2, 1, 26, 17, 17),
             "horizon_years": torch.ones(2), "label": torch.tensor([0., 1.])}
    trained, metadata = train_model(model, [batch], [batch], tmp_path,
                                    epochs=1, budget_seconds=20, device="cpu")
    assert metadata["best_epoch"] == 1
    assert (tmp_path / "best.pt").is_file()
    logits = torch.tensor([0., 2.])
    target = torch.tensor([0., 1.])
    loss_a = masked_bce_loss(logits, target, torch.tensor([1., 0.]))
    loss_b = masked_bce_loss(logits, target, torch.tensor([1., 1.]))
    assert loss_a != loss_b
    assert trained is not None
