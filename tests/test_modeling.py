import numpy as np
import torch

from stl10_ssl.config import RunConfig
from stl10_ssl.models import MaskedConvAutoencoder
from stl10_ssl.pipeline import evaluate_probe


def test_autoencoder_preserves_image_shape_and_emits_embedding() -> None:
    model = MaskedConvAutoencoder(embedding_dim=32)
    reconstruction, embeddings = model(torch.rand(3, 3, 48, 48))
    assert reconstruction.shape == (3, 3, 48, 48)
    assert embeddings.shape == (3, 32)
    assert reconstruction.min().item() >= 0 and reconstruction.max().item() <= 1


def test_linear_probe_metrics_have_all_classes() -> None:
    rng = np.random.default_rng(42)
    centres = np.eye(10) * 5
    train_x = np.vstack([rng.normal(centres[label], 0.1, size=(4, 10)) for label in range(10)])
    train_y = np.repeat(np.arange(10), 4)
    test_x = np.vstack([rng.normal(centres[label], 0.1, size=(2, 10)) for label in range(10)])
    test_y = np.repeat(np.arange(10), 2)
    metrics, predictions = evaluate_probe(train_x, train_y, test_x, test_y, c=1.0)
    assert len(predictions) == 20
    assert len(metrics["confusion_matrix"]) == 10
    assert metrics["macro_f1"] == 1.0


def test_config_rejects_invalid_mask_or_patch_size() -> None:
    try:
        RunConfig(image_size=50, patch_size=8).validate()
    except ValueError as error:
        assert "divisible" in str(error)
    else:
        raise AssertionError("Expected an invalid geometry error")
