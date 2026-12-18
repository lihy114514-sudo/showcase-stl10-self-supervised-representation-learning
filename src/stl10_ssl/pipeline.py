from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from .runtime import configure_torch_dlls

configure_torch_dlls()
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CHECKPOINT_ROOT, CLASS_NAMES, RESULTS_ROOT, RunConfig
from .data import build_dataloaders, make_patch_mask, seed_everything
from .models import MaskedConvAutoencoder


def pretrain(model: MaskedConvAutoencoder, loader, config: RunConfig, device: torch.device) -> pd.DataFrame:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    rows = []
    for epoch in range(1, config.pretrain_epochs + 1):
        loss_sum = 0.0
        examples = 0
        for images, _ in loader:
            images = images.to(device)
            mask = make_patch_mask(images, config.patch_size, config.mask_ratio)
            reconstruction, _ = model(images * (1.0 - mask))
            mask_sum = mask.sum().clamp_min(1.0)
            loss = (((reconstruction - images) ** 2) * mask).sum() / (mask_sum * images.shape[1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(images)
            examples += len(images)
        rows.append({"epoch": epoch, "masked_mse": loss_sum / max(examples, 1)})
    return pd.DataFrame(rows)


@torch.no_grad()
def extract_embeddings(model: MaskedConvAutoencoder, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    embeddings, labels = [], []
    for images, targets in loader:
        embeddings.append(model.encode(images.to(device)).cpu().numpy())
        labels.append(np.asarray(targets))
    return np.concatenate(embeddings), np.concatenate(labels)


def evaluate_probe(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray, c: float) -> tuple[dict[str, object], np.ndarray]:
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, random_state=42))
    probe.fit(train_x, train_y)
    predictions = probe.predict(test_x)
    metrics: dict[str, object] = {
        "accuracy": round(float(accuracy_score(test_y, predictions)), 4),
        "macro_f1": round(float(f1_score(test_y, predictions, average="macro")), 4),
        "confusion_matrix": confusion_matrix(test_y, predictions, labels=range(len(CLASS_NAMES))).tolist(),
        "classification_report": classification_report(test_y, predictions, target_names=CLASS_NAMES, output_dict=True, zero_division=0),
    }
    return metrics, predictions


def run(config: RunConfig) -> dict[str, object]:
    config.validate()
    seed_everything(config.seed)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = build_dataloaders(config)

    model = MaskedConvAutoencoder(config.embedding_dim).to(device)
    started = time.perf_counter()
    losses = pretrain(model, loaders["unlabeled"], config, device)
    elapsed = time.perf_counter() - started
    losses.to_csv(RESULTS_ROOT / "pretraining_loss.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "config": asdict(config)}, CHECKPOINT_ROOT / "mcae.pt")

    train_x, train_y = extract_embeddings(model, loaders["probe_train"], device)
    test_x, test_y = extract_embeddings(model, loaders["probe_test"], device)
    ssl_metrics, predictions = evaluate_probe(train_x, train_y, test_x, test_y, config.probe_c)

    seed_everything(config.seed)
    random_model = MaskedConvAutoencoder(config.embedding_dim).to(device)
    random_train_x, _ = extract_embeddings(random_model, loaders["probe_train"], device)
    random_test_x, _ = extract_embeddings(random_model, loaders["probe_test"], device)
    random_metrics, _ = evaluate_probe(random_train_x, train_y, random_test_x, test_y, config.probe_c)

    report_frame = pd.DataFrame(ssl_metrics["classification_report"]).transpose().reset_index(names="label")
    report_frame.to_csv(RESULTS_ROOT / "class_metrics.csv", index=False)
    sample_count = min(2500, len(test_x))
    sample_indices = np.random.default_rng(config.seed).choice(len(test_x), sample_count, replace=False)
    coords = PCA(n_components=2, random_state=config.seed).fit_transform(test_x[sample_indices])
    pd.DataFrame({"pc1": coords[:, 0], "pc2": coords[:, 1], "label": test_y[sample_indices], "prediction": predictions[sample_indices]}).to_csv(
        RESULTS_ROOT / "embedding_sample.csv", index=False
    )
    summary: dict[str, object] = {
        "run_config": asdict(config),
        "device": str(device),
        "pretraining_seconds": round(elapsed, 2),
        "unlabeled_examples_used": len(loaders["unlabeled"].dataset),
        "probe_train_examples": len(train_y),
        "probe_test_examples": len(test_y),
        "masked_autoencoder_linear_probe": ssl_metrics,
        "random_encoder_linear_probe": random_metrics,
        "interpretation": "The linear probe is trained only on STL-10 train fold 0. The official test split is used once for locked evaluation.",
    }
    (RESULTS_ROOT / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
