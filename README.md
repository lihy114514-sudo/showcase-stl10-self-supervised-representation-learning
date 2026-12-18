# STL-10 Self-Supervised Representation Learning

[中文说明](README.zh-CN.md)  ·  [Portfolio case study (中文)](https://hangyi-data-portfolio.foggycinch32.chatgpt.site/#p5)

## How much does masked pretraining help with limited labels?

I pretrained a masked convolutional autoencoder on **25,000** unlabeled STL-10 images. I froze the encoder and fitted linear classifiers on the same 1,000 labels for both pretrained and randomly initialized features.

On 8,000 test images, accuracy rose from 31.81% to **42.11%**, a **10.30 percentage point** gain. The control is random initialization, not an unmasked autoencoder. This is not an MAE versus AE experiment.

![Linear probe test accuracy](assets/results.png)

[Encoder](src/stl10_ssl/models.py) · [Linear probing](src/stl10_ssl/pipeline.py) · [Streamlit](app.py) · [Tests](tests/)

Chart source for this run (generated locally): `results/evaluation.json`

## What it demonstrates

- Public-data provenance and reproducible data download
- Self-supervised masked-pixel reconstruction on unlabeled images
- A strict representation-learning evaluation split: unlabeled pretraining, labeled train-fold linear probe, one locked official test evaluation
- Comparison with a randomly initialized encoder, per-class metrics, a confusion matrix, and a PCA feature explorer
- A compact Streamlit interface built for transparent review instead of performance claims

## Data

[STL-10](https://cs.stanford.edu/~acoates/stl10/) contains 96x96 colour images from 10 classes. The pipeline uses a seeded subset of its 100,000-image unlabeled split for pretraining, fold 0 of its labeled train split (1,000 images) for the linear probe, and 8,000 official test images for final evaluation. It downloads data directly through `torchvision`, records access date and SHA-256 locally, and never commits images or model files.

Use is subject to the STL-10 source terms. This repository does not redistribute the dataset.

## Quick start

Use a separate Python 3.11 or 3.12 environment in the repository root. Initial data download requires network access.

```bash
python -m pip install -e ".[dev]"
python run_pipeline.py --download --smoke
python -m streamlit run app.py
```

The smoke profile uses 1,000 unlabeled images and one epoch to validate the complete pipeline. To reproduce the chart configuration, run the following instead of the smoke profile:

```bash
python run_pipeline.py --download --max-unlabeled 25000 --epochs 15 --batch-size 128
python -m pytest -q
```

## Method

The MCAE hides 50% of non-overlapping 8x8 image patches from 48x48 inputs and optimizes MSE only on hidden pixels. After pretraining, the encoder is frozen. A multinomial logistic-regression probe is fitted only on labeled train fold 0. No official test labels influence model selection, fitting, normalisation, or early stopping.

The result is an explanatory comparison, not a state-of-the-art benchmark. Performance is sensitive to compute budget, the sampled unlabeled subset, architecture, augmentation, and the unusually small labeled training fold.

## Streamlit pages

- `Overview`: run configuration and random-encoder comparison
- `Pretraining`: masked reconstruction loss
- `Linear Probe`: locked test confusion matrix and class-level metrics
- `Representation Explorer`: filtered PCA view of frozen test features
- `Methodology`: data flow, split boundaries, and limitations

## Repository hygiene

`data/`, `results/`, checkpoints, and archives are ignored by Git. The project is inspired by a university coursework research theme but is an independent reconstruction: it contains no University of Sydney course materials, course questions, submitted work, teammates' work, original code, reports, notebooks, or personal information.

It is not a deployment recommendation, safety assurance, investment advice, or causal claim.
