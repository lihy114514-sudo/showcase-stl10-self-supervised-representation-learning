from __future__ import annotations

import argparse
import json

from stl10_ssl.config import RunConfig
from stl10_ssl.download import download_stl10
from stl10_ssl.pipeline import run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="STL-10 masked autoencoder and linear-probe pipeline")
    parser.add_argument("--download", action="store_true", help="Download the public STL-10 archive before training.")
    parser.add_argument("--max-unlabeled", type=int, default=25_000)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--smoke", action="store_true", help="Use a small CPU smoke-test profile (1,000 images, 1 epoch).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.download:
        print(json.dumps(download_stl10(), indent=2))
    if args.smoke:
        config = RunConfig(max_unlabeled=1_000, pretrain_epochs=1, batch_size=64)
    else:
        config = RunConfig(max_unlabeled=args.max_unlabeled, pretrain_epochs=args.epochs, batch_size=args.batch_size)
    print(json.dumps(run(config), indent=2))


if __name__ == "__main__":
    main()
