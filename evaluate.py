import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import AttributeEncoder, NpzSegmentationDataset
from metrics import dice_per_sample, fairness_report
from models import FairPneumUNet
from utils import save_json, to_device


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a FairPneum checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--image_key", default=None)
    parser.add_argument("--mask_key", default=None)
    parser.add_argument("--sensitive_attrs", nargs="+", default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=2)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    train_args = ckpt["args"]
    attr_encoder = AttributeEncoder.from_state_dict(ckpt["attribute_encoder"])

    image_key = args.image_key or train_args["image_key"]
    mask_key = args.mask_key or train_args["mask_key"]
    sensitive_attrs = args.sensitive_attrs or train_args["sensitive_attrs"]
    image_size = args.image_size or train_args["image_size"]

    files = sorted(Path(args.data_dir).glob("*.npz"))
    dataset = NpzSegmentationDataset(files, attr_encoder, image_key, mask_key, image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FairPneumUNet(
        in_channels=1,
        base_channels=train_args["base_channels"],
        num_attr_classes=attr_encoder.num_classes,
        method=train_args["method"],
        counterfactual_prob=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_scores = []
    all_sensitive = []
    for batch in loader:
        batch = to_device(batch, device)
        logits, _ = model(
            batch["image"],
            sensitive=batch["sensitive"],
            task_class=batch["task_class"],
            fair_mode=model.method != "baseline",
        )
        all_scores.extend(dice_per_sample(logits, batch["mask"]).tolist())
        all_sensitive.append(batch["sensitive"].detach().cpu())

    sensitive = torch.cat(all_sensitive, dim=0).numpy()
    report = fairness_report(all_scores, sensitive, sensitive_attrs)
    print(report)
    if args.output_json:
        save_json(report, args.output_json)


if __name__ == "__main__":
    main()

