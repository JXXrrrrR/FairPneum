import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import AttributeEncoder, NpzSegmentationDataset, build_splits
from losses import multi_attribute_focal_loss, segmentation_loss
from metrics import dice_per_sample, fairness_report
from models import FairPneumUNet
from utils import save_json, seed_everything, to_device


def parse_args():
    parser = argparse.ArgumentParser(description="FairPneum CT segmentation reproduction")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", default="runs/fairpneum")
    parser.add_argument("--image_key", default="image")
    parser.add_argument("--mask_key", default="mask")
    parser.add_argument("--sensitive_attrs", nargs="+", default=["sex", "age", "region", "subtype"])
    parser.add_argument("--age_threshold", type=float, default=18.0)
    parser.add_argument("--method", choices=["baseline", "fairpneum_minus", "fairpneum"], default="fairpneum")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--disc_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lambda_adv", type=float, default=0.05)
    parser.add_argument("--counterfactual_prob", type=float, default=0.5)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def discriminator_loss(model, records, sensitive):
    losses = []
    for ed_logits, eb_logits in model.discriminator_logits(records, detach=True):
        losses.append(multi_attribute_focal_loss(ed_logits, sensitive))
        losses.append(multi_attribute_focal_loss(eb_logits, sensitive))
    return torch.stack(losses).mean()


def decoupler_adversarial_loss(model, records, sensitive):
    losses = []
    for ed_logits, eb_logits in model.discriminator_logits(records, detach=False):
        # Confuse D on Ed while preserving sensitive information in Eb.
        losses.append(-multi_attribute_focal_loss(ed_logits, sensitive))
        losses.append(multi_attribute_focal_loss(eb_logits, sensitive))
    return torch.stack(losses).mean()


@torch.no_grad()
def run_validation(model, loader, device, attr_names):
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
    return fairness_report(all_scores, sensitive, attr_names)


def main():
    args = parse_args()
    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = build_splits(args.data_dir, args.val_ratio, args.test_ratio, args.seed)
    attr_encoder = AttributeEncoder(args.sensitive_attrs, args.age_threshold).fit(splits["train"])

    train_ds = NpzSegmentationDataset(
        splits["train"], attr_encoder, args.image_key, args.mask_key, args.image_size
    )
    val_ds = NpzSegmentationDataset(
        splits["val"], attr_encoder, args.image_key, args.mask_key, args.image_size
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FairPneumUNet(
        in_channels=1,
        base_channels=args.base_channels,
        num_attr_classes=attr_encoder.num_classes,
        method=args.method,
        counterfactual_prob=args.counterfactual_prob,
    ).to(device)

    task_opt = torch.optim.AdamW(
        model.task_parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999)
    )
    disc_opt = None
    if args.method != "baseline":
        disc_opt = torch.optim.AdamW(
            model.discriminator_parameters(),
            lr=args.disc_lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
        )

    save_json(
        {
            "args": vars(args),
            "splits": {k: [str(p) for p in v] for k, v in splits.items()},
            "attribute_encoder": attr_encoder.state_dict(),
        },
        output_dir / "config.json",
    )

    best_dice = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in progress:
            batch = to_device(batch, device)

            if args.method != "baseline":
                model.set_discriminators_requires_grad(True)
                disc_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    _, records = model(
                        batch["image"],
                        sensitive=batch["sensitive"],
                        task_class=batch["task_class"],
                        fair_mode=True,
                    )
                d_loss = discriminator_loss(model, records, batch["sensitive"])
                d_loss.backward()
                disc_opt.step()
            else:
                d_loss = torch.tensor(0.0, device=device)

            model.set_discriminators_requires_grad(False)
            task_opt.zero_grad(set_to_none=True)
            logits, records = model(
                batch["image"],
                sensitive=batch["sensitive"],
                task_class=batch["task_class"],
                fair_mode=args.method != "baseline",
            )
            seg_loss = segmentation_loss(logits, batch["mask"])
            if args.method != "baseline":
                adv_loss = decoupler_adversarial_loss(model, records, batch["sensitive"])
                loss = seg_loss + args.lambda_adv * adv_loss
            else:
                adv_loss = torch.tensor(0.0, device=device)
                loss = seg_loss
            loss.backward()
            task_opt.step()
            model.set_discriminators_requires_grad(True)

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                seg=f"{seg_loss.item():.4f}",
                disc=f"{d_loss.item():.4f}",
                adv=f"{adv_loss.item():.4f}",
            )

        report = run_validation(model, val_loader, device, args.sensitive_attrs)
        save_json(report, output_dir / f"val_epoch_{epoch:03d}.json")
        val_dice = report["overall_dice"]
        print(f"epoch={epoch} val_dice={val_dice:.4f} gpe={report['gpe']:.4f}")
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "attribute_encoder": attr_encoder.state_dict(),
                    "best_dice": best_dice,
                },
                output_dir / "best.pt",
            )


if __name__ == "__main__":
    main()

