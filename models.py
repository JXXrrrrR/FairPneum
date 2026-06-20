import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class DecouplingBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, 3, padding=1),
        )

    def forward(self, x):
        out = self.net(x)
        return out.chunk(2, dim=1)


class ReconstructionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels, 3, padding=1),
        )

    def forward(self, ed, eb):
        return self.net(torch.cat([ed, eb], dim=1))


class AttributeDiscriminator(nn.Module):
    def __init__(self, channels, num_classes):
        super().__init__()
        hidden = max(channels // 2, 16)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, n) for n in num_classes])

    def forward(self, x):
        z = self.shared(self.pool(x))
        return [head(z) for head in self.heads]


def _make_counterfactual_eb(eb, sensitive, task_class, prob):
    batch_size = eb.shape[0]
    if batch_size < 2 or prob <= 0:
        return torch.zeros_like(eb)

    sensitive_signature = sensitive.detach().cpu()
    task_class_cpu = task_class.detach().cpu()
    use_cf = torch.rand(batch_size, device=eb.device) < prob
    mixed = torch.zeros_like(eb)

    for idx in range(batch_size):
        if not bool(use_cf[idx]):
            continue
        candidates = []
        for j in range(batch_size):
            if j == idx:
                continue
            same_task = int(task_class_cpu[j]) == int(task_class_cpu[idx])
            different_sensitive = not torch.equal(sensitive_signature[j], sensitive_signature[idx])
            if same_task and different_sensitive:
                candidates.append(j)
        if candidates:
            partner_pos = torch.randint(len(candidates), (1,), device=eb.device).item()
            mixed[idx] = eb[candidates[partner_pos]]
    return mixed


class FairPneumUNet(nn.Module):
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=32,
        num_attr_classes=None,
        method="fairpneum",
        counterfactual_prob=0.5,
    ):
        super().__init__()
        if num_attr_classes is None:
            num_attr_classes = []
        self.method = method
        self.counterfactual_prob = counterfactual_prob
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]

        self.encoders = nn.ModuleList()
        prev = in_channels
        for ch in channels:
            self.encoders.append(ConvBlock(prev, ch))
            prev = ch

        self.pools = nn.ModuleList([nn.MaxPool2d(2) for _ in channels[:-1]])
        self.ups = nn.ModuleList(
            [nn.ConvTranspose2d(channels[i], channels[i - 1], 2, stride=2) for i in range(3, 0, -1)]
        )
        self.decoders = nn.ModuleList(
            [ConvBlock(channels[i], channels[i - 1]) for i in range(3, 0, -1)]
        )
        self.head = nn.Conv2d(channels[0], out_channels, 1)

        self.use_fair = method in {"fairpneum", "fairpneum_minus"}
        if self.use_fair:
            self.decouplers = nn.ModuleList([DecouplingBlock(ch) for ch in channels])
            self.reconstructors = nn.ModuleList([ReconstructionBlock(ch) for ch in channels])
            self.discriminators = nn.ModuleList(
                [AttributeDiscriminator(ch, num_attr_classes) for ch in channels]
            )
        else:
            self.decouplers = nn.ModuleList()
            self.reconstructors = nn.ModuleList()
            self.discriminators = nn.ModuleList()

    def discriminator_parameters(self):
        return self.discriminators.parameters()

    def task_parameters(self):
        discriminator_ids = {id(p) for p in self.discriminator_parameters()}
        for param in self.parameters():
            if id(param) not in discriminator_ids:
                yield param

    def set_discriminators_requires_grad(self, enabled):
        for param in self.discriminator_parameters():
            param.requires_grad_(enabled)

    def encode(self, x, sensitive=None, task_class=None, fair_mode=True):
        skips = []
        records = []
        out = x
        for idx, encoder in enumerate(self.encoders):
            out = encoder(out)
            if self.use_fair and fair_mode:
                ed, eb = self.decouplers[idx](out)
                records.append((idx, ed, eb))
                if self.training:
                    if self.method == "fairpneum":
                        cf_eb = _make_counterfactual_eb(
                            eb, sensitive, task_class, self.counterfactual_prob
                        )
                    else:
                        cf_eb = torch.zeros_like(eb)
                    out = self.reconstructors[idx](ed, cf_eb)
                else:
                    out = ed
            skips.append(out)
            if idx < len(self.pools):
                out = self.pools[idx](out)
        return skips, records

    def decode(self, skips):
        out = skips[-1]
        skip_iter = list(reversed(skips[:-1]))
        for up, decoder, skip in zip(self.ups, self.decoders, skip_iter):
            out = up(out)
            if out.shape[-2:] != skip.shape[-2:]:
                out = F.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            out = torch.cat([skip, out], dim=1)
            out = decoder(out)
        return self.head(out)

    def forward(self, x, sensitive=None, task_class=None, fair_mode=True):
        skips, records = self.encode(x, sensitive=sensitive, task_class=task_class, fair_mode=fair_mode)
        logits = self.decode(skips)
        return logits, records

    def discriminator_logits(self, records, detach=False):
        outputs = []
        for idx, ed, eb in records:
            if detach:
                ed = ed.detach()
                eb = eb.detach()
            outputs.append((self.discriminators[idx](ed), self.discriminators[idx](eb)))
        return outputs

