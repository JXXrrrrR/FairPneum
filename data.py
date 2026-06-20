from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def build_splits(data_dir, val_ratio=0.15, test_ratio=0.15, seed=42):
    files = sorted(Path(data_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(files))
    n_test = int(round(len(files) * test_ratio))
    n_val = int(round(len(files) * val_ratio))
    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]
    return {
        "train": [files[i] for i in train_idx],
        "val": [files[i] for i in val_idx],
        "test": [files[i] for i in test_idx],
    }


def _as_scalar(value):
    arr = np.asarray(value)
    if arr.shape == ():
        return arr.item()
    if arr.size == 1:
        return arr.reshape(-1)[0].item()
    return str(arr.tolist())


class AttributeEncoder:
    def __init__(self, attr_names, age_threshold=18.0):
        self.attr_names = list(attr_names)
        self.age_threshold = age_threshold
        self.vocabs = {name: {} for name in self.attr_names}

    def _normalize(self, name, value):
        value = _as_scalar(value)
        if name.lower() == "age":
            return f">={self.age_threshold:g}" if float(value) >= self.age_threshold else f"<{self.age_threshold:g}"
        return str(value)

    def fit(self, files):
        for file in files:
            with np.load(file, allow_pickle=True) as data:
                for name in self.attr_names:
                    value = self._normalize(name, data[name])
                    if value not in self.vocabs[name]:
                        self.vocabs[name][value] = len(self.vocabs[name])
        return self

    def transform_npz(self, data):
        encoded = []
        labels = []
        for name in self.attr_names:
            value = self._normalize(name, data[name])
            vocab = self.vocabs[name]
            if value not in vocab:
                vocab[value] = len(vocab)
            encoded.append(vocab[value])
            labels.append(value)
        return np.asarray(encoded, dtype=np.int64), labels

    @property
    def num_classes(self):
        return [len(self.vocabs[name]) for name in self.attr_names]

    def state_dict(self):
        return {
            "attr_names": self.attr_names,
            "age_threshold": self.age_threshold,
            "vocabs": self.vocabs,
        }

    @classmethod
    def from_state_dict(cls, state):
        encoder = cls(state["attr_names"], state["age_threshold"])
        encoder.vocabs = state["vocabs"]
        return encoder


class NpzSegmentationDataset(Dataset):
    def __init__(
        self,
        files,
        attr_encoder,
        image_key="image",
        mask_key="mask",
        image_size=512,
    ):
        self.files = [Path(file) for file in files]
        self.attr_encoder = attr_encoder
        self.image_key = image_key
        self.mask_key = mask_key
        self.image_size = image_size

    def __len__(self):
        return len(self.files)

    def _load_image(self, array, is_mask=False):
        tensor = torch.as_tensor(array)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 3 and tensor.shape[0] not in (1, 3):
            # Treat HWC or DHW conservatively as a single-channel 2D image by
            # taking the first plane. For 3D training, replace this dataset.
            tensor = tensor[0].unsqueeze(0)
        tensor = tensor.float()
        if is_mask:
            tensor = (tensor > 0).float()
        tensor = tensor.unsqueeze(0)
        mode = "nearest" if is_mask else "bilinear"
        tensor = F.interpolate(
            tensor,
            size=(self.image_size, self.image_size),
            mode=mode,
            align_corners=False if mode == "bilinear" else None,
        )
        return tensor.squeeze(0)

    def __getitem__(self, idx):
        file = self.files[idx]
        with np.load(file, allow_pickle=True) as data:
            image = self._load_image(data[self.image_key], is_mask=False)
            mask = self._load_image(data[self.mask_key], is_mask=True)
            sensitive, sensitive_labels = self.attr_encoder.transform_npz(data)

        task_class = int(mask.sum().item() > 0)
        return {
            "image": image,
            "mask": mask,
            "sensitive": torch.as_tensor(sensitive, dtype=torch.long),
            "task_class": torch.as_tensor(task_class, dtype=torch.long),
            "path": str(file),
            "sensitive_labels": sensitive_labels,
        }

