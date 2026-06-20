# FairPneum Reproduction 🫁

A compact PyTorch reproduction of **FairPneum** for pneumonia CT lesion segmentation.  
The paper has been accepted by **MICCAI 2026** 🎉.

## Dataset 📦
Put all samples in one folder:

```text
folder/
  0001.npz
  0002.npz
  ...
```

Each `.npz` file should contain:

- `image`: normalized CT image, shape `(H, W)` or `(1, H, W)`
- `mask`: lesion segmentation ground truth, shape `(H, W)` or `(1, H, W)`
- sensitive attributes such as `sex`, `age`, `region`, `subtype`

The default keys are configurable. For example:

```bash
python train.py --data_dir folder --image_key image --mask_key mask \
  --sensitive_attrs sex age region subtype
```

By default, `age` is binned at 18 years, following the CT segmentation setting in the paper. Other sensitive attributes are treated as categorical values.

Example datasets can be downloaded from [Google Drive](https://drive.google.com/file/d/1c0X2KW4rs_fha-3KzB_HkC4JveBaz4kS/view?usp=sharing).

## Training 🚀

```bash
python train.py \
  --data_dir folder \
  --output_dir runs/fairpneum_unet \
  --sensitive_attrs sex age region subtype \
  --epochs 100 \
  --batch_size 16 \
  --image_size 512 \
  --lambda_adv 0.05 \
  --counterfactual_prob 0.5
```

Available methods:

- `--method fairpneum`: full hierarchical disentanglement with counterfactual re-entanglement.
- `--method fairpneum_minus`: FairPneum without counterfactual replacement.
- `--method baseline`: plain U-Net baseline.

## Evaluation 📊

Training saves the best checkpoint as `best.pt`. To evaluate it:

```bash
python evaluate.py \
  --checkpoint runs/fairpneum_unet/best.pt \
  --data_dir folder \
  --sensitive_attrs sex age region subtype
```

The evaluator reports:

- overall DSC
- per-group DSC for each sensitive attribute
- LPE for each sensitive attribute
- GPE over all selected sensitive attributes
