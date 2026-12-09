# Pretrained Model Checkpoints for FRES-Net

This directory contains the verified PyTorch weights (`.pth`) for the **FRES-Net** parametric width-scaling family evaluated in:

> **"FRES-Net: A fast residual efficient segmentation network with dilated factorized blocks and dual-gated fusion for crop–weed segmentation"**  
> *Indra Agustian, Igi Ardiyanto, Sunu Wibirama\*, and Ruvita Faurina*

All checkpoints use the detached inference graph (`PCL` branch removed at inference) at canonical `512 × 512` resolution (`THOP`: `GFLOPs = 2 × MACs`).

---

## Available Pretrained Weights

| Checkpoint File | Benchmark | Width Tier (`w`) | Infer. Params | GFLOPs (`512²`) | File Size | Verified Test / Val Performance |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `fresnet_cwfid_micro_w033_ema.pth` | **CWFID** (stratified `45/6/9`) | Micro (`0.33`) | `0.178M` | `6.52` | `0.76 MB` | **73.17%** Test mIoU (`60.65%` $\mathrm{mIoU}_{\mathrm{cw}}$, PDR `11.22`) |
| `fresnet_cwfid_standard_w100_ema.pth` | **CWFID** (stratified `45/6/9`) | Standard (`1.00`) | `0.554M` | `10.88` | `2.18 MB` | **78.65%** Test mIoU (`68.72%` $\mathrm{mIoU}_{\mathrm{cw}}$, PDR `7.23`) |
| `fresnet_cwfid_wide_w300_ema.pth` | **CWFID** (stratified `45/6/9`) | Wide (`3.00`) | `3.598M` | `38.96` | `14.00 MB` | **82.39%** Test mIoU (`74.30%` $\mathrm{mIoU}_{\mathrm{cw}}$, PDR `2.11`) |
| `fresnet_phenobench_micro_w033_best.pth` | **PhenoBench** (`1407/772/693`) | Micro (`0.33`) | `0.178M` | `6.52` | `0.76 MB` | **82.91%** Open Val / **80.45%** Official Blind Test mIoU |
| `fresnet_phenobench_best.pth` | **PhenoBench** (`1407/772/693`) | Standard (`1.00`) | `0.554M` | `10.88` | `2.19 MB` | **86.62%** Open Val / **84.41%** Official Blind Test mIoU (`ID 931902`) |
| `fresnet_phenobench_wide_w300_best.pth` | **PhenoBench** (`1407/772/693`) | Wide (`3.00`) | `3.598M` | `38.96` | `14.00 MB` | **86.39%** Open Val / **84.70%** Official Blind Test (`82.90%` unseen 2021) |

*(Static `opset=12` ONNX exports for all 3 FRES-Net width tiers plus 10 external CWFID baselines used in the NVIDIA Jetson Nano 4GB 5W TensorRT 8.2.1 FP16 benchmark reside in [`../jetson_onnx_models/`](../jetson_onnx_models/).)*

---

## Quick Loading in Python

```python
import torch
from models.fresnet import FRESNet

model = FRESNet(num_classes=3, width_mult=1.00)  # 0.33 (Micro), 1.00 (Standard), 3.00 (Wide)
ckpt = torch.load('pretrained_weights/fresnet_phenobench_best.pth', map_location='cpu')
state_dict = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
model.load_state_dict(state_dict, strict=False)
model.eval()
```
