<div align="center">

# FRES-Net: Fast Residual Efficient Segmentation Network

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0f766e.svg?style=flat&logo=onnx)](https://indraagustian.github.io/fresnet/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.10+-3776ab.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)

**Official PyTorch Implementation, Pretrained Weights, ONNX Edge Models, and Reproducibility Notebooks for:**  
> **"FRES-Net: A fast residual efficient segmentation network with dilated factorized blocks and dual-gated fusion for crop–weed segmentation"**  
> *Indra Agustian<sup>a,b</sup>, Igi Ardiyanto<sup>a</sup>, Sunu Wibirama<sup>a,\*</sup>, and Ruvita Faurina<sup>c</sup>*  
> <sup>a</sup>*Universitas Gadjah Mada, Yogyakarta, Indonesia* | <sup>b,c</sup>*Universitas Bengkulu, Bengkulu, Indonesia*  
> *Corresponding author: `sunu@ugm.ac.id`*

</div>

---

## Live Interactive Web Demo

Try all trained models directly in your browser (100% client-side via **ONNX Runtime Web** — WebGPU / WebAssembly, zero server upload):

> **Launch Demo:** [https://indraagustian.github.io/fresnet/](https://indraagustian.github.io/fresnet/)

* **16 Trained `opset=12` ONNX Models (`512 × 512`, verified 100% `argmax` parity with PyTorch):**
  * **CWFID Track (13 models):** 3 FRES-Net width tiers (`Micro`, `Standard`, `Wide`) + 10 lightweight SOTA baselines (`MFRWF-CWF`, `ERFNet`, `PIDNet-S`, `SegNeXt-T`, `BiSeNetV2`, `EfficientViT-B0`, `HybridCNNTrans`, `TopFormer-T`, `Fast-SCNN`, `SegFormer-B0`).
  * **PhenoBench Track (3 models):** Blind-test-verified FRES-Net width tiers (`Micro`, `Standard`, `Wide`).
* **Interactive Tools:** Single-model before/after split slider, **Side-by-Side Arena (`A vs B`)** with pixel-level **Disagreement Map**, 5 held-out test samples per track + custom image drag-and-drop, class isolation filters, PNG export, and live browser latency telemetry alongside paper benchmarks.

---

## Key Highlights

* **Asymmetric Capacity Allocation & Parametric Width Scaling ($w \in \{0.33, 1.00, 3.00\}$):** Rapid stride-8 Learning-to-Downsample (LTD) stem (`1.2%` of nominal params), three-block dilated 1D Global Feature Extractor (`31.4%`, $d=\{1,2,4\}$), dual-stage channel-gated Feature Fusion Module (FFM, `33.3%`, incorporating Efficient Channel Attention, ECA), and pruned factorized transposed decoder (`34.1%`, fixed `64 → 16 → 3`).
  * **FRES-Net Micro (`w=0.33`):** `0.178M` params (`0.70 MB` ONNX), `6.52 GFLOPs` ($512 \times 512$)
  * **FRES-Net Standard (`w=1.00`, nominal):** `0.554M` params (`2.13 MB` ONNX), `10.88 GFLOPs` ($512 \times 512$)
  * **FRES-Net Wide (`w=3.00`):** `3.598M` params (`13.73 MB` ONNX), `38.96 GFLOPs` ($512 \times 512$)
* **Zero-Overhead Training Regularization:** Foreground-anchored Pixel Contrastive Learning (PCL, $\tau=0.1$) cuts crop-as-weed phytotoxicity error by **`7.06 pp`** and raises 10-px overlap crop IoU by **`+7.07 pp`** on CWFID (`A7 → A6`) at **`+0` inference parameters and `+0` GFLOPs**.
* **CWFID (2015) Unified 14-Model From-Scratch Benchmark (`45/6/9` Quantile-$L_1$ Stratified Split):**
  * **Standard (`w=1.00`):** **`78.65%`** test mIoU (`60.49%` crop, `76.94%` weed, PDR `7.23`), leading all `<1M` models and beating ultra-fast baselines by `+5.80` to `+18.56 pp` on `5–15 px` near-crop weed IoU.
  * **Wide (`w=3.00`):** **`82.39%`** test mIoU (`74.30%` $\mathrm{mIoU}_{\mathrm{cw}}$, lowest compression slope $\mathrm{RTR}=0.0719$ vs. `51.826M` DeepLabV3+ MiT-B3).
* **PhenoBench (2024) Official CodaBench Multi-Season Blind Test ($N_{\mathrm{test}}=693$):**
  * **Standard (`w=1.00`, ID `931902`):** **`84.41%`** blind-test mIoU (`86.62%` open val), within `3.24 pp` of `266.2M`-parameter DINOv2 Poly HL at **`2.7×–41×` higher Performance Density Ratio** than larger official and foundation baselines (`PDR = 7.76`).
  * **Wide (`w=3.00`):** **`84.70%`** overall blind-test mIoU and **`82.90%`** unseen 2021 mIoU (cutting inter-annual mIoU erosion to **`1.98 pp`** and lifting unseen 2021 weed IoU by `+8.56 pp`).
* **Cross-Hardware Profiling (`512 × 512`, `bs=1`):**
  * **NVIDIA L4 (FP32):** `221.67 FPS` (`4.51 ms`, Micro), `211.06 FPS` (`4.74 ms`, Standard), `210.49 FPS` (`4.75 ms`, Wide).
  * **NVIDIA Jetson Nano 4GB (NV Power Mode `5W`, TensorRT `8.2.1` FP16):** **`18.58 FPS`** (`53.81 ms`, `3.71 W`, `199.6 mJ/frame` Micro) and **`12.67 FPS`** (`78.91 ms`, `3.83 W`, `302.2 mJ/frame` Standard).

---

## Verified Benchmark Summary

### 1. CWFID (2015) Unified 14-Model From-Scratch & Cross-Hardware Summary (`seed=42`)

| Method | Params (M) | GFLOPs (`512²`) | Test mIoU (%) | PDR | L4 FPS (FP32) | Jetson 5W FPS (FP16) | Active Energy (`mJ/f`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DeepLabV3+ MiT-B3 (`>10M` anchor) | 51.826 | 117.29 | 88.02 | 0.75 | 29.39 | — *(>4 GB RAM)* | — |
| MFRWF-CWF (`OHybridCR` single-stream RGB) | 1.650 | 203.60 | **85.17** | 0.42 | 70.70 | 1.74 | 2,220.9 |
| **FRES-Net Wide (`w=3.00`, Proposed)** | 3.598 | 38.96 | 82.39 | 2.11 | 210.49 | 4.38 | 886.1 |
| ERFNet | 2.063 | 29.52 | 81.31 | 2.75 | 103.15 | 6.74 | 572.8 |
| PIDNet-S | 7.747 | 51.45 | 79.05 | 1.54 | 93.84 | 18.72 | 223.2 |
| SegNeXt-T | 4.224 | 47.86 | 78.70 | 1.64 | 69.76 | 2.65 | 1,476.9 |
| **FRES-Net Standard (`w=1.00`, Proposed)** | 0.554 | 10.88 | 78.65 | 7.23 | 211.06 | 12.67 | 302.2 |
| BiSeNetV2 | 3.342 | 98.77 | 77.84 | 0.79 | 144.21 | 9.44 | 436.4 |
| EfficientViT-B0 | 0.405 | 3.99 | 77.56 | 19.44 | 165.81 | 22.89 | 184.0 |
| HybridCNNTrans | **0.137** | 13.50 | 77.44 | 5.74 | 91.43 | 6.68 | 546.3 |
| TopFormer-T | 1.622 | 3.73 | 76.21 | 20.43 | 113.23 | 24.71 | 164.2 |
| Fast-SCNN | 1.130 | **1.77** | 75.41 | **42.60** | 172.77 | **30.92** | **126.0** |
| SegFormer-B0 | 3.715 | 54.18 | 74.33 | 1.37 | 92.90 | — *(TRT SegFault)* | — |
| **FRES-Net Micro (`w=0.33`, Proposed)** | 0.178 | 6.52 | 73.17 | 11.22 | **221.67** | 18.58 | 199.6 |

### 2. PhenoBench (2024) Official CodaBench Multi-Season Blind Test ($N_{\mathrm{test}}=693$)

| Variant (`w`) | Eval Res. | 2020 mIoU (%) | Unseen 2021 mIoU (%) | Shift ($\Delta$) | Overall Blind Test mIoU (%) | Blind Test PDR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FRES-Net Micro (`0.33`, `0.178M`) | $512^2$ | 80.77 | 77.78 | -2.99 pp | 80.45 | **12.34** |
| **FRES-Net Standard (`1.00`, `0.554M`)** | $512^2$ | **84.90** | 79.97 | -4.93 pp | 84.41 | 7.76 |
| FRES-Net Wide (`3.00`, `3.598M`) | $512^2$ | 84.88 | **82.90** | **-1.98 pp** | **84.70** | 2.17 |

---

## Repository Structure (`Supplementary Section S8.3`)

```text
fresnet/
├── modelstudent_fresnet.py                  # Standalone FRES-Net width-scaling + PCL architecture (S8.3)
├── split_stratified.json                    # Exact quantile-L1 stratified CWFID 45/6/9 split (Table S2)
├── models/                                  # Modular PyTorch FRES-Net package (LTD, GFE, ECA-FFM, Decoder, Losses)
├── datasets/
│   ├── cwfid_dataset.py                     # CWFID loader defaulting to split_stratified.json
│   ├── phenobench_dataset.py                # PhenoBench 3-class loader (merging partial crop/weed)
│   └── splits/split_stratified.json
├── notebooks/                               # Complete experimental & diagnostic Colab/L4 notebooks (S8.3)
│   ├── 01b_FRESNet_Ablation_Basic_Cosine_3Seed.ipynb
│   ├── 02_PhenoBench_FRESNet_WidthScaling.ipynb
│   ├── 03_CWFID_MFRWF_CWF_Stratified_RichEMA.ipynb
│   ├── 04_Micro_Prediction_Analysis_CWFID_PhenoBench.ipynb
│   ├── 06_CWFID_6ModernSOTA_FromScratch_L4.ipynb
│   └── 07_Export_14Models_ONNX_for_JetsonNano.ipynb
├── pretrained_weights/                      # Verified CWFID (last_ema) & PhenoBench (best_val) .pth checkpoints
├── jetson_onnx_models/                      # 13 static opset=12 Jetson TensorRT 5W latency-profiling graphs & logs
├── cwfid_onnx_models/                       # 13 trained opset=12 CWFID ONNX models (3 FRES-Net tiers + 10 lightweight SOTA)
├── phenobench_onnx_models/                  # 3 trained opset=12 PhenoBench FRES-Net ONNX models (Micro, Standard, Wide)
├── docs/                                    # Interactive GitHub Pages ONNX Runtime Web live demo (16 trained models)
├── benchmark_results/
│   ├── cwfid_14models/                      # 14-model cross-hardware master CSV & 10-module M01–M10 CSVs
│   └── phenobench_codabench_submission_1957/ # Official CodaBench blind-test logs & scores.txt
├── tools/
│   ├── export_onnx.py                       # Static ONNX opset=12 exporter
│   └── profile_latency.py                   # PyTorch latency & FPS profiler
├── train_cwfid.py / train_phenobench.py / eval.py / inference.py
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/indraagustian/fresnet.git
cd fresnet
pip install -r requirements.txt
```

### Evaluate Pretrained Weights on CWFID (`split_stratified.json`) or PhenoBench

```bash
# CWFID (held-out test split, 9 frames)
python eval.py --dataset cwfid --data_root /path/to/CWFID \
  --checkpoint pretrained_weights/fresnet_cwfid_standard_w100_ema.pth --width_mult 1.00

# PhenoBench (open validation split, 772 frames)
python eval.py --dataset phenobench --data_root /path/to/PhenoBench \
  --checkpoint pretrained_weights/fresnet_phenobench_best.pth --width_mult 1.00
```

### Reproduce Jetson Nano 4GB (`5W`, TensorRT 8.2.1 FP16) Benchmarking

All 13 static `opset=12` ONNX graphs (`0.65 MB – 29.53 MB`) and exact `trtexec` / `tegrastats` logs are provided in [`jetson_onnx_models/`](jetson_onnx_models/):

```bash
cd jetson_onnx_models
bash run_jetson_trt_benchmark.sh
```

---

## Citation

If you use this codebase, pretrained weights, ONNX models, or the stratified CWFID split (`split_stratified.json`) in your research, please cite this repository:

```bibtex
@misc{agustian2026fresnet,
  title        = {{FRES-Net}: A fast residual efficient segmentation network with dilated factorized blocks and dual-gated fusion for crop--weed segmentation},
  author       = {Agustian, Indra and Ardiyanto, Igi and Wibirama, Sunu and Faurina, Ruvita},
  year         = {2026},
  howpublished = {\url{https://github.com/indraagustian/fresnet}},
  note         = {Official PyTorch implementation, ONNX edge models, and reproducibility artifacts (manuscript under review)}
}
```

## Acknowledgment

The authors would like to thank the Indonesia Endowment Fund for Education (LPDP) for providing a doctoral scholarship to Indra Agustian through the Indonesian Education Scholarship scheme (Decree No. KEP.1241/LPDP/LPDP.3/2022).

