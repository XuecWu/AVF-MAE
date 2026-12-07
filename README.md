<p align="center">
  <img src="figs/title_final.jpg" width="20%" alt="AVF-MAE++ logo"><br>
</p>

<h1 align="center">AVF-MAE++: Scaling Affective Video Facial Masked Autoencoders via Efficient Audio-Visual Self-Supervised Learning</h1>

<p align="center">
  <a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Wu_AVF-MAE_Scaling_Affective_Video_Facial_Masked_Autoencoders_via_Efficient_Audio-Visual_CVPR_2025_paper.pdf"><img src="https://img.shields.io/badge/CVPR-2025-8A2BE2" alt="CVPR 2025"></a>
  <a href="https://huggingface.co/Conna/AVF-MAE"><img src="https://img.shields.io/badge/Model-HuggingFace-yellow?logo=huggingface" alt="HuggingFace model"></a>
  <img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="License">
</p>

<p align="center">
  Xuecheng Wu, Heli Sun, Yifan Wang, Jiayu Nie, Jie Zhang, Yabing Wang, Junxiao Xue, Liang He
</p>

<p align="center">
  Xi'an Jiaotong University · University of Science and Technology of China · A*STAR · Zhejiang Lab
</p>

## Overview

AVF-MAE++ is an audio-visual self-supervised learning framework for affective video facial analysis. It scales masked autoencoding to affective facial video representation learning and improves audio-visual correlation modeling through dual masking, local-global attention, and progressive semantic injection.

<p align="center">
  <img src="figs/AVF-MAE++_v6_0315.png" width="90%" alt="AVF-MAE++ overview">
</p>

The repository contains the training, pretraining, fine-tuning, evaluation, preprocessing, and experiment script code used for AVF-MAE++.

## Main Results

<p align="center">
  <img src="figs/radar_1030.png" width="55%" alt="Overall comparison"><br>
  Performance comparisons on 17 datasets across CEA, DEA, and MER tasks.
</p>

<p align="center">
  <img src="figs/CEA-DEA.jpg" width="75%" alt="CEA and DEA results"><br>
  Comparison with state-of-the-art CEA and DEA methods.
</p>

<p align="center">
  <img src="figs/MER.jpg" width="55%" alt="MER results"><br>
  Comparison with state-of-the-art MER methods in terms of UF1.
</p>

## Repository Structure

```text
.
├── run_mae_pretraining_av.py        # audio-visual masked autoencoder pretraining
├── run_class_finetuning_av.py       # fine-tuning and evaluation
├── modeling_pretrain_av.py          # pretraining architecture
├── modeling_finetune_av.py          # fine-tuning architecture
├── modeling_attention_av.py         # attention and fusion blocks
├── engine_for_pretraining_av.py     # pretraining loop
├── engine_for_finetuning_av.py      # fine-tuning/evaluation loop
├── datasets_av.py                   # dataset factory
├── kinetics_av.py                   # video/audio dataset implementation
├── preprocess/                      # dataset list generation and preprocessing utilities
└── scripts/                         # example pretraining, fine-tuning, and evaluation scripts
```

## Installation

Create a Python environment and install dependencies:

```bash
conda create -n avfmaepp python=3.8 -y
conda activate avfmaepp
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA environment. Some data preprocessing utilities require external tools such as `ffmpeg` and OpenFace.

## Data Preparation

Raw videos, frames, and audio files are not included in this repository. Generated audio-visual split files are included under `saved/data/` for CREMA-D, DFEW, HYBRID-FT-DATASETS-13-913-UPDATED, IEMOCAP, MAFW, MER2023, MER24-LABELED, RAVDESS, and Werewolf-XL.

```text
saved/data/<dataset>/audio_visual/.../*.csv
saved/data/Werewolf-XL/audio-visual/.../*.csv
datasets/<dataset>/...
```

CSV sample paths use the anonymized repository-relative prefix `./datasets/`; they do not contain user-specific absolute paths. Place the raw dataset directories under `datasets/`, preserving the relative paths recorded in each CSV. Each row points to visual frames, audio files, and labels according to the dataset loader used by `datasets_av.py` and `kinetics_av.py`.

The `preprocess/` directory provides scripts for generating additional audio-visual list files. Review dataset paths before running them on a new machine.

## Pretraining

Example single-node pretraining command:

```bash
python -m torch.distributed.launch --nproc_per_node=1 run_mae_pretraining_av.py \
  --model pretrain_hicmae_dim512_patch16_160_a256 \
  --encoder_depth 10 \
  --decoder_depth 4 \
  --encoder_depth_audio 10 \
  --decoder_depth_audio 4 \
  --encoder_fusion_depth 2 \
  --data_path /path/to/pretrain-split.csv \
  --output_dir saved/model/avfmaepp_pretrain \
  --log_dir saved/model/avfmaepp_pretrain \
  --batch_size 32 \
  --epochs 100 \
  --input_size 160 \
  --input_size_audio 256 \
  --mask_ratio 0.75 \
  --mask_ratio_audio 0.8
```

### Progressive Pretraining

Pass `--finetune` to initialize a new pretraining run from an earlier checkpoint. The loader accepts either a raw state dict or a checkpoint containing `model` or `module`.

```bash
python -m torch.distributed.launch --nproc_per_node=1 run_mae_pretraining_av.py \
  --model pretrain_hicmae_dim512_patch16_160_a256 \
  --encoder_depth 10 \
  --decoder_depth 4 \
  --encoder_depth_audio 10 \
  --decoder_depth_audio 4 \
  --encoder_fusion_depth 2 \
  --data_path /path/to/progressive-split.csv \
  --finetune /path/to/original_pretrain_checkpoint.pth \
  --output_dir saved/model/avfmaepp_progressive \
  --log_dir saved/model/avfmaepp_progressive \
  --batch_size 32 \
  --epochs 100
```

Progressive pretraining examples are under `scripts/audio_visual/hicmae_pretrain_base/progressive-pretrain-s1/`. Their dataset and checkpoint paths should be adapted to the local experiment.

## Fine-tuning and Evaluation

Example fine-tuning command on an affective video dataset:

```bash
python -m torch.distributed.launch --nproc_per_node=1 run_class_finetuning_av.py \
  --model avit_dim768_patch16_160_a256 \
  --depth 15 \
  --depth_audio 15 \
  --fusion_depth 2 \
  --data_set MAFW \
  --nb_classes 11 \
  --data_path saved/data/MAFW/audio_visual/single/split01 \
  --finetune /path/to/pretrained_checkpoint.pth \
  --output_dir saved/model/avfmaepp_finetune \
  --log_dir saved/model/avfmaepp_finetune \
  --batch_size 8 \
  --epochs 100 \
  --input_size 160 \
  --input_size_audio 256
```

### Hybrid 13-Class Fine-tuning

The progressive workflow also supports 13-class hybrid fine-tuning followed by dataset-specific fine-tuning:

```bash
python -m torch.distributed.launch --nproc_per_node=1 run_class_finetuning_av.py \
  --model avit_dim768_patch16_160_a256 \
  --depth 15 \
  --depth_audio 15 \
  --fusion_depth 2 \
  --data_set HYBRID-FT-DATASETS-13-913-UPDATED \
  --nb_classes 13 \
  --data_path saved/data/HYBRID-FT-DATASETS-13-913-UPDATED/audio_visual/single/split01 \
  --finetune /path/to/pretrained_checkpoint.pth \
  --output_dir saved/model/avfmaepp_hybrid \
  --log_dir saved/model/avfmaepp_hybrid \
  --batch_size 8 \
  --epochs 100
```

When a 13-class hybrid checkpoint is used for downstream fine-tuning, the classification head is converted with the mappings in `misc/label_13to*.json`. MAFW-43 has a dedicated 11-to-43-class conversion. Hybrid and downstream examples are available under `scripts/audio_visual/*/fine-tune/progressive-hybrid-13-ft/`.

The published hybrid splits use `HYBRID-FT-DATASETS-13-913-UPDATED`. The loader also accepts the legacy `HYBRID-FT-DATASETS-13-829-NEW` name for local experiments, but its splits are not included.

The `scripts/` directory contains additional experiment templates for different model scales, pretraining data mixtures, and downstream datasets. Before running a script, check the following variables:

- `DATA_PATH`
- `OUTPUT_DIR`
- `CHECKPOINT`
- `CUDA_VISIBLE_DEVICES`

## Model Weights

Pretrained models are hosted on HuggingFace:

https://huggingface.co/Conna/AVF-MAE

Weights and checkpoints are intentionally not committed to this repository.

## Notes

- Curated split CSVs under `saved/data/` are tracked; raw datasets, checkpoints, logs, and new evaluation outputs are ignored by git.
- The codebase is designed for CUDA-based distributed training.
- The example commands are templates; adapt paths and hyperparameters to your local environment.

## Acknowledgements

This project builds on ideas and code from HiCMAE, MAE-DFER, VideoMAE, AudioMAE, and timm. We thank the authors for their open-source contributions.

## Citation

If this repository is useful for your research, please cite:

```bibtex
@InProceedings{Wu_2025_CVPR,
    author    = {Wu, Xuecheng and Sun, Heli and Wang, Yifan and Nie, Jiayu and Zhang, Jie and Wang, Yabing and Xue, Junxiao and He, Liang},
    title     = {AVF-MAE++: Scaling Affective Video Facial Masked Autoencoders via Efficient Audio-Visual Self-Supervised Learning},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {9142--9153}
}
```

Related work:

```bibtex
@article{sun2024hicmae,
  title={HiCMAE: Hierarchical Contrastive Masked Autoencoder for Self-Supervised Audio-Visual Emotion Recognition},
  author={Sun, Licai and Lian, Zheng and Liu, Bin and Tao, Jianhua},
  journal={Information Fusion},
  volume={108},
  pages={102382},
  year={2024},
  publisher={Elsevier}
}
```

```bibtex
@inproceedings{sun2023mae,
  title={MAE-DFER: Efficient Masked Autoencoder for Self-Supervised Dynamic Facial Expression Recognition},
  author={Sun, Licai and Lian, Zheng and Liu, Bin and Tao, Jianhua},
  booktitle={Proceedings of the 31st ACM International Conference on Multimedia},
  pages={6110--6121},
  year={2023}
}
```
