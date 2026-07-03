# Crop & Weed Segmentation with Limited Training Data

Semantic segmentation of crop and weed regions in agricultural imagery, built for the COMP3007 Computer Vision coursework at the University of Nottingham. The task: segment a dataset of only 50 labelled images captured by a mobile robot in a field, using MATLAB.

## Overview

Deep learning models typically need large datasets to generalise well. This project explores what happens when you only have 50 labelled images, and how far transfer learning, class balancing, and data augmentation can close that gap.

A naive baseline model trained from scratch collapses to predicting background for almost every pixel, achieving 94.6% global accuracy while completely failing on the crop and weed classes. The improved model addresses this directly, raising mean IoU from 0.318 to 0.605 and crop/weed classification accuracy to 91.5% and 84.1% respectively.

## Method

**Baseline model**
A lightweight encoder-decoder CNN trained from scratch on all 50 images, with no augmentation or class weighting. This was a deliberately naive reference point to show what happens without any of the interventions below.

**Improved model**
Built on DeepLab v3+ with a pretrained ResNet-18 backbone, addressing three specific weaknesses in the baseline:

- **Transfer learning**: ImageNet-pretrained ResNet-18 encoder provides feature representations that 40 training images alone couldn't produce. Backbone layers were trained at 10% of the decoder's learning rate to avoid overwriting pretrained features early on.
- **Median frequency class weighting**: Corrects for severe background dominance in the dataset, which is what caused the baseline to collapse to a single-class solution.
- **Data augmentation**: Random flipping, rotation (±15°), and HSV colour jitter, applied only to training images to increase effective variety without touching the label maps' integrity.

The 50 images were split into 40 training and 10 held-out validation images using a fixed seed for reproducibility.

## Results

| Model | Mean IoU | Crop Accuracy | Weed Accuracy | Mean BF Score |
|---|---|---|---|---|
| Baseline | 0.318 | 0.5% | 0.4% | 0.301 |
| Improved | 0.605 | 91.5% | 84.1% | 0.637 |

The baseline's near-zero crop and weed IoU despite 94.6% global accuracy is a textbook case of why accuracy alone is a misleading metric under severe class imbalance. The improved model's gains are concentrated almost entirely in the minority classes, confirming that transfer learning and class weighting were the right levers to pull.

The main remaining limitation is weed IoU (0.372), reflecting the difficulty of distinguishing two visually similar green vegetation classes from limited training data.

## Files

- `segment_base.m` — baseline model training and evaluation
- `segment_imp.m` — improved model training and evaluation
- `segmentnet_base` — trained baseline network
- `segmentnet_imp` — trained improved network
- `report.pdf` — full IEEE-style write-up with methodology, evaluation and discussion

## Tech stack

MATLAB, Deep Learning Toolbox, DeepLab v3+, ResNet-18
