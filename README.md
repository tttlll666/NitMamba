NITMamba is a multimodal semantic segmentation model for optical and synthetic aperture radar (SAR) remote sensing imagery. It takes paired optical and SAR images of the same area and predicts a land cover class for each pixel.

This README documents the dataset splits, experimental environment, training settings, and checkpoint selection criteria for WHU-OPT-SAR and DDHR-SK. We will release the model architecture, training code, and weights after the paper is accepted.

## Datasets and splits

We train, evaluate, and select checkpoints separately for each dataset using fixed sample lists. Each sample consists of an optical tile, a matching SAR tile, and a pixel-level segmentation mask.

| Dataset     | Tile size | Classes | Training samples | Selection samples | Split used for selection |
| ----------- | --------: | ------: | ---------------: | ----------------: | ------------------------ |
| WHU-OPT-SAR | 512 × 512 |       7 |            5,600 |             1,400 | Test (`test`)            |
| DDHR-SK     | 256 × 256 |       5 |            3,087 |             3,086 | Validation (`val`)       |

**WHU-OPT-SAR** is split by scene. The training set contains 80 scenes and the test set contains 20 other scenes, with no overlap. We use the test set for checkpoint selection because we do not set aside a separate validation set. Scores on this split therefore do not provide an independent estimate of test performance.

**DDHR-SK** uses the full validation set for checkpoint selection. We divide it into 929 high-similarity samples and the remaining 2,157 samples for subgroup analysis only. We evaluate both groups with the same checkpoint selected on the full validation set.

<details>
<summary>Split files and label encoding</summary>


| Dataset     | Training list                               | Evaluation list                            |
| ----------- | ------------------------------------------- | ------------------------------------------ |
| WHU-OPT-SAR | `whuoptsar_train_(512, 512)_(512, 512).txt` | `whuoptsar_test_(512, 512)_(512, 512).txt` |
| DDHR-SK     | `trainM_list.txt`                           | `valM_list.txt`                            |

- **WHU-OPT-SAR** maps the original label `0` to the ignore index `255` and labels `1–7` to `0–6`. The classes, in order, are farmland, urban areas, villages, water bodies, forest, roads, and other land cover.
- **DDHR-SK** retains the original labels `0–4` for buildings, roads, green space, water bodies, and farmland, respectively. Label `0` is a valid class (buildings). The ignore index is `255`.

</details>

## Experimental environment

| Component                        | Hardware or version               |
| -------------------------------- | --------------------------------- |
| GPU                              | 1 × NVIDIA GeForce RTX 4080 SUPER |
| Python                           | `3.8.10`                          |
| PyTorch                          | `2.0.0+cu118`                     |
| CUDA / cuDNN                     | `11.8` / `8.7.0`                  |
| NumPy / OpenCV                   | `1.24.2` / `4.9.0`                |
| MMCV / MMEngine / MMSegmentation | `2.1.0` / `0.10.7` / `1.2.2`      |

We train in FP32 with TF32 and cuDNN benchmarking disabled. We set the random seed to `42` for Python, NumPy, and PyTorch.

## Inputs and preprocessing

We read optical images in **B, G, R** channel order and SAR images as a single channel. We standardize each channel using `(x - mean) / std` directly on the 8-bit pixel values, without first dividing by 255.

| Dataset     | Statistic          |         B |         G |         R |      SAR |
| ----------- | ------------------ | --------: | --------: | --------: | -------: |
| WHU-OPT-SAR | Mean               |    80.475 |    98.217 |   106.364 |   53.837 |
| WHU-OPT-SAR | Standard deviation |    29.480 |    26.953 |    24.829 |   48.475 |
| DDHR-SK     | Mean               | 166.90821 | 164.49541 | 162.66723 | 50.80659 |
| DDHR-SK     | Standard deviation |  37.17195 |  39.30031 |  41.66593 | 49.59050 |

During training, we apply the same geometric transformations to both images and the segmentation mask to preserve pixel alignment.

1. Sample a scale factor uniformly from `[0.5, 2.0]`. Resize the images with bilinear interpolation and the mask with nearest-neighbor interpolation.
2. If the resized tile is larger than the original, randomly crop it to the original size. Accept a crop if the most frequent class accounts for less than 75% of valid pixels, excluding ignored pixels. If none of 10 attempts meets this condition, use the last crop.
3. Apply horizontal and vertical flips independently, each with probability 0.5.
4. Standardize each image channel. If the tile is smaller than the original, pad the right and bottom edges to restore the original size. Use `0` for the standardized images and `255` for the mask.

At evaluation time, we use full tiles at their original resolution and apply the same channel standardization. We disable random augmentation and test-time augmentation.

## Training and optimization

We use the same number of optimizer updates on both datasets to keep the training budget comparable. We initialize the model independently for each run and reshuffle the samples before each pass through the training set.

| Parameter                           | Setting                                                      |
| ----------------------------------- | ------------------------------------------------------------ |
| Optimizer                           | AdamW                                                        |
| Initial learning rate               | `1e-4`                                                       |
| First and second moment decay rates | `β₁ = 0.9`, `β₂ = 0.999`                                     |
| Other AdamW settings                | `foreach=False`, with `eps` set to the default for the PyTorch version listed above |
| Weight decay                        | `0.05` for the regular parameter group and `0` for the group exempt from weight decay |
| Learning rate schedule              | Cosine annealing after each optimizer update, with `T_max = 80000` and `eta_min = 0` |
| Learning rate warmup                | None                                                         |
| Batch size (training / evaluation)  | `4` / `4`                                                    |
| Gradient accumulation steps         | `1`                                                          |
| Data loader workers                 | `4`                                                          |
| Training budget per dataset         | 80,000 updates covering 320,000 samples, including repeated samples |
| Ignore index                        | `255`, excluded from both loss computation and evaluation    |

## Checkpoint selection and evaluation

We save a checkpoint for resuming training every **4,000 updates** and evaluate on the entire selection split every **8,000 updates**. Each complete training run includes 10 scheduled evaluations.

1. Select the checkpoint with the highest **mIoU** on the full selection split. Compare unrounded scores and keep the earlier checkpoint in the event of a tie.
2. Report all metrics for a dataset using the same selected checkpoint. Additional evaluations and subgroup scores do not affect checkpoint selection.
3. After training, reload the selected checkpoint and repeat the evaluation on the full split using the same procedure. Verify the valid pixel count and confusion matrix against the original evaluation. The absolute difference for each primary metric must be at most `0.001` percentage points.

### Metrics

We exclude ignored pixels and sum the confusion matrices across all tiles. Rows represent ground-truth classes and columns represent predicted classes. We report all metrics as percentages.

| Metric       | Definition                                                   |
| ------------ | ------------------------------------------------------------ |
| IoU / mIoU   | Compute intersection over union (IoU) for each class. Mean IoU (mIoU) is the arithmetic mean over classes with a nonempty union. |
| OA           | Overall accuracy is the fraction of valid pixels classified correctly. |
| mF1          | Compute per-class F1 scores from the pooled confusion matrix and take the arithmetic mean over classes with a nonempty union. |
| Global Kappa | Compute Cohen’s κ from the pooled confusion matrix.          |
| mKappa       | Compute Cohen’s κ for each tile. Exclude tiles with no valid pixels, undefined κ, or observed agreement below the agreement expected by chance. Take the unweighted mean over the remaining tiles. |
