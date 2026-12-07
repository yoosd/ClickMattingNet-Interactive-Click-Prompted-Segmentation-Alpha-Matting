# ClickMattingNet: Click-Prompted Segmentation and Background Matting

A TensorFlow/Keras prototype for **interactive object selection and high-quality background removal**. A user indicates the intended object with positive and negative clicks. The network predicts several candidate object masks, selects a candidate using a learned IoU head, and refines the selected mask into a soft alpha matte for clean cut-outs.

> **Project status:** Research/prototype implementation in a Kaggle notebook. This repository snapshot contains the notebook implementation; it is not yet packaged as a standalone Python library or application.

---

## Contents

- [1. Overview](#1-overview)
- [2. Task and approach](#2-task-and-approach)
- [3. Model architecture](#3-model-architecture)
- [4. End-to-end data flow](#4-end-to-end-data-flow)
- [5. Loss functions](#5-loss-functions)
- [6. Datasets and data pipeline](#6-datasets-and-data-pipeline)
- [7. Training configuration](#7-training-configuration)
- [8. Evaluation metrics and results](#8-evaluation-metrics-and-results)
- [9. Inference and interactive usage](#9-inference-and-interactive-usage)
- [10. Environment and setup](#10-environment-and-setup)
- [11. Project structure and generated artifacts](#11-project-structure-and-generated-artifacts)
- [12. Limitations and future work](#12-limitations-and-future-work)
- [13. References and acknowledgements](#13-references-and-acknowledgements)

---

## 1. Overview

Removing the background from an image is not only a binary segmentation problem. A useful cut-out must identify the intended object and preserve uncertain boundaries such as hair, fur, thin structures, and partially transparent details.

ClickMattingNet approaches this as a two-stage prediction problem:

1. **Interactive segmentation:** positive and negative user clicks identify which object should be selected. The segmentation decoder predicts three candidate masks and a learned IoU score for each candidate.
2. **Alpha matting:** a separate refinement head uses the selected mask, the original RGB image, and shallow encoder features to estimate a soft alpha matte.

The image encoder is run once for each uploaded image. Subsequent user clicks reuse the cached image features and run the prompt encoder, mask decoder, and matting refiner again. A previous mask can also be fed back into the model so that a user can iteratively correct the selection.

### Main characteristics

| Property | Implementation |
|---|---|
| Task | Click-prompted instance segmentation and alpha matting for background removal |
| Framework | TensorFlow / Keras |
| Image input | RGB image, resized to `512 × 512` |
| Image backbone | ImageNet-pretrained MobileNetV2 |
| Prompt types | Positive clicks, negative clicks, previous predicted mask |
| Mask candidates | 3 |
| Sparse point slots | 8 |
| Mask decoder | 2 SAM-style two-way attention blocks |
| Matting head | Trimap branch + local alpha branch |
| Output | Selected binary mask, soft alpha matte, RGBA cut-out or composited image |
| Trainable parameters | Approximately **3.88 million** in the recorded notebook run |

The implementation borrows design ideas from promptable segmentation, iterative mask correction, and portrait matting. It is a custom TensorFlow/Keras model, **not an implementation of the official SAM, RITM, or P3M-Net models**.

---

## 2. Task and approach

### 2.1 Problem formulation

Given an RGB image \(I\) and a set of user prompts \(P\), predict the foreground object selected by the user.

The prompts contain:

- Positive points: pixels that should belong to the selected object.
- Negative points: pixels that should not belong to the selected object.
- An optional previous mask: the prediction from the preceding interaction step.

The segmentation branch predicts candidate mask logits:

\[
\{M_1, M_2, M_3\} = f_{\text{seg}}(I, P)
\]

An IoU prediction head estimates a quality score for each candidate:

\[
\hat{\mathbf{q}} = f_{\text{IoU}}(I, P)
\]

The candidate with the highest predicted score is selected:

\[
m^* = \operatorname*{argmax}_{m \in \{1,2,3\}} \hat{q}_m
\]

The selected mask is then passed to the matting refiner, which predicts trimap logits and a local alpha matte. The final alpha output combines the local matte with the predicted trimap classes.

### 2.2 Why segmentation and matting are separated

A binary mask answers *which pixels belong to the object*. It does not represent partial opacity at an edge. A hard mask can therefore create jagged contours or remove fine structures.

The model gives the two tasks different responsibilities:

- The segmentation decoder establishes object identity and approximate object extent using user clicks.
- The matting refiner estimates fine foreground opacity, guided by the RGB image and the selected segmentation mask.

This division is especially relevant when an image contains several objects: the clicks define which instance is selected, and the matting head refines that selected instance rather than trying to matte every object.

### 2.3 Interaction loop

```mermaid
flowchart TD
    A[Upload RGB image] --> B[Encode image once]
    B --> C[User adds positive or negative click]
    C --> D[Encode click and previous-mask prompts]
    D --> E[Predict 3 candidate masks and IoU scores]
    E --> F[Select candidate with highest predicted IoU]
    F --> G[Predict trimap and local alpha]
    G --> H[Fuse into final alpha matte]
    H --> I[Display mask and cut-out]
    I --> J{Needs correction?}
    J -- Yes --> C
    J -- No --> K[Export RGBA or composite]
```

---

## 3. Model architecture

The network is implemented by `ClickMattingNet` and contains four principal modules:

1. `ImageEncoder`
2. `PromptEncoder`
3. `MaskDecoder`
4. `MattingRefiner`

### 3.1 High-level architecture

```mermaid
flowchart TB
    IMG[RGB image<br/>512 x 512 x 3]

    subgraph IE[Image Encoder]
        BB[ImageNet MobileNetV2<br/>feature taps at strides 2, 4, 8, 16, 32]
        PR[1x1 channel projections]
        FUSE[Upsample stride-32 feature<br/>and fuse with stride-16 feature]
        FEATS[Image features<br/>f2, f4, f8, f16]
        BB --> PR --> FUSE --> FEATS
    end

    subgraph PE[Prompt Encoder]
        PM[Positive click map<br/>Negative click map<br/>Previous mask<br/>has_previous flag]
        DOWNSAMPLE[Convolutional downsampling]
        PFEATS[Prompt features<br/>p4, p8, p16]
        PM --> DOWNSAMPLE --> PFEATS
    end

    subgraph MD[Mask Decoder]
        F16[Combine f16 + p16]
        TOKENS[IoU token + 3 mask tokens<br/>+ up to 8 point tokens]
        TWO_WAY[2 two-way attention blocks<br/>and final token-to-image attention]
        UPSAMPLE[Upsample stride 16 to 8 to 4<br/>with f8 and f4 skip additions]
        HYPER[One hypernetwork per mask token]
        MASKS[3 full-resolution mask logits]
        IOU[IoU prediction head]
        F16 --> TWO_WAY
        TOKENS --> TWO_WAY
        TWO_WAY --> UPSAMPLE
        TWO_WAY --> HYPER
        UPSAMPLE --> HYPER --> MASKS
        TWO_WAY --> IOU
    end

    subgraph MR[Matting Refiner]
        GUIDE[RGB image + selected mask logits]
        ENCODER[Convolutional stem and downsampling<br/>with f2/f4 feature guidance]
        DUAL[Two residual refinement blocks]
        TRIMAP[Semantic branch<br/>3-class trimap logits]
        ALPHA[Detail branch<br/>local alpha matte]
        FUSION[Trimap-guided alpha fusion]
        GUIDE --> ENCODER --> DUAL
        DUAL --> TRIMAP --> FUSION
        DUAL --> ALPHA --> FUSION
    end

    IMG --> IE
    IMG --> GUIDE
    FEATS --> F16
    FEATS --> UPSAMPLE
    FEATS --> ENCODER
    PFEATS --> F16
    MASKS --> GUIDE
    IOU --> SELECT[Select candidate with highest IoU score]
    SELECT --> GUIDE
    FUSION --> OUT[Final alpha matte<br/>512 x 512 x 1]
```

### 3.2 Image encoder

The image encoder uses **MobileNetV2 with ImageNet weights** and `include_top=False`. The implementation scans the backbone outputs and selects feature maps at spatial strides 2, 4, 8, 16, and 32.

For a `512 × 512` input, the projected feature maps have these dimensions:

| Feature | Spatial size | Channels | Role |
|---|---:|---:|---|
| `f2` | `256 × 256` | 24 | High-resolution detail guidance for matting |
| `f4` | `128 × 128` | 32 | Fine segmentation and matting guidance |
| `f8` | `64 × 64` | 64 | Intermediate decoder skip |
| `f16` | `32 × 32` | 128 | Transformer image embedding |
| `f32` | `16 × 16` | 128 before fusion | Coarse/global context |

Each selected backbone feature is projected with a `1 × 1` convolution. The stride-32 feature is bilinearly resized to the stride-16 resolution, added to `f16`, and processed by a `ConvIN` block. This injects coarse context into the transformer-scale representation.

The notebook configures `BACKBONE_TRAINABLE = True`, so non-BatchNorm backbone weights can be fine-tuned. Its 52 BatchNormalization layers are frozen, and the backbone is always called with `training=False`. The recorded run successfully loaded ImageNet MobileNetV2 weights.

**Input preprocessing:** RGB values are first scaled to `[0, 1]`; MobileNetV2 receives `2x - 1`, giving values in `[-1, 1]`.

### 3.3 Dense prompt encoder

The prompt encoder converts four full-resolution channels into multiscale prompt features:

| Channel | Meaning |
|---|---|
| 1 | Positive click disk map |
| 2 | Negative click disk map |
| 3 | Signed previous mask, enabled only when a previous mask exists |
| 4 | Broadcast `has_prev` flag |

The resulting tensor is passed through four stride-2 convolutional stages:

| Stage | Output size | Channels |
|---|---:|---:|
| First downsampling | `256 × 256` | 16 |
| `p4` | `128 × 128` | 32 |
| `p8` | `64 × 64` | 64 |
| `p16` | `32 × 32` | 128 |

The prompt features are added to the matching image features before decoding:

\[
\tilde f_s = f_s + p_s,\qquad s \in \{4,8,16\}
\]

The point coordinates are also passed to the mask decoder as sparse prompts.

### 3.4 Sparse point encoding and positional embeddings

The decoder supports up to eight point slots. Each point has:

- A normalized \((x,y)\) coordinate in `[0, 1]`.
- A label: positive, negative, or padding.

Coordinates are encoded with a fixed random Fourier positional embedding. The same Gaussian projection matrix is used for image-grid locations and click locations, allowing the point tokens and image tokens to share a positional representation.

A learned label embedding is added to each point embedding. Padded points are masked out of attention.

### 3.5 Two-way transformer mask decoder

The mask decoder operates on the stride-16 image feature map, which has shape:

\[
B \times 32 \times 32 \times 128
\]

The spatial feature map is flattened into 1,024 image tokens of width 128. The decoder also creates four learned output tokens:

- One IoU token.
- Three mask tokens.

Up to eight sparse point tokens are appended, giving at most 12 tokens in the decoder sequence.

The decoder contains **two `TwoWayAttentionBlock` layers**, each with four attention heads. Each block performs:

1. Token self-attention.
2. Token-to-image cross-attention.
3. A GELU MLP with hidden width `4 × 128`.
4. Image-to-token cross-attention.

Layer normalization is applied around the residual updates. A final token-to-image attention operation updates the tokens before mask generation.

### 3.6 Mask upsampling and hypernetwork generation

The updated image representation is reshaped to a `32 × 32 × 128` feature map and upsampled through two transposed-convolution stages:

| Stage | Spatial size | Channels | Skip connection |
|---|---:|---:|---|
| Stride 16 → 8 | `64 × 64` | 64 | Add `f8 + p8` |
| Stride 8 → 4 | `128 × 128` | 32 | Add `f4 + p4` |

An additional `ConvIN` block refines the stride-4 feature map.

Each of the three mask tokens is passed through its own hypernetwork MLP:

\[
128 \rightarrow 128 \rightarrow 128 \rightarrow 32
\]

The resulting per-mask vector is used as a dynamic linear projection over the stride-4 feature map:

\[
L_{b,h,w,m} =
\sum_c E_{b,h,w,c} W_{b,m,c}
\]

The three low-resolution mask logits are bilinearly resized to `512 × 512`.

A separate IoU MLP maps the IoU token through two 128-dimensional GELU layers and predicts three candidate-quality scores. At inference, the candidate with the highest predicted score is selected by `argmax`.

The three candidates are trained with a min-over-candidates segmentation objective. The implementation encourages candidate specialization, but it does not enforce a fixed semantic meaning such as “whole object”, “part”, or “subpart” for a particular token index.

### 3.7 Matting refiner

The matting refiner receives:

- The original normalized RGB image.
- The selected mask logits, scaled and passed through `tanh`.
- The stride-2 and stride-4 image features from the image encoder.

The RGB image and selected mask logits are concatenated to form a four-channel guidance tensor:

\[
G = [I,\ \tanh(M^*/4)]
\]

The refiner has a shared feature stem followed by two branches.

#### Shared feature extraction

| Operation | Output size | Channels |
|---|---:|---:|
| `5 × 5` stem | `512 × 512` | 24 |
| Stride-2 convolution + projected `f2` | `256 × 256` | 32 |
| Stride-2 convolution + projected `f4` | `128 × 128` | 64 |
| Two `ResIN` blocks | `128 × 128` | 64 |

`ConvIN` uses reflection padding, convolution, InstanceNorm, and (where specified) ReLU. `ResIN` contains two convolutional InstanceNorm blocks and a residual addition.

#### Semantic branch: trimap prediction

The semantic branch applies 64-channel and 32-channel convolutional blocks, resizes the feature map to full resolution, and predicts three trimap logits:

- Class 0: background.
- Class 1: unknown / boundary region.
- Class 2: foreground.

#### Detail branch: local alpha prediction

The detail branch upsamples the shared feature representation and fuses it with shallow features from the stride-2 and full-resolution stem. A final convolution and sigmoid produce a local alpha estimate:

\[
\alpha_{\text{local}} \in [0,1]^{512 \times 512}
\]

#### Trimap-guided fusion

The predicted trimap is converted to a class map using `argmax`. The final alpha output is:

\[
\alpha =
\alpha_{\text{local}} \cdot \mathbb{1}[\text{unknown}]
+ \mathbb{1}[\text{foreground}]
\]

Thus, predicted background pixels receive alpha 0, predicted foreground pixels receive alpha 1, and predicted unknown pixels use the local soft alpha estimate.

### 3.8 Normalization and padding

The custom convolutional blocks use **InstanceNorm**, not BatchNorm. Instance statistics are computed over the spatial dimensions for each sample. Convolutions use reflection padding to reduce artificial edge effects.

The transformer blocks use LayerNorm with epsilon `1e-5`. The pretrained MobileNetV2 backbone retains its own BatchNorm layers, but those layers are frozen and the backbone runs in inference mode.

---

## 4. End-to-end data flow

### 4.1 Training inputs

The training batch contains image data, segmentation and alpha targets, trimap targets, click maps, previous-mask prompts, point coordinates, and flags indicating which supervision source supplied a sample.

| Tensor | Shape per sample | Purpose |
|---|---|---|
| `image` | `512 × 512 × 3` | RGB input in `[0, 1]` |
| `gt_mask` | `512 × 512 × 1` | Binary segmentation target |
| `gt_alpha` | `512 × 512 × 1` | Soft alpha target for P3M; binary mask for COCO |
| `trimap` | `512 × 512 × 1` | Values `0`, `128`, `255` |
| `alpha_w` | `512 × 512 × 1` | Pixel weights for alpha loss |
| `pos_map` | `512 × 512 × 1` | Positive click disks |
| `neg_map` | `512 × 512 × 1` | Negative click disks |
| `prev_map` | `512 × 512 × 1` | Simulated previous prediction |
| `has_prev` | scalar | Indicates whether a previous mask is present |
| `has_alpha` | scalar | Indicates real alpha-matte supervision |
| `coords` | `8 × 2` | Normalized sparse point coordinates |
| `labels` | `8` | Positive, negative, or padded point labels |

### 4.2 Click simulation

Clicks are simulated from the target binary mask:

- The first positive click is placed at the deepest interior point, found using a distance transform.
- Additional positive points are sampled from the object interior, with distance-weighted sampling.
- Negative clicks are sampled from a nearby exterior ring, another object in the same image when available, or the background.
- Each click is rasterized into a disk with radius 6 pixels.
- The number of positive clicks is sampled from 1–3; the number of negative clicks is sampled from 0–3.
- At most eight sparse points are passed to the decoder.

For 50% of training examples, a synthetic previous mask is generated. It is degraded using random erosion, dilation, removal of an object region, or leakage into the background, followed by Gaussian blur. This simulates the previous prediction that will be fed back during iterative inference.

### 4.3 Trimap and alpha weighting

Trimaps are generated from the alpha target. An eroded definite-foreground region and a dilated non-zero region define the known foreground and uncertain band. The trimap uses the P3M convention:

- `0`: background.
- `128`: unknown.
- `255`: foreground.

For P3M samples, the alpha loss is weighted uniformly. For COCO samples, the implementation down-weights the uncertain boundary band because COCO polygon masks are binary annotations rather than true soft alpha mattes.

### 4.4 Dataset pipeline

```mermaid
flowchart TD
    COCO[COCO instance polygons] --> CROP[Object-centric crop and resize]
    P3M[P3M-10k images and alpha mattes] --> PCROP[Boundary-aware random crop and resize]
    CROP --> CLICK[Simulate clicks and previous mask]
    PCROP --> CLICK
    CLICK --> TRI[Build trimap and alpha weights]
    TRI --> MIX[Mix sources with 0.5 / 0.5 sampling weights]
    MIX --> BATCH[Batch 4 and prefetch]
    BATCH --> NET[ClickMattingNet]
    NET --> LOSS[Segmentation, IoU, trimap and alpha losses]
    LOSS --> OPT[Gradient accumulation and Adam update]
```

---

## 5. Loss functions

The training objective combines segmentation, candidate-IoU prediction, trimap classification, alpha regression, and multiscale edge/detail supervision.

### 5.1 Segmentation loss: focal + Dice, with min-over-masks

For each candidate mask \(m\), the implementation calculates focal loss and Dice loss:

\[
L_{\text{seg}}^{(m)}
=
20 L_{\text{focal}}^{(m)}
+
L_{\text{Dice}}^{(m)}
\]

The focal loss uses \(\alpha=0.25\) and \(\gamma=2\). This reduces the contribution of already-easy pixels and gives more emphasis to harder examples.

The Dice loss is based on the sigmoid mask probabilities:

\[
L_{\text{Dice}}
=
1 -
\frac{2\sum_i p_i y_i + \epsilon}
{\sum_i p_i + \sum_i y_i + \epsilon}
\]

Only the candidate with the lowest combined focal-plus-Dice loss contributes to the segmentation loss for that sample:

\[
L_{\text{seg}}
=
\frac{1}{B}
\sum_{b=1}^{B}
\min_m L_{\text{seg},b}^{(m)}
\]

This is the notebook's min-over-mask-candidates training strategy.

### 5.2 IoU prediction loss

The decoder predicts one IoU score for each of the three candidate masks. The target IoU is calculated from the thresholded mask prediction and ground-truth binary mask. The IoU target is detached from the gradient graph.

\[
L_{\text{IoU}}
=
\operatorname{MSE}(\hat{\mathbf{q}}, \mathbf{q})
\]

This trains the quality head to estimate the overlap quality of its corresponding mask candidate.

### 5.3 Trimap classification loss

The semantic branch predicts three classes. The target values `0`, `128`, and `255` are mapped to class indices `0`, `1`, and `2`.

The loss is sparse categorical cross-entropy:

\[
L_{\text{trimap}}
=
\operatorname{CE}(\text{trimap}, \text{trimap logits})
\]

### 5.4 Weighted alpha L1 loss

The local alpha matte and the fused alpha output are each supervised against the ground-truth alpha matte with pixel weights:

\[
L_{\alpha}
=
L_{1,w}(\alpha_{\text{fused}}, \alpha_{\text{gt}})
+
L_{1,w}(\alpha_{\text{local}}, \alpha_{\text{gt}})
\]

The weighted L1 term is normalized by the sum of the pixel weights. P3M samples use uniform weights; COCO samples reduce the weight near uncertain polygon boundaries.

### 5.5 Laplacian pyramid loss

A four-level Laplacian-style loss is applied to the local alpha prediction and the ground-truth alpha matte. At each level, the implementation compares Gaussian-blurred high-frequency residuals and then downsamples the blurred images. A final low-resolution absolute-error term is added.

This term is gated by `has_alpha`: it is applied only to samples with real alpha supervision (P3M), not to binary COCO masks. This avoids teaching the network that a polygon boundary is a true soft matte edge.

### 5.6 Complete objective and weights

The total objective is:

\[
\boxed{
L_{\text{total}}
=
L_{\text{seg}}
+
1.0L_{\text{IoU}}
+
1.0L_{\text{trimap}}
+
2.0L_{\alpha}
+
1.0L_{\text{lap}}
}
\]

| Component | Weight | Notes |
|---|---:|---|
| Focal term inside segmentation loss | 20.0 | Focal loss, \(\alpha=0.25,\ \gamma=2\) |
| Dice term inside segmentation loss | 1.0 | Combined with focal per mask candidate |
| IoU prediction | 1.0 | MSE between predicted and target candidate IoUs |
| Trimap cross-entropy | 1.0 | Three-class semantic trimap prediction |
| Alpha loss | 2.0 | Weighted L1 on both fused and local alpha |
| Laplacian loss | 1.0 | Applied only to samples with real alpha mattes |

The training loss is an optimization objective. It is **not** an evaluation metric and should not be compared directly with IoU, SAD, or MSE.

---

## 6. Datasets and data pipeline

The notebook combines two supervision sources with different roles.

### 6.1 COCO 2017: instance selection and click supervision

**Source:** COCO 2017 instance annotations.

The code reads `instances_train2017.json` and `instances_val2017.json` and rasterizes polygon segmentations with OpenCV. It skips `iscrowd` annotations and annotations whose segmentation is not a usable polygon list. Compressed RLE crowd masks are therefore not used.

The indexer applies two size filters:

- Instance area must be at least 2,500 pixels.
- Instance area must be at least 0.5% of its source image.

The training index is capped at 150,000 instances. The validation index is capped at 4,000 instances.

| Split | Indexed instances | Images containing indexed instances |
|---|---:|---:|
| COCO training | 150,000 | 58,089 |
| COCO validation | 4,000 | 1,505 |

**Preprocessing and augmentation**

- Convert BGR images loaded by OpenCV to RGB.
- Rasterize the selected polygon into a binary mask.
- Use an object-centric square crop during training. The crop scale is sampled from 1.3–3.0 times the larger bounding-box dimension, with center jitter.
- Resize image and mask to `512 × 512`.
- Apply horizontal flip with probability 0.5.
- Simulate positive/negative clicks and a previous mask.
- Use binary alpha targets and down-weight the uncertain boundary band for alpha regression.

The notebook uses the Kaggle dataset path `awsaf49/coco-2017-dataset` for the COCO files.

### 6.2 P3M-10k: high-quality alpha supervision

**Source:** P3M-10k, using the `blurred_image` and `mask` folders.

The notebook uses the P3M training images and masks, and the `P3M-500-P` validation subset.

| Split | Image/mask pairs |
|---|---:|
| P3M training | 9,421 |
| P3M validation (`P3M-500-P`) | 500 |

**Preprocessing and augmentation**

- Read the image and grayscale alpha matte.
- Normalize the alpha matte to `[0, 1]`.
- During training, choose a square crop from 512, 768, or 1024 pixels, limited by the source dimensions.
- With probability 0.7, place the crop using a sampled location near alpha-transition pixels; otherwise sample a random crop.
- Resize image and alpha matte to `512 × 512`.
- Apply horizontal flip with probability 0.5.
- Generate clicks from the binarized alpha target and build a trimap from the original soft alpha.

P3M samples set `has_alpha = 1`, allowing the Laplacian loss to use genuine soft matte supervision.

### 6.3 Mixed-source sampling

The two datasets are mixed with equal sampling weights:

| Source | Sampling weight | Main supervision |
|---|---:|---|
| COCO | 0.5 | Instance mask, object selection, click supervision |
| P3M-10k | 0.5 | Soft alpha matte and boundary detail |

These are **sampling weights**, not percentages of the total number of indexed records. The datasets are repeated and sampled into a mixed stream.

### 6.4 Dataset caveats

- The COCO annotations are polygon-based; crowd/RLE annotations are skipped by this loader.
- COCO masks are binary and are not treated as true alpha mattes.
- P3M training images are face-blurred images, and the configured validation set is `P3M-500-P`.
- The reported validation numbers are produced by the mixed validation stream, not by a separate full COCO test or full P3M-10k test benchmark.

---

## 7. Training configuration

The following values are taken from the notebook configuration and recorded run.

| Setting | Value |
|---|---:|
| Input resolution | `512 × 512` |
| Physical batch size | 4 |
| Gradient accumulation steps | 4 |
| Effective batch size | 16 |
| Epochs | 24 |
| Steps per epoch | 1,200 micro-batches |
| Validation steps | 50 |
| Optimizer | Adam |
| Base learning rate | `2e-4` |
| Warmup | 800 optimizer updates |
| Minimum learning rate | `1e-5` (`5%` of base LR) |
| LR schedule | Linear warmup followed by cosine decay |
| Adam epsilon | `1e-8` |
| Global gradient clipping | 5.0 |
| Mixed precision | Disabled; float32 policy |
| Random seed | 42 |
| Backbone | Trainable MobileNetV2, with BatchNorm layers frozen |

The schedule is defined over 7,200 optimizer updates:

\[
\frac{1,200\ \text{micro-batches}}{4\ \text{accumulation steps}}
\times 24\ \text{epochs}
= 7,200\ \text{updates}
\]

Gradients are accumulated over four micro-batches before an optimizer update. The implementation clips the accumulated gradient global norm to 5.0.

### Recorded runtime environment

The executed notebook reports:

- TensorFlow 2.20.0
- Keras 3.13.2
- OpenCV 4.13.0
- NVIDIA Tesla P100 GPU with approximately 16 GB memory
- Float32 mixed-precision policy

The notebook logs approximately 8 minutes per training epoch in this environment. Runtime depends on the Kaggle instance, input pipeline, and hardware.

---

## 8. Evaluation metrics and results

### 8.1 Metrics implemented

| Metric | What it measures | Preferred direction |
|---|---|---|
| Mask IoU / mIoU | Intersection-over-union of predicted and target binary masks | Higher |
| IoU@k | Mean mask IoU after `k` simulated interaction clicks | Higher |
| NoC@90 | Mean number of clicks needed to reach IoU 0.90 | Lower |
| SAD | Sum of absolute alpha error, divided by 1,000 in the implementation | Lower |
| MSE | Mean squared alpha error | Lower |
| MAD | Mean absolute alpha error | Lower |

The notebook also defines a **boundary IoU** helper that computes IoU in a band around the predicted and target mask boundaries. This helper is not included in the logged training/validation results in the saved run.

Similarly, a NumPy helper can return SAD, MSE, and MAD, but the saved validation loop logs SAD and MSE; MAD is not included in the reported training history.

For the validation loop, SAD and MSE are calculated from the fused alpha output and the alpha target. The validation `mask IoU` is calculated from the selected mask logits.

### 8.2 Best checkpoint

The notebook chooses the best checkpoint using:

\[
\text{score}
=
\text{val\_maskIoU}
-
0.02 \times \text{val\_SAD}
\]

The best recorded score is **0.7733 at epoch 21**. This checkpoint is saved as:

`/kaggle/working/ckpt/clickmat_best.weights.h5`

Best-checkpoint validation metrics from epoch 21:

| Metric | Value | Interpretation |
|---|---:|---|
| Validation mask IoU | **0.8610** | Selected binary mask overlap |
| Validation SAD | **4.3863** | Lower alpha absolute error is better |
| Validation MSE | **0.0143** | Lower alpha squared error is better |
| Validation total loss | 0.4210 | Composite training objective, not a quality metric |
| Best selection score | **0.7733** | Internal checkpoint-selection score |

These values are averages from the notebook's 50-step mixed validation stream. They are not results on a separate held-out test benchmark.

### 8.3 Interactive evaluation

The notebook evaluates iterative interaction every three epochs on 40 selected validation records. Because the COCO validation records are available, the `source='auto'` path selects the COCO validation records for this interactive evaluation.

At epoch 21, the interactive evaluation reported:

| Metric | Value |
|---|---:|
| IoU@1 | 0.469 |
| IoU@2 | 0.486 |
| IoU@3 | 0.491 |
| IoU@4 | 0.490 |
| IoU@5 | 0.491 |
| NoC@90 | 5.875 |
| Alpha SAD | 21.751 |

The interactive evaluator starts with a positive click at the center of the target object's distance transform. Later simulated clicks are placed in the largest remaining false-positive or false-negative error region. The previous predicted mask is fed back at each step.

**NoC@90 interpretation:** the evaluation is limited to five clicks. An image that does not reach IoU 0.90 within those five clicks is assigned a value of six for the NoC calculation. Therefore, the reported mean of 5.875 indicates that the IoU 0.90 target was rarely reached within the five-click budget in this evaluation. It should not be presented as evidence that the target was reliably achieved.

`Alpha SAD` in this interactive table is computed on the same COCO validation examples, whose alpha targets are binary masks. It is not the same as a dedicated P3M soft-matting benchmark.

### 8.4 Final-epoch reference

For completeness, epoch 24 (the final training epoch, not the selected best checkpoint) reported:

| Metric | Epoch 24 |
|---|---:|
| Validation mask IoU | 0.8435 |
| Validation SAD | 4.9875 |
| Validation MSE | 0.0166 |
| Validation total loss | 0.4559 |
| Interactive IoU@1 | 0.474 |
| Interactive IoU@2 | 0.486 |
| Interactive IoU@3 | 0.485 |
| Interactive IoU@4 | 0.476 |
| Interactive IoU@5 | 0.466 |
| Interactive NoC@90 | 5.775 |
| Interactive alpha SAD | 27.244 |

The epoch-21 checkpoint remains the selected checkpoint because it achieved the highest internal selection score.

### 8.5 Model size and timing observations

| Measurement | Recorded value |
|---|---:|
| Total trainable parameters | **3.88 M** |
| Image encoder | 2.59 M |
| Prompt encoder | 0.10 M |
| Mask decoder | 0.92 M |
| Matting refiner | 0.26 M |
| Image encoding in one demo | 161 ms |
| First click prediction in the same demo | 311 ms |

The latency values are individual observations from the notebook demo on a Tesla P100, not a repeated or statistically controlled benchmark. They should not be interpreted as a stable FPS or production latency result. The notebook does not report FLOPs or a standardized CPU/mobile inference benchmark.

### 8.6 Qualitative results

The notebook generates sample grids containing the input with click locations, the selected mask, the alpha prediction, and a white-background cut-out. It also saves an interactive demo.

Add the generated images to the repository before enabling these links:

| Asset | Suggested path |
|---|---|
| Architecture overview | `assets/architecture.png` |
| Training/validation curves | `assets/training_curves.png` |
| Validation predictions | `assets/validation_samples.png` |
| Interactive click demo | `assets/demo_interactive.png` |
| Background-removal example | `assets/cutout_demo.png` |

<!-- Uncomment these image references after adding the assets:
![Architecture](assets/architecture.png)
![Validation examples](assets/validation_samples.png)
![Interactive demo](assets/demo_interactive.png)
-->

---

## 9. Inference and interactive usage

The notebook exposes an `InteractiveSegmenter` session class. The intended workflow is:

1. Create a session.
2. Call `set_image()` once to resize the image and cache its image features.
3. Add positive and negative clicks using original-image pixel coordinates.
4. Call `predict()` after each click.
5. Export the result as an RGBA PNG or composite it over a chosen background.

### 9.1 Load the best checkpoint

The notebook saves and loads Keras weights with the `.weights.h5` format. The model architecture must be instantiated before loading the checkpoint.

```python
# Run the notebook cells that define ClickMattingNet and build `model` first.
model.load_weights("/kaggle/working/ckpt/clickmat_best.weights.h5")

segmenter = InteractiveSegmenter(model)
```

### 9.2 Interactive example

```python
import cv2

# Load an image as RGB.
bgr = cv2.imread("photo.jpg", cv2.IMREAD_COLOR)
if bgr is None:
    raise FileNotFoundError("Could not read photo.jpg")

image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# Create a session and encode the image once.
segmenter = InteractiveSegmenter(model)
encode_seconds = segmenter.set_image(image_rgb)

# Positive click: select the object.
# Coordinates are in the original image's pixel coordinate system.
result = segmenter.add_click(x=320, y=240, positive=True)

# Optional negative click: mark a region that should be excluded.
# result = segmenter.add_click(x=30, y=30, positive=False)

# `result` contains:
#   result["mask"]        - selected mask probability at 512 x 512
#   result["alpha"]       - alpha matte resized to original image resolution
#   result["alpha_small"] - alpha matte at 512 x 512
#   result["iou_scores"]  - three predicted candidate IoU scores
#   result["selected"]    - selected candidate index
#   result["all_masks"]   - all three candidate mask probabilities

# Export transparent RGBA cut-out.
segmenter.save_png("cutout.png")
```

### 9.3 Convenience function in the notebook

The notebook also defines:

```python
result = remove_background(
    image_path="photo.jpg",
    clicks=[(320, 240, True)],
    out_path="cutout.png",
)
```

`clicks` is a list of `(x, y, positive)` tuples in the loaded image's original pixel coordinates. If `bg` is supplied, the function returns a composite over that color; otherwise it returns an RGBA cut-out.

### 9.4 High-resolution alpha refinement

The network predicts alpha at `512 × 512`. During interactive inference, the alpha map is bilinearly resized to the original image dimensions. When `refine_hires=True`, a guided filter uses the original RGB image as guidance to refine the upsampled alpha edges.

This post-processing step does not change the segmentation mask; it refines the full-resolution alpha matte.

> **Important:** the code examples above assume the notebook's model classes, helper functions, and checkpoint are available in the current Python session. The provided project snapshot does not yet contain a standalone inference package or a committed checkpoint.

---

## 10. Environment and setup

### 10.1 Notebook environment

The implementation was developed and executed in Kaggle. The notebook expects the datasets to be available under `/kaggle/input/` and writes checkpoints, history, and visual outputs under `/kaggle/working/`.

The core Python imports are:

- `tensorflow`
- `numpy`
- `opencv-python` (`cv2`)
- `matplotlib`
- `tqdm`

The first notebook cell also imports `pandas` and `kagglehub` for Kaggle environment setup.

The recorded run used TensorFlow 2.20.0, Keras 3.13.2, and OpenCV 4.13.0. These are the versions shown in the notebook output; no pinned `requirements.txt` is included in the supplied project.

### 10.2 Dataset setup

Attach or download the datasets so the paths in the notebook resolve:

**COCO 2017**
- `train2017/`
- `val2017/`
- `annotations/instances_train2017.json`
- `annotations/instances_val2017.json`

**P3M-10k**
- `train/blurred_image/`
- `train/mask/`
- `validation/P3M-500-P/blurred_image/`
- `validation/P3M-500-P/mask/`

Update the path constants in the configuration/data-indexing cells if your dataset directory structure differs.

### 10.3 Running the notebook

1. Open `sam-like-background-remover.ipynb` in Kaggle or a compatible Jupyter environment.
2. Attach the COCO 2017 and P3M-10k datasets.
3. Verify the dataset paths and available GPU memory.
4. Run the notebook cells in order to build the indices, data pipelines, model, losses, optimizer, and training loop.
5. After training, retrieve `ckpt/clickmat_best.weights.h5` from the notebook output directory.
6. Use the `InteractiveSegmenter` class or `remove_background()` helper for inference.

The notebook configures a fixed `512 × 512` model input and asserts that the resolution is divisible by 32.

---

## 11. Project structure and generated artifacts

The supplied project snapshot contains one notebook. The following is the structure directly established by the uploaded file and its runtime paths:

```text
project/
└── sam-like-background-remover.ipynb
```

During a Kaggle run, the notebook writes:

```text
/kaggle/working/
├── ckpt/
│   ├── clickmat_epoch01.weights.h5
│   ├── ...
│   └── clickmat_best.weights.h5
├── samples/
│   ├── init_epoch000.png
│   ├── val_epoch001.png
│   └── ...
├── history.json
├── demo_interactive.png
└── cutout_demo.png
```

The runtime artifacts above are generated by the notebook; they are not included in the uploaded notebook file itself. The epoch checkpoint names shown are produced by the training loop.

A future packaged repository could separate the notebook's cells into files such as `model/`, `data/`, `training/`, and `inference/`, but those directories are **not present in the supplied project snapshot**.

---

## 12. Limitations and future work

### 12.1 Current limitations established by the implementation

- **Fixed input size:** the network is built around `512 × 512` inputs, with spatial dimensions assumed to be divisible by 32.
- **Aspect-ratio handling:** `InteractiveSegmenter.set_image()` resizes every image directly to a square. This can distort non-square images; it does not preserve aspect ratio with letterboxing.
- **COCO mask quality:** COCO polygon annotations are binary and crowd/RLE annotations are skipped. They do not provide the soft boundary information available in true alpha mattes.
- **Limited interactive evaluation:** the saved interactive evaluation uses 40 COCO validation records and at most five clicks. It is a small evaluation protocol, not a broad benchmark.
- **No independent test benchmark:** the recorded metrics are validation metrics; the notebook does not report a separate held-out test-set evaluation.
- **Latency evidence is limited:** only a single demo's image-encoding and first-click timings are printed. There is no repeated latency, FPS, CPU, or mobile benchmark.
- **Notebook-centric delivery:** model, data, training, and inference code are stored in one notebook. A reusable Python package, API, or user interface is not included in the supplied snapshot.
- **No video tracking pipeline:** the implementation provides interactive processing for individual images; it does not implement temporal tracking or video segmentation.

### 12.2 Potential future work

These are possible directions, not features already implemented:

- Preserve aspect ratio with letterbox preprocessing and correctly map click coordinates back to the original image.
- Evaluate on a dedicated held-out portrait-matting test set and report standard P3M metrics separately from COCO binary-mask results.
- Increase the number of interactive evaluation images and report confidence intervals or repeated-run variability.
- Add explicit boundary-IoU reporting to complement region IoU.
- Benchmark on target CPUs and mobile hardware; profile image encoding separately from per-click decoding.
- Export and test a deployment format such as TensorFlow Lite, after verifying the compatibility of attention and guided-filter operations.
- Package the model, preprocessing, checkpoint loading, and inference API into reusable modules.
- Extend the image interaction pipeline to video only after adding an explicit temporal consistency or object-tracking component.

---

## 13. References and acknowledgements

The implementation uses or adapts ideas associated with the following work. These references describe the inspirations and data sources; they do not imply that this project reproduces the original methods.

1. **Segment Anything (SAM)** — Alexander Kirillov et al., 2023. Promptable segmentation, image/prompt encoder separation, mask tokens, and ambiguity-aware mask outputs.  
   https://arxiv.org/abs/2304.02643

2. **Reviving Iterative Training with Mask Guidance for Interactive Segmentation (RITM)** — Konstantin Sofiiuk, Ilia A. Petrov, and Anton Konushin, 2021. Iterative click-based segmentation and previous-mask guidance.  
   https://arxiv.org/abs/2102.06583

3. **Privacy-Preserving Portrait Matting / P3M-10k** — Jizhizi Li et al., 2021. The P3M-10k dataset and portrait-matting context.  
   https://arxiv.org/abs/2104.14222  
   Official project and dataset resources: https://github.com/ViTAE-Transformer/P3M-Net

4. **MobileNetV2: Inverted Residuals and Linear Bottlenecks** — Mark Sandler et al., CVPR 2018. The image backbone used by the notebook.  
   https://arxiv.org/abs/1801.04381

5. **Microsoft COCO: Common Objects in Context** — COCO dataset and instance annotations.  
   https://cocodataset.org/

### Acknowledgements

This project builds on the ideas and resources documented in the papers and dataset resources above. Please consult the original licenses and terms for the datasets, pretrained weights, and third-party dependencies before redistribution or commercial use.

---

## Reproducibility notes

- The configuration values and result tables in this README are transcribed from the uploaded notebook and its saved execution outputs.
- The best checkpoint recorded by the notebook is the epoch-21 checkpoint selected with `val_maskIoU - 0.02 × val_SAD`.
- The validation metrics are specific to the notebook's mixed COCO/P3M validation stream and should not be presented as standardized benchmark scores.
- No model checkpoint, dataset files, `requirements.txt`, or generated visualization assets were part of the supplied notebook attachment.
