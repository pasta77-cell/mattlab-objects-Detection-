# Underwater Plastic Bag vs. Jellyfish Detection (`detection.m`)

A MATLAB image-processing pipeline for classifying underwater images into **plastic bags** (`Sachet en plastique`) or **jellyfish** (`Méduse`) using underwater background modeling, shape matching (rotation/mirror-invariant IoU + Hu moments), and biological color/morphology penalties.

## Repository Contents

| File(s) | Description |
| --- | --- |
| `detection.m` | Main MATLAB script containing the full detection pipeline and local helper functions. |
| `p1.png` – `p4.png` | Reference silhouettes of plastic bags used as shape templates. |
| `11.png` – `16.png`, `21.png` – `26.png` | 12 underwater test images classified by the script. |

## Requirements

- **MATLAB** (R2016b or newer, required for local functions inside scripts)
- **Image Processing Toolbox** (`rgb2lab`, `rgb2hsv`, `graythresh`, `imopen`, `imclose`, `imfill`, `bwareaopen`, `bwlabel`, `regionprops`, `imcrop`, `imresize`, `imrotate`, `medfilt2`, `strel`)

## Usage

1. Open MATLAB and set the current working directory to this folder.
2. Run the script from the MATLAB Command Window:

```matlab
detection
```

The script automatically loads `p1.png`–`p4.png` as the reference database and looks up each test image (`11`–`16`, `21`–`26`) as `.png` first, then `.jpg`.

## How It Works

### 1. Reference Database Preparation
Each reference template (`p1.png`–`p4.png`) is converted to grayscale (if RGB), thresholded (`> 128`), hole-filled, reduced to its main connected component, and represented by:
- A `64 × 64` aspect-ratio-preserving normalized binary mask (`normaliserMasque`).
- Its first 4 log-scaled Hu invariant moments (`extraireMomentsHu`).

### 2. Preprocessing & Underwater Segmentation (`segmenterSousMarin`)
- Images larger than `360 px` on their longest side are downscaled for fast, uniform processing.
- The image is converted to CIE `L*a*b*`, and a 2D linear plane `(Lbg, Abg, Bbg)` is fit to border pixels with MAD-based outlier rejection to model water color gradients.
- An asymmetric distance from the water plane is computed (suppressing dark background regions such as rocks/corals where `L < Lbg - 6` and `a < 4`), filtered with a `5 × 5` median filter, and binarized with a relaxed Otsu threshold (`0.85 × graythresh`).
- Morphological opening (`disk`, radius 3), closing (`disk`, radius 7), hole filling, and small-component removal (`< 0.5%` of image area) refine the mask.
- `garderObjetPrincipal` selects the primary subject by weighting area against distance from the image center while penalizing top-edge surface reflections.

### 3. Shape Matching
- `precalculerRotations` generates 48 variants of the normalized test mask (24 rotations from `0°` to `345°` in `15°` increments × original and horizontally flipped).
- Against each reference template (`p1`–`p4`), the script computes:
  - **Max IoU** (`calculerMaxIoU`) across all 48 orientations.
  - **Hu Moment Similarity**: `simHu = exp(-0.8 * norm(huTest - baseHu(i, :)))`.
  - **Shape Score**: `scoreForme = 0.70 * iou + 0.30 * simHu`.
- The highest `scoreForme` and closest reference template are kept.

### 4. Jellyfish Penalties
To distinguish translucent jellyfish that may share rough silhouettes with plastic bags, two penalties (each capped at `0.50`) are subtracted:
- **Chromatic Penalty (`calculerIndiceMeduseCouleur`)**: Measures the fraction of pixels inside the segmented mask exhibiting pink, magenta, purple, reddish, or amber biological pigmentation in `L*a*b*` (`a > 5`) and `HSV` space:
  $$\text{penaliteCouleur} = \min\big(0.50,\; 2.2 \cdot \max(0,\; \text{ratioPigment} - 0.025)\big)$$
- **Bell Morphology Penalty (`calculerIndiceClocheMeduse`)**: Penalizes smooth, convex, circular jellyfish bells using mask `Solidity` (`> 0.80`) and circularity $4\pi \cdot \text{Area} / \text{Perimeter}^2$ (`> 0.45`), in contrast to folded or handled plastic bags:
  $$\text{penaliteCloche} = \min\big(0.50,\; 0.28 \cdot \text{penSolid} + 0.25 \cdot \text{penCirc}\big)$$

### 5. Decision Rule
```matlab
scoreFinal = max(0, meilleurScoreForme - penaliteCouleur - penaliteCloche);
```
- `scoreFinal >= 0.55` → **Sachet en plastique** (Plastic bag, red title)
- `scoreFinal < 0.55` → **Méduse** (Jellyfish, blue title)

## Output

1. **Console Table**: Displays per-image metrics for every test file:
   - `Fichier`: Test filename
   - `Proche`: Closest reference plastic-bag template (`p1.png`–`p4.png`)
   - `IoU`: Best orientation-invariant Intersection over Union
   - `SimHu`: Hu-moment similarity score
   - `PenCoul`: Color penalty
   - `PenCloch`: Bell morphology penalty
   - `Score`: Final plastic-bag similarity score (`0.000`–`1.000`)
   - `Résultat`: Predicted class (`Sachet en plastique` or `Méduse`)
2. **Visualization Window**: A `3 × 4` subplot figure (`Reconnaissance Méduse vs Sachet en plastique`) showing all 12 images labeled with their predicted class and final score.

## Key Configurable Parameters

All main parameters are defined near the top of `detection.m`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `fichiersBase` | `{'p1.png', 'p2.png', 'p3.png', 'p4.png'}` | Reference plastic-bag template filenames |
| `tailleNorm` | `[64, 64]` | Normalized mask resolution for IoU matching |
| `nomsBaseTest` | `{'11'..'16', '21'..'26'}` | Base names of test images to classify |
| `seuilDecision` | `0.55` | Decision threshold separating plastic bags from jellyfish |
