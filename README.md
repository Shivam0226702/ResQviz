# Human Detection Using Image Processing
## Vidyalankar Institute of Technology – MVRP Lab
### Course Project: Vision-Based Perception System

---

## Project Overview

This project implements a **classical image processing pipeline** to detect whether a human is present in an image — without any deep learning or neural networks.

---

## Files in This Project

| File | Task | Description |
|------|------|-------------|
| `Task3_ImageEnhancement.m`  | Week 3  | Brightness, contrast, negative, log, gamma transforms |
| `Task4_HistogramProcessing.m` | Week 4 | Histogram equalization (HE + CLAHE) |
| `Task5_SpatialFiltering.m`  | Week 5  | Gaussian/S&P noise + Mean/Gaussian/Median filters |
| `Task6_EdgeDetection.m`     | Week 6  | Sobel, Prewitt, Canny edge detectors |
| `Task7_Segmentation.m`      | Week 7  | RGB→HSV, skin thresholding, K-means |
| `Task8_MorphologicalOps.m`  | Week 8  | Erosion, Dilation, Opening, Closing |
| `Task9_ObjectDetection.m`   | Week 9  | Contour analysis, regionprops, bounding boxes |
| `Task11_RoboticPerception.m`| Week 11 | Object position, orientation, robotic response |
| `Task12_IntegratedSystem.m` | Week 12 | **Full pipeline — run this for final demo** |

---

## Dataset Instructions

### Option A: Use Your Own Image (Recommended)
1. Take a photo of a person using your mobile camera or webcam.
2. Save it as `human.jpg` in the **same folder** as the `.m` files.
3. The image should:
   - Have a reasonably clear human visible
   - Have decent lighting (avoid very dark or backlit images)
   - Not have too many people with overlapping skin regions

### Option B: Use a Free Dataset
Download images from any of these sources:
- **USC SIPI** (http://sipi.usc.edu/database/) – People images
- **Kaggle "Humans in Images"** datasets
- Any portrait photo / person photo

### Option C: Built-in Synthetic Image
If no image is found, all scripts **automatically generate** a synthetic human stick figure with correct skin-tone colors. This lets you test the pipeline immediately.

---

## How to Run

### Run All Tasks Individually (Week-by-Week)
```
>> Task3_ImageEnhancement      % Week 3
>> Task4_HistogramProcessing   % Week 4
>> Task5_SpatialFiltering      % Week 5
>> Task6_EdgeDetection         % Week 6
>> Task7_Segmentation          % Week 7 – produces skinMask.mat
>> Task8_MorphologicalOps      % Week 8 – produces refinedMask.mat
>> Task9_ObjectDetection       % Week 9 – produces detectionResult.mat
>> Task11_RoboticPerception    % Week 11
```

### Run Full Integrated System (Week 12 Demo)
```
>> Task12_IntegratedSystem     % Runs entire pipeline end-to-end
```

> Tasks 7→8→9→11 pass data via `.mat` files in the `outputs/` folder.

---

## Key Concepts Implemented

| # | Concept | Where Used |
|---|---------|-----------|
| 1 | RGB to HSV color space conversion | Task 7, Task 12 |
| 2 | Skin color detection using HSV thresholds | Task 7, Task 12 |
| 3 | Image thresholding (binary mask) | Task 7, Task 12 |
| 4 | Morphological operations | Task 8, Task 12 |
| 5 | Connected component analysis | Task 9, Task 12 |
| 6 | regionprops (Area, Perimeter, Centroid, BBox) | Task 9, Task 12 |
| 7 | Bounding boxes around human regions | Task 9, Task 11, Task 12 |

---

## HSV Threshold Tuning Guide

Open `Task12_IntegratedSystem.m` and modify the `cfg` values:

```matlab
cfg.H_min = 0.0;   cfg.H_max = 0.10;   % Hue: skin reddish-yellow
cfg.S_min = 0.15;  cfg.S_max = 0.90;   % Saturation: moderate
cfg.V_min = 0.20;  cfg.V_max = 1.00;   % Value: not too dark
```

| Condition | Adjustment |
|-----------|-----------|
| Dark/brown skin tones | Increase `H_max` to 0.15 |
| Very pale/fair skin | Decrease `S_min` to 0.10 |
| Low-light image | Decrease `V_min` to 0.10 |
| Too many false positives | Decrease `H_max`, increase `S_min` |

---

## Output Files

All outputs are saved in the `outputs/` folder:
- `Task3_PointProcessing.png`
- `Task4_HistogramProcessing.png`
- `Task5_GaussianNoiseFiltering.png`
- `Task5_SaltPepperFiltering.png`
- `Task6_EdgeDetection.png`
- `Task7_Segmentation.png`
- `Task8_MorphologicalOps.png`
- `Task8_StructuringElements.png`
- `Task9_ObjectDetection.png`
- `Task11_RoboticPerception.png`
- `Task12_IntegratedSystem.png` ← Final demo image

---

## Requirements
- MATLAB R2019b or later
- Image Processing Toolbox
- Statistics and Machine Learning Toolbox (for K-means in Task 7)

---

*Vidyalankar Institute of Technology | MVRP Lab | Human Detection Project*
