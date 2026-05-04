# Visual Defect Detection in Manufacturing Using Transfer Learning

[![Visual Defect Detection Demo](https://img.shields.io/badge/View-Demo-blue)](https://drive.google.com/file/d/1R75UEFXbb-Cu14rA76tv5t3pCYByBxPp/view)

## Overview

This project builds an automated visual inspection system that classifies manufactured products as defective or non-defective. Manual inspection on production lines is slow and inconsistent, and even small defects can affect product quality. By fine-tuning a pre-trained ResNet-50 on a real industrial dataset, we get a model that generalizes well without needing a large amount of labeled defect data.

## Approach

We use ResNet-50 pre-trained on ImageNet as the base model. The general visual features it learned transfer well to defect detection, so we only need to retrain the later layers on our specific task.

The steps we followed:

- Froze the early layers of ResNet-50 and replaced the final fully connected layer for binary classification (good vs. defective).
- Experimented with unfreezing deeper layers to improve performance.
- Applied data augmentation to handle the limited size of defect datasets.
- Used weighted loss to address class imbalance between good and defective samples.
- Added early stopping and model checkpointing during training.

## Dataset

We used the MVTec Anomaly Detection dataset (MVTec AD), which contains high-resolution images of industrial products such as metal parts, circuit boards, and textiles, labeled as normal or defective.

Download: https://www.mvtec.com/company/research/datasets/mvtec-ad

References:

[1] Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger, Carsten Steger: The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection; in: International Journal of Computer Vision 129(4):1038-1059, 2021, DOI: 10.1007/s11263-020-01400-4.

[2] Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger: MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection; in: IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 9584-9592, 2019, DOI: 10.1109/CVPR.2019.00982.

## Notebooks

Three notebooks are included, each representing a different stage of model development:

1. **Baseline Model** (`Visual_Defects_Baseline.ipynb`)  
   A simple 2-layer CNN trained from scratch. Used as a performance baseline.

2. **Single Layer Frozen Model** (`Visual_Defects_Last_Layer.ipynb`)  
   ResNet-50 with all layers frozen except the final classifier. Trained on both single-category and multi-category subsets of MVTec AD.

3. **Enhanced 2-Layer Frozen Model** (`Visual_Detection_2LayersDeep_Enhanced.ipynb`)  
   ResNet-50 with `layer4` and `fc` unfrozen. Includes stronger data augmentation, weighted loss for class imbalance, early stopping, and model checkpointing. This is the configuration used for the final model.

## Evaluation

Models were evaluated using accuracy, precision, recall, and F1 score. Results are compared across the three configurations. Confusion matrices and sample predictions are included in the notebooks.

## Web App

The Streamlit app loads the fine-tuned model and uses Grad-CAM to highlight the regions of an image that influenced the prediction.

To run it:

1. Make sure `app.py` and `model.pth` are in the same directory.
2. Install dependencies (see below).
3. Run:

```bash
streamlit run app.py
```

Upload a JPEG or PNG image of a product. The app will show the predicted label (good or defective), the confidence score, and a Grad-CAM heatmap overlaid on the image.

## Requirements

```bash
pip install streamlit torch torchvision pillow numpy grad-cam
```

## Team

[Ankita Maria John](https://github.com/ankita-m-john)  
[Jayalakshmi Sasidharan](https://github.com/jayalakshmi-sasidharan)  
[Pragnya Ambekar](https://github.com/pragnyaambekar)
