# Melanoma Classification
Exploring transfer learning and staged fine-tuning of different architectures for melanoma classification

## Datasets

| Dataset | Role | Details |
|---|---|---|
| [ISIC 2020 (224x224 resized JPG)](https://www.kaggle.com/datasets/nischaydnk/isic-2020-jpg-224x224-resized) | Training / cross-validation | 33,126 images; 32,542 benign, 584 malignant (about 1.76% positive) |
| [PH2](https://www.kaggle.com/datasets/spacesurfer/ph2-dataset) | External test | 200 dermoscopy images: 80 common nevi, 80 atypical nevi, 40 melanomas. Binarized to melanoma (1) vs. non-melanoma (0), about 20% positive |

## Methodology

### Cross-validation
- `StratifiedGroupKFold` (5 folds, shuffled, fixed seed), stratified on the image-level label and grouped by `patient_id`.
- Validation folds are disjoint, so predictions pooled across folds cover every image exactly once (out-of-fold, OOF).

### Training time handling of class imbalance
- **Balanced epoch sampling** with `WeightedRandomSampler`, using inverse-class-frequency weights. Sampled class draws are expected to be about 50:50.
- `num_samples = 2 * n_pos * pos_repeat` (`pos_repeat = 5`): each real positive is drawn about 5 times per epoch, while negatives are subsampled afresh each epoch.

### Augmentation
Training: `RandomResizedCrop(224, scale=(0.75, 1.0))`, horizontal and vertical flips, random 90-degree rotations (avoid black corners), brightness/contrast jitter (no hue/saturation), ImageNet normalization. Validation: normalization only. PH2 test: `Resize(256)` + `CenterCrop(224)` to preserve aspect ratio and crop away the black dermoscopy lens border.

### Models and staged fine-tuning
All models use ImageNet-pretrained torchvision weights with a new 2-class linear head, trained with cross-entropy and AdamW (`ReduceLROnPlateau` on validation AUPRC, gradient clipping).

| Architecture | Stage 1 (backbone frozen) | Stage 2 (partial unfreezing) |
|---|---|---|
| ResNet50 | Train `fc` head only | Unfreeze `layer4` + `fc` |
| DenseNet121 | Train `classifier` head only | Unfreeze `denseblock4` + `norm5` + `classifier` |
| Swin-T | Train `head` only | Unfreeze last block of the final stage (`features[-1][-1]`) + `norm` + `head` |

Stage 2 given lower learning rates for the unfrozen backbone compared to the head. The checkpoint with the best validation AUPRC across both stages is kept for each fold.

## Interesting Observations:

The fine-tuned models were mostly "looking at" the lesion itself.
Instances where fold models were "distracted" by surrounding hair captured in the image. This occurred most often with ResNet50.

## Project Organization

```
├── LICENSE            
├── Makefile           
├── README.md          
├── data
│   ├── external       
│   ├── interim        
│   ├── isic2020-224   <- ISIC 2020 competition training set
│   ├── ph2_cache      <- external PH2 dermoscopy test set
│   ├── processed
│   └── raw            
│
├── docs               
│
├── models             <- trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- jupyter notebooks. 
│
├── pyproject.toml     <- project configuration file with package metadata for melanoma_cls
│
├── references         
│
├── reports            
│   └── figures        
│
├── requirements.txt   <- the requirements file generated with `pip freeze > requirements.txt`
│
├── setup.cfg          
│
└── melanoma_cls   
    │
    ├── __init__.py             
    │
    ├── config.py               <- useful variables and configuration
    │
    ├── dataset.py              <- scripts to download or generate data
    │
    ├── features.py             <- code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- code to run model inference with trained models          
    │   └── train.py            <- code to train models
    │
    └── plots.py                <- code to create visualizations
```

--------

