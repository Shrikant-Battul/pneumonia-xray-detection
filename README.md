# Pneumonia Chest X-ray Classification (PRAICP-1012)

**Learning project. NOT a medical device. Do not use it for any health decision.**

Detects signs of pneumonia in chest X-ray images, with a Streamlit app that shows a model score and a heat map.

## Data
5,856 chest X-rays of children, in train, val and test folders, each split into NORMAL and PNEUMONIA.
The images are not stored in this repository.
Source: Kermany, Zhang and Goldbaum (2018), Mendeley Data V2, doi:10.17632/rscbjbr9sj.2 (CC BY 4.0).

## Method
1. Data audit: class balance, image sizes, duplicates, patient IDs inferred from filenames.
2. New validation split grouped by ID (4,468 train / 738 validation). Test left as supplied (624).
3. Size-only baseline, a simple CNN, MobileNetV2 and DenseNet121.
4. Hyperparameter tuning on validation. Final model: MobileNetV2 with random-border augmentation.
5. Grad-CAM and stress tests (hidden edges, centre crop).

## Model comparison (validation, thresholds set for 95% pneumonia recall)
| Model | AUC | False alarms (of 195 normal) |
|---|---|---|
| Image size only | 0.895 | 115 |
| Simple CNN | 0.987 | 13 |
| DenseNet121 | 0.993 | 5 |
| MobileNetV2 | 0.996 | 1 |
| Tuned MobileNetV2 | 0.996 | 0 |

## Test results
| Model | AUC | Pneumonia caught | Healthy cleared |
|---|---|---|---|
| MobileNetV2 (first look at test) | 0.980 | 383 / 390 | 191 / 234 |
| Tuned MobileNetV2 (second look) | 0.985 | 384 / 390 | 199 / 234 |

The tuned figures are slightly optimistic because the test set had already been used once.

## Limitations
- Validation looked far better than test, especially for false alarms.
- Image size and file format differ between classes, so shortcuts are possible.
- Predictions are sensitive to image edges. Heat maps do not show that the model found disease.
- Children's X-rays from one hospital only. Scores are not probabilities.

## Files
- `notebooks/pneumonia_detection.ipynb`: analysis, models, comparison and challenges
- `app.py`, `inference.py`, `requirements.txt`: Streamlit app
- `models/`: TensorFlow Lite model, heat-map weights, threshold

## Run the app (Python 3.12)
```
conda create -n pneumonia-app python=3.12 -y
conda activate pneumonia-app
python -m pip install -r requirements.txt
streamlit run app.py
```

Training used a separate environment: Python 3.10 and TensorFlow 2.10 (GPU on native Windows).
Live app: https://pneumonia-xray-detection-fekgjtpwezeqcbh2qwwpqf.streamlit.app/
