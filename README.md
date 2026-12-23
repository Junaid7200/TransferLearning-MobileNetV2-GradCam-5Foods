# Pakistani Food Classifier (MobileNetV2 Transfer Learning + Grad-CAM)

A 5-class image classifier for Pakistani dishes and desserts, built with transfer learning on a frozen ImageNet MobileNetV2 backbone. The dataset is very small (134 images), so the project leans on heavy data augmentation, a fixed-seed train/val/test split for reproducible evaluation, and Grad-CAM heatmaps to check that the model looks at the food and not at background cues. The trained model is served through a small FastAPI endpoint.

Classes: `biryani`, `chapli_kebab`, `chocolate_cake`, `samosa`, `seekh_kebab`.

## Key results

- **96.3% test accuracy** on the held-out 27-image test split with the single-head model (frozen MobileNetV2, GAP, 5-way softmax).
- The current `Finalized.ipynb` trains a two-head variant that keeps the original ImageNet head next to the new food head. Its saved output shows **88.9% test accuracy** on the same 27-image split.
- The test set is tiny, so treat these numbers as indicative, not definitive.

## What is inside

| File | What it does |
| --- | --- |
| `exploration.ipynb` | Getting familiar with MobileNetV2: layers, kernel sizes, raw ImageNet predictions, first head swap, first augmentation trials. |
| `augmentation-GradCam.ipynb` | Augmented training run, validation report and confusion matrix, error analysis on single images, first Grad-CAM implementation. |
| `Finalized.ipynb` | Final pipeline: data inventory, deterministic split (seed 42), generators, seeding, model build (single-head and two-head versions), training, test evaluation, learning curves, Grad-CAM overlays. Saves the model to `saved_model_dir/`. |
| `deploy.py` | FastAPI app that loads `saved_model_dir/food_classifier.keras` and exposes `/health` and `/predict` (top-k food labels, plus ImageNet top-k when the two-head model is used). |
| `saved_model_dir/` | Trained model in `.keras` and `.h5` formats. |
| `imagenet_class_index.json` | ImageNet label map used by the API for the ImageNet head. |
| `notes.md` | Project summary and interview-style Q&A on transfer learning, fine-tuning, GAP and augmentation. |

## Data and method

- Raw data: 109 training and 25 validation images, roughly balanced across 5 classes (not committed; see `.gitignore`).
- Deterministic split with seed 42: 80 train, 27 validation, 27 test images.
- Augmentation (training only): rotation up to 30 degrees, horizontal flip, zoom 0.2, width and height shift 0.15, brightness 0.8 to 1.2, shear 0.1.
- Model: MobileNetV2 (`include_top=False`, ImageNet weights, frozen), then `GlobalAveragePooling2D`, then `Dense(5, softmax)`.
- Training: Adam, categorical cross-entropy, 5 epochs, fixed seeds.
- Interpretability: Grad-CAM on the last convolutional block, shown as original image, overlay and raw heatmap with the predicted label and confidence.

## Tech

Python 3.12, TensorFlow / Keras, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn, Pillow, FastAPI, Uvicorn, uv.

## How to run

```bash
# install dependencies (uv.lock included)
pip install uv
uv sync

# notebooks: open them in VS Code or Jupyter using the .venv kernel (ipykernel is included)

# API
uv run uvicorn deploy:app --reload
# then send an image to the predict endpoint
curl -F "file=@some_food.jpg" "http://127.0.0.1:8000/predict?food_top_k=3"
```

To retrain, put the images in `Data_original/Train/<class>/` and `Data_original/Validation/<class>/`, then run `Finalized.ipynb` top to bottom. Skip the split cell on later runs if you do not want `Data_split/` rebuilt.

## Next steps

- Fine-tune the upper MobileNetV2 blocks and compare EfficientNet or ResNet backbones.
- Collect more images for a larger hold-out test set and report multi-seed averages.
- Add a simple web demo on top of the API.
