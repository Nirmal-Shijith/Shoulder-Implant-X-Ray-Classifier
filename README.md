# Shoulder Implant Detection

A deep learning web application that classifies shoulder implant models from X-ray images using a fine-tuned **EfficientNet-B3** backbone and a **Streamlit** interface.

## Features

- Classifies uploaded shoulder X-ray images (JPG/PNG) across **21 implant classes**
- Displays prediction confidence alongside the predicted class
- Training pipeline (`main.py`) with Albumentations augmentations, weighted random sampling, label smoothing, `ReduceLROnPlateau` scheduling, and early stopping
- Shared model and dataset utilities (`model.py`)

## Project Structure

```text
.
├── app.py              # Streamlit web app for inference
├── main.py             # EfficientNet-B3 training and evaluation script
├── model.py            # Shared model definition, preprocessing, and dataset class
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3.9+
- (Optional) CUDA-capable GPU for faster training and inference

## Installation

```bash
git clone https://github.com/Nirmal-Shijith/Shoulder-Implant-X-Ray-Classifier.git
cd Shoulder-Implant-X-Ray-Classifier
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

### 1. Run the Web App

Place the trained weights file `efficientnet_b3_best_model.pth` in the project root directory (not committed to Git due to size), then run:

```bash
streamlit run app.py
```

### 2. Train the Model

Organize your dataset with one subfolder per implant class. By default, `main.py` looks in `temp shoulder/shoulder_implants`. You can override this with the `DATASET_PATH` environment variable:

```bash
# Windows (PowerShell)
$env:DATASET_PATH="path/to/shoulder_implants"
python main.py

# macOS / Linux
DATASET_PATH="path/to/shoulder_implants" python main.py
```

The best checkpoint is saved to `efficientnet_b3_best_model.pth`.
