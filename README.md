# Dog Breed Classification 🐶

A deep learning project that classifies dog breeds from images, built as part of the **AI Skills Projects 2026** course (Basic of AI Skills, Computer Vision track).

The model recognizes **10 breeds** from the **Stanford Dogs** dataset. Predictions are served through:
- **FastAPI**: a REST API that accepts an image and returns the top-3 predicted breeds.
- **Streamlit**: a web interface for image upload and a live webcam demo.

---

## Table of Contents

1. [Project Goals]
2. [Dataset]
3. [Project Structure]
4. [Requirements]
5. [Environment Setup]
6. [Data Path Configuration]
7. [Running the Notebooks (Google Colab)]
8. [Running the API (FastAPI)]
9. [Running the App (Streamlit and Webcam)]
10. [Preprocessing Pipeline]
11. [Models]
12. [Results]
13. [Model Optimization (TFLite)]
14. [Team and Responsibilities]
15. [Troubleshooting]
16. [Notes]
17. [References]

---

## 1. Project Goals

- Build a complete data pipeline: cleaning, splitting, augmentation, and OpenCV preprocessing.
- Compare 5 transfer learning models pretrained on ImageNet against two baselines trained from scratch.
- Explain model decisions with **Grad-CAM** on correct and incorrect predictions.
- Optimize and export the best model to **TFLite**.
- Deploy the model as a REST API with **FastAPI** .
- Provide a live webcam demo that displays the predicted breed .

---

## 2. Dataset

| Item | Value |
|---|---|
| Source | Stanford Dogs Dataset on Kaggle (`mxyyll/standford-dogs`) |
| Breeds used | 10 (randomly selected with `seed=42`) |
| Split | Stratified 70 / 15 / 15 |
| Train / Val / Test | 1142 / 245 / 245 images |

### The 10 breeds

1. Pekinese
2. Bluetick
3. Black-and-tan coonhound
4. Redbone
5. Staffordshire bullterrier
6. Border terrier
7. Norwich terrier
8. Border collie
9. Miniature pinscher
10. French bulldog

> The split is saved to Google Drive. All notebooks read the same split so the comparison is fair.

---

## 3. Project Structure
classification_Dogs/
│
├── notebooks/                          # Google Colab notebooks
│   ├── 00_data_baselines_and_comparison.ipynb
│   ├── 01_vgg16.ipynb
│   ├── 02_resnet50.ipynb
│   ├── 03_mobilenetv2.ipynb
│   ├── 04_efficientnetb0.ipynb
│   └── 05_densenet121.ipynb
│
├── config.py          # Constants (image size, model names, Drive data path)
├── api.py             # FastAPI: prediction endpoints
├── app.py             # Streamlit: image upload and live webcam
├── requirements.txt   # Python dependencies
├── .env               # Environment variables (data path), not committed
├── .gitignore         # Files excluded from Git (venv, .env, pycache)
└── README.md

Trained models and results are stored in Google Drive under `MyDrive/dogs/`:
- `processed/`: preprocessed images
- `splits/`: train, validation, and test CSV files
- `results/`: JSON metrics per model
- `models/`: trained `.keras` models

---

## 4. Requirements

- Python 3.11 to 3.12 (required for TensorFlow).
- A Google account for Colab, with a **T4 GPU** runtime.
- A Kaggle account (used by `kagglehub` to download the dataset).
- Windows with PowerShell (the commands below are written for Windows).

---

## 5. Environment Setup

From the project root in PowerShell:

```powershell
# 1) Create the virtual environment
python -m venv venv

# 2) Activate it
.\venv\Scripts\Activate.ps1

# 3) Install dependencies
pip install -r requirements.txt


6. Data Path Configuration

config.py looks for the Google Drive data folder in this order:

1. The environment variable DOGS_DRIVE_DIR, if it is set.
2. Common Google Drive for Desktop paths on Windows, such as G:\My Drive\dogs.

If the folder is not found on your machine, set the path manually:

$env:DOGS_DRIVE_DIR = "G:\My Drive\dogs"


7. Running the Notebooks (Google Colab)

The notebooks must be run in this order, because each one depends on the previous one:

1. 00_data_baselines_and_comparison.ipynb
   ◦ Download the dataset from Kaggle, select the breeds, clean the data, and run EDA.
   ◦ Create the train/validation/test split and save it to Drive.
   ◦ Train the MLP and CNN baselines from scratch.
   ◦ Run the final comparison and convert the best model to TFLite.
2. 01 to 05 (the five transfer learning models)
   ◦ Each notebook follows the same template: setup cell, config cell, training cell.
   ◦ Training has two stages: feature extraction, then fine-tuning.
   ◦ Evaluate on the test set and save the results to results/.
   ◦ Run Grad-CAM on correct and incorrect predictions.

Colab setup:

• Go to Runtime → Change runtime type → T4 GPU.
• If you see "updated in another tab", close the other Colab tabs and restart the session.

8. Running the API (FastAPI)

uvicorn api:app --reload
• Swagger UI: http://127.0.0.1:8000/docs
• Endpoints (verify these match api.py):
Method	Endpoint	Description
GET	/health	Checks that the server is running and the models are loaded
POST	/predict	Upload a JPG or PNG image and get the top-3 breeds with confidence

Example response from /predict:


  "model": "best",
  "top3": 
    "breed": "Norwich terrier", "confidence


    Running the App (Streamlit and Webcam)

streamlit run app.py
• Upload an image from your computer and get predictions.
• The live webcam feed (via streamlit-webrtc) displays the predicted breed and confidence on the video in real time.

If the Streamlit app calls the API, run the API and Streamlit in separate terminals.

10. Preprocessing Pipeline

Step	Details
Cleaning	Detect corrupted images, keep RGB only, remove duplicates
OpenCV	Resize to 224×224 (INTER_AREA) and apply Gaussian Blur (3×3)
Augmentation (training only)	Horizontal flip, rotation (0.08), zoom (0.1)
Normalization	Model-specific preprocess_input

11. Models

Baselines (trained from scratch)

Model	Description
MLP	Flatten + Dense layers. A simple baseline with no spatial feature extraction.
CNN	4 convolution blocks with BatchNorm and max pooling.

Transfer Learning (pretrained on ImageNet)

Model	Last conv layer (for Grad-CAM)	Layers unfrozen in fine-tuning
VGG16	block5_conv3	4
ResNet50	conv5_block3_out	30
MobileNetV2	out_relu	30
EfficientNetB0	top_activation	30
DenseNet121	relu	60

Training settings (same for all models)

• Optimizer: Adam (1e-3 for the classifier head, 1e-5 for fine-tuning).
• Loss: Sparse Categorical Crossentropy.
• Callbacks: EarlyStopping (patience=5) and ReduceLROnPlateau.
• Epochs: 10 (head stage) + 15 (fine-tuning stage).

12. Results

The table below is filled from the results/*.json files after all notebooks are complete. Replace the _TBD_ values with your actual results.

Model:	        Accuracy (Test) & Precision & Recall & F1 & Params & Training time (s)
MLP (baseline):	0.3061	& 0.2923 &  0.2948 & 0.2828	& 6427402   & 114.4845
CNN (baseline):	0.4286	& 0.4441 & 0.4287  & 0.4234.4 &	424042  & 280.6104
VGG16:	        0.9265 & 0.9298  & 0.9248   & 0.9252 & 14719818	& 864.4192
ResNet50:	    0.9551	& 0.9537 & 0.9543  & 0.9537	& 23608202  & 477.9195
MobileNetV2:	0.9918 & 0.9923 & 0.9913	& 0.9915 & 2270794	& 1330.3860
EfficientNetB0:	0.9796	& 0.9801 &	0.9781	& 0.9783 &	4062381	& 2124.7376
DenseNet121:    0.9755	& 0.9772 &	0.9739	& 0.9746 & 7047754	& 4099.6434


##by Mohamed Said & Hassan Hany & Gamal Ahmed & Hamza Elturkly & Mohamed Hammed



