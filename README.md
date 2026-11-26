# Animal Vision System

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-EfficientNetB0-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Mobile--Friendly-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

An end-to-end animal image processing and machine learning application. The system combines two animal image datasets, evaluates and improves image quality, trains an EfficientNetB0 classifier, and provides predictions through a mobile-friendly Streamlit interface.

The project was developed as a combined **Image Processing** and **Machine Learning** lab project.

## Highlights

- Smart image-quality analysis and conditional preprocessing
- Ten-class animal classification with EfficientNetB0
- Transfer learning followed by fine-tuning
- Image upload and mobile camera input
- Top-3 predictions with confidence scores
- Calibrated uncertainty warning
- Grad-CAM model explanation
- Downloadable processed images and CSV reports
- Responsive Streamlit interface for desktop and mobile screens

## Supported Animal Classes

| | | | | |
|---|---|---|---|---|
| Butterfly | Cat | Chicken | Cow | Dog |
| Elephant | Horse | Sheep | Spider | Squirrel |

## Project Workflow

```text
Animals-10 + Animal Image Dataset (90 Different Animals)
                         |
                         v
             Label standardization
                         |
                         v
       Exact and near-duplicate detection
                         |
                         v
        Image-quality analysis and processing
                         |
                         v
              224 x 224 RGB dataset
                         |
                         v
             Train / validation / test split
                         |
                         v
        EfficientNetB0 transfer learning
                         |
                         v
         Fine-tuning and held-out evaluation
                         |
                         v
          Streamlit prediction application
```

## Image Processing Pipeline

The preprocessing stage measures image brightness, clipping, contrast, blur, noise, resolution, and aspect ratio. Corrections are applied only when the corresponding problem is detected.

- Gamma correction for dark or overexposed images
- CLAHE for low-contrast images
- Bilateral filtering for noisy images
- Unsharp masking for soft images
- Aspect-ratio-preserving resize and padding to `224 x 224`
- SHA-256 exact-duplicate detection
- Perceptual-hash near-duplicate detection
- Review and quarantine paths for uncertain or corrupted images

## Machine Learning Model

| Item | Configuration |
|---|---|
| Architecture | EfficientNetB0 with a custom classification head |
| Input | `224 x 224 x 3` RGB image |
| Classes | 10 |
| Training | Frozen-base transfer learning followed by fine-tuning |
| Output | Softmax probabilities and Top-3 predictions |
| Explanation | Grad-CAM heatmap |
| Uncertainty threshold | `0.90` |

## Evaluation Results

The final model was evaluated on a held-out test set containing 760 images.

| Metric | Result |
|---|---:|
| Test accuracy | **96.97%** |
| Macro precision | **97.06%** |
| Macro recall | **96.97%** |
| Macro F1-score | **96.97%** |
| Test loss | **0.0987** |

### Training History

![Training history](models/training_history.png)

### Confusion Matrix

![Confusion matrix](models/confusion_matrix.png)

Detailed per-class results are available in [`models/classification_report.csv`](models/classification_report.csv).

## Streamlit Application

The interface contains four sections:

- **Home** - project summary, supported classes, and workflow
- **Process** - quality analysis, conditional enhancement, comparison, histogram, and downloads
- **Predict** - image upload or camera capture, Top-3 classification, uncertainty warning, and Grad-CAM
- **Model** - model configuration, metrics, and limitations

## Project Structure

```text
animal-vision-system/
|-- .streamlit/
|   `-- config.toml
|-- models/
|   |-- best_model.keras
|   |-- class_names.json
|   |-- metrics.json
|   |-- model_config.json
|   |-- uncertainty_config.json
|   |-- classification_report.csv
|   |-- confusion_matrix.png
|   `-- training_history.png
|-- app.py
|-- config.py
|-- dataset_pipeline.py
|-- image_processing.py
|-- model_utils.py
|-- train_model.py
|-- requirements.txt
`-- Start_Animal_Vision_App.bat
```

## Run on Windows

### One-click start

Install Python 3.13, then double-click:

```text
Start_Animal_Vision_App.bat
```

The first run creates a virtual environment and installs the required packages. Later runs start the application directly.

### Manual setup

Open Command Prompt inside the project folder and run:

```bat
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the application at:

```text
http://localhost:8501
```

Keep the terminal window open while using the local application.

## Mobile Access

The deployed Streamlit application can be opened directly from a phone browser. The local version can also be shared over the same trusted Wi-Fi network:

```bat
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 0.0.0.0
```

Then open `http://<computer-ip>:8501` on the phone. HTTPS deployment is recommended for reliable mobile camera permission.

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **Deploy a public app from GitHub**.
4. Choose this repository and the `main` branch.
5. Set the entrypoint to `app.py`.
6. Select Python 3.13 in Advanced settings.
7. Deploy and share the generated `streamlit.app` URL.

## Datasets

The training pipeline combines images from:

- [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10)
- [Animal Image Dataset - 90 Different Animals](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals)

Only the ten supported classes are selected. Italian labels from Animals-10 are standardized to the corresponding English class names before merging.

## Important Limitations

- The classifier recognizes only the ten listed animal classes.
- The uncertainty threshold measures confidence for known classes; it is not a validated unknown-animal detector.
- Grad-CAM is an explanation aid and does not prove that the model understands an animal.
- Predictions can be affected by poor lighting, occlusion, unusual viewpoints, backgrounds, and images outside the training distribution.
- This project is intended for academic demonstration, not safety-critical decision-making.

## Technology Stack

- Python
- TensorFlow and Keras
- EfficientNetB0
- OpenCV
- Pillow
- ImageHash
- Pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn
- Streamlit

## Author

Developed by [developeramena](https://github.com/developeramena).
