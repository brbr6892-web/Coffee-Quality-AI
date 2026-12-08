<div align="center">

# Coffee Quality AI

**From coffee characteristics to an estimated cup score.**

An interactive machine learning application for coffee quality estimation,<br>
built with Python, scikit-learn, and Streamlit.

[![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white&style=flat-square)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white&style=flat-square)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white&style=flat-square)](https://streamlit.io/)
[![Models](https://img.shields.io/badge/Models-3-6F4E37?style=flat-square)](#machine-learning-models)

**[Explore the live application](https://coffee-quality-ai.streamlit.app/)**

<br>

<img src="assets/interface.png" alt="Coffee Quality AI web application and its eight input fields" width="100%">

</div>

---

## Overview

Coffee Quality AI estimates **Total Cup Points**, a numerical measure of coffee quality, from eight sensory and physical characteristics. The application brings three regression models into a single interface, making it possible to compare their predictions and view a combined estimate without running the training process for every request.

The project connects the machine learning workflow—from data preparation and model evaluation to an interactive deployment—with a practical coffee quality estimation use case.

## Product experience

| Capability | What it delivers |
| :--- | :--- |
| Interactive prediction | Enter eight coffee characteristics and request a quality estimate. |
| Multi-model inference | View individual predictions from KNN, Linear Regression, and MLP. |
| Combined score | See the arithmetic mean of the three predicted scores. |
| Quality indication | Identify estimated specialty coffee using an 80-point threshold when predictions are within the expected range. |
| Visual comparison | Compare individual model predictions in an interactive bar chart. |
| Pre-trained inference | Load saved models and a fitted scaler directly in the web application. |

## Machine learning models

| Model | Method |
| :--- | :--- |
| **K-Nearest Neighbors (KNN)** | Distance-weighted regression using seven nearest training examples. |
| **Linear Regression** | Estimates a continuous score using learned linear coefficients. |
| **Multi-Layer Perceptron (MLP)** | Neural network regression with two hidden layers (32 and 16 neurons). |

All three models estimate the same numerical target. The application reports their predictions individually and uses an equally weighted mean as its combined estimate.

## System architecture

```mermaid
flowchart TD
    A[Coffee quality dataset] --> B[Cleaning and feature selection]
    B --> C[80 / 20 train-test split]
    C --> D[Fit scaler on training data]
    D --> E[Train three regression models]
    E --> F[Evaluate on held-out test data]
    E --> G[Save trained models and scaler]
    H[Streamlit input form] --> I[Transform new input]
    G --> I
    I --> J[Individual model predictions]
    J --> K[Combined score and comparison chart]
```

The training script reports R², MAE, MSE and RMSE. These metrics evaluate regression performance; the values displayed in the application are predicted cup scores, not model accuracy percentages.

## Application preview

### Prediction results

<img src="assets/prediction-results.png" alt="Three model predictions and a combined coffee quality estimate of 76.99 points" width="100%">

*Example prediction from the live interface: an estimated combined score of 76.99 / 100.*

### Model comparison

<img src="assets/model-comparison.png" alt="Bar chart comparing the three predicted coffee quality scores" width="100%">

*The chart compares the model outputs for the entered coffee characteristics.*

## Dataset and inputs

The project uses coffee quality assessment data originating from the Coffee Quality Institute (CQI). The target column is `Total.Cup.Points`.

| Input | Description | Accepted input range |
| :--- | :--- | :--- |
| Aroma | Fragrance and aroma score | 0–10 |
| Flavor | Flavor score | 0–10 |
| Aftertaste | Taste remaining after consumption | 0–10 |
| Acidity | Perceived acidity score | 0–10 |
| Body | Mouthfeel and texture | 0–10 |
| Balance | Harmony of sensory characteristics | 0–10 |
| Moisture | Moisture as a fraction (0.12 = 12%) | 0–1 |
| Altitude | Growing elevation in meters | 100–5,000 m |

The training workflow removes missing, duplicate and out-of-range records before splitting the data and applying `StandardScaler`.

## Getting started

The easiest way to try the project is through the [live Streamlit application](https://coffee-quality-ai.streamlit.app/).

To run it locally, download or clone this repository and open a terminal in the project folder. Ensure the saved `.pkl` model files and `scaler.pkl` are in the same directory as `app.py`.

**1. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

**2. Start the application**

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal. The application uses the saved models, so retraining is not required for inference.

## Technology stack

| Layer | Tools |
| :--- | :--- |
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn |
| Model persistence | Joblib |
| Visualization | Streamlit charts, Matplotlib dependency |
| Interface and deployment | Streamlit, Streamlit Community Cloud |

## Project limitations

The predictions are estimates, not certified coffee assessments. Several sensory inputs already contribute to the overall coffee evaluation, so the models should not be interpreted as replacing professional cupping from farm data alone. Predictions outside the expected 0–100 range trigger a warning. The project is intended for educational use and experimentation.

---

<div align="center">

**Coffee Quality AI**<br>
Machine learning in every cup.

[Live application](https://coffee-quality-ai.streamlit.app/)

</div>
