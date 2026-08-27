# 💧 Groundwater Quality Classification

A multiclass machine learning pipeline and interactive Streamlit web app for classifying groundwater quality using hydrochemical parameters from Telangana (CGWB Post-Monsoon 2018 dataset).

> **Course:** CL653 · **Author:** Sujal Navandher · **Roll No:** 230107080

---

## 📌 Overview

This project analyses groundwater quality data collected by the Central Ground Water Board (CGWB) across districts of Telangana, India. It builds a complete ML pipeline that:

1. **Explores** the dataset through interactive EDA visualisations
2. **Computes** an Entropy-based Water Quality Index (EWQI) to score samples
3. **Trains & compares** 6 classification models on quality labels
4. **Tunes** the best model via GridSearchCV and RandomizedSearchCV
5. **Deploys** a single-sample prediction interface for real-time inference

All of the above is packaged into a polished **Streamlit** web application with a dark, GitHub-inspired UI.

---

## ✨ Features

| Page                         | Description                                                                                                                                                                       |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **📊 EDA**                   | Dataset preview, descriptive stats, missing-value analysis, class distribution bar chart, and correlation heatmap                                                                 |
| **🌊 EWQI**                  | Entropy-based Water Quality Index computation with bar chart, pie chart, and histogram visualisations                                                                             |
| **🤖 Model Training**        | Trains 6 classifiers (KNN, Softmax Regression, Decision Tree, Random Forest, Naive Bayes, SVM), shows accuracy comparison, confusion matrix, and per-model classification reports |
| **⚙️ Hyperparameter Tuning** | GridSearchCV & RandomizedSearchCV (5-fold CV) on the best baseline model with accuracy comparison charts                                                                          |
| **🏆 Final Model**           | Displays final tuned model results — confusion matrix, classification report, and decision tree visualisation (when applicable)                                                   |
| **🔮 Predict**               | Enter hydrochemical parameter values to get an instant water quality classification with class probabilities                                                                      |

---

## 📂 Project Structure

```
├── app.py                              # Streamlit web application
├── 230107080.ipynb                     # Main analysis notebook (full pipeline)
├── dataset.ipynb                       # Dataset exploration notebook
├── ground_water_quality_2018_post.csv  # Primary dataset (post-monsoon 2018)
├── requirements.txt                    # Python dependencies
├── 230107080_report.pdf                # Project report
├── Streamlit_Website_Link.pdf          # Deployed app link
├── Dataset/
│   ├── postmonsoon/                    # Post-monsoon datasets (2019–2022)
│   └── premonsoon/                     # Pre-monsoon datasets (2018–2022)
└── README.md
```

---

## 🗂️ Dataset

- **Source:** Central Ground Water Board (CGWB), Telangana
- **Primary file:** `ground_water_quality_2018_post.csv` (post-monsoon 2018)
- **Additional data:** Pre-monsoon and post-monsoon CSVs from 2018–2022 in the `Dataset/` directory

### Key Parameters

| Parameter       | Description                        |
| --------------- | ---------------------------------- |
| pH              | Acidity/alkalinity                 |
| E.C             | Electrical Conductivity            |
| TDS             | Total Dissolved Solids             |
| CO₃, HCO₃       | Carbonates & Bicarbonates          |
| Cl, F, NO₃, SO₄ | Anions                             |
| Na, K, Ca, Mg   | Cations                            |
| T.H             | Total Hardness                     |
| SAR             | Sodium Adsorption Ratio            |
| RSC             | Residual Sodium Carbonate          |
| GWL             | Groundwater Level                  |
| Classification  | Target label (water quality class) |

---

## 🧠 Methodology

### EWQI (Entropy-based Water Quality Index)

Sixteen hydrochemical parameters are min-max normalised, multiplied by expert-assigned weights, summed, and scaled ×100 to produce a quality score:

| EWQI Range | Category       |
| ---------- | -------------- |
| 0 – 25     | Excellent      |
| 25 – 50    | Good           |
| 50 – 100   | Medium         |
| 100 – 150  | Poor           |
| > 150      | Extremely Poor |

### ML Models

All models run inside scikit-learn `Pipeline`s with median imputation and (where appropriate) `StandardScaler`:

| #   | Model                  | Key Traits                               |
| --- | ---------------------- | ---------------------------------------- |
| 1   | **KNN**                | Distance-based, tunable k and metric     |
| 2   | **Softmax Regression** | Multinomial logistic regression          |
| 3   | **Decision Tree**      | Interpretable, visualisable tree         |
| 4   | **Random Forest**      | Ensemble of decision trees               |
| 5   | **Naive Bayes**        | Gaussian likelihood, fast baseline       |
| 6   | **Multiclass SVM**     | One-vs-Rest with RBF/linear/poly kernels |

### Hyperparameter Tuning

- **GridSearchCV** — exhaustive search over a defined parameter grid
- **RandomizedSearchCV** — 30-iteration random sampling from broader distributions
- Both use **5-fold cross-validation** and select the model with the highest test accuracy

---

## 🛠️ Tech Stack

- **Python 3.8+**
- [Streamlit](https://streamlit.io/) — interactive web UI
- [pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) — data manipulation
- [Matplotlib](https://matplotlib.org/) & [Seaborn](https://seaborn.pydata.org/) — visualisation
- [scikit-learn](https://scikit-learn.org/) — ML models, pipelines, and evaluation

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/Sujalmaheshwari15/ground-water-quality-analysis.git
cd ground-water-quality-analysis

# Install dependencies
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`. Upload `ground_water_quality_2018_post.csv` via the sidebar to start the pipeline.

---

## 📖 Usage

1. **Upload** the CSV dataset using the sidebar file uploader
2. **Navigate** between pages using the sidebar radio buttons
3. **EDA** — explore the raw data and correlations
4. **EWQI** — view physics-informed quality scoring
5. **Model Training** — click _"Train all 6 models"_ to run baseline comparison
6. **Hyperparameter Tuning** — click _"Run hyperparameter tuning"_ to optimise the best model
7. **Final Model** — review the tuned model's performance
8. **Predict** — enter parameter values and get a real-time classification

---

## 📄 License

This project is for academic purposes as part of the CL653 coursework.
