# 📱 Machine Learning Prognosis for Smartphone Dependency

> 🌐 **Live Demo:** [machine-learning-prognosis-for-smart.onrender.com](https://machine-learning-prognosis-for-smart.onrender.com) *(Demo Login: `admin` / `admin`; free tier may take ~30–50s to wake on first load)*

A machine learning web application that predicts a user's level of **smartphone addiction/dependency** based on their behavioral patterns. Built with Flask and powered by three ensemble ML models.

---

## 🎯 What It Does

Users answer a short questionnaire about their smartphone habits (e.g., checking phone without notifications, taking it to the bathroom, worrying about losing it). The app then runs the responses through three trained ML models and predicts the user's dependency level.

---

## 🧠 Models & Leak-Free Evaluation

Measured across **501 behavioral survey records (18 features)** with stratified 80/20 splitting performed **before** training-fold oversampling and scaling (`python CODE/eval_clean.py`):

| Model | Test Accuracy | F1 Score | ROC-AUC | 5-Fold Stratified CV |
|-------|---------------|----------|---------|----------------------|
| **ExtraTrees Classifier** | 83.17% | 73.85% | 0.928 | 80.82% ± 4.57% |
| **RandomForest Classifier** | 83.17% | 74.63% | 0.935 | 80.83% ± 4.01% |
| **GradientBoosting Classifier** | 85.15% | 78.87% | 0.936 | — |

> **Leakage Fix:** `CODE/model/model.ipynb` was patched so `train_test_split` runs before `RandomOverSampler` and `StandardScaler` (the earlier `100%` ExtraTrees test score resulted from pre-split oversampling). Pre-trained `.pkl` artifacts served by `CODE/app.py` include `ExtraTrees`, `CatBoost`, and `Stacking`.

---

## 🛠 Tech Stack

- **Backend:** Python 3.12, Flask 3.0.3
- **ML:** scikit-learn, CatBoost, XGBoost
- **Data:** pandas, numpy
- **Frontend:** HTML, CSS (Bootstrap), JavaScript (jQuery)

---

## 📁 Project Structure

```
CODE/
├── app.py                  ← Flask entry point
├── requirements.txt        ← Python dependencies
├── model/
│   ├── et_model.pkl        ← ExtraTrees model
│   ├── stacking.pkl        ← Stacking classifier
│   ├── catboost.pkl        ← CatBoost model
│   └── smartphone_de.csv   ← Training dataset
├── templates/              ← HTML pages (index, prediction, result, etc.)
├── static/
│   ├── css/                ← Stylesheets
│   ├── js/                 ← Bootstrap + jQuery
│   └── images/             ← UI images and charts
└── test_data/
    └── test_data.csv       ← Sample test data
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/vishruth-tech/Machine-learning-prognosis-for-smart-phone-dependency.git
cd Machine-learning-prognosis-for-smart-phone-dependency
```

### 2. Install dependencies
```bash
cd CODE
pip install -r requirements.txt
```

### 3. Run the app
```bash
python app.py
```

### 4. Open in browser
Navigate to: **http://localhost:5000**

---

## 📊 Dataset

The model was trained on a survey dataset capturing smartphone usage behavior across students. Features include:

- Gender
- Taking pictures of class notes with phone
- Accessing books/study material via mobile
- Running for charger when battery dies
- Worry about losing phone
- Taking phone to bathroom
- Phone usage in social gatherings/parties
- Checking phone without any notification

---

## 🔮 Predictions

The app predicts whether a user is:
- **Addicted** to their smartphone
- **Not Addicted**

Based on ensemble voting across the three trained models.

---

## ⚠️ Notes

- Run the app from inside the `CODE/` directory so model paths resolve correctly.
- The app runs in debug mode by default (development use only). Set `FLASK_DEBUG=False` for production.
