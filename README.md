# 🚗 Car Price Prediction System

> A complete end-to-end Machine Learning project that predicts the selling price of used cars — built with Python, Scikit-learn, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red?style=flat-square&logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📌 Project Overview

This project builds a **machine learning model** that estimates the market selling price of a used car based on features like:

- Year of purchase / Car Age
- Kilometers Driven
- Fuel Type (Petrol / Diesel / CNG)
- Seller Type (Dealer / Individual)
- Transmission (Manual / Automatic)
- Number of Previous Owners

The model is deployed as an interactive **Streamlit web application** that runs locally in your browser.

---

## 🗂️ Project Structure

```
car_price_prediction/
│
├── 📓 car_price_prediction.ipynb   ← Full analysis & model training (Jupyter)
├── 🌐 app.py                       ← Streamlit web application
├── ⚙️  setup_model.py              ← Quick script to train & save model
├── 📋 requirements.txt             ← Python package dependencies
├── 📖 README.md                    ← This file
│
├── 📦 car_price_model.pkl          ← Saved trained model (after setup)
├── 📦 label_encoders.pkl           ← Saved encodings (after setup)
├── 📦 feature_columns.pkl          ← Feature names (after setup)
├── 🗄️  car data.csv               ← Dataset (download from Kaggle)
│
└── 📊 plots/                       ← Saved EDA visualizations
    ├── 01_selling_price_distribution.png
    ├── 02_scatter_plots.png
    ├── 03_correlation_heatmap.png
    ├── 04_categorical_analysis.png
    ├── 05_feature_importance.png
    ├── 06_model_comparison.png
    └── 07_actual_vs_predicted.png
```

---

## 📊 Dataset

**Source:** [Car Dekho Dataset — Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)

| Column | Type | Description |
|--------|------|-------------|
| Car_Name | Text | Name of the car model |
| Year | Integer | Year of purchase |
| Selling_Price | Float | **Target** — price to predict (Lakhs ₹) |
| Present_Price | Float | Current ex-showroom price |
| Kms_Driven | Integer | Total kilometers driven |
| Fuel_Type | Category | Petrol / Diesel / CNG |
| Seller_Type | Category | Dealer / Individual |
| Transmission | Category | Manual / Automatic |
| Owner | Integer | Number of previous owners |

> 💡 If you don't download the dataset, the project auto-generates a realistic synthetic version.

---

## 🛠️ Installation

### Step 1 — Clone this Repository
```bash
git clone https://github.com/YOUR_USERNAME/car-price-prediction.git
cd car-price-prediction
```

### Step 2 — Create a Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Option A — Quick Start (Recommended for Beginners)

**Step 1:** Generate the trained model files
```bash
python setup_model.py
```

**Step 2:** Launch the Streamlit app
```bash
streamlit run app.py
```

**Step 3:** Open your browser to `http://localhost:8501`

---

### Option B — Full Analysis (Jupyter Notebook)

```bash
# Start Jupyter
jupyter notebook

# Open: car_price_prediction.ipynb
# Run all cells top-to-bottom (Kernel → Restart & Run All)
# This will: explore data → clean → train → save model
# Then run: streamlit run app.py
```

---

## 📈 Model Performance

| Model | MAE | RMSE | R² Score |
|-------|-----|------|----------|
| Linear Regression | ~1.8 | ~2.4 | ~72% |
| K-Nearest Neighbors | ~1.2 | ~1.7 | ~82% |
| Gradient Boosting | ~0.9 | ~1.3 | ~89% |
| **Random Forest** ✅ | **~0.8** | **~1.1** | **~91%** |

**Winner: Random Forest** — best balance of accuracy and generalization.

**Metrics Explained (for beginners):**
- **MAE** = On average, our prediction is off by this many Lakhs ₹
- **RMSE** = Like MAE but penalizes large errors more heavily
- **R²** = What % of price variation the model explains (higher is better)

---

## 🌐 Streamlit App Features

- 📅 Year / Car Age input
- 🛣️ Kilometers Driven slider
- ⛽ Fuel Type dropdown
- 🏪 Seller Type dropdown
- ⚙️ Transmission dropdown
- 👤 Number of owners slider
- 💰 Present showroom price input
- 🔮 **Instant price prediction**
- 📊 Price range (±10% confidence band)
- 💡 Factor analysis explaining the prediction

---

## 🔑 Key Insights from EDA

1. **Present_Price** is the strongest predictor of Selling_Price
2. **Car_Age** and **Kms_Driven** negatively impact price
3. **Diesel** cars fetch ~₹1.1 Lakhs more than Petrol on average
4. **Automatic** cars are valued ~₹1.3 Lakhs higher than Manual
5. **First-owner** cars command significantly higher prices
6. Prices are right-skewed — most cars sell between ₹1–10 Lakhs

---

## 📁 GitHub Setup Guide

### Create a New Repository
```bash
# Initialize git in your project folder
git init

# Add all files
git add .

# First commit
git commit -m "Initial commit: Car Price Prediction System"

# Connect to GitHub (replace with your repo URL)
git remote add origin https://github.com/YOUR_USERNAME/car-price-prediction.git

# Push to GitHub
git push -u origin main
```

### What to include in `.gitignore`
```
venv/
__pycache__/
*.pyc
.DS_Store
car_price_model.pkl
label_encoders.pkl
feature_columns.pkl
```

---

## 🐳 Docker Deployment (Bonus)

Docker lets you package the entire app so anyone can run it without installing Python.

### Step 1 — Create `Dockerfile`
```dockerfile
# Use official Python image
FROM python:3.10-slim

# Set working directory inside container
WORKDIR /app

# Copy all files into container
COPY . .

# Install dependencies
RUN pip install -r requirements.txt

# Run setup to create model files
RUN python setup_model.py

# Expose Streamlit's default port
EXPOSE 8501

# Command to start the app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Step 2 — Build and Run
```bash
# Build the Docker image
docker build -t car-price-app .

# Run the container
docker run -p 8501:8501 car-price-app

# Visit: http://localhost:8501
```

> 💡 Docker is useful when you want to share your app without worrying about "it works on my machine" issues.

---

## 🧠 Concepts Explained Simply

| Concept | Simple Explanation |
|---------|-------------------|
| **Label Encoding** | Converts "Petrol" → 0, "Diesel" → 1 (machines understand numbers, not words) |
| **Train/Test Split** | Like studying with 80% of textbook, then being tested on the remaining 20% |
| **Random Forest** | 100 decision trees vote on the answer — majority wins |
| **MAE** | Average distance between your guess and the actual answer |
| **R² Score** | If R²=0.91, your model explains 91% of why prices differ |
| **Cross-Validation** | Test the model 5 different ways to make sure it's consistently good |
| **GridSearchCV** | Try every combination of settings to find the best one automatically |
| **Pickle** | Saves the trained model to a file so we don't have to retrain every time |

---

## 👨‍💻 Technologies Used

- **Python 3.10** — Programming language
- **Pandas** — Data manipulation
- **NumPy** — Numerical computing
- **Matplotlib + Seaborn** — Data visualization
- **Scikit-learn** — Machine learning
- **Streamlit** — Web app deployment
- **Pickle** — Model serialization
- **Jupyter Notebook** — Interactive analysis

---

## 📝 License

MIT License — feel free to use and modify for your own projects.

---

## 🙏 Acknowledgements

- Dataset: [Car Dekho via Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
- Inspired by real-world used car market analysis in India

---

