# 💳 Credit Card Fraud Detection

A machine learning system that detects fraudulent credit card transactions using Logistic Regression with class-weight balancing to handle extreme class imbalance.

---

## 🚨 Problem Statement

Credit card fraud is a critical real-world problem — fraudulent transactions account for less than 0.2% of all transactions, making detection extremely challenging due to severe class imbalance. Traditional models tend to ignore the minority (fraud) class entirely.

This project builds a model that prioritizes **catching fraud** (high Recall) while maintaining acceptable precision.

---

## 📊 Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions
- **Fraud rate:** ~0.17% (highly imbalanced)
- **Features:** 30 features — `Time`, `Amount`, and V1–V28 (PCA-transformed for confidentiality)
- **Target:** `Class` — 0 (Legitimate), 1 (Fraud)

---

## ⚙️ Approach

### Handling Class Imbalance
Instead of oversampling (SMOTE) or undersampling, used **`class_weight='balanced'`** in Logistic Regression — this penalizes misclassification of the minority (fraud) class more heavily during training.

**Why this approach:**
- Preserves original data distribution
- No synthetic data generation
- Computationally efficient
- Interpretable

### Pipeline
```
Raw Data
   ↓
Exploratory Data Analysis (class distribution, feature stats)
   ↓
Train/Test Split (80/20, stratified to preserve fraud ratio)
   ↓
Logistic Regression (class_weight='balanced', max_iter=1000)
   ↓
Evaluation (Accuracy, Precision, Recall, F1, ROC-AUC)
   ↓
Prediction on new transaction
```

---

## 📈 Results


| **Metric**              | **Value** |
|:-------------------------|:---------:|
| Accuracy                 | ~97%      |
| ROC-AUC Score            | ~0.97     |
| Recall (Fraud Class)     | 0.92      |
| Precision (Fraud Class)  | 0.06 |


> **Why Recall is the priority metric here:**
> Missing a fraudulent transaction (False Negative) is far more costly than a false alarm (False Positive). A customer wrongly flagged can be contacted; an undetected fraud causes direct financial loss.


---

## 🔍 Key Decisions & Interview Talking Points

**1. Why Logistic Regression over complex models?**
- Interpretable — coefficients show feature impact directly
- Fast to train on large datasets (284k rows)
- Strong baseline; ROC-AUC ~0.97 shows it's sufficient here

**2. Why `class_weight='balanced'` instead of SMOTE?**
- SMOTE generates synthetic fraud samples — risky in financial domain
- `class_weight='balanced'` adjusts loss function directly without modifying data
- Cleaner, more production-realistic approach

**3. What are the limitations?**
- Features V1–V28 are PCA-transformed — we cannot interpret what they represent
- Logistic Regression assumes linear decision boundary — may miss complex fraud patterns
- In production, would explore XGBoost or Isolation Forest for better performance

---

## 🛠️ Tech Stack


|   Category   |   Technology   |   Purpose   |
|:------------|:---------------|:------------|
| Programming | Python | Core programming language |
| Data Processing | Pandas, NumPy | Data cleaning and manipulation |
| Machine Learning | Scikit-learn | Model training and evaluation |
| Visualization | Matplotlib, Seaborn | Data analysis and performance visualization |

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/ValliJalla/creditcard-fraud-detection.git
cd creditcard-fraud-detection

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset
# Place creditcard.csv in the project root
# Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

# 5. Run the script
python fraud_detection.py
```

---

## 📁 Project Structure

```
creditcard-fraud-detection/
├── fraud_detection.py       # Main ML pipeline
├── requirements.txt         # Dependencies
└── README.md                # Project documentation
```

---

