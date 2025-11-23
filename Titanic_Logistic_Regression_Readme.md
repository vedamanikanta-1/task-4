# Titanic Logistic Regression Classification – README

This project demonstrates a complete binary classification workflow on the **Titanic dataset**, including preprocessing, train/test split, feature scaling, Logistic Regression modeling, threshold tuning, and performance evaluation.

---

## 📌 Project Overview
The goal is to predict whether a passenger:

- **Survived (1)**
- **Did not survive (0)**

using **Logistic Regression**.

---

## 📂 Dataset
Features used:
- `pclass`
- `age`
- `sibsp`
- `parch`
- `fare`
- `sex`
- `embarked`

Target variable:
- `survived` (binary)

---

## 🧹 Data Preprocessing
Steps:
1. Load dataset using seaborn.
2. Select useful columns.
3. Handle missing values:
   - `age` → median
   - `embarked` → mode
4. Convert categorical to numeric using **one-hot encoding**.

---

## ✂️ Train/Test Split
Split:
- **80%** training
- **20%** testing

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

---

## 📏 Standardization
Numeric columns scaled with **StandardScaler**.

```python
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols]  = scaler.transform(X_test[numeric_cols])
```

---

## 🤖 Logistic Regression Model
Model fitting:

```python
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
```

---

## 📊 Model Evaluation
Metrics:
- **Confusion Matrix**
- **Precision**
- **Recall**
- **F1 Score**
- **ROC-AUC**

```python
cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
```

---

## 📈 ROC Curve

```python
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr)
```

---

## 🎛 Threshold Tuning
Default threshold = **0.5**
Example threshold = **0.3**:

```python
y_pred_custom = (y_prob >= 0.3).astype(int)
```

Effects:
- Lower threshold → higher recall, lower precision
- Higher threshold → higher precision, lower recall

---

## 🧠 Sigmoid Function
Logistic Regression uses **sigmoid** to convert linear score → probability.

Formula:

σ(z) = 1 / (1 + e^(-z))

Meaning:
- large +z → probability near 1
- z = 0 → 0.5
- large –z → probability near 0

---

## ✔️ Summary
This project includes:
- Data preprocessing
- Train/test splitting
- Feature scaling
- Logistic Regression training
- Evaluation metrics
- Threshold tuning
- Sigmoid explanation

A complete ML pipeline for Titanic survival prediction.
