# Logistic Regression from Scratch in Python

A clean, light-weight implementation of Logistic Regression built entirely from scratch using **NumPy** and basic math principles—without relying on high-level machine learning frameworks like `scikit-learn` for training.

This project focuses on demystifying the core mechanics of binary classification, loss optimization via gradient descent, and probability mapping using the Sigmoid activation function.

---

## 📌 Project Overview

Understanding machine learning algorithms at a fundamental level requires building them from first principles. This repository contains a ground-up implementation of Logistic Regression to demonstrate:
- Mathematical formulation of the **Sigmoid (Logistic) Function**.
- Formulation and calculation of **Binary Cross-Entropy (Log Loss)**.
- Parameter estimation via iterative **Gradient Descent**.
- Direct benchmarking against `scikit-learn`'s standard implementation.

---

## 📂 Repository Structure

```text
.
├── study_pass_data.csv                       # Dataset (Hours Studied vs. Pass Outcome)
├── Logistic_Regression_without_sklearn.ipynb  # Interactive Jupyter Notebook with walkthrough & plots
├── logistic_regression_without_sklearn.py     # Standalone Python module / execution script
└── README.md                                 # Project documentation
```

---

## 📊 Dataset: Study Hours vs. Exam Outcome

The model is evaluated on a binary classification task: predicting whether a student passes an exam based on the number of hours spent studying.

* **File:** `study_pass_data.csv`
* **Features:** `Hours` (Continuous)
* **Target:** `Pass` (Binary: `1` = Pass, `0` = Fail)

---

## ⚙️ How It Works (Mathematical Foundations)

### 1. The Sigmoid Function
To map real-valued linear predictions $z = w \cdot x + b$ to probabilities between $0$ and $1$:

$$\sigma(z) = rac{1}{1 + e^{-z}}$$

### 2. Loss Function: Binary Cross-Entropy (Log Loss)
Measures the performance of a classification model whose output is a probability value between 0 and 1:

$$J(w, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(\hat{y}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)}) \right]$$

### 3. Gradient Descent Updates
At each iteration, weights $w$ and bias $b$ are updated in the direction of steepest descent:

$$\frac{\partial J}{\partial w} = \frac{1}{m} X^T (\hat{y} - y)$$

$$\frac{\partial J}{\partial b} = \frac{1}{m} \sum (\hat{y} - y)$$

$$w := w - \alpha \frac{\partial J}{\partial w}, \quad b := b - \alpha \frac{\partial J}{\partial b}$$
---

## 📈 Benchmark & Results

To validate the correctness of the custom implementation, both models were evaluated using the same dataset and hyperparameters.

| Metric | Custom Implementation | Scikit-Learn (`LogisticRegression`) | Difference |
| :--- | :---: | :---: | :---: |
| **Log Loss (Binary Cross-Entropy)** | **0.3338** | **0.3304** | $pprox 0.0034$ |

> **Conclusion:** The hand-coded model closely matches the optimization quality of Scikit-Learn's standard solver, proving the correctness of the custom vectorization and gradient update steps.

---

## 🚀 Key Takeaways & Learnings

- **Mathematical Intuition:** Understood how probability output is derived from unbounded linear projections.
- **Optimization Dynamics:** Visualized log loss convergence across iterations and learned the sensitivity of learning rates.
- **Vectorized Computation:** Utilized NumPy matrix operations to efficiently process operations across all training samples without explicit Python loops.
- **Benchmarking Standards:** Verified custom algorithmic logic against industry-standard production implementations.
