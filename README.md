# Linear Regression from Scratch (NumPy)

A from-scratch implementation of linear regression with gradient descent, written purely in NumPy — no sklearn, no autograd. Built to understand what actually happens under the hood during model training.

## What's implemented

- Full and stochastic gradient descent (SGD)
- Mini-batch SGD (by count or fraction)
- L1, L2, and ElasticNet regularization
- Learning rate scheduling (static or callable)
- Evaluation metrics: MAE, MSE, RMSE, MAPE, R²
- Verbose training log with loss and metric tracking

## Usage

```python
model = MyLineReg(
    n_iter=100,
    learning_rate=0.1,
    metric="rmse",
    reg="elasticnet",
    l1_coef=0.1,
    l2_coef=0.1,
    sgd_sample=0.5,
    random_state=42
)

model.fit(X_train, y_train, verbose=10)
predictions = model.predict(X_test)
print(model.get_best_score())
```

## Requirements