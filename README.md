# Car Price Prediction — Linear Regression from Scratch

A machine learning project that predicts a car's **price** from its **engine size**, using linear regression built **from scratch** with gradient descent — no scikit-learn shortcut. The goal is to show the mechanics behind a linear model instead of treating it as a black box.

## Problem

How much of a car's price can be explained by a single technical feature? This project isolates **engine size** — the strongest single predictor of price — and fits a one-variable linear model to quantify that relationship.

- **Independent variable:** `enginesize` (engine displacement)
- **Target:** `price` (USD)

## Dataset

- **Source:** `CarPrice_Assignment.csv`
- **Rows:** 205 cars
- **Columns:** 26 technical features (fuel type, body style, horsepower, engine size, city/highway mpg, ...)

## Method

Linear regression is implemented manually to expose every step of the learning process:

| Component | Role |
| --- | --- |
| `compute_cost()` | Mean squared error cost function |
| `compute_gradient()` | Partial derivatives of the cost w.r.t. weight and bias |
| `gradient_descent()` | Iterative parameter-update loop |

Feature normalization is applied before training so gradient descent converges reliably.

## Results

Trained for 10,000 iterations of gradient descent:

| Parameter | Normalized | Unnormalized |
| --- | --- | --- |
| Weight (w) | 6966.36 | 115.97 |
| Bias (b) | 13276.71 | -737.69 |

Cost decreased steadily from ~1.05x10^7 to ~1.01x10^7 over training, confirming convergence. The learned slope implies price rises by roughly **$116 per unit of engine size** on average.

## Files

- `car_price_(one_variable)_ML.ipynb` — full notebook (exploration, normalization, gradient descent, visualization)
- `CarPrice_Projesi.docx` — project report

## Tech Stack

Python · NumPy · Pandas · Matplotlib

## Next Steps

- Extend to **multivariate** regression (horsepower, curb weight, brand) for higher accuracy
- Validate the from-scratch model against scikit-learn's `LinearRegression`
- Add R², MAE and residual analysis for formal evaluation

## Repository history

This is the single, canonical repository for the car-price regression study.
Three earlier fragments — `car-price-ml-colab`, `car-price-one-variable` and the private
`Car_Price` working area — have been archived; their content lives here.

## Author

**Sena Saygın Şenyüz** — Industrial Engineer · AI &amp; Business Analysis for Manufacturing
[senasayginsenyuz.com](https://senasayginsenyuz.github.io) · ECBA® certified
