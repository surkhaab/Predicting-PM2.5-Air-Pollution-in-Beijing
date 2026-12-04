# Predicting PM2.5 Air Pollution in Beijing

Course project (UIUC CS 412, Spring 2023) by Surkhab Kaur and Qurat ul ain Fatima.

PM2.5 (particulate matter under 2.5 µm) is one of the most harmful air pollutants. We predict hourly PM2.5 concentration at the Aotizhongxin monitoring station in Beijing from the other pollutants (PM10, SO2, NO2, CO, O3) and weather data (temperature, pressure, dew point, wind direction and speed). We compare linear models, tree-based models, XGBoost and a neural network.

## Data

[Beijing Multi-Site Air-Quality dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) from the UCI ML Repository: hourly records from March 2013 to February 2017 (35,064 rows). Only the Aotizhongxin station file is used, and it's included in `data/`.

## Notebooks

Files should be run in order because Notebook 01 writes the cleaned CSVs that the rest read.

| Notebook | What it does |
|---|---|
| `01_cleaning_interpolation` | Finds the missing-data gaps and compares linear vs. spline interpolation |
| `02_eda_correlation` | Outliers, time series, correlation and multicollinearity |
| `03_regression_models` | OLS, multilinear regression, decision tree, random forest (GridSearchCV) |
| `04_xgboost` | XGBoost with GridSearchCV, plus raw vs. linear vs. spline data comparison |
| `05_pca` | PCA to deal with multicollinearity, then OLS on the components |
| `06_neural_network` | Keras feed-forward network, on the original features and on PCA components |

## Cleaning

About 9% of rows have at least one missing pollutant value. One 343-hour stretch is missing for every pollutant, and CO has two more long gaps. We tried two approaches:

- **Linear interpolation:** drop the rows where all pollutants are missing, then interpolate the short gaps.
- **Spline interpolation:** remove the long gaps first (the spline goes wild and negative across them), then spline the rest and drop any negative values.

OLS gives R² = 0.82 on the linearly interpolated data and 0.74 on the spline data, so all models use the linear version.

## Results

Test set is 20% of the data (random_state=42).

| Model | R² | RMSE (µg/m³) |
|---|---|---|
| Multilinear regression | 0.855 | 30.2 |
| PCA (7 components) + OLS | 0.802 | – |
| Decision tree | 0.863 | 29.4 |
| Random forest (tuned) | 0.929 | 21.2 |
| **XGBoost (tuned)** | **0.944** | **18.8** |
| Neural network | 0.928 | 21.4 |
| PCA + neural network | 0.854 | – |

- XGBoost performs best. It also does almost as well on the raw, un-interpolated data (R² 0.941), since it handles missing values natively.
- PM10 and CO are by far the most important predictors.
- PCA removes multicollinearity but loses information, so it lowers R² for both OLS and the neural network.
- The OLS residuals are not normally distributed, and the pollutants are heavily right-skewed. We kept the high values because they look like real pollution episodes, not errors.

## Setup

```
pip install -r requirements.txt
jupyter notebook
```
