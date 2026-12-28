# Used Car Price Prediction using Stacking Regressor

## 1. Overview
This project estimates the resale price (`selling_price`, in Indian rupees) of used cars from their specifications, brand and usage history. It is a supervised regression problem. The final model is a Stacking Regressor that blends Random Forest, Gradient Boosting and XGBoost using Ridge regression.

| Item | Detail |
|---|---|
| Dataset | `cardekho_imputated.csv` |
| Raw size | 15,411 rows, 14 columns |
| Size after cleaning | 15,244 rows |
| Target | `selling_price` |
| Missing values | None |

## 2. Files
| File | Purpose |
|---|---|
| `Used_Car_Price_Prediction_Stacking_Regressor.ipynb` | Complete notebook with code and outputs |
| `README_Used_Car_Price.md` | This document |

## 3. How to run in Google Colab
1. Open https://colab.research.google.com and upload the notebook.
2. Select Runtime > Run all.
3. Upload `cardekho_imputated.csv` when prompted.
4. Allow roughly 10 to 20 minutes on a free CPU runtime.

Numbers may differ slightly from the saved outputs because library versions differ.

## 4. Work done

### 4.1 Core project
1. **Libraries and data:** loaded the data and checked unique values, types, statistics and missing values.
2. **Exploratory analysis:** categorical counts, top 30 car names, brands and models, and numerical histograms.
3. **Preprocessing:** dropped redundant columns, encoded categories, scaled features and checked correlations.
4. **Model comparison:** eight regression algorithms.
5. **Stacking ensemble:** tuned Random Forest, Gradient Boosting and XGBoost, then combined them with a RidgeCV meta-model using 5-fold predictions.
6. **Inference:** a function that prices new cars.

### 4.2 New features added
| Feature | Description |
|---|---|
| `km_per_year` | Kilometres driven divided by (age + 1) |
| `power_per_litre` | Maximum power relative to engine size |
| `is_luxury` | Flags premium and luxury brands |
| `power_to_age` | Maximum power divided by (age + 1) |

### 4.3 Other additions
- Views of the target's skew, price by age and price by brand.
- Comparison of results with and without the new features.
- Voting Regressor built alongside the Stacking Regressor for comparison.
- Meta-model weights, error analysis and error by price band.
- Permutation importance and SHAP explanations.
- An approximate 80% price range for each prediction.
- Predictions for three sample cars, with a warning for unknown brands or models.

### 4.4 Code refinements
| Earlier script | Refined version | Reason |
|---|---|---|
| Duplicate rows kept | 167 duplicates removed before splitting | Stops the same record appearing in train and test |
| Brand and model averages computed manually | `TargetEncoder` inside the pipeline | Cross-fitted, so a row's own price does not directly shape its encoding |
| Model trained on raw price | Model trained on log(price) | Price skew is 10.05, against 0.57 after log |
| Models compared on test R2 | Selected by cross-validated R2 on log(price) | Test data stays for evaluation; rupee R2 is swayed by very expensive cars |
| 0-seat rows and two spellings of Isuzu | Corrected | Data quality |
| Five separate `.pkl` files | One saved pipeline | Training and inference stay consistent |

The hyperparameter search was also made smaller (3 folds and 8 to 12 candidates, instead of 5 folds and 20) to reduce running time. A wider search may change the scores.

## 5. Results
All money values are in Indian rupees.

### 5.1 Baseline models
| Model | CV R2 (log) | Test R2 | Test RMSE | Test MAE |
|---|---|---|---|---|
| XGBoost | 0.937 | 0.928 | 208,687 | 96,776 |
| Random Forest | 0.937 | 0.921 | 219,102 | 96,485 |
| Gradient Boosting | 0.932 | 0.905 | 240,890 | 105,020 |
| K-Neighbors | 0.918 | 0.912 | 231,175 | 108,655 |
| Lasso | 0.908 | 0.807 | 342,974 | 127,782 |
| Ridge | 0.908 | 0.811 | 338,631 | 127,706 |
| Linear Regression | 0.908 | 0.811 | 338,567 | 127,706 |
| Decision Tree | 0.886 | 0.875 | 275,668 | 126,027 |

### 5.2 Tuned models and ensembles (test set)
| Model | Train R2 | Test R2 | Test RMSE | Test MAE | Median error |
|---|---|---|---|---|---|
| Random Forest | 0.881 | 0.932 | 203,457 | 92,784 | 9.47% |
| Gradient Boosting | 0.971 | 0.848 | 304,383 | 97,316 | 9.70% |
| XGBoost | 0.918 | **0.934** | **200,610** | 92,892 | 9.56% |
| Voting Regressor | 0.926 | 0.924 | 215,029 | **91,978** | 9.38% |
| Stacking Regressor | 0.930 | 0.926 | 212,751 | 92,280 | **9.35%** |

The meta-model weights were XGBoost 0.46, Gradient Boosting 0.30 and Random Forest 0.24.

### 5.3 Effect of the new features
| Feature set (XGBoost, cross-validation) | R2 (log) | R2 (rupees) | RMSE | MAE |
|---|---|---|---|---|
| Without new features | 0.9414 | 0.860 | 337,534 | 99,146 |
| With new features | 0.9411 | 0.875 | 319,660 | 98,769 |

The new features reduced RMSE by about 5%, while R2 on log price and MAE stayed almost unchanged. `power_to_age` was the most important input in the final model.

### 5.4 Error by price band
| Price band | Mean absolute error | Mean percentage error |
|---|---|---|
| Lowest 20% | 38,479 | 15.6% |
| Low | 52,771 | 12.5% |
| Middle | 59,036 | 10.3% |
| High | 81,501 | 10.5% |
| Highest 20% | 230,310 | 11.6% |

### 5.5 Sample predictions
| Car | Age | Predicted price | Approximate 80% range |
|---|---|---|---|
| Maruti Swift | 5 years | 451,909 | 374,284 to 546,654 |
| Hyundai Creta | 3 years | 1,065,005 | 882,068 to 1,288,286 |
| BMW 5 | 6 years | 2,403,016 | 1,990,247 to 2,906,815 |

## 6. Conclusion
The Stacking Regressor predicts used car prices with a test R2 of 0.926 and a typical (median) error of about 9%.

Stacking did not clearly beat the simpler options. It had the lowest median error, but tuned XGBoost and Random Forest had higher test R2 and lower RMSE, and simple voting had a slightly lower average error. The differences in MAE and median error are very small. For deployment, tuned XGBoost alone is a sensible choice because it is simpler, smaller and about as accurate. The stacking model is kept as the final model because building it is the objective of this project.

Engine power, vehicle age and the specific car model are the main drivers of price. Tree-based models did much better than linear models on the test set in rupees.

The model is suitable as a pricing benchmark for sellers and dealers, to be used together with a physical inspection of the car.

## 7. Limitations
- The data does not include accident history, service records, number of owners, city or physical condition.
- Predictions reflect the market when the data was collected.
- Luxury and rare cars have few examples, so their estimates are less reliable.
- Percentage error is highest for the cheapest cars.
- The price range comes from overall errors and does not widen for unusual cars.
- Results come from a single train-test split, so small gaps between models may not be meaningful.

## 8. Future improvements
- Run a wider hyperparameter search and repeat the evaluation over several splits.
- Try LightGBM or CatBoost as base learners.
- Add ownership, location and condition data.
- Deploy as a web application and retrain on recent listings.
