# Uber Fare Prediction

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Milestone](https://img.shields.io/badge/Milestone-3-purple?style=for-the-badge)

## Project Overview

An end-to-end data science project investigating ride pricing, cancellation behaviour, fare prediction, and rider tipping patterns in a course-provided ride-hailing dataset.

Developed as part of **Milestone 3 — Statistics & Supervised Machine Learning** of the Data Science & AI Mentorship Program at WsCube Tech, the project combines applied statistics, exploratory data analysis, A/B testing, regression, regularization, classification, and descriptive time series analysis.

The objective is not only to build models, but also to assess whether their results are reliable enough to support pricing, product, and operational decisions.

**Notebook:** [UberFarePrediction.ipynb](UberFarePrediction.ipynb)

## Dataset

The course-provided Excel workbook, `uber_trip_data.xlsx`, contains two sheets covering 1 May–29 June 2026.

| Sheet | Records | Columns | Purpose |
|---|---:|---:|---|
| `Trip_Data` | 6,000 | 21 | Trip characteristics, fares, experiment groups, cancellations and tips |
| `Daily_City_Trends` | 300 | 9 | Daily demand and fare trends across five cities |

- **Cities:** Bangalore, Delhi NCR, Mumbai, Pune and Hyderabad.
- **Vehicle types:** UberGo, Premier, Auto and Moto.
- **Regression target:** `fare_amount` (INR).
- **Classification target:** `tip_given` (binary).
- **A/B test outcome:** `cancelled_flag` (binary).

The data quality checks found no missing values, duplicate rows, duplicate trip IDs or duplicate city-date records. Of the 6,000 trip requests, 5,257 were completed and 743 were cancelled (12.38%). Completed trips are used for fare modelling and tipping classification; cancellation analyses use all trip requests.

## Project Workflow

| Question | Analysis |
|---|---|
| Q1–Q2 | Descriptive statistics and fare variability by vehicle type and city |
| Q3–Q4 | Percentiles, IQR-based outliers and trip-duration distribution |
| Q5–Q6 | Pearson correlation, contingency tables and conditional probability |
| Q7 | Sampling and 95% confidence intervals for mean UberGo fares |
| Q8 | A/B testing using chi-square and Welch's independent-samples t-test |
| Q9 | Multiple linear regression, 5-fold cross-validation and held-out evaluation |
| Q10 | Variance inflation factors (VIF), Ridge, Lasso and learning curves |
| Q11 | Logistic regression, k-NN, decision trees and class imbalance |
| Q12 | Daily trip demand, weekday/weekend comparison and fare trends |

## Results & Key Findings

The results below are drawn from the saved outputs of the project notebook. Monetary values are in Indian rupees (₹), and all reported predictive metrics refer to held-out test observations unless otherwise indicated.

### 1. Ride pricing and descriptive statistics

| Vehicle type | Mean fare | Median fare | Mean distance |
|---|---:|---:|---:|
| Moto | ₹55.34 | ₹47.44 | 5.08 km |
| Auto | ₹84.98 | ₹73.48 | 5.19 km |
| UberGo | ₹146.04 | ₹125.39 | 5.04 km |
| Premier | ₹217.41 | ₹184.91 | 4.96 km |

- **Premier** recorded the highest mean fare and the largest relative mean–median gap (17.57%); Auto had the highest fare skewness (2.20).
- **Mumbai** exhibited the most variable completed-trip fares (standard deviation ₹109.45), while **Hyderabad** had the lowest variability (₹74.48).
- The median completed-trip fare was **₹100.12**; the 25th, 75th and 90th percentiles were ₹64.28, ₹156.54 and ₹233.35, respectively.
- The IQR upper fence of ₹294.93 flagged **258 unusually expensive trips (4.91%)**. Around 73.64% of these occurred during active surge pricing, and 53.49% were Premier rides.
- Completed-trip duration was strongly right-skewed (skewness 1.5743), highlighting the need to assess regression errors across different journey lengths.

### 2. Correlation and probability

| Metric | Result |
|---|---:|
| Duration–fare Pearson correlation | 0.5744 |
| Distance–fare Pearson correlation | 0.5737 |
| Surge multiplier–fare correlation | 0.4455 |
| Distance–duration correlation | 0.9070 |
| Overall probability of surge | 21.22% |
| Probability of surge during peak hours | 38.14% |
| Probability of surge outside peak hours | 10.78% |

Peak-hour trips were approximately **3.54 times as likely** to experience surge pricing as non-peak trips. Peak-hour status and surge were not independent in the observed data. Distance and duration were strongly correlated, motivating the multicollinearity and regularization analysis.

### 3. Sampling and confidence intervals

Two random samples of completed UberGo trips were used to estimate the population mean fare of ₹146.04.

| Sample size | Sample mean | 95% t-confidence interval | Interval width |
|---|---:|---|---:|
| 40 | ₹152.94 | ₹126.27–₹179.61 | ₹53.33 |
| 200 | ₹147.74 | ₹135.94–₹159.53 | ₹23.59 |

Increasing the sample size from 40 to 200 reduced the confidence interval width by approximately **55.8%**, improving the precision of the estimate at the same confidence level. Both intervals contained the observed population mean.

### 4. Fare display A/B test

The control group saw a range of estimated fares, while the treatment group saw a fixed upfront fare.

| Metric | Control: estimate range | Treatment: upfront fare |
|---|---:|---:|
| Trip requests | 2,999 | 3,001 |
| Cancelled trips | 420 | 323 |
| Cancellation rate | 14.00% | 10.76% |
| Mean completed-trip fare | ₹125.04 | ₹122.62 |

**Cancellation rate:** the treatment reduced the observed cancellation rate by **3.24 percentage points (23.15% relative)**. Pearson's chi-square test found a statistically significant difference (χ² = 14.5272, p = 0.00013815).

**Fare comparison:** Welch's t-test found no statistically significant difference in mean completed-trip fares (t = −0.9686, p = 0.332805). The treatment-minus-control difference was −₹2.42, with a 95% confidence interval of −₹7.32 to ₹2.48.

**Business implication:** the result supports a phased rollout of the upfront fare display, subject to confirming experiment validity and monitoring customer satisfaction and revenue per request. The completed-trip fare test does not prove that prices stayed identical, and differential cancellation rates may affect which trips enter the fare comparison.

### 5. Fare prediction and regularization

The assignment-specified regression uses distance, duration, surge multiplier, peak-hour status and one-hot encoded city (eight encoded predictors).

- 80:20 train/test split with random seed 42 (4,205 training and 1,052 test trips).
- Continuous numeric features standardized using training data.
- Five-fold cross-validation for linear regression, with scaling fitted separately inside each training fold.
- MAE, RMSE and R² used to evaluate predictive performance.

| Model | Test MAE (₹) | Test RMSE (₹) | Test R² |
|---|---:|---:|---:|
| Mean-fare baseline | 65.30 | 94.91 | — |
| Linear Regression | 45.28 | 63.02 | 0.5584 |
| Ridge (α = 1) | 45.28 | 63.02 | 0.5584 |
| Lasso (α = 1) | 44.99 | 63.15 | 0.5567 |
| Linear Regression + vehicle type (diagnostic extension) | 21.69 | 36.33 | 0.8533 |

The original linear model achieved a mean five-fold cross-validation R² of **0.5431**. Its test MAE was approximately 44% of the test-set median fare (₹103), making it unsuitable for rider-facing fare estimates in its current form.

The diagnostic extension, which adds vehicle-type indicators using the same split, improved test R² to **0.8533** and reduced MAE by approximately **52.1%**. This highlights vehicle type as a valuable missing predictor. The comparison is exploratory; the improved model requires independent validation and pre-booking feature availability checks before deployment.

**Multicollinearity and regularization:** distance and duration had VIF values of 7.12 and 7.51, respectively. Ridge and Lasso did not materially improve held-out accuracy with the original features. Lasso at α = 1 reduced the active coefficients from eight to five. The notebook also explores CV-selected regularization strengths, with similarly modest results; those tuning runs should be repeated with fold-specific scaling.

The Ridge learning curve converged at training R² ≈ 0.545 and validation R² ≈ 0.543, indicating a likely high-bias or feature-limited model rather than substantial overfitting.

### 6. Tipping classification

Only 1,124 of 5,257 completed trips (21.38%) included a tip. A stratified 80:20 split was used, with numerical features standardized for logistic regression and k-NN. The decision tree uses unscaled features.

Precision, recall and F1-score refer to the positive class (a tip was given).

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline | 0.7861 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.7842 | 0.0000 | 0.0000 | 0.0000 | 0.5842 |
| k-NN (k = 5) | 0.7452 | 0.1972 | 0.0622 | 0.0946 | 0.4881 |
| Decision Tree (depth 5) | 0.7795 | 0.3158 | 0.0267 | 0.0492 | 0.6103 |
| Class-weighted Logistic Regression | 0.5675 | 0.2624 | 0.5644 | 0.3583 | 0.5837 |
| Class-weighted Decision Tree (depth 4) | 0.5827 | 0.2694 | 0.5556 | 0.3628 | 0.5877 |

The unweighted decision tree achieved the highest observed ROC-AUC (0.6103), but detected just 6 of 225 actual tipping trips in the test set. The majority-class baseline outperformed all models on accuracy, demonstrating why accuracy alone is insufficient for an imbalanced classification task.

Class-weighted logistic regression identified **127 of 225 actual tipping trips (56.44% recall)**, compared with zero for its unweighted counterpart, but also produced 357 false positives. It is an interpretable candidate for further evaluation of a low-cost tipping prompt, not a production-ready model. Any intervention should be evaluated independently and should not disadvantage riders based on predicted tipping behaviour.

### 7. Daily demand and fare trends

| City | Total completed trips | Weekday average | Weekend average | Weekend change |
|---|---:|---:|---:|---:|
| Mumbai | 1,115 | 18.36 | 19.11 | +4.11% |
| Hyderabad | 1,058 | 17.93 | 16.94 | −5.49% |

Across all five cities, average completed trips per city-day were 17.46 on weekdays and 17.67 on weekends. The city-level changes were small and mixed in direction, providing no clear evidence of a consistent weekend demand uplift over the observed period.

In Mumbai, the mean daily average fare was ₹143.12. The last seven days averaged ₹133.13 compared with ₹142.73 in the first seven days (−6.72%); the first-versus-last 30-day comparison showed a smaller decline of 2.54%. The evidence suggests modest downward movement amid substantial day-to-day noise, not an established long-term trend.

## Business Recommendations

- **Fare transparency:** Pilot a phased upfront-fare rollout and monitor cancellations, rider satisfaction and revenue outcomes.
- **Fare estimation:** Incorporate vehicle type, validate estimates by city and trip characteristics, and use only information genuinely available before booking.
- **Tipping:** Prioritize recall and precision over accuracy for a low-cost prompt experiment. Validate the intervention before using tipping predictions operationally.
- **Driver allocation:** Avoid a universal weekend staffing uplift based on this dataset. Use recent demand and real-time ride requests, account for cancellations and driver utilization, and collect more historical data.

## Technology Stack

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| Pandas, NumPy | Data preparation and numerical analysis |
| Matplotlib, Seaborn | Data visualization |
| SciPy | Probability, confidence intervals and hypothesis testing |
| Scikit-learn | Regression, classification, scaling and evaluation |
| openpyxl | Reading the supplied Excel workbook |
| Jupyter Notebook | Analysis, code, saved outputs and interpretations |
| Git & GitHub | Version control and project documentation |

## Project Structure

The notebook expects the following local structure:

```text
Ride-Fare-Prediction/
├── data/
│   └── uber_trip_data.xlsx
├── UberFarePrediction.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation & Usage

1. Clone the repository:

   ```bash
   git clone https://github.com/arav-bishnoi/Ride-Fare-Prediction.git
   cd Ride-Fare-Prediction
   ```

2. Create and activate a virtual environment (Python 3.12 recommended):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   On Windows, activate using `.venv\Scripts\activate`.

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   Ensure the dependencies include `openpyxl` for Excel loading and `notebook` for Jupyter Notebook.

4. Place the original course-provided `uber_trip_data.xlsx` workbook inside the `data/` directory. The workbook must contain the sheets `Trip_Data` and `Daily_City_Trends`. Obtain it through the course if it is not included in the repository; redistribution permission has not been established.

5. Launch Jupyter and open the notebook:

   ```bash
   jupyter notebook
   ```

   Run the cells sequentially from a fresh kernel.

## Limitations & Reproducibility

- This educational dataset covers 60 days and five cities; the findings should not be generalized to real Uber operations.
- A/B test interpretation depends on randomization and independent observations. A non-significant fare test is not an equivalence test.
- Actual trip duration and distance are not necessarily known before booking. A real fare estimator needs reliable pre-booking estimates and prospective validation.
- The final test set is also used for exploratory feature and class-weight comparisons. These extensions require an independently evaluated test set before making deployment claims.
- The optional regularization tuning uses an already standardized training matrix; fold-specific preprocessing is recommended for rigorous CV-based alpha selection.
- When converting linear regression coefficients back to original units, explicitly copy the coefficient array (e.g., `lr_model.coef_.copy()`) to prevent mutation of the fitted estimator across pandas versions.
- Daily trip counts are completed-trip counts, not total demand. Repeated city-day observations may be dependent, and no forecasting model was fitted.

## Author

**Arav Bishnoi**  
Data Science & AI Mentorship Program — WsCube Tech

[GitHub](https://github.com/arav-bishnoi) · [LinkedIn](https://www.linkedin.com/in/arav-bishnoi-5692b930a/)

## Acknowledgements & Disclaimer

This project is part of the WsCube Tech Data Science & AI Mentorship Program (Milestone 3), using the dataset supplied for the course. It is an independent educational project and is not affiliated with or endorsed by Uber. Its models are intended for learning and analysis, not production use.
