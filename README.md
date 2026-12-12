# Uber Fare Prediction

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge)
![Statsmodels](https://img.shields.io/badge/Statsmodels-4051B5?style=for-the-badge)

![Status](https://img.shields.io/badge/Status-In_Progress-orange?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Supervised-blue?style=for-the-badge)
![Milestone](https://img.shields.io/badge/Milestone-3-purple?style=for-the-badge)

## Project Overview

An end-to-end Data Science and Machine Learning project focused on understanding ride pricing, evaluating fare display strategies through A/B testing, predicting trip fares and analyzing rider tipping behaviour.

Using 6,000 trip records and 300 daily city-level observations across five Indian cities, this project applies statistical analysis and supervised machine learning to address real-world pricing, product and operational challenges in the ride-hailing industry.

Developed as part of **Milestone 3 — Statistics & Supervised Machine Learning** of the Data Science & AI Mentorship Program at WsCube Tech.

## Business Problem

Ride-hailing platforms must balance accurate fare estimates, customer satisfaction, cancellation rates and driver availability.

This project investigates the following business questions:

- What factors influence ride fares?
- How does fare variability differ across cities and vehicle types?
- Does displaying a fixed upfront fare reduce trip cancellations?
- How accurately can machine learning predict trip fares?
- Can rider tipping behaviour be predicted using available trip characteristics?
- How can historical ride demand inform driver allocation?

## Project Objectives

- Perform exploratory data analysis to understand ride characteristics and fare distributions.
- Identify unusually expensive trips and their associated factors.
- Analyze relationships between distance, duration, surge pricing and fares.
- Apply probability, sampling and confidence interval estimation.
- Evaluate a new upfront fare display through statistical hypothesis testing.
- Develop and evaluate regression models for fare prediction.
- Investigate multicollinearity, regularization and model generalization.
- Compare classification algorithms for predicting tipping behaviour.
- Analyze city-level ride demand and fare trends.
- Translate analytical findings into actionable business recommendations.

## Dataset

The project uses a course-provided dataset containing two tables covering May–June 2026.

| Dataset | Records | Features |
|---|---:|---:|
| Trip Data | 6,000 | 21 |
| Daily City Trends | 300 | 9 |

### Cities Covered

- Bangalore
- Delhi NCR
- Mumbai
- Pune
- Hyderabad

### Vehicle Types

- UberGo
- Premier
- Auto
- Moto

### Trip Data

| Feature | Description |
|---|---|
| `trip_id` | Unique trip identifier |
| `ride_date` | Date of the ride request |
| `day_of_week` | Day of the week |
| `hour_of_day` | Hour the trip started |
| `is_weekend` | Weekend indicator |
| `city` | City where the trip occurred |
| `vehicle_type` | Vehicle category |
| `distance_km` | Trip distance in kilometres |
| `duration_min` | Trip duration in minutes |
| `weather` | Weather conditions at pickup |
| `peak_hour_flag` | Peak commute hour indicator |
| `surge_flag` | Surge pricing indicator |
| `surge_multiplier` | Applied surge multiplier |
| `fare_amount` | Final trip fare in INR |
| `driver_rating` | Driver's average rating |
| `rider_tenure_months` | Rider's tenure on the platform |
| `payment_mode` | Payment method |
| `test_group` | Fare display experiment group |
| `cancelled_flag` | Trip cancellation indicator |
| `completed_flag` | Trip completion indicator |
| `tip_given` | Whether the rider tipped |

### Daily City Trends

The daily dataset contains city-level observations of completed trips, average fares, surge multipliers, trip distances, requested trips and cancellation rates.

## A/B Testing Experiment

The dataset includes an experiment comparing two fare display strategies.

| Group | Fare Display |
|---|---|
| Control | Estimated fare range |
| Treatment | Fixed upfront fare |

The experiment investigates whether displaying a fixed upfront fare reduces trip cancellations and whether average completed-trip fares differ between the two groups.

Statistical significance is evaluated using chi-square tests and independent-samples t-tests.

## Project Workflow

### Phase 1 — Data Preparation

- Dataset loading and inspection
- Missing-value analysis
- Duplicate detection
- Data type validation
- Datetime conversion
- Trip status validation
- Separation of completed and cancelled trips

### Phase 2 — Descriptive Statistics & Exploratory Data Analysis

- Measures of central tendency
- Variance and standard deviation
- Percentile analysis
- Interquartile range and outlier detection
- Distribution analysis
- Pearson correlation analysis

### Phase 3 — Probability & Sampling

- Contingency tables
- Marginal and conditional probability
- Statistical independence
- Random sampling
- Confidence interval estimation
- Sample size comparison

### Phase 4 — Hypothesis Testing & A/B Testing

- Null and alternative hypotheses
- Chi-square test of independence
- Independent-samples t-test
- Statistical and practical significance
- Product rollout recommendations

### Phase 5 — Regression & Regularization

- Feature selection
- Train-test splitting
- Basic categorical encoding
- Feature scaling
- Linear Regression
- Ridge Regression
- Lasso Regression
- Five-fold cross-validation
- Multicollinearity analysis
- Coefficient comparison
- Learning curve analysis

### Phase 6 — Classification

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Classification model comparison
- False-positive and false-negative analysis
- Business-oriented model selection

### Phase 7 — Time Series Analysis

- Daily ride demand visualization
- City-level trend comparison
- Weekday and weekend patterns
- Average fare trends
- Driver availability recommendations

## Machine Learning Models

### Regression

**Target variable:** `fare_amount`

| Model | Purpose |
|---|---|
| Linear Regression | Establish baseline fare prediction performance |
| Ridge Regression | Reduce coefficient instability through L2 regularization |
| Lasso Regression | Apply L1 regularization and investigate coefficient shrinkage |

### Classification

**Target variable:** `tip_given`

| Model | Purpose |
|---|---|
| Logistic Regression | Establish an interpretable classification baseline |
| K-Nearest Neighbors | Classify riders using similar observations |
| Decision Tree | Capture nonlinear relationships and decision rules |

## Model Evaluation

### Regression Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)
- Cross-validation scores
- Learning curves

### Classification Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Model selection considers predictive performance, interpretability, generalization and practical business requirements rather than relying on a single evaluation metric.

## Results & Key Findings

*Analysis in progress. This section will be updated upon completion of the statistical analysis and machine learning experiments.*

## Business Recommendations

*Business recommendations will be documented following the completion of all analytical and modelling tasks.*

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Probability and hypothesis testing |
| Scikit-learn | Machine learning and model evaluation |
| Statsmodels | Statistical analysis |
| Jupyter Notebook | Interactive analysis and documentation |
| Git & GitHub | Version control |
| VS Code | Development environment |

## Project Structure

```
uber-fare-prediction/
│
├── data/
│   ├── uber_trip_data(Trip_Data).csv
│   └── uber_trip_data(Daily_City_Trends).csv
│
├── uber_analysis.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/arav-bishnoi/Ride-Fare-Prediction.git

cd uber-fare-prediction
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Place the original course-provided CSV files inside the `data/` directory.

The datasets are not included in this repository because redistribution permissions have not been established.

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `uber_analysis.ipynb` and execute the cells sequentially.

## Methodological Considerations

- Cancelled trips are excluded from completed-trip fare analysis and predictive modelling.
- All trip requests are retained for cancellation-related statistical analysis.
- Feature scaling is fitted exclusively on training data or individual cross-validation training folds.
- Held-out test data is reserved for final model evaluation.
- Statistical significance is distinguished from practical business significance.
- Model limitations and potential sources of data leakage are explicitly acknowledged.
- Real-world pre-booking fare prediction would require estimated trip distance and duration rather than information available only after trip completion.

## Learning Outcomes

This project aims to develop practical understanding of:

- Applied statistics and probability
- Exploratory data analysis
- Experimental design and A/B testing
- Statistical hypothesis testing
- Supervised machine learning
- Regression and classification
- Regularization and multicollinearity
- Cross-validation and model generalization
- Time series exploration
- Business-oriented analytical communication

## Project Status

**In Progress — Milestone 3**

- [ ] Data Preparation
- [ ] Descriptive Statistics & EDA
- [ ] Probability & Sampling
- [ ] Hypothesis Testing & A/B Testing
- [ ] Regression & Regularization
- [ ] Classification
- [ ] Time Series Analysis
- [ ] Final Documentation

## Author

**Arav Bishnoi**

Aspiring Machine Learning Engineer

Data Science & AI Mentorship Program — WsCube Tech

## Acknowledgements

WsCube Tech for providing the educational dataset and project framework.

## Disclaimer

This is an independent educational project developed using a course-provided case-study dataset. It is not affiliated with, endorsed by, or sponsored by Uber Technologies, Inc.

The findings and predictive models are intended for educational and analytical purposes and should not be interpreted as validated production pricing systems.