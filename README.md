# 🛒 Walmart Sales Forecasting: Predictive Inventory Engine

**An End-to-End Machine Learning & Statistical Pipeline for Weekly Sales Forecasting**

A sophisticated forecasting system to predict weekly sales across 45 Walmart stores. By benchmarking modern Gradient Boosting against classical Statistical Inference, the pipeline identifies the optimal balance between raw predictive accuracy and business interpretability.

---

## 📋 Project Overview

The objective is to predict the `Weekly_Sales` for different store-department combinations. Retail forecasting is uniquely challenging due to high seasonality, holiday-driven demand spikes, and external economic factors.

**Key Achievement**: Developed an XGBoost model that leverages lag-based feature engineering to outperform traditional baselines, while using SARIMAX to audit feature significance via $p$-values.

---

## 🎯 Project Strategy: The Complete Pipeline

1. **Data Loading & Preprocessing** - Merge multiple data sources and clean missing values
2. **Advanced Feature Engineering** - Create lag features and rolling averages for time-series context
3. **Model Selection (Store 1, Dept 1)** - A localized benchmarking between Random Forest, XGBoost, and SARIMAX to determine the best mathematical fit for the data
4. **Performance Visualization** - Analyze model metrics and comparisons with interactive charts
5. **Timeline Forecasting** - Visualize predictions vs. actuals over time with historical fit and future forecasts
6. **Data Scaling** - Apply the winning architecture (XGBoost) to the full dataset with Early Stopping to prevent overfitting on 142k+ rows

---

## 📊 Dataset & Requirements

### Source

The data is sourced from the [Kaggle Walmart Recruiting - Store Sales Forecasting competition](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data).

### Input Structure

```
data/raw/
├── train/                # Historical sales data (2010-02-05 to 2012-10-26)
├── test/                 # Test period (future dates without sales)
├── features/             # External factors (Temperature, Fuel Price, CPI, Unemployment, Holidays)
├── sampleSubmission/     # Sample submission format reference
└── stores.csv            # Metadata (Store Type and Size)
```

---

## 🔧 Feature Engineering

The core of the model's intelligence comes from transforming static data into a time-aware sequence:

### Lag Features (The Memory)

- **Lag_1** - Captures immediate week-over-week momentum
- **Lag_52** - Captures the annual seasonal cycle (the "52-week anchor")

### Rolling Statistics

- **Rolling_Mean_4** - Smooths out weekly noise to identify monthly trends

### Engineered Flags

- **has_markdown** - A binary indicator to simplify the impact of 5 different promotional tiers

---

## 🏆 Model Selection: Benchmarking & Comparison

We compared three distinct modeling philosophies to find the best balance of performance and logic:

| Model | Category | Primary Strength | WMAE Status |
|-------|----------|------------------|------------|
| **XGBoost** | Boosting | Best overall accuracy; handles non-linear spikes | **Winner** |
| **Random Forest** | Bagging | Robust baseline; hard to overfit | Runner-up |
| **SARIMAX** | Statistical | Provides p-values to prove feature importance | Validation Tool |

### Why XGBoost Won

XGBoost's ability to correct its own errors through gradient descent made it the most adaptive model for holiday spikes. We optimized it with:

- `learning_rate=0.01` (Slow, precise learning)
- `early_stopping_rounds=50` (Automated termination to prevent memorization)

### SARIMAX for Statistical Validation

While XGBoost provided the best predictions, we used SARIMAX to validate our features. By analyzing $p$-values, we discovered that variables like Temperature and Unemployment often had low statistical significance compared to historical lags, allowing us to simplify our final feature set.

---

## 📈 Evaluation Metrics

We evaluate performance using two industry-standard metrics:

### WMAE (Weighted Mean Absolute Error)

The primary metric for this competition. Holiday weeks are given a weight of 5, while non-holiday weeks have a weight of 1.

$$WMAE = \frac{1}{\sum w_i} \sum_{i=1}^{n} w_i |y_i - \hat{y}_i|$$

### WAPE (Weighted Absolute Percentage Error)

Used to communicate accuracy to business stakeholders in percentage terms.

$$WAPE = \frac{\sum |actual - predicted|}{\sum |actual|} \times 100$$

---

## 🚀 Deployment & Usage

### 1. Environment Setup

```bash
git clone https://github.com/sanjai-c/walmart-sales-forecasting.git
cd walmart-sales-forecasting
pip install -r requirements.txt
```

### 2. Execution: Step-by-Step

Run the main pipeline to generate the final Kaggle submission:

```bash
jupyter notebook notebooks/sales_forecasting_final.ipynb
```

#### Step 1: Data Loading & Preprocessing
- Loads train.csv, test.csv, features.csv, and stores.csv from Kaggle
- Merges all datasets on Store, Date, and IsHoliday
- Cleans markdown columns and fills missing values using forward-fill
- Creates foundational time features (year, month, week)

#### Step 2: Advanced Feature Engineering
- Creates lag features (Lag_1, Lag_2, Lag_4, Lag_52) for temporal memory
- Generates rolling statistics (Rolling_Mean_4) for trend smoothing
- Engineers binary flags (has_markdown) for promotional indicators
- Groups by Store and Dept to prevent data leakage

#### Step 3: Model Selection (Store 1, Dept 1)
- Focuses on a single store-department combination for detailed analysis
- Trains three models: RandomForest (Basic & Advanced), XGBoost, and SARIMAX
- Evaluates using WMAE and WAPE metrics on validation split
- XGBoost emerges as the clear winner

#### Step 4: Performance Visualization
- Creates side-by-side bar charts comparing WMAE and WAPE across models
- Uses Plotly for interactive exploration
- Shows that XGBoost achieves lowest weighted error
- Identifies statistical significance of features via SARIMAX p-values

#### Step 5: Timeline Forecasting Visualization
- Plots entire historical timeline for Store 1, Dept 1
- **Blue line** = Actual historical sales
- **Dotted orange line** = XGBoost historical fit (model tracing history)
- **Solid orange line** = Future forecast for 2013 test period
- **Red vertical line** = Marks transition from historical to future period
- Includes hover-over details for precise values
- Uses proper date formatting (Month-Year) on x-axis

#### Step 6: Data Scaling to Production
- Trains XGBoost on 100% of historical data (maximum training signal)
- Handles missing future lags strategically: fills `Lag_1`, `Lag_2`, `Lag_4` with `Lag_52` (last year's seasonality)
  - **Kaggle Insight**: For the unseen future test period, recent lags are NA, so we use the 52-week lag as a proxy to capture seasonal patterns without data leakage
- Uses safe features that exist in test set (no forward-looking information)
- Applies model to all 4,215 store-department combinations
- Generates final submission: `walmart_final_submission.csv`
- Output format: Id (Store_Dept_Date), Weekly_Sales prediction

### 3. Output

The model generates `data/processed/walmart_final_submission.csv` containing predictions for the hidden test period with 39K+ rows of predictions.

---

## � Key Visualization Outputs

The notebook generates multiple interactive visualizations to understand the forecasting process:

### Model Performance Comparison (Step 4)
- **Subplot 1**: WMAE Bar Chart comparing all models
  - Shows XGBoost has the lowest weighted error in dollars
  - RandomForest performs as a strong baseline
  - SARIMAX validates statistical significance
  
- **Subplot 2**: WAPE Bar Chart for percentage-based accuracy
  - Illustrates model accuracy as percentage of actual sales
  - XGBoost again dominates with lowest WAPE
  - Helps stakeholders understand prediction reliability

![Model Performance Comparison](data/processed/model_metrics_comparisons.png)

### Timeline Forecast Visualization (Step 5)
- **Interactive Plotly chart** showing:
  - `Weekly_Sales` (actual history in blue)
  - `Historical_Pred` (XGBoost fit on historical data, dotted orange)
  - `Forecast` (XGBoost predictions on future/test period, solid orange diamonds)
  - Vertical dividing line marking train/test boundary
  - Hover tooltips with exact values and dates
  - Formatted x-axis showing Month-Year labels
  
- **Key insight from visualization**:
  - Model captures seasonal peaks (holiday spikes)
  - Smoothly transitions from historical fit to future forecast
  - Diamond markers highlight weekly test period predictions

![Timeline Forecast](data/processed/model_forecast_actual_comp_store1_dept1.png)

### EDA Insights (Steps 1-2)
- Multi-collinearity heatmaps showing feature relationships
- Seasonal pattern decomposition by store type
- Distribution plots for key variables
- Lag feature effectiveness on different time scales

---

### Lag Over External Flags

Historical patterns (52-week cycles) are more reliable than raw holiday indicators, as they "bake in" the customer behavior of previous years.

### Size Matters

Store size is the strongest linear correlate with sales volume, acting as a proxy for customer footprint.

### Operational Scalability

The global model allows for a single deployment to manage 95+ departments, significantly reducing maintenance overhead compared to individual per-department models.

---

## 📁 Project Structure

```
walmart-sales-forecasting/
├── notebooks/
│   └── sales_forecasting_final.ipynb    # Main pipeline notebook
├── data/
│   ├── raw/                              # Original Kaggle datasets
│   │   ├── train/
│   │   │   └── train.csv
│   │   ├── test/
│   │   │   └── test.csv
│   │   ├── features/
│   │   │   └── features.csv
│   │   ├── sampleSubmission/
│   │   │   └── sampleSubmission.csv
│   │   └── stores.csv
│   └── processed/                        # Auto-generated on run
│       ├── features_correlation.png
│       ├── model_metrics_comparisons.png
│       ├── model_forecast_actual_comp_store1_dept1.png
│       ├── best_model_feature_importance.png
│       ├── walmart_final_submission.csv
│       └── walmart_sales_xgboost_model.pkl
├── requirements.txt                      # Package dependencies
└── README.md                             # This file
```

---

## 📝 Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | ≥1.3.0 | Data manipulation and analysis |
| numpy | ≥1.20.0 | Numerical computations |
| scikit-learn | ≥1.0.0 | RandomForest and ML utilities |
| xgboost | ≥1.5.0 | Gradient boosting (winning model) |
| statsmodels | ≥0.13.0 | SARIMAX for statistical validation |
| plotly | ≥5.0.0 | Interactive visualizations |
| kaleido | ≥0.2.1 | Plotly static image export (PNG) |
| matplotlib | ≥3.3.0 | Static plots |
| seaborn | ≥0.11.0 | Statistical visualization |
| joblib | ≥1.2.0 | Model serialization |

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 🔍 Key Insights from EDA

### Seasonal Heartbeats

Different store types exhibit distinct seasonal patterns:
- Type A stores show strong holiday peaks
- Type B stores display more stable demand
- Type C stores (small format) have higher volatility

### Multi-collinearity Findings

- **CPI** and **Unemployment** are highly correlated (correlation > 0.85)
- **Lag_52** and **Rolling_Mean_4** capture complementary patterns
- **Temperature** shows weak correlation with sales across most stores

### Holiday Impact

Holiday weeks exhibit 3-5x higher demand variability than regular weeks, justifying the 5x weight in WMAE calculations.

---

## 🎓 Learning Outcomes

By studying this project, you'll gain expertise in:

- ✅ Time-series feature engineering with temporal autoregression
- ✅ Model selection through rigorous benchmarking methodology
- ✅ Combining predictive accuracy (XGBoost) with statistical validation (SARIMAX)
- ✅ Early stopping and hyperparameter optimization for large datasets
- ✅ Business-grade evaluation metrics (WMAE, WAPE)
- ✅ Scaling from single-store analysis to global deployment
- ✅ Interactive visualization and storytelling with Plotly

---

## 📚 Technical Deep Dives

### Why Temporal Autoregression?

Traditional features (temperature, CPI) lack the "memory" of time-series data. By adding lag features, we capture:
- **Short-term momentum** (Lag_1, Lag_2)
- **Seasonal cycles** (Lag_52)
- **Trend smoothing** (Rolling_Mean_4)

This transforms the problem from static regression to sequential pattern recognition.

### Early Stopping Strategy

XGBoost's `early_stopping_rounds=50` prevents overfitting by monitoring validation WMAE:
- If no improvement for 50 consecutive rounds, training stops
- Prevents memorization on 142k+ rows
- Reduces training time while improving generalization

### SARIMAX for Statistical Validation

While computationally expensive, SARIMAX provides:
- **Statistical significance tests** ($p$-values)
- **Confidence intervals** for predictions
- **Diagnostic plots** to validate model assumptions

This validates our XGBoost selection by confirming which features have true statistical significance. Features with $p$-value > 0.05 in SARIMAX indicated lower importance compared to historical lags.

---

## 🚀 Future Enhancements

Potential areas for extension:

- **Ensemble Methods** - Combine XGBoost predictions with SARIMAX confidence intervals
- **Anomaly Detection** - Flag unusual demand patterns (supply chain disruptions, promotions)
- **Hierarchical Forecasting** - Reconcile store-level and department-level predictions
- **External Data Integration** - Include competitor pricing, social media sentiment, weather forecasts
- **Real-time Dashboard** - Deploy predictions to Tableau/Looker for stakeholder monitoring

---

## 🔗 References

- **XGBoost Documentation**: https://xgboost.readthedocs.io
- **Statsmodels SARIMAX**: https://www.statsmodels.org/stable/varmax.html
- **Kaggle Competition**: https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting/
- **Time Series Best Practices**: https://otexts.com/fpp2/

---

## 📧 Project Information

- **Author**: Sanjai Chinnadurai
- **Date**: March 2026
- **Status**: Production-ready forecasting pipeline
- **Notebook**: `notebooks/sales_forecasting_final.ipynb`
- **Tools**: Python, XGBoost, Statsmodels, Plotly, Scikit-Learn

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Connect
**Sanjai C** 
- LinkedIn: [Sanjai C](https://www.linkedin.com/in/sanjai-c-4197b8204/)
- Project Status: ✅ Completed (Production-Ready)

---
*Created in March 2026 as part of a Retail Analytics Portfolio.*