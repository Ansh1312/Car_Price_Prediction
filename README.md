# Car Sales Price Prediction System

An end-to-end **Machine Learning & Streamlit Web Application** built with Python to clean and analyze used car sales data, benchmark multiple regression models, persist the best model with **Joblib**, and predict car resale prices in **Indian Rupees (₹)** through a modern blue-and-white interactive dashboard.

---

## Key Deliverables (Repository Files)

| File / Folder | Description |
| :--- | :--- |
| `app.py` | Main Streamlit multi-page web dashboard |
| `run_training.py` | End-to-end training script (cleaning, EDA plots, training & Joblib export) |
| `car_sales_price_dataset.csv` | Main dataset (`1,500` car listings, `11` features) |
| `Car_Sales_Price_Prediction_Project_Report.pdf` | Complete 5-page ML Project Report with metrics, UI screenshots & EDA plots |
| `requirements.txt` | Python package dependencies |
| `README.md` | Project documentation, architecture, results & setup guide |
| `src/config.py` | Centralized paths, schema, blue-and-white theme palette & INR (`₹`) formatters |
| `src/data_cleaning.py` | Pandas data loading, missing-value imputation, duplicate removal & domain checks |
| `src/eda.py` | Exploratory Data Analysis & Matplotlib/Seaborn visualization generator |
| `src/train_models.py` | Model training, R²/MAE/MSE/RMSE evaluation, selection & Joblib serialization |
| `src/predict.py` | Single-car and batch CSV prediction helpers using the saved Joblib pipeline |
| `src/ui_styles.py` | Custom CSS, KPI cards, hero banners & responsive styling for Streamlit |
| `src/generate_report.py` | Automated ReportLab generator for the PDF project report |
| `models/best_car_price_model.joblib` | Saved best-performing Scikit-learn preprocessing + regression pipeline |
| `outputs/` | Evaluation CSVs (`model_comparison.csv`, `test_predictions.csv`), cleaning report & EDA plots |

---

## Dataset Overview

The dataset (`car_sales_price_dataset.csv`) contains **1,500 records** and **11 columns** spanning **10 brands** (`Maruti`, `Hyundai`, `Honda`, `Toyota`, `Tata`, `Mahindra`, `Ford`, `Kia`, `Renault`, `Volkswagen`) from **2008 to 2025**:

- **Categorical Features**: `brand`, `fuel_type` (`Petrol`, `Diesel`, `CNG`, `Electric`), `transmission` (`Manual`, `Automatic`), `owner` (`First`, `Second`, `Third`, `Fourth+`)
- **Numeric Features**: `year`, `km_driven`, `engine_cc`, `mileage_kmpl`, `seats`, `max_power_bhp`
- **Target Variable**: `selling_price_inr` (Selling Price in Indian Rupees `₹`, ranging from `₹ 88,575` to `₹ 52,75,901`)

### Data Cleaning & Preprocessing
- Strips whitespace and standardizes text values across categorical columns.
- Coerces numeric features and drops invalid/non-positive targets.
- Handles missing values (median imputation for numeric columns, mode imputation for categorical columns) and removes exact duplicate rows.
- Applies a `ColumnTransformer` with `StandardScaler` (numeric) and `OneHotEncoder(handle_unknown="ignore")` (categorical) inside a Scikit-learn `Pipeline` on an **80/20 train-test split** (`1,200` train / `300` test).

---

## Model Training & Performance Comparison

Three regression models were trained and evaluated on the held-out test set (`300` cars):

| Model | Test R² Score | Test MAE (₹) | Test MSE | Test RMSE (₹) | Train R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** *(Best)* | **0.9188** | **₹ 1,50,258** | **61,336,201,005** | **₹ 2,47,661** | **0.9843** |
| Decision Tree Regressor | 0.8420 | ₹ 1,98,369 | 119,415,264,625 | ₹ 3,45,565 | 0.9758 |
| Linear Regression | 0.8059 | ₹ 2,91,737 | 146,712,198,693 | ₹ 3,83,030 | 0.8141 |

**Selected Best Model**: **Random Forest Regressor** achieved the highest Test R² (`0.9188`) and lowest errors (`MAE: ₹ 1,50,258`, `RMSE: ₹ 2,47,661`), and is persisted at `models/best_car_price_model.joblib`.

---

## Streamlit Web Application Features

Designed with a modern **Blue & White Theme**, sidebar navigation, responsive KPI cards, and interactive Plotly + Matplotlib/Seaborn charts:

1. **Home Dashboard**: KPI cards (Cleaned Records, Average Price in `₹`, Best Model, Best Test R²), Brand Valuation chart, Fuel Type share, and pipeline summary.
2. **Dataset Overview**: Cleaning audit metrics, interactive multi-filter explorer, summary statistics, and filtered CSV download.
3. **Data Visualization (EDA)**: Interactive Plotly explorer plus Matplotlib & Seaborn plots (price distribution, brand averages, fuel/transmission boxplots, year/owner trends, correlation heatmap, power & km scatter plots).
4. **Model Performance**: Full metrics comparison table, R²/MAE/RMSE charts, **Actual vs Predicted** price graphs, feature importance ranking, residual distribution, and downloadable evaluation CSVs.
5. **Price Prediction**: Interactive car specification form returning predicted resale price in **Indian Rupees (`₹`)**, expected market range, comparable cars in the dataset, batch CSV predictor, and **Download Prediction Results as CSV**.

---

## Setup & Local Execution

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the full data cleaning, EDA, and model training pipeline**:
   ```bash
   python run_training.py
   ```

3. **Launch the Streamlit web application**:
   ```bash
   streamlit run app.py
   ```
   Open your browser at `http://localhost:8501`.
