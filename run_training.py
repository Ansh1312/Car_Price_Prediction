"""End-to-end training entrypoint: data cleaning, EDA plot generation, model training, and Joblib export."""

import json

from src.config import BEST_MODEL_PATH, CLEANED_DATASET_PATH, PLOTS_DIR, format_inr
from src.data_cleaning import run_cleaning_pipeline
from src.eda import generate_all_eda_plots
from src.train_models import train_and_evaluate_models


def main() -> None:
    """Run data cleaning, EDA visualization generation, and ML model training."""
    print("=" * 65)
    print("Car Sales Price Prediction System — Full Training Pipeline")
    print("=" * 65)

    # 1. Data Loading & Cleaning
    cleaned_df, cleaning_report = run_cleaning_pipeline(save_outputs=True)
    print("\n[1/3] Data Cleaning Completed")
    print(f" - Raw shape       : {cleaning_report['raw_rows']} rows x {cleaning_report['raw_columns']} cols")
    print(f" - Cleaned shape   : {cleaning_report['cleaned_rows']} rows x {cleaning_report['cleaned_columns']} cols")
    print(f" - Missing handled : {cleaning_report['total_missing_before']} -> {cleaning_report['total_missing_after']}")
    print(f" - Duplicates drop : {cleaning_report['duplicates_removed']}")
    print(f" - Saved cleaned   : {CLEANED_DATASET_PATH}")

    # 2. Exploratory Data Analysis Plots
    plot_paths = generate_all_eda_plots(cleaned_df, save=True, output_dir=PLOTS_DIR)
    print(f"\n[2/3] Generated {len(plot_paths)} EDA Visualizations in {PLOTS_DIR}")
    for name in plot_paths:
        print(f" - {name}")

    # 3. Model Training, Evaluation & Best Model Selection
    summary = train_and_evaluate_models(cleaned_df)
    results_df = summary["results_df"]
    best_model = summary["best_model_name"]
    best_metrics = summary["model_bundle"]["test_metrics"]

    print("\n[3/3] Model Training & Comparison Completed")
    print(results_df.to_string(index=False))
    print("\n" + "-" * 65)
    print(f"Selected Best Model : {best_model}")
    print(
        f"Test Metrics        : R2 = {best_metrics['r2']:.4f} | "
        f"MAE = {format_inr(best_metrics['mae'])} | "
        f"RMSE = {format_inr(best_metrics['rmse'])}"
    )
    print(f"Saved Joblib Bundle : {BEST_MODEL_PATH}")
    print("-" * 65)


if __name__ == "__main__":
    main()
