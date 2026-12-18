"""Main Streamlit Web Application for the Car Sales Price Prediction System."""

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    ALL_FEATURES,
    BEST_MODEL_PATH,
    CHART_PALETTE,
    CLEANED_DATASET_PATH,
    CLEANING_REPORT_PATH,
    DARK_NAVY,
    DATASET_PATH,
    FEATURE_IMPORTANCE_PATH,
    FEATURE_LABELS,
    MODEL_RESULTS_PATH,
    PRIMARY_BLUE,
    ROYAL_BLUE,
    SKY_BLUE,
    TARGET_COL,
    TEST_PREDICTIONS_PATH,
    format_inr,
    format_inr_compact,
)
from src.data_cleaning import run_cleaning_pipeline
from src.eda import (
    compute_eda_summary,
    plot_avg_price_by_brand,
    plot_correlation_heatmap,
    plot_power_and_km_scatter,
    plot_price_by_fuel_and_transmission,
    plot_price_distribution,
    plot_year_trend_and_owner,
)
from src.predict import load_model_bundle, predict_batch, predict_single_car
from src.train_models import plot_actual_vs_predicted, train_and_evaluate_models
from src.ui_styles import (
    inject_custom_css,
    render_hero,
    render_kpi_card,
    render_section_header,
)

st.set_page_config(
    page_title="Car Sales Price Prediction System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


def _artifacts_ready() -> bool:
    """Check whether cleaned data, trained model, and evaluation outputs exist."""
    required = [
        CLEANED_DATASET_PATH,
        CLEANING_REPORT_PATH,
        BEST_MODEL_PATH,
        MODEL_RESULTS_PATH,
        TEST_PREDICTIONS_PATH,
        FEATURE_IMPORTANCE_PATH,
    ]
    return all(Path(p).exists() for p in required)


@st.cache_resource(show_spinner="Initializing dataset and ML models...")
def load_system_state() -> Dict[str, Any]:
    """Load cleaned dataset, reports, evaluation metrics, and trained Joblib model."""
    if not _artifacts_ready():
        cleaned_df, cleaning_report = run_cleaning_pipeline(DATASET_PATH, save_outputs=True)
        train_and_evaluate_models(cleaned_df)
    else:
        cleaned_df = pd.read_csv(CLEANED_DATASET_PATH)
        with open(CLEANING_REPORT_PATH, "r", encoding="utf-8") as f:
            cleaning_report = json.load(f)

    results_df = pd.read_csv(MODEL_RESULTS_PATH)
    test_pred_df = pd.read_csv(TEST_PREDICTIONS_PATH)
    feature_importance_df = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    model_bundle = load_model_bundle(BEST_MODEL_PATH)

    return {
        "df": cleaned_df,
        "cleaning_report": cleaning_report,
        "results_df": results_df,
        "test_pred_df": test_pred_df,
        "feature_importance_df": feature_importance_df,
        "model_bundle": model_bundle,
    }


def _plotly_layout(fig: go.Figure, title: str, height: int = 410) -> go.Figure:
    """Apply uniform blue-and-white styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=DARK_NAVY)),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=DARK_NAVY, family="sans-serif"),
        height=height,
        margin=dict(l=40, r=25, t=55, b=40),
        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#E2E8F0", borderwidth=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig


def render_home_page(state: Dict[str, Any]) -> None:
    """Render the Home Dashboard page."""
    df = state["df"]
    results_df = state["results_df"]
    bundle = state["model_bundle"]
    eda_summary = compute_eda_summary(df)
    best_row = results_df.iloc[0]

    render_hero(
        "Car Sales Price Prediction System",
        "End-to-end Machine Learning analytics & valuation dashboard in Indian Rupees (₹)",
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(
            "Cleaned Records",
            f"{eda_summary['total_records']:,}",
            f"{eda_summary['unique_brands']} Brands | {eda_summary['year_range'][0]}–{eda_summary['year_range'][1]}",
        )
    with col2:
        render_kpi_card(
            "Average Selling Price",
            format_inr(eda_summary["avg_price"]),
            f"Median: {format_inr(eda_summary['median_price'])}",
        )
    with col3:
        render_kpi_card(
            "Best Performing Model",
            bundle["best_model_name"],
            f"RMSE: {format_inr(best_row['Test RMSE'])}",
        )
    with col4:
        render_kpi_card(
            "Best Test R² Score",
            f"{best_row['Test R2']:.4f}",
            f"MAE: {format_inr(best_row['Test MAE'])}",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.35, 1])
    with left_col:
        render_section_header("Average Selling Price by Brand (₹)")
        brand_df = (
            df.groupby("brand", as_index=False)[TARGET_COL]
            .agg(Avg_Price="mean", Count="count")
            .sort_values("Avg_Price", ascending=True)
        )
        fig_brand = px.bar(
            brand_df,
            x="Avg_Price",
            y="brand",
            orientation="h",
            text=brand_df["Avg_Price"].apply(format_inr_compact),
            color="Avg_Price",
            color_continuous_scale=["#93C5FD", "#1D4ED8"],
            labels={"Avg_Price": "Average Price (₹)", "brand": "Brand"},
        )
        fig_brand.update_traces(textposition="outside")
        fig_brand.update_coloraxes(showscale=False)
        _plotly_layout(fig_brand, "Brand Valuation Overview", height=420)
        st.plotly_chart(fig_brand, width="stretch")

    with right_col:
        render_section_header("Inventory Share by Fuel Type")
        fuel_df = df["fuel_type"].value_counts().reset_index()
        fuel_df.columns = ["Fuel Type", "Cars"]
        fig_fuel = px.pie(
            fuel_df,
            names="Fuel Type",
            values="Cars",
            hole=0.52,
            color_discrete_sequence=CHART_PALETTE,
        )
        fig_fuel.update_traces(textposition="inside", textinfo="percent+label")
        _plotly_layout(fig_fuel, "Fuel Type Distribution", height=420)
        st.plotly_chart(fig_fuel, width="stretch")

    render_section_header("ML Pipeline & System Snapshot")
    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        st.info(
            "**1. Data Cleaning & EDA**\n\n"
            f"- Loaded `{state['cleaning_report']['raw_rows']:,}` raw records\n"
            f"- Missing values handled: `{state['cleaning_report']['total_missing_before']}`\n"
            f"- Duplicates removed: `{state['cleaning_report']['duplicates_removed']}`"
        )
    with p_col2:
        st.info(
            "**2. Model Training & Selection**\n\n"
            "- Trained Linear Regression, Decision Tree, and Random Forest\n"
            f"- Evaluated on `{bundle['test_size']}` test cars (80/20 split)\n"
            f"- Selected **{bundle['best_model_name']}** via Test R² & RMSE"
        )
    with p_col3:
        st.info(
            "**3. Interactive Valuation**\n\n"
            "- Persisted full pipeline with `joblib`\n"
            "- Instant predictions formatted in Indian Rupees (`₹`)\n"
            "- Single-car & batch CSV export supported"
        )


def render_dataset_overview_page(state: Dict[str, Any]) -> None:
    """Render the Dataset Overview & Cleaning Report page."""
    df = state["df"]
    report = state["cleaning_report"]

    render_hero(
        "Dataset Overview & Data Cleaning",
        "Inspect raw vs cleaned records, missing value treatment, duplicate removal, and summary statistics",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Raw Rows", f"{report['raw_rows']:,}", f"{report['raw_columns']} Columns")
    with c2:
        render_kpi_card("Cleaned Rows", f"{report['cleaned_rows']:,}", "Ready for ML training")
    with c3:
        render_kpi_card("Missing Values", f"{report['total_missing_before']}", f"After cleaning: {report['total_missing_after']}")
    with c4:
        render_kpi_card("Duplicates Removed", f"{report['duplicates_removed']}", f"Invalid rows dropped: {report['invalid_domain_rows_removed']}")

    render_section_header("Filter & Explore Cleaned Dataset")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        brands = st.multiselect("Brand", sorted(df["brand"].unique()), default=[])
    with f2:
        fuels = st.multiselect("Fuel Type", sorted(df["fuel_type"].unique()), default=[])
    with f3:
        trans = st.multiselect("Transmission", sorted(df["transmission"].unique()), default=[])
    with f4:
        min_yr, max_yr = int(df["year"].min()), int(df["year"].max())
        yr_range = st.slider("Manufacturing Year", min_yr, max_yr, (min_yr, max_yr))

    filtered = df.copy()
    if brands:
        filtered = filtered[filtered["brand"].isin(brands)]
    if fuels:
        filtered = filtered[filtered["fuel_type"].isin(fuels)]
    if trans:
        filtered = filtered[filtered["transmission"].isin(trans)]
    filtered = filtered[(filtered["year"] >= yr_range[0]) & (filtered["year"] <= yr_range[1])]

    st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** records")
    display_df = filtered.copy()
    display_df["selling_price_formatted"] = display_df[TARGET_COL].apply(format_inr)
    st.dataframe(display_df, width="stretch", height=360)

    st.download_button(
        label="Download Filtered Dataset (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_car_sales_dataset.csv",
        mime="text/csv",
    )

    tab1, tab2 = st.tabs(["Numeric Summary Statistics", "Column Types & Missing Check"])
    with tab1:
        st.dataframe(filtered.describe().round(2), width="stretch")
    with tab2:
        schema_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Label": [FEATURE_LABELS.get(c, c) for c in df.columns],
                "Data Type": [str(df[c].dtype) for c in df.columns],
                "Unique Values": [int(df[c].nunique()) for c in df.columns],
                "Missing (Cleaned)": [int(df[c].isnull().sum()) for c in df.columns],
            }
        )
        st.dataframe(schema_df, width="stretch")


def render_data_visualization_page(state: Dict[str, Any]) -> None:
    """Render Interactive (Plotly) and Statistical (Matplotlib & Seaborn) EDA charts."""
    df = state["df"]

    render_hero(
        "Exploratory Data Analysis (EDA)",
        "Interactive charts and Matplotlib/Seaborn statistical visualizations uncovering car pricing patterns",
    )

    viz_tab1, viz_tab2 = st.tabs(["Interactive Charts (Plotly)", "Matplotlib & Seaborn Visuals"])

    with viz_tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig_hist = px.histogram(
                df,
                x=TARGET_COL,
                nbins=35,
                marginal="box",
                color_discrete_sequence=[PRIMARY_BLUE],
                labels={TARGET_COL: "Selling Price (₹)"},
            )
            _plotly_layout(fig_hist, "Selling Price Distribution (₹)")
            st.plotly_chart(fig_hist, width="stretch")

        with c2:
            yearly_df = (
                df.groupby(["year", "transmission"], as_index=False)[TARGET_COL]
                .mean()
                .rename(columns={TARGET_COL: "Avg_Price"})
            )
            fig_line = px.line(
                yearly_df,
                x="year",
                y="Avg_Price",
                color="transmission",
                markers=True,
                color_discrete_sequence=[PRIMARY_BLUE, SKY_BLUE],
                labels={"year": "Year", "Avg_Price": "Average Price (₹)", "transmission": "Transmission"},
            )
            _plotly_layout(fig_line, "Average Selling Price Trend by Year & Transmission")
            st.plotly_chart(fig_line, width="stretch")

        render_section_header("Custom Relationship Explorer")
        ctrl1, ctrl2 = st.columns(2)
        with ctrl1:
            x_axis = st.selectbox(
                "Select X-Axis Feature",
                options=["max_power_bhp", "km_driven", "engine_cc", "mileage_kmpl", "year", "seats"],
                format_func=lambda k: FEATURE_LABELS.get(k, k),
            )
        with ctrl2:
            color_by = st.selectbox(
                "Color Points By",
                options=["fuel_type", "transmission", "owner", "brand"],
                format_func=lambda k: FEATURE_LABELS.get(k, k),
            )

        fig_scatter = px.scatter(
            df,
            x=x_axis,
            y=TARGET_COL,
            color=color_by,
            hover_data=["brand", "year", "km_driven", "fuel_type", "transmission"],
            color_discrete_sequence=CHART_PALETTE,
            labels={x_axis: FEATURE_LABELS.get(x_axis, x_axis), TARGET_COL: "Selling Price (₹)"},
            opacity=0.75,
        )
        _plotly_layout(fig_scatter, f"{FEATURE_LABELS.get(x_axis, x_axis)} vs Selling Price (₹)", height=450)
        st.plotly_chart(fig_scatter, width="stretch")

    with viz_tab2:
        st.caption("Static publication-ready visualizations built with **Matplotlib** and **Seaborn**.")
        m1, m2 = st.columns(2)
        with m1:
            st.pyplot(plot_price_distribution(df), width="stretch")
            st.pyplot(plot_correlation_heatmap(df), width="stretch")
        with m2:
            st.pyplot(plot_avg_price_by_brand(df), width="stretch")
            st.pyplot(plot_year_trend_and_owner(df), width="stretch")

        st.pyplot(plot_price_by_fuel_and_transmission(df), width="stretch")
        st.pyplot(plot_power_and_km_scatter(df), width="stretch")


def render_model_performance_page(state: Dict[str, Any]) -> None:
    """Render Model Comparison, Actual vs Predicted Graph, Residuals, and Feature Importance."""
    results_df = state["results_df"]
    test_pred_df = state["test_pred_df"]
    fi_df = state["feature_importance_df"]
    bundle = state["model_bundle"]
    best_row = results_df.iloc[0]

    render_hero(
        "Model Performance & Evaluation",
        "Benchmarking Linear Regression, Decision Tree, and Random Forest on R², MAE, MSE, and RMSE",
    )

    st.markdown(
        f"""
        <div class="best-model-banner">
            <strong>Best Performing Model:</strong> {bundle['best_model_name']} &nbsp;|&nbsp;
            <strong>Test R²:</strong> {best_row['Test R2']:.4f} &nbsp;|&nbsp;
            <strong>MAE:</strong> {format_inr(best_row['Test MAE'])} &nbsp;|&nbsp;
            <strong>RMSE:</strong> {format_inr(best_row['Test RMSE'])} &nbsp;|&nbsp;
            <strong>Saved Artifact:</strong> <code>models/best_car_price_model.joblib</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_left, top_right = st.columns([3, 1])
    with top_right:
        if st.button("Retrain All Models", width="stretch"):
            with st.spinner("Retraining Linear Regression, Decision Tree, and Random Forest..."):
                train_and_evaluate_models(state["df"])
                st.cache_resource.clear()
            st.success("Models retrained and best model updated!")
            st.rerun()

    with top_left:
        render_section_header("Regression Metrics Comparison Table")

    formatted_results = results_df.copy()
    formatted_results["Test R2"] = formatted_results["Test R2"].map(lambda v: f"{v:.4f}")
    formatted_results["Train R2"] = formatted_results["Train R2"].map(lambda v: f"{v:.4f}")
    formatted_results["Test MAE"] = formatted_results["Test MAE"].map(format_inr)
    formatted_results["Test RMSE"] = formatted_results["Test RMSE"].map(format_inr)
    formatted_results["Train RMSE"] = formatted_results["Train RMSE"].map(format_inr)
    formatted_results["Test MSE"] = formatted_results["Test MSE"].map(lambda v: f"{v:,.0f}")
    st.dataframe(formatted_results, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_r2 = px.bar(
            results_df,
            x="Model",
            y="Test R2",
            text=results_df["Test R2"].map(lambda x: f"{x:.4f}"),
            color="Model",
            color_discrete_sequence=[PRIMARY_BLUE, ROYAL_BLUE, SKY_BLUE],
        )
        fig_r2.update_traces(textposition="outside")
        fig_r2.update_layout(showlegend=False, yaxis_range=[0, min(1.12, float(results_df["Test R2"].max()) + 0.12)])
        _plotly_layout(fig_r2, "Model Comparison — Test R² Score (Higher is Better)")
        st.plotly_chart(fig_r2, width="stretch")

    with c2:
        err_melted = results_df.melt(
            id_vars="Model",
            value_vars=["Test MAE", "Test RMSE"],
            var_name="Metric",
            value_name="Error_INR",
        )
        fig_err = px.bar(
            err_melted,
            x="Model",
            y="Error_INR",
            color="Metric",
            barmode="group",
            color_discrete_sequence=[PRIMARY_BLUE, "#60A5FA"],
            labels={"Error_INR": "Error (₹)"},
        )
        _plotly_layout(fig_err, "Model Error Comparison — MAE & RMSE in ₹ (Lower is Better)")
        st.plotly_chart(fig_err, width="stretch")

    render_section_header("Actual vs Predicted Car Price Graph")
    model_choice = st.selectbox(
        "Select Model to Inspect Actual vs Predicted Graph",
        options=results_df["Model"].tolist(),
        index=0,
    )
    pred_col = model_choice.replace(" ", "_") + "_Pred"
    selected_r2 = float(results_df.loc[results_df["Model"] == model_choice, "Test R2"].iloc[0])

    g1, g2 = st.columns(2)
    with g1:
        fig_avp = px.scatter(
            test_pred_df,
            x="Actual_Price_INR",
            y=pred_col,
            hover_data=["brand", "year", "fuel_type", "transmission"],
            color_discrete_sequence=[PRIMARY_BLUE],
            opacity=0.72,
            labels={"Actual_Price_INR": "Actual Price (₹)", pred_col: "Predicted Price (₹)"},
        )
        min_v = float(min(test_pred_df["Actual_Price_INR"].min(), test_pred_df[pred_col].min()))
        max_v = float(max(test_pred_df["Actual_Price_INR"].max(), test_pred_df[pred_col].max()))
        fig_avp.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="#DC2626", dash="dash", width=2),
            )
        )
        _plotly_layout(fig_avp, f"Interactive Actual vs Predicted — {model_choice} (R² = {selected_r2:.4f})", height=430)
        st.plotly_chart(fig_avp, width="stretch")

    with g2:
        fig_mpl_avp = plot_actual_vs_predicted(
            test_pred_df["Actual_Price_INR"].values,
            test_pred_df[pred_col].values,
            model_choice,
            selected_r2,
        )
        st.pyplot(fig_mpl_avp, width="stretch")

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        render_section_header(f"Top Feature Importances ({bundle['best_model_name']})")
        top_fi = fi_df.head(12).sort_values("Importance", ascending=True)
        fig_fi = px.bar(
            top_fi,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#BFDBFE", "#1D4ED8"],
        )
        fig_fi.update_coloraxes(showscale=False)
        _plotly_layout(fig_fi, "Most Influential Features", height=400)
        st.plotly_chart(fig_fi, width="stretch")

    with f_col2:
        render_section_header("Prediction Residuals (Best Model)")
        fig_res = px.histogram(
            test_pred_df,
            x="Residual_INR",
            nbins=30,
            color_discrete_sequence=[SKY_BLUE],
            labels={"Residual_INR": "Actual − Predicted (₹)"},
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color="#DC2626")
        _plotly_layout(fig_res, "Test Residual Error Distribution (₹)", height=400)
        st.plotly_chart(fig_res, width="stretch")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Model Comparison Metrics (CSV)",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="model_comparison_metrics.csv",
            mime="text/csv",
        )
    with dl2:
        st.download_button(
            "Download Test Set Actual vs Predicted (CSV)",
            data=test_pred_df.to_csv(index=False).encode("utf-8"),
            file_name="test_actual_vs_predicted.csv",
            mime="text/csv",
        )


def render_prediction_page(state: Dict[str, Any]) -> None:
    """Render the Car Price Prediction form, INR valuation display, and CSV download."""
    df = state["df"]
    bundle = state["model_bundle"]
    meta = bundle["feature_metadata"]
    cat_opts = meta["categorical_options"]
    num_ranges = meta["numeric_ranges"]

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    render_hero(
        "Car Price Prediction",
        f"Enter car specifications below to estimate fair market resale value in Indian Rupees (₹) using {bundle['best_model_name']}",
    )

    tab_single, tab_batch = st.tabs(["Single Car Price Predictor", "Batch Prediction via CSV"])

    with tab_single:
        with st.form("car_price_form"):
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                brand = st.selectbox("Brand", options=cat_opts["brand"])
                year = st.number_input(
                    "Manufacturing Year",
                    min_value=int(num_ranges["year"]["min"]),
                    max_value=int(max(2026, num_ranges["year"]["max"])),
                    value=int(num_ranges["year"]["median"]),
                    step=1,
                )
                km_driven = st.number_input(
                    "Kilometers Driven",
                    min_value=0,
                    max_value=500000,
                    value=int(num_ranges["km_driven"]["median"]),
                    step=1000,
                )
                seats = st.selectbox(
                    "Seating Capacity",
                    options=sorted(df["seats"].unique().tolist()),
                    index=sorted(df["seats"].unique().tolist()).index(5)
                    if 5 in df["seats"].unique().tolist()
                    else 0,
                )

            with col_b:
                fuel_type = st.selectbox("Fuel Type", options=cat_opts["fuel_type"])
                transmission = st.selectbox("Transmission", options=cat_opts["transmission"])
                owner = st.selectbox("Owner History", options=cat_opts["owner"])

            with col_c:
                engine_cc = st.number_input(
                    "Engine Capacity (CC)",
                    min_value=600,
                    max_value=5000,
                    value=int(num_ranges["engine_cc"]["median"]),
                    step=100,
                )
                mileage_kmpl = st.number_input(
                    "Mileage (km/l)",
                    min_value=5.0,
                    max_value=45.0,
                    value=float(round(num_ranges["mileage_kmpl"]["median"], 1)),
                    step=0.5,
                )
                max_power_bhp = st.number_input(
                    "Max Power (BHP)",
                    min_value=30,
                    max_value=500,
                    value=int(num_ranges["max_power_bhp"]["median"]),
                    step=5,
                )

            submitted = st.form_submit_button("Predict Car Price (₹)", type="primary", width="stretch")

        if submitted:
            car_input = {
                "brand": brand,
                "year": int(year),
                "km_driven": int(km_driven),
                "fuel_type": fuel_type,
                "transmission": transmission,
                "owner": owner,
                "engine_cc": int(engine_cc),
                "mileage_kmpl": float(mileage_kmpl),
                "seats": int(seats),
                "max_power_bhp": int(max_power_bhp),
            }
            result = predict_single_car(car_input, bundle)

            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="prediction-label">Estimated Selling Price ({result['model_used']})</div>
                    <div class="prediction-price">{result['formatted_price_inr']}</div>
                    <div class="prediction-meta">
                        Expected Market Range: <strong>{result['formatted_range']}</strong>
                        &nbsp;|&nbsp; Compact Value: <strong>{format_inr_compact(result['predicted_price_inr'])}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            record = {
                **car_input,
                "predicted_price_inr": result["predicted_price_inr"],
                "formatted_price_inr": result["formatted_price_inr"],
                "model_used": result["model_used"],
            }
            st.session_state["prediction_history"].insert(0, record)

            # Show comparable cars in dataset
            similar = df[(df["brand"] == brand) & (df["fuel_type"] == fuel_type)].copy()
            if not similar.empty:
                similar["year_diff"] = (similar["year"] - year).abs()
                similar = similar.sort_values(["year_diff", "km_driven"]).head(5).drop(columns=["year_diff"])
                similar["selling_price_formatted"] = similar[TARGET_COL].apply(format_inr)
                render_section_header(f"Comparable {brand} ({fuel_type}) Cars in Dataset")
                st.dataframe(similar, width="stretch", hide_index=True)

        if st.session_state["prediction_history"]:
            render_section_header("Prediction Results History")
            history_df = pd.DataFrame(st.session_state["prediction_history"])
            st.dataframe(history_df, width="stretch", hide_index=True)

            dl_col, clr_col = st.columns([2, 1])
            with dl_col:
                st.download_button(
                    label="Download Prediction Results as CSV",
                    data=history_df.to_csv(index=False).encode("utf-8"),
                    file_name="car_price_prediction_results.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with clr_col:
                if st.button("Clear History", width="stretch"):
                    st.session_state["prediction_history"] = []
                    st.rerun()

    with tab_batch:
        st.write("Upload a CSV containing car specifications with the required columns to predict prices in bulk.")
        sample_df = df[ALL_FEATURES].head(10)
        st.download_button(
            "Download Sample Input CSV Template",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_cars_input.csv",
            mime="text/csv",
        )
        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
        if uploaded_file is not None:
            try:
                batch_input = pd.read_csv(uploaded_file)
                batch_output = predict_batch(batch_input, bundle)
                st.success(f"Generated predictions for {len(batch_output):,} cars!")
                st.dataframe(batch_output, width="stretch")
                st.download_button(
                    "Download Batch Prediction Results (CSV)",
                    data=batch_output.to_csv(index=False).encode("utf-8"),
                    file_name="batch_car_price_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Could not process uploaded CSV: {exc}")


def main() -> None:
    """Application entrypoint with sidebar navigation."""
    state = load_system_state()

    with st.sidebar:
        st.markdown("## 🚗 Car Price AI")
        st.caption("ML Valuation Dashboard (INR ₹)")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            options=[
                "Home Dashboard",
                "Dataset Overview",
                "Data Visualization",
                "Model Performance",
                "Price Prediction",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        bundle = state["model_bundle"]
        st.markdown(f"**Active Model:** {bundle['best_model_name']}")
        st.markdown(f"**Test R² Score:** `{bundle['test_metrics']['r2']:.4f}`")
        st.markdown(f"**Test MAE:** `{format_inr(bundle['test_metrics']['mae'])}`")
        st.markdown(f"**Dataset:** `{len(state['df']):,} cars`")

    if page == "Home Dashboard":
        render_home_page(state)
    elif page == "Dataset Overview":
        render_dataset_overview_page(state)
    elif page == "Data Visualization":
        render_data_visualization_page(state)
    elif page == "Model Performance":
        render_model_performance_page(state)
    elif page == "Price Prediction":
        render_prediction_page(state)


if __name__ == "__main__":
    main()
