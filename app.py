"""Streamlit dashboard for Solar PV Fault Detection & Classification."""

from __future__ import annotations

from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from pv_fault import (
    BASE_DIR,
    CLASS_META,
    CLASS_NAMES,
    DEFAULT_VALUES,
    FEATURE_BOUNDS,
    FEATURE_LABELS,
    FEATURES,
    load_assets,
    load_evaluation_summary,
    predict_batch,
    predict_fault,
    validate_sensor_inputs,
)

st.set_page_config(
    page_title="Solar PV Fault Detection",
    page_icon="☀️",
    layout="wide",
)

# Subtle layout polish compatible with both light and dark Streamlit themes
st.markdown(
    """
<style>
.block-container {
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
}
.result-card {
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}
.result-title {
    font-size: 2.1rem;
    font-weight: 700;
    line-height: 1.2;
}
.result-subtitle {
    font-size: 1.05rem;
    margin-top: 0.35rem;
    opacity: 0.9;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("☀️ Solar PV Fault Detection")
st.caption("Supervised ANN classifier: 6 sensor inputs → 32 → 16 → 5 operating conditions")


@st.cache_resource
def get_assets():
    return load_assets(BASE_DIR)


@st.cache_data
def get_eval_summary():
    return load_evaluation_summary(BASE_DIR / "results.txt")


try:
    model, scaler = get_assets()
except Exception as err:
    st.error(f"Failed to load model artifacts: {err}")
    st.stop()

# Load optional example rows for quick demo testing
samples_path = BASE_DIR / "samples.csv"
samples_df = None
if samples_path.exists():
    try:
        candidate = pd.read_csv(samples_path)
        if set(FEATURES + ["f_nv"]).issubset(candidate.columns):
            samples_df = candidate
        else:
            st.warning("samples.csv is missing required columns; manual input mode active.")
    except Exception as err:
        st.warning(f"Could not read samples.csv ({err}); manual input mode active.")

# Initialize session state
for feat in FEATURES:
    st.session_state.setdefault(feat, float(DEFAULT_VALUES[feat]))
st.session_state.setdefault("loaded_class", None)
st.session_state.setdefault("loaded_values", None)
st.session_state.setdefault("result", None)
st.session_state.setdefault("history", [])
st.session_state.setdefault("batch_result", None)
st.session_state.setdefault("batch_warnings", [])


def _matches_loaded_example(current: dict[str, float]) -> bool:
    loaded = st.session_state.get("loaded_values")
    if not loaded:
        return False
    return all(abs(current[f] - loaded[f]) < 1e-4 for f in FEATURES)


def _record_history(
    inputs: dict[str, float],
    pred_class: str,
    confidence: float,
    source: str,
) -> None:
    entry = {
        "Timestamp": datetime.now().strftime("%H:%M:%S"),
        "Source": source,
        **{f: round(inputs[f], 4) for f in FEATURES},
        "Predicted Class": pred_class,
        "Confidence (%)": round(confidence, 2),
    }
    st.session_state["history"].insert(0, entry)


tab_predict, tab_batch, tab_perf, tab_how = st.tabs(
    ["🔍 Predict", "📂 Batch CSV", "📊 Model Performance", "ℹ️ How It Works"]
)

# ── TAB 1: INDIVIDUAL PREDICT + HISTORY ───────────────────────────────────────
with tab_predict:
    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        if samples_df is not None:
            st.subheader("Load Example")
            ex_col1, ex_col2 = st.columns([2, 1])
            sel_class = ex_col1.selectbox("Class", CLASS_NAMES, key="sel_class")
            class_idx = CLASS_NAMES.index(sel_class)
            rows = samples_df[samples_df["f_nv"] == class_idx]
            row_labels = [f"Row {i + 1}" for i in range(len(rows))]
            sel_row = ex_col2.selectbox("Row", row_labels, key="sel_row")
            row_idx = row_labels.index(sel_row) if row_labels else 0

            if st.button("📂 Load example", width="stretch"):
                if rows.empty:
                    st.warning(f"No sample rows found for {sel_class}.")
                else:
                    row = rows.iloc[row_idx]
                    loaded_vals = {f: float(row[f]) for f in FEATURES}
                    for f, val in loaded_vals.items():
                        st.session_state[f] = val
                    st.session_state["loaded_class"] = sel_class
                    st.session_state["loaded_values"] = loaded_vals
                    st.session_state["result"] = None
                    st.rerun()

            st.divider()

        st.subheader("Sensor Readings")
        input_vals: dict[str, float] = {}
        for i in range(0, len(FEATURES), 2):
            c_left, c_right = st.columns(2)
            for col, feat in zip((c_left, c_right), FEATURES[i : i + 2]):
                min_v, max_v, _, _ = FEATURE_BOUNDS[feat]
                input_vals[feat] = col.number_input(
                    FEATURE_LABELS[feat],
                    key=feat,
                    min_value=min_v,
                    max_value=max_v,
                    format="%.4f",
                )

        st.write("")
        if st.button("⚡ Predict Fault", type="primary", width="stretch"):
            try:
                range_warnings = validate_sensor_inputs(input_vals)
                pred_res = predict_fault(model, scaler, input_vals)
                is_exact_example = _matches_loaded_example(input_vals)
                true_cls = st.session_state["loaded_class"] if is_exact_example else None
                if not is_exact_example:
                    st.session_state["loaded_class"] = None
                    st.session_state["loaded_values"] = None

                st.session_state["result"] = {
                    "probs": pred_res.probabilities,
                    "pred_class": pred_res.predicted_class,
                    "confidence": pred_res.confidence_pct,
                    "warnings": range_warnings,
                    "true_class": true_cls,
                }
                source = f"Example ({true_cls})" if true_cls else "Manual"
                _record_history(input_vals, pred_res.predicted_class, pred_res.confidence_pct, source)
                st.rerun()
            except ValueError as err:
                st.error(f"Invalid sensor input: {err}")

    with col_out:
        res = st.session_state["result"]
        if res is None:
            st.info(
                "👈  **Fill in sensor readings** (or load an example) "
                "and press **Predict Fault** to classify the panel condition."
            )
        else:
            pred = res["pred_class"]
            conf = res["confidence"]
            probs = res["probs"]
            color, icon, meaning, action = CLASS_META[pred]

            st.markdown(
                f"""
<div class="result-card" style="background:{color}22; border-left: 6px solid {color};">
  <div class="result-title" style="color:{color};">{icon} {pred}</div>
  <div class="result-subtitle">Softmax Score: <strong>{conf:.2f}%</strong></div>
</div>
""",
                unsafe_allow_html=True,
            )

            for warn in res.get("warnings", []):
                st.warning(warn)

            st.markdown(f"**What it means:** {meaning}")
            st.markdown(f"**Suggested action:** {action}")
            st.write("")

            st.subheader("Class Probabilities")
            prob_df = pd.DataFrame(
                {
                    "Class": CLASS_NAMES,
                    "Probability (%)": [float(p) * 100.0 for p in probs],
                }
            )
            prob_chart = (
                alt.Chart(prob_df)
                .mark_bar(cornerRadiusEnd=4, color="#3b82f6")
                .encode(
                    x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Class:N", sort=CLASS_NAMES, title=None),
                    tooltip=["Class", alt.Tooltip("Probability (%):Q", format=".2f")],
                )
                .properties(height=210)
            )
            st.altair_chart(prob_chart, width="stretch")

            true_cls = res.get("true_class")
            if true_cls:
                if pred == true_cls:
                    st.success(f"✅ Prediction **matches** the true class: **{true_cls}**")
                else:
                    st.error(
                        f"❌ Prediction **does not match** the true class: "
                        f"**{true_cls}** (got **{pred}**)"
                    )

    st.divider()
    hist_col1, hist_col2, hist_col3 = st.columns([3, 1, 1])
    hist_col1.subheader("Prediction History (Current Session)")
    history = st.session_state["history"]
    if history:
        hist_df = pd.DataFrame(history)
        hist_col2.download_button(
            "⬇️ Export History",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="pv_prediction_history.csv",
            mime="text/csv",
            width="stretch",
        )
        if hist_col3.button("🗑️ Clear History", width="stretch"):
            st.session_state["history"] = []
            st.rerun()
        st.dataframe(hist_df, hide_index=True, width="stretch")
    else:
        st.caption("No predictions recorded yet in this session. Predictions appear here automatically.")

# ── TAB 2: BATCH CSV PREDICTION ───────────────────────────────────────────────
with tab_batch:
    st.subheader("Batch Fault Classification")
    st.write(
        "Upload a CSV file containing the 6 sensor columns "
        "(`irr`, `pvt`, `idc1`, `idc2`, `vdc1`, `vdc2`). "
        "An optional `f_nv` column (0–4) will also compute batch match accuracy."
    )

    tpl_col1, tpl_col2 = st.columns([1, 1])
    template_df = (
        samples_df[FEATURES]
        if samples_df is not None
        else pd.DataFrame([DEFAULT_VALUES], columns=FEATURES)
    )
    tpl_col1.download_button(
        "⬇️ Download Sample CSV Template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="pv_batch_template.csv",
        mime="text/csv",
        width="stretch",
    )
    if samples_df is not None and tpl_col2.button("🧪 Run Demo Batch (samples.csv)", width="stretch"):
        try:
            batch_out, batch_warn = predict_batch(model, scaler, samples_df)
            st.session_state["batch_result"] = batch_out
            st.session_state["batch_warnings"] = batch_warn
        except ValueError as err:
            st.error(f"Batch validation failed: {err}")

    uploaded_file = st.file_uploader("Upload sensor readings CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            batch_out, batch_warn = predict_batch(model, scaler, raw_df)
            st.session_state["batch_result"] = batch_out
            st.session_state["batch_warnings"] = batch_warn
        except Exception as err:
            st.session_state["batch_result"] = None
            st.session_state["batch_warnings"] = []
            st.error(f"Could not process uploaded CSV: {err}")

    batch_res = st.session_state.get("batch_result")
    if batch_res is not None:
        for warn in st.session_state.get("batch_warnings", []):
            st.warning(warn)

        total_rows = len(batch_res)
        fault_rows = int((batch_res["predicted_class"] != "Normal").sum())
        avg_conf = float(batch_res["confidence_pct"].mean())

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Rows Classified", f"{total_rows:,}")
        kpi2.metric("Faults Detected", f"{fault_rows:,}")
        kpi3.metric("Avg Softmax Score", f"{avg_conf:.2f}%")
        if "match" in batch_res.columns:
            match_pct = float(batch_res["match"].mean()) * 100.0
            kpi4.metric("Ground-Truth Match", f"{match_pct:.1f}%")
        else:
            kpi4.metric("Normal Rows", f"{total_rows - fault_rows:,}")

        dist_counts = (
            batch_res["predicted_class"]
            .value_counts()
            .reindex(CLASS_NAMES, fill_value=0)
            .reset_index()
        )
        dist_counts.columns = ["Class", "Count"]
        dist_chart = (
            alt.Chart(dist_counts)
            .mark_bar(cornerRadiusEnd=4, color="#10b981")
            .encode(
                x=alt.X("Class:N", sort=CLASS_NAMES, title=None),
                y=alt.Y("Count:Q"),
                tooltip=["Class", "Count"],
            )
            .properties(height=230, title="Predicted Condition Distribution")
        )
        st.altair_chart(dist_chart, width="stretch")

        st.dataframe(batch_res, hide_index=True, width="stretch")
        st.download_button(
            "⬇️ Download Batch Predictions CSV",
            data=batch_res.to_csv(index=False).encode("utf-8"),
            file_name="pv_batch_predictions.csv",
            mime="text/csv",
            type="primary",
        )

# ── TAB 3: MODEL PERFORMANCE ──────────────────────────────────────────────────
with tab_perf:
    try:
        summary = get_eval_summary()
    except Exception as err:
        st.error(f"Could not load evaluation metrics from results.txt: {err}")
    else:
        st.subheader("Verified Test-Set Evaluation (Balanced 5,000-Sample Holdout)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Test Accuracy",
            f"{summary['test_accuracy'] * 100:.2f}%",
            f"{summary['correct_samples']:,} / {summary['total_samples']:,} correct",
        )
        k2.metric("Test Loss", f"{summary['test_loss']:.4f}")
        if summary["final_val_acc"] is not None:
            k3.metric("Validation Accuracy", f"{summary['final_val_acc'] * 100:.2f}%")
        if summary["final_train_acc"] is not None:
            k4.metric("Training Accuracy", f"{summary['final_train_acc'] * 100:.2f}%")

        st.caption(
            "All metrics above are parsed directly from results.txt. "
            "Note: Evaluated on a balanced test set (1,000 rows/class); in natural field prevalence "
            "(~84.7% Normal), precision for rare faults will differ."
        )
        st.divider()

        viz_left, viz_right = st.columns(2, gap="large")

        with viz_left:
            st.subheader("Confusion Matrix (Actual vs. Predicted)")
            cm = summary["confusion_matrix"]
            cm_records = [
                {
                    "Actual": CLASS_NAMES[r],
                    "Predicted": CLASS_NAMES[c],
                    "Count": int(cm[r, c]),
                }
                for r in range(len(CLASS_NAMES))
                for c in range(len(CLASS_NAMES))
            ]
            cm_long = pd.DataFrame(cm_records)
            base_cm = alt.Chart(cm_long).encode(
                x=alt.X("Predicted:N", sort=CLASS_NAMES),
                y=alt.Y("Actual:N", sort=CLASS_NAMES),
            )
            heatmap = base_cm.mark_rect().encode(
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                tooltip=["Actual", "Predicted", "Count"],
            )
            text_layer = base_cm.mark_text(fontWeight="bold").encode(
                text="Count:Q",
                color=alt.condition(
                    alt.datum.Count > int(cm.max() * 0.5),
                    alt.value("white"),
                    alt.value("black"),
                ),
            )
            st.altair_chart((heatmap + text_layer).properties(height=340), width="stretch")
            st.caption(
                f"**Error concentration:** {summary['normal_shadow_errors']} of "
                f"{summary['total_errors']} misclassifications are Normal ↔ Shadowing."
            )

        with viz_right:
            st.subheader("Per-Class Precision, Recall & F1 (%)")
            metric_records = []
            for cls in CLASS_NAMES:
                prec, rec, f1, _ = summary["per_class"][cls]
                metric_records.extend(
                    [
                        {"Class": cls, "Metric": "Precision", "Score (%)": prec},
                        {"Class": cls, "Metric": "Recall", "Score (%)": rec},
                        {"Class": cls, "Metric": "F1-Score", "Score (%)": f1},
                    ]
                )
            metric_df = pd.DataFrame(metric_records)
            prf_chart = (
                alt.Chart(metric_df)
                .mark_bar()
                .encode(
                    x=alt.X("Class:N", sort=CLASS_NAMES, title=None),
                    y=alt.Y("Score (%):Q", scale=alt.Scale(domain=[90, 100])),
                    xOffset="Metric:N",
                    color=alt.Color("Metric:N"),
                    tooltip=["Class", "Metric", "Score (%)"],
                )
                .properties(height=340)
            )
            st.altair_chart(prf_chart, width="stretch")

            perf_table = pd.DataFrame(
                [(cls, *summary["per_class"][cls]) for cls in CLASS_NAMES],
                columns=["Class", "Precision (%)", "Recall (%)", "F1 (%)", "Support"],
            )
            st.dataframe(perf_table, hide_index=True, width="stretch")

        st.divider()
        bench_left, bench_right = st.columns(2, gap="large")

        with bench_left:
            if summary["comparison"]:
                st.subheader("Benchmark vs. Classical ML")
                comp_df = pd.DataFrame(summary["comparison"])
                comp_chart = (
                    alt.Chart(comp_df)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("Accuracy (%):Q", scale=alt.Scale(domain=[90, 100])),
                        y=alt.Y("Model:N", sort="-x", title=None),
                        color=alt.condition(
                            alt.datum.Model == "ANN (this work)",
                            alt.value("#f59e0b"),
                            alt.value("#3b82f6"),
                        ),
                        tooltip=["Model", "Accuracy (%)", "Macro F1", "Train Time (s)"],
                    )
                    .properties(height=250)
                )
                st.altair_chart(comp_chart, width="stretch")
                st.dataframe(comp_df, hide_index=True, width="stretch")

        with bench_right:
            if summary["feature_importance"]:
                st.subheader("Random Forest Feature Importance")
                fi_df = pd.DataFrame(
                    [
                        {"Feature": k, "Importance": v}
                        for k, v in summary["feature_importance"].items()
                    ]
                )
                fi_chart = (
                    alt.Chart(fi_df)
                    .mark_bar(cornerRadiusEnd=4, color="#6366f1")
                    .encode(
                        x=alt.X("Importance:Q"),
                        y=alt.Y("Feature:N", sort="-x", title=None),
                        tooltip=["Feature", "Importance"],
                    )
                    .properties(height=210)
                )
                st.altair_chart(fi_chart, width="stretch")

            if summary["net_sizes"]:
                st.subheader("ANN Hidden-Layer Size Ablation")
                st.dataframe(
                    pd.DataFrame(summary["net_sizes"]),
                    hide_index=True,
                    width="stretch",
                )

# ── TAB 4: HOW IT WORKS ───────────────────────────────────────────────────────
with tab_how:
    st.subheader("Pipeline Overview")
    st.markdown(
        """
| Step | Detail |
|------|--------|
| **Raw data** | 1,373,798 rows from two MATLAB sensor files (`dataset_elec.mat` + `dataset_amb.mat`) |
| **Balancing** | Sampled without replacement to **5,000 rows per class** (25,000 total, 0 duplicates) |
| **Split** | Stratified 80 / 20 train-test split → 20,000 train / 5,000 test (0 overlapping rows) |
| **Scaling** | `StandardScaler` fit on **training set only**, applied to train, test, and inference |
| **Model** | ANN with **837 trainable parameters** |
| **Output** | 5-class softmax probabilities (`Normal`, `Short-Circuit`, `Degradation`, `Open-Circuit`, `Shadowing`) |
"""
    )

    st.subheader("Network Architecture")
    st.markdown(
        """
```
Input  (6 features)
  │
Dense(32, activation='relu')      → 224 params
  │
Dense(16, activation='relu')      → 528 params
  │
Dense(5,  activation='softmax')   →  85 params
```

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | Adam |
| Loss | Sparse Categorical Cross-Entropy |
| Batch size | 64 |
| Epochs | 20 (`validation_split=0.2`) |
| Total parameters | 837 |
"""
    )

    st.subheader("Fault Classes")
    for cls, (_, icon, meaning, action) in CLASS_META.items():
        st.markdown(f"**{icon} {cls}** — {meaning} *Action: {action}*")
