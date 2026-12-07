"""Streamlit dashboard for Solar PV Fault Detection & Classification."""

from __future__ import annotations

from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pv_evaluation import DERIVED_FEATURES, add_engineered_features
from pv_fault import (
    BASE_DIR,
    CLASS_META,
    CLASS_NAMES,
    DEFAULT_VALUES,
    FEATURE_BOUNDS,
    FEATURE_LABELS,
    FEATURES,
    load_json_evaluation,
    load_v3_assets,
    predict_batch,
    predict_fault,
    validate_sensor_inputs,
)

st.set_page_config(
    page_title="Solar PV Fault Detection",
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

st.title("Solar PV Fault Detection")
st.caption(
    "V3 Engineered ANN classifier: 6 raw sensors + 5 inter-string features (11 inputs) → 32 → 16 → 5 operating conditions"
)


@st.cache_resource
def get_assets():
    return load_v3_assets(BASE_DIR)


@st.cache_data
def get_v3_evaluation():
    return load_json_evaluation(BASE_DIR / "evaluation_v3_engineered.json")


@st.cache_data
def get_optional_evaluation(filename: str):
    path = BASE_DIR / filename
    if not path.exists():
        return None
    return load_json_evaluation(path)


try:
    model, scaler = get_assets()
except (OSError, ValueError, RuntimeError, TypeError) as err:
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
    except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as err:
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
st.session_state.setdefault("batch_source", None)
st.session_state.setdefault("last_uploaded_file_sig", None)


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
    ["Predict", "Batch CSV", "Model Performance", "How It Works"]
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

            if st.button("Load example", width="stretch"):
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
        if st.button("Predict Fault", type="primary", width="stretch"):
            try:
                range_warnings = validate_sensor_inputs(input_vals)
                pred_res = predict_fault(model, scaler, input_vals)
                eng_row = add_engineered_features(pd.DataFrame([input_vals], columns=FEATURES)).iloc[0]
                derived_vals = {feat: float(eng_row[feat]) for feat in DERIVED_FEATURES}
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
                    "derived": derived_vals,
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
                "**Fill in sensor readings** (or load an example) "
                "and press **Predict Fault** to classify the panel condition."
            )
        else:
            pred = res["pred_class"]
            conf = res["confidence"]
            probs = res["probs"]
            color, icon, meaning, action = CLASS_META[pred]
            title_text = f"{icon} {pred}".strip()

            st.markdown(
                f"""
<div class="result-card" style="background:{color}22; border-left: 6px solid {color};">
  <div class="result-title" style="color:{color};">{title_text}</div>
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

            derived = res.get("derived")
            if derived:
                with st.expander("Computed Inter-String Features (11-feature V3 input)", expanded=False):
                    derived_df = pd.DataFrame(
                        [
                            {"Feature": "v_diff (vdc1 - vdc2)", "Value": round(derived["v_diff"], 4)},
                            {"Feature": "i_diff (idc1 - idc2)", "Value": round(derived["i_diff"], 4)},
                            {"Feature": "p1 (idc1 * vdc1)", "Value": round(derived["p1"], 2)},
                            {"Feature": "p2 (idc2 * vdc2)", "Value": round(derived["p2"], 2)},
                            {"Feature": "p_diff (p1 - p2)", "Value": round(derived["p_diff"], 2)},
                        ]
                    )
                    st.dataframe(derived_df, hide_index=True, width="stretch")

            true_cls = res.get("true_class")
            if true_cls:
                if pred == true_cls:
                    st.success(f"Prediction **matches** the true class: **{true_cls}**")
                else:
                    st.error(
                        f"Prediction **does not match** the true class: "
                        f"**{true_cls}** (got **{pred}**)"
                    )

    st.divider()
    hist_col1, hist_col2, hist_col3 = st.columns([3, 1, 1])
    hist_col1.subheader("Prediction History (Current Session)")
    history = st.session_state["history"]
    if history:
        hist_df = pd.DataFrame(history)
        hist_col2.download_button(
            "Export History",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="pv_prediction_history.csv",
            mime="text/csv",
            width="stretch",
        )
        if hist_col3.button("Clear History", width="stretch"):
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
        "Download Sample CSV Template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="pv_batch_template.csv",
        mime="text/csv",
        width="stretch",
    )
    if samples_df is not None and tpl_col2.button("Run Demo Batch (samples.csv)", width="stretch"):
        try:
            batch_out, batch_warn = predict_batch(model, scaler, samples_df)
            st.session_state["batch_result"] = batch_out
            st.session_state["batch_warnings"] = batch_warn
            st.session_state["batch_source"] = "Demo Batch (samples.csv)"
        except ValueError as err:
            st.error(f"Batch validation failed: {err}")

    uploaded_file = st.file_uploader("Upload sensor readings CSV", type=["csv"])
    if uploaded_file is None:
        st.session_state["last_uploaded_file_sig"] = None
    else:
        file_sig = (
            uploaded_file.name,
            uploaded_file.size,
            getattr(uploaded_file, "file_id", None),
        )
        if file_sig != st.session_state.get("last_uploaded_file_sig"):
            st.session_state["last_uploaded_file_sig"] = file_sig
            try:
                raw_df = pd.read_csv(uploaded_file)
                batch_out, batch_warn = predict_batch(model, scaler, raw_df)
                st.session_state["batch_result"] = batch_out
                st.session_state["batch_warnings"] = batch_warn
                st.session_state["batch_source"] = f"Uploaded CSV ({uploaded_file.name})"
            except (
                OSError,
                ValueError,
                KeyError,
                UnicodeDecodeError,
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
            ) as err:
                st.session_state["batch_result"] = None
                st.session_state["batch_warnings"] = []
                st.session_state["batch_source"] = None
                st.error(f"Could not process uploaded CSV: {err}")

    batch_res = st.session_state.get("batch_result")
    if batch_res is not None:
        if st.session_state.get("batch_source"):
            st.caption(f"Showing results for: **{st.session_state['batch_source']}**")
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
            "Download Batch Predictions CSV",
            data=batch_res.to_csv(index=False).encode("utf-8"),
            file_name="pv_batch_predictions.csv",
            mime="text/csv",
            type="primary",
        )

# ── TAB 3: MODEL PERFORMANCE ──────────────────────────────────────────────────
with tab_perf:
    try:
        v3_eval = get_v3_evaluation()
    except (OSError, ValueError, KeyError, TypeError) as err:
        st.error(f"Could not load Phase 3 evaluation metrics from evaluation_v3_engineered.json: {err}")
    else:
        val_m = v3_eval["selected_model_validation_metrics"]
        val_days = v3_eval["split"]["val_days"]
        selected_name = v3_eval["artifacts_saved"]["selected_name"]

        st.subheader("V3 Engineered ANN — Validation Split Evaluation")
        st.info(
            f"**Validation Split Only (Days {val_days}, {val_m['samples']:,} natural-distribution rows):** "
            "Held-out test set has **not** been evaluated for V3 (`test_set_evaluated: false`); "
            "these validation metrics do not establish test-set generalization."
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Validation Accuracy",
            f"{val_m['accuracy'] * 100:.2f}%",
            f"{val_m['correct']:,} / {val_m['samples']:,} correct",
        )
        k2.metric("Validation Macro F1", f"{val_m['macro_f1']:.4f}")
        k3.metric("Validation Macro PR-AUC", f"{val_m['macro_pr_auc']:.4f}")
        k4.metric(
            "Normal → Shadowing FA",
            f"{val_m['normal_shadow_errors']['normal_to_shadowing']:,}",
            f"Loss: {val_m['sparse_categorical_crossentropy_loss']:.4f}",
        )

        st.caption(
            f"Active model: `{selected_name}` ({v3_eval['artifacts_saved']['trainable_params']} trainable params, "
            "11 inputs). Metrics parsed directly from `evaluation_v3_engineered.json`."
        )
        st.divider()

        viz_left, viz_right = st.columns(2, gap="large")

        with viz_left:
            st.subheader("Validation Confusion Matrix (Actual vs. Predicted)")
            cm = np.array(val_m["confusion_matrix"]["counts"], dtype=int)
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
            shad_deg = int(cm[CLASS_NAMES.index("Shadowing"), CLASS_NAMES.index("Degradation")])
            st.caption(
                f"**Key errors (Validation):** {val_m['normal_shadow_errors']['normal_to_shadowing']:,} "
                f"Normal → Shadowing false alarms · {shad_deg:,} Shadowing → Degradation errors."
            )

        with viz_right:
            st.subheader("Validation Per-Class Precision, Recall, F1 & PR-AUC")
            metric_records = []
            table_rows = []
            for cls in CLASS_NAMES:
                cls_stats = val_m["per_class"][cls]
                prec = round(cls_stats["precision"] * 100.0, 2)
                rec = round(cls_stats["recall"] * 100.0, 2)
                f1 = round(cls_stats["f1"] * 100.0, 2)
                pr_auc = round(cls_stats["pr_auc"] * 100.0, 2)
                metric_records.extend(
                    [
                        {"Class": cls, "Metric": "Precision", "Score (%)": prec},
                        {"Class": cls, "Metric": "Recall", "Score (%)": rec},
                        {"Class": cls, "Metric": "F1-Score", "Score (%)": f1},
                        {"Class": cls, "Metric": "PR-AUC", "Score (%)": pr_auc},
                    ]
                )
                table_rows.append((cls, prec, rec, f1, pr_auc, int(cls_stats["support"])))

            metric_df = pd.DataFrame(metric_records)
            prf_chart = (
                alt.Chart(metric_df)
                .mark_bar()
                .encode(
                    x=alt.X("Class:N", sort=CLASS_NAMES, title=None),
                    y=alt.Y("Score (%):Q", scale=alt.Scale(domain=[0, 100])),
                    xOffset="Metric:N",
                    color=alt.Color("Metric:N"),
                    tooltip=["Class", "Metric", "Score (%)"],
                )
                .properties(height=340)
            )
            st.altair_chart(prf_chart, width="stretch")

            perf_table = pd.DataFrame(
                table_rows,
                columns=["Class", "Precision (%)", "Recall (%)", "F1 (%)", "PR-AUC (%)", "Support"],
            )
            st.dataframe(perf_table, hide_index=True, width="stretch")

        st.divider()
        ab_left, ab_right = st.columns(2, gap="large")

        with ab_left:
            st.subheader("Phase 3 Feature Ablation (Validation Only)")
            ab_rows = []
            for arm in v3_eval.get("ablation_study_validation", []):
                ab_rows.append(
                    {
                        "Experiment": arm["name"],
                        "Features": arm["feature_count"],
                        "Arch": "×".join(str(x) for x in arm["hidden_layers"]),
                        "Val Acc (%)": round(arm["val_accuracy"] * 100.0, 2),
                        "Val Macro F1": round(arm["val_macro_f1"], 4),
                        "Normal→Shadow FA": arm["val_normal_to_shadowing_errors"],
                        "Shadow→Deg": arm["val_shadowing_to_degradation_errors"],
                    }
                )
            ab_df = pd.DataFrame(ab_rows)
            if not ab_df.empty:
                ab_chart = (
                    alt.Chart(ab_df)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("Val Macro F1:Q", scale=alt.Scale(domain=[0.95, 1.0])),
                        y=alt.Y("Experiment:N", sort="-x", title=None),
                        color=alt.condition(
                            alt.datum.Experiment == selected_name,
                            alt.value("#10b981"),
                            alt.value("#3b82f6"),
                        ),
                        tooltip=[
                            "Experiment",
                            "Features",
                            "Val Acc (%)",
                            "Val Macro F1",
                            "Normal→Shadow FA",
                            "Shadow→Deg",
                        ],
                    )
                    .properties(height=210)
                )
                st.altair_chart(ab_chart, width="stretch")
                st.dataframe(ab_df, hide_index=True, width="stretch")

        with ab_right:
            st.subheader("Preserved V1 vs. V2 Day-Block Test Benchmarks")
            hist_rows = []
            v1_eval = get_optional_evaluation("evaluation.json")
            v2_eval = get_optional_evaluation("evaluation_v2.json")
            if v1_eval and "test_metrics" in v1_eval:
                m1 = v1_eval["test_metrics"]
                hist_rows.append(
                    {
                        "Model": "V1 Legacy ANN (6 feat, balanced split)",
                        "Split": "Day-Block Test",
                        "Accuracy (%)": round(m1["accuracy"] * 100.0, 2),
                        "Macro F1": round(m1["macro_f1"], 4),
                        "Macro PR-AUC": round(m1["macro_pr_auc"], 4),
                        "Normal→Shadow FA": m1["normal_shadow_errors"]["normal_to_shadowing"],
                    }
                )
            if v2_eval and "test_metrics" in v2_eval:
                m2 = v2_eval["test_metrics"]
                hist_rows.append(
                    {
                        "Model": "V2 Fresh ANN (6 feat, day-block train)",
                        "Split": "Day-Block Test",
                        "Accuracy (%)": round(m2["accuracy"] * 100.0, 2),
                        "Macro F1": round(m2["macro_f1"], 4),
                        "Macro PR-AUC": round(m2["macro_pr_auc"], 4),
                        "Normal→Shadow FA": m2["normal_shadow_errors"]["normal_to_shadowing"],
                    }
                )
            if hist_rows:
                st.dataframe(pd.DataFrame(hist_rows), hide_index=True, width="stretch")
                st.caption(
                    "V1 and V2 figures above were evaluated on the held-out day-block test set "
                    "(Days `[7, 10, 15]`, `257,231` rows). V3 test evaluation is intentionally deferred."
                )
            else:
                st.caption("V1/V2 test benchmark JSON files not found.")

# ── TAB 4: HOW IT WORKS ───────────────────────────────────────────────────────
with tab_how:
    st.subheader("Pipeline Overview")
    st.markdown(
        """
| Step | Detail |
|------|--------|
| **Raw data** | 1,373,798 rows across 16 solar days (`dataset_elec.mat` + `dataset_amb.mat`) |
| **Leakage-free split** | Whole solar-day block split at nighttime midpoints (`10` train / `3` val / `3` test days, 0 overlapping rows) |
| **Feature engineering** | 6 raw sensors + 5 row-wise inter-string features (`v_diff`, `i_diff`, `p1`, `p2`, `p_diff`) |
| **Train-only balancing** | Majority capping without replacement (`Normal: 60,000`, `Shadowing: 15,000`) + square-root damped class weights on training data only |
| **Scaling** | `StandardScaler` fit on **raw training split only** (`857,533` rows × 11 features) |
| **Active model (V3)** | Compact ANN with **997 trainable parameters** (`11 → 32 → 16 → 5`) |
| **Output** | 5-class softmax scores (`Normal`, `Short-Circuit`, `Degradation`, `Open-Circuit`, `Shadowing`) |
"""
    )

    st.subheader("Network Architecture (V3 Engineered)")
    st.markdown(
        """
```
Input  (11 features: irr, pvt, idc1, idc2, vdc1, vdc2, v_diff, i_diff, p1, p2, p_diff)
  │
Dense(32, activation='relu')      → 384 params
  │
Dense(16, activation='relu')      → 528 params
  │
Dense(5,  activation='softmax')   →  85 params
```

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam (`lr = 1e-3` with `ReduceLROnPlateau`) |
| Loss | Sparse Categorical Cross-Entropy |
| Batch size | 256 (`EarlyStopping` patience = 6 on `val_loss`) |
| Total parameters | 997 |
"""
    )

    st.subheader("Fault Classes")
    for cls, (_, icon, meaning, action) in CLASS_META.items():
        cls_label = f"{icon} {cls}".strip()
        st.markdown(f"**{cls_label}** — {meaning} *Action: {action}*")
