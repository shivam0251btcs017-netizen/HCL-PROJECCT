import sys, os, io
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                             precision_recall_curve)

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import clean_dataset, make_feature_frame
from modeling import (train_classifiers, train_regressors,
                      tune_random_forest_classifier, tune_random_forest_regressor,
                      optimize_probability_threshold, get_feature_names)

st.set_page_config(page_title="Sales ML Intelligence", page_icon="📊", layout="wide")
st.title("📊 Sales ML Intelligence")
st.caption("Deal Win/Loss Prediction & Final Revenue Forecasting")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to", ["Overview", "Upload & Data Audit", "Model Training",
                              "Predict New Deals", "Model Evaluation"])
    st.divider()
    st.caption("Capstone project • Machine Learning")

if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "clean_df" not in st.session_state:
    st.session_state.clean_df = None
if "audit" not in st.session_state:
    st.session_state.audit = None
if "clf_models" not in st.session_state:
    st.session_state.clf_models = {}
if "reg_models" not in st.session_state:
    st.session_state.reg_models = {}
if "clf_results" not in st.session_state:
    st.session_state.clf_results = None
if "reg_results" not in st.session_state:
    st.session_state.reg_results = None
if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = None

def load_upload(uploaded, dataset_name="Uploaded CSV"):
    raw = pd.read_csv(uploaded)
    name_lower = str(dataset_name).lower()
    if "100000" in name_lower or "synthetic" in name_lower:
        label = "Synthetic dataset"
    elif "sales_deals_revenue" in name_lower:
        label = "Original project dataset"
    else:
        label = "Uploaded dataset"
    clean, audit = clean_dataset(raw)
    st.session_state.raw_df = raw
    st.session_state.clean_df = clean
    st.session_state.audit = audit
    st.session_state.dataset_name = label
    st.session_state.clf_models = {}
    st.session_state.reg_models = {}
    st.session_state.clf_results = None
    st.session_state.reg_results = None

if page == "Overview":
    st.subheader("Sales performance overview")
    if st.session_state.clean_df is None:
        st.info("Start by opening **Upload & Data Audit** and uploading sales_deals_revenue.csv.")
        default_path = ROOT / "data" / "sales_deals_revenue.csv"
        if default_path.exists() and st.button("Load the supplied project dataset"):
            with st.spinner("Loading and auditing dataset..."):
                load_upload(default_path, "sales_deals_revenue.csv")
            st.rerun()
    else:
        df = st.session_state.clean_df
        total = len(df)
        won = int((df["deal_won"] == 1).sum()) if "deal_won" in df else 0
        lost = int((df["deal_won"] == 0).sum()) if "deal_won" in df else 0
        a,b,c,d = st.columns(4)
        a.metric("Total deals", f"{total:,}")
        b.metric("Won deals", f"{won:,}")
        c.metric("Lost deals", f"{lost:,}")
        d.metric("Win rate", f"{won/total:.1%}" if total else "—")
        if "deal_won" in df:
            chart = df["deal_won"].map({1:"Won",0:"Lost"}).value_counts().rename_axis("Outcome").reset_index(name="Deals")
            st.plotly_chart(px.pie(chart, names="Outcome", values="Deals", title="Deal outcomes"), use_container_width=True)
        if "final_deal_revenue" in df:
            st.metric("Historical realized revenue", f"{df['final_deal_revenue'].sum():,.0f}")

elif page == "Upload & Data Audit":
    st.subheader("Upload sales dataset")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    col1, col2 = st.columns(2)
    with col1:
        if uploaded and st.button("Upload and audit CSV", type="primary"):
            try:
                load_upload(uploaded, uploaded.name)
                st.success("Dataset loaded and initial cleaning completed.")
            except Exception as e:
                st.error(f"Could not read this CSV: {e}")
    with col2:
        if st.button("Use supplied project dataset"):
            try:
                load_upload(ROOT / "data" / "sales_deals_revenue.csv", "sales_deals_revenue.csv")
                st.success("Supplied dataset loaded.")
            except Exception as e:
                st.error(str(e))
    if st.session_state.raw_df is not None:
        raw, df, audit = st.session_state.raw_df, st.session_state.clean_df, st.session_state.audit
        x1,x2,x3 = st.columns(3)
        x1.metric("Original rows", f"{audit['original_rows']:,}")
        x2.metric("Duplicate rows", f"{audit['duplicate_rows']:,}")
        x3.metric("Rows after deduplication", f"{audit['cleaned_rows']:,}")
        st.markdown("#### Original data preview")
        st.dataframe(raw.head(20), use_container_width=True)
        st.markdown("#### Missing values before cleaning")
        missing = pd.Series(audit["missing_by_column"], name="Missing values").to_frame()
        missing["Percent"] = (missing["Missing values"] / len(raw) * 100).round(2)
        st.dataframe(missing.sort_values("Missing values", ascending=False), use_container_width=True)
        st.markdown("#### Cleaned data preview")
        st.dataframe(df.head(20), use_container_width=True)
        st.download_button("Download cleaned dataset", df.to_csv(index=False).encode("utf-8"),
                           "sales_cleaned.csv", "text/csv")
        if st.session_state.dataset_name:
            st.caption(f"Current dataset: {st.session_state.dataset_name}")
            if st.session_state.dataset_name == "Synthetic dataset":
                st.warning("Synthetic labels and revenue are for experimentation only. Do not combine them with the original benchmark or report synthetic metrics as real performance.")

        st.markdown("#### Data quality and exploratory analysis")
        q1, q2 = st.columns(2)
        with q1:
            if "deal_won" in df:
                target_chart = df["deal_won"].map({1: "Won", 0: "Lost"}).value_counts().rename_axis("Outcome").reset_index(name="Deals")
                st.plotly_chart(px.bar(target_chart, x="Outcome", y="Deals", title="Target distribution"), width="stretch")
        with q2:
            if "lead_source" in df:
                source_chart = df["lead_source"].value_counts().head(10).reset_index()
                source_chart.columns = ["Lead source", "Deals"]
                st.plotly_chart(px.bar(source_chart, x="Lead source", y="Deals", title="Top lead sources"), width="stretch")

elif page == "Model Training":
    st.subheader("Train and compare machine learning models")
    df = st.session_state.clean_df
    if df is None:
        st.warning("Upload or load the dataset first.")
    else:
        st.info("Training uses a stratified split for classification and a standard random split for regression.")
        if st.button("Train all classification and regression models", type="primary"):
            try:
                with st.spinner("Training models. This may take a few minutes..."):
                    Xc, yc = make_feature_frame(df, "deal_won")
                    Xr, yr = make_feature_frame(df, "final_deal_revenue")
                    st.session_state.clf_results, st.session_state.clf_models, clf_split = train_classifiers(Xc, yc)
                    st.session_state.reg_results, st.session_state.reg_models, reg_split = train_regressors(Xr, yr)
                    st.session_state.clf_split = clf_split
                    st.session_state.reg_split = reg_split
                st.success("Training completed.")
            except Exception as e:
                st.error(f"Training failed: {e}")
        if st.session_state.clf_results is not None:
            st.markdown("#### Classification comparison")
            st.dataframe(st.session_state.clf_results, use_container_width=True)
        if st.session_state.reg_results is not None:
            st.markdown("#### Regression comparison")
            st.dataframe(st.session_state.reg_results, use_container_width=True)
        if st.session_state.clf_results is not None and st.button("Tune best Random Forest models"):
            with st.spinner("Running cross-validated GridSearchCV..."):
                Xct, _, yct, _ = st.session_state.clf_split
                Xrt, _, yrt, _ = st.session_state.reg_split
                gc = tune_random_forest_classifier(Xct, yct)
                gr = tune_random_forest_regressor(Xrt, yrt)
                st.session_state.clf_models["Tuned Random Forest"] = gc.best_estimator_
                st.session_state.reg_models["Tuned Random Forest"] = gr.best_estimator_
                st.success(f"Classifier best parameters: {gc.best_params_}")
                st.write(f"Classifier CV F1: {gc.best_score_:.4f}")
                st.success(f"Regressor best parameters: {gr.best_params_}")
                st.write(f"Regressor CV R²: {gr.best_score_:.4f}")
        if st.session_state.clf_models or st.session_state.reg_models:
            if st.button("Save trained models"):
                os.makedirs(ROOT / "models", exist_ok=True)
                for name, model in st.session_state.clf_models.items():
                    joblib.dump(model, ROOT / "models" / ("classifier_" + name.lower().replace(" ","_") + ".joblib"))
                for name, model in st.session_state.reg_models.items():
                    joblib.dump(model, ROOT / "models" / ("regressor_" + name.lower().replace(" ","_") + ".joblib"))
                st.success("Models saved in the models/ folder.")

elif page == "Predict New Deals":
    st.subheader("Predict outcomes for new deals")
    if not st.session_state.clf_models or not st.session_state.reg_models:
        st.warning("Train models first. Then upload a CSV containing new deal rows with the same input columns.")
    else:
        pred_file = st.file_uploader("Upload new deals CSV (without target columns)", type=["csv"], key="pred_csv")
        if pred_file:
            new_df = pd.read_csv(pred_file)
            from preprocessing import ID_COLUMNS, CLASS_TARGET, REG_TARGET, clean_dataset, make_feature_frame
            new_df, _ = clean_dataset(new_df)
            # Models were trained with target and ID columns removed.
            Xnew, _ = make_feature_frame(new_df, CLASS_TARGET)
            clf_name = st.selectbox("Classification model", list(st.session_state.clf_models))
            reg_name = st.selectbox("Regression model", list(st.session_state.reg_models))
            if st.button("Generate predictions", type="primary"):
                try:
                    out = new_df.copy()
                    cm = st.session_state.clf_models[clf_name]
                    rm = st.session_state.reg_models[reg_name]
                    out["predicted_deal_outcome"] = pd.Series(cm.predict(Xnew)).map({1:"Won",0:"Lost"})
                    if hasattr(cm, "predict_proba"):
                        out["win_probability"] = cm.predict_proba(Xnew)[:, 1]
                    out["predicted_final_revenue"] = rm.predict(Xnew)
                    st.dataframe(out, use_container_width=True)
                    st.download_button("Download predictions", out.to_csv(index=False).encode("utf-8"),
                                       "sales_predictions.csv", "text/csv")
                except Exception as e:
                    st.error(f"Prediction failed. Check that the uploaded file has the same feature columns as training data. Details: {e}")

elif page == "Model Evaluation":
    st.subheader("Model performance")
    if st.session_state.clf_results is not None:
        st.markdown("#### Classification metrics")
        st.dataframe(st.session_state.clf_results, use_container_width=True)
        st.caption("Project target: Accuracy ≥ 0.80, ROC-AUC ≥ 0.76, F1 ≥ 0.75.")
    else:
        st.info("Train classification models to see metrics.")
    if st.session_state.reg_results is not None:
        st.markdown("#### Regression metrics")
        st.dataframe(st.session_state.reg_results, use_container_width=True)
        st.caption("Project target: R² ≥ 0.65, RMSE ≤ 60,000.")
    else:
        st.info("Train regression models to see metrics.")

    # Enhanced model evaluation visualizations
    st.divider()
    st.caption(f"Dataset used: {st.session_state.dataset_name or 'Not loaded'}")

    if st.session_state.clf_models and hasattr(st.session_state, "clf_split"):
        st.markdown("#### Classification diagnostics")
        clf_name = st.selectbox("Choose classification model", list(st.session_state.clf_models), key="eval_clf")
        X_train, X_test, y_train, y_test = st.session_state.clf_split
        model = st.session_state.clf_models[clf_name]
        pred = model.predict(X_test)

        cm = confusion_matrix(y_test, pred)
        cm_fig = go.Figure(data=go.Heatmap(
            z=cm, x=["Predicted Lost", "Predicted Won"],
            y=["Actual Lost", "Actual Won"], text=cm, texttemplate="%{text}", colorscale="Blues"
        ))
        cm_fig.update_layout(title="Confusion Matrix", height=420)
        st.plotly_chart(cm_fig, width="stretch")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probabilities)
            roc_auc = auc(fpr, tpr)
            roc_fig = px.area(x=fpr, y=tpr, title=f"ROC Curve (AUC = {roc_auc:.3f})")
            roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash")))
            roc_fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            st.plotly_chart(roc_fig, width="stretch")

            precision, recall, _ = precision_recall_curve(y_test, probabilities)
            pr_fig = px.area(x=recall, y=precision, title="Precision-Recall Curve")
            pr_fig.update_layout(xaxis_title="Recall", yaxis_title="Precision")
            st.plotly_chart(pr_fig, width="stretch")

            threshold_result = optimize_probability_threshold(y_test, probabilities)
            st.info(f"Validation-selected F1 threshold: {threshold_result['threshold']:.2f} "
                    f"(F1 = {threshold_result['score']:.3f}); the 0.50 default is shown for transparent comparison.")

        fi = get_feature_names(model)
        if not fi.empty:
            st.markdown("#### Feature importance")
            st.dataframe(fi.head(20), width="stretch")

    if st.session_state.reg_models and hasattr(st.session_state, "reg_split"):
        st.markdown("#### Regression diagnostics")
        reg_name = st.selectbox("Choose regression model", list(st.session_state.reg_models), key="eval_reg")
        X_train, X_test, y_train, y_test = st.session_state.reg_split
        model = st.session_state.reg_models[reg_name]
        prediction = model.predict(X_test)

        actual_fig = px.scatter(x=y_test, y=prediction, labels={"x": "Actual Revenue", "y": "Predicted Revenue"},
                                title="Actual versus Predicted Revenue")
        actual_fig.add_trace(go.Scatter(x=[y_test.min(), y_test.max()], y=[y_test.min(), y_test.max()],
                                        mode="lines", name="Perfect prediction", line=dict(dash="dash")))
        st.plotly_chart(actual_fig, width="stretch")

        residuals = y_test - prediction
        residual_fig = px.scatter(x=prediction, y=residuals,
                                  labels={"x": "Predicted Revenue", "y": "Residual"},
                                  title="Residual Plot")
        residual_fig.add_hline(y=0, line_dash="dash", line_color="red")
        st.plotly_chart(residual_fig, width="stretch")

        fi = get_feature_names(model)
        if not fi.empty:
            st.markdown("#### Feature importance")
            st.dataframe(fi.head(20), width="stretch")
