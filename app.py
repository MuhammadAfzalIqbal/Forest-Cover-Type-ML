import json
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Forest Cover Type Predictor", page_icon="🌲", layout="wide")


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_stats():
    with open("stats.json") as f:
        return json.load(f)


bundle = load_model()
stats = load_stats()
model = bundle["model"]
scaler = bundle["scaler"]
needs_scaling = bundle["needs_scaling"]
feature_names = bundle["feature_names"]
cover_names = {int(k): v for k, v in stats["cover_type_names"].items()}

st.title("🌲 Forest Cover Type Predictor")
st.caption(
    f"Best model from evaluation: **{stats['model_name']}** "
    f"— {stats['accuracies'][stats['model_name']] * 100:.2f}% test accuracy, "
    f"trained on {stats['n_rows']:,} rows."
)

tab_predict, tab_analytics = st.tabs(["🔮 Predict", "📊 Analytics"])

# ----------------------------------------------------------------------------
# PREDICT TAB
# ----------------------------------------------------------------------------
with tab_predict:
    st.subheader("Enter terrain features")
    numeric_cols = list(stats["feature_ranges"].keys())

    col1, col2 = st.columns(2)
    inputs = {}
    for i, col in enumerate(numeric_cols):
        rng = stats["feature_ranges"][col]
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            inputs[col] = st.slider(
                col.replace("_", " "),
                min_value=float(rng["min"]),
                max_value=float(rng["max"]),
                value=float(rng["mean"]),
                key=col,
            )

    col3, col4 = st.columns(2)
    with col3:
        wilderness = st.selectbox(
            "Wilderness Area",
            options=[1, 2, 3, 4],
            format_func=lambda x: f"Wilderness Area {x}",
        )
    with col4:
        soil_type = st.selectbox(
            "Soil Type",
            options=list(range(1, 41)),
            format_func=lambda x: f"Soil Type {x}",
        )

    if st.button("Predict Cover Type", type="primary"):
        row = dict(inputs)
        for a in range(1, 5):
            row[f"Wilderness_Area{a}"] = 1 if a == wilderness else 0
        for s in range(1, 41):
            row[f"Soil_Type{s}"] = 1 if s == soil_type else 0

        X = pd.DataFrame([[row[f] for f in feature_names]], columns=feature_names)
        X_input = scaler.transform(X) if needs_scaling else X

        pred = model.predict(X_input)[0]
        pred_label = cover_names.get(int(pred), str(pred))

        st.success(f"### Predicted Cover Type: 🌲 {pred_label}")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_input)[0]
            classes = model.classes_
            proba_df = pd.DataFrame({
                "Cover Type": [cover_names.get(int(c), str(c)) for c in classes],
                "Probability": proba,
            }).sort_values("Probability", ascending=False)
            fig = px.bar(
                proba_df, x="Probability", y="Cover Type", orientation="h",
                title="Prediction confidence by class",
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# ANALYTICS TAB
# ----------------------------------------------------------------------------
with tab_analytics:
    st.subheader("Model comparison")
    acc_df = pd.DataFrame(
        {"Model": list(stats["accuracies"].keys()), "Accuracy": list(stats["accuracies"].values())}
    ).sort_values("Accuracy", ascending=True)
    fig = px.bar(acc_df, x="Accuracy", y="Model", orientation="h", text_auto=".2%",
                 title="Test accuracy by algorithm")
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Feature correlation")
        corr = pd.DataFrame(stats["correlation_matrix"])
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                         title="Correlation heatmap (numeric features)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Cover type distribution")
        dist = stats["class_distribution"]
        fig = px.pie(names=list(dist.keys()), values=list(dist.values()),
                     title="Class balance")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        st.subheader("Elevation spread")
        box = stats["elevation_box"]
        fig = go.Figure(go.Box(
            q1=[box["q1"]], median=[box["median"]], q3=[box["q3"]],
            lowerfence=[box["min"]], upperfence=[box["max"]], name="Elevation",
        ))
        fig.update_layout(title=f"Elevation box plot ({box['outliers_clipped']} outliers clipped)")
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.subheader("Hillshade 9am vs 3pm")
        hs = stats["hillshade_sample"]
        fig = px.scatter(x=hs["Hillshade_9am"], y=hs["Hillshade_3pm"], trendline="ols",
                          labels={"x": "Hillshade 9am", "y": "Hillshade 3pm"},
                          title="Hillshade relationship (sampled points)")
        st.plotly_chart(fig, use_container_width=True)

    if stats.get("feature_importance"):
        st.subheader(f"Feature importance ({stats['model_name']})")
        fi = pd.DataFrame(
            list(stats["feature_importance"].items())[:15], columns=["Feature", "Importance"]
        ).sort_values("Importance", ascending=True)
        fig = px.bar(fi, x="Importance", y="Feature", orientation="h", title="Top 15 features")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Confusion matrix")
    cm = np.array(stats["confusion_matrix"])
    labels = stats["confusion_labels"]
    fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                     labels={"x": "Predicted", "y": "Actual"},
                     title=f"Confusion matrix — {stats['model_name']}")
    st.plotly_chart(fig, use_container_width=True)
