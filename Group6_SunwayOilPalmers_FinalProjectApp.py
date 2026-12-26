"""
BAI1033 Foundations of Machine Learning — Interactive Presentation App
Group 6: SunwayOilPalmers (Kan Yu Zhe, Yeoh Jun Hao, Alvin Lim Jun Yi)

Six-Story-Page Interactive Streamlit Application for Oil Palm Fruit Ripeness
Classification Using Fully Connected Neural Networks (PyTorch).

Loads precomputed analytical results (`artifacts/precomputed_results.json`,
`artifacts/embeddings_and_pca.npz`, `artifacts/gallery/`) and the saved trained
PyTorch model (`artifacts/best_mlp_model.pt`) for instant (<1s) interaction
locally and on Streamlit Community Cloud.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from oil_palm_ml import (
    CLASS_COLORS,
    CLASS_NAMES,
    IDX_TO_CLASS,
    load_mlp_checkpoint,
    predict_mlp,
    preprocess_image,
    safe_open_rgb,
)


# ------------------------------------------------------------------------------
# Page Configuration & Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="SunwayOilPalmers | Oil Palm Ripeness AI",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

STORY_PAGES = [
    "1. Problem & Stakeholder",
    "2. Data",
    "3. Models",
    "4. Diagnosis",
    "5. Insights",
    "6. Recommendation",
]

HARVEST_ACTIONS = {
    "Unripe": {
        "badge": "DO NOT HARVEST — LEAVE ON PALM",
        "color": "#2E7D32",
        "bg": "#E8F5E9",
        "advice": (
            "Fruit bunch is still unripe (Belum Masak). Cutting now permanently sacrifices "
            "Crude Palm Oil (CPO) yield. Re-inspect in 7–14 days."
        ),
    },
    "Ripe": {
        "badge": "OPTIMAL HARVEST WINDOW — CUT NOW",
        "color": "#E65100",
        "bg": "#FFF3E0",
        "advice": (
            "Fruit bunch is at peak ripeness (Masak). Harvest during this cycle to maximize "
            "Oil Extraction Rate (OER) while keeping Free Fatty Acids (FFA) low."
        ),
    },
    "Overripe": {
        "badge": "URGENT HARVEST & PRIORITY MILLING",
        "color": "#6D4C41",
        "bg": "#EFEBE9",
        "advice": (
            "Fruit bunch is overripe (Terlalu Masak). Harvest immediately, collect detached loose "
            "fruitlets, and prioritize rapid milling to prevent further FFA quality degradation."
        ),
    },
}

st.markdown(
    """
    <style>
    .main-banner {
        background: linear-gradient(120deg, #1B5E20 0%, #2E7D32 55%, #E65100 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-banner h1 {
        color: white !important;
        margin: 0 0 0.25rem 0;
        font-size: 1.85rem;
    }
    .main-banner p {
        color: #F1F8E9;
        margin: 0;
        font-size: 0.98rem;
    }
    .callout-box {
        background-color: #F8FAF8;
        border-left: 5px solid #2E7D32;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 0.8rem 0;
    }
    .warn-box {
        background-color: #FFF8E1;
        border-left: 5px solid #E65100;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 0.8rem 0;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# Cached Artifact Loaders (Fast <1s startup & interactions)
# ------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_precomputed_results() -> Dict[str, Any]:
    path = ARTIFACTS_DIR / "precomputed_results.json"
    if not path.exists():
        st.error(
            f"Missing precomputed results at `{path}`. Please run `python train_and_export.py` first."
        )
        st.stop()
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_embeddings_npz() -> Dict[str, np.ndarray]:
    path = ARTIFACTS_DIR / "embeddings_and_pca.npz"
    if not path.exists():
        st.error(
            f"Missing PCA/embedding arrays at `{path}`. Please run `python train_and_export.py` first."
        )
        st.stop()
    data = np.load(path)
    return {k: data[k] for k in data.files}


@st.cache_resource(show_spinner=False)
def load_saved_neural_network():
    ckpt_path = ARTIFACTS_DIR / "best_mlp_model.pt"
    if not ckpt_path.exists():
        st.error(
            f"Missing saved neural network checkpoint at `{ckpt_path}`. "
            "Please run `python train_and_export.py` first."
        )
        st.stop()
    return load_mlp_checkpoint(ckpt_path)


def render_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="main-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_nav_footer(current_idx: int) -> None:
    """Previous / Next story-page buttons for smooth live presentation flow."""
    st.divider()
    col_prev, col_mid, col_next = st.columns([1.2, 2.6, 1.2])
    with col_prev:
        if current_idx > 0:
            if st.button(f"← {STORY_PAGES[current_idx - 1]}", width="stretch"):
                st.session_state["nav_page"] = STORY_PAGES[current_idx - 1]
                st.rerun()
    with col_mid:
        st.markdown(
            f"<div style='text-align:center;color:#607D8B;font-size:0.9rem;padding-top:0.4rem;'>"
            f"Story Page {current_idx + 1} of {len(STORY_PAGES)} • Group 6: SunwayOilPalmers (BAI1033)</div>",
            unsafe_allow_html=True,
        )
    with col_next:
        if current_idx < len(STORY_PAGES) - 1:
            if st.button(f"{STORY_PAGES[current_idx + 1]} →", width="stretch", type="primary"):
                st.session_state["nav_page"] = STORY_PAGES[current_idx + 1]
                st.rerun()


# ==============================================================================
# STORY PAGE 1: PROBLEM & STAKEHOLDER
# ==============================================================================
def page_problem_and_stakeholder(data: Dict[str, Any]) -> None:
    render_banner(
        "1. Problem & Stakeholder — Automating Oil Palm Fruit Ripeness Grading",
        "Can a fully connected neural network help Malaysian palm oil estates cut harvesting bottlenecks and protect oil yield?",
    )

    tuned_cv = data["model_comparison"]["Tuned Regularized Dense MLP"]["cv"]
    tuned_test = data["model_comparison"]["Tuned Regularized Dense MLP"]["test"]
    audit = data["audit_summary"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Target Classes", "3 Stages", "Unripe • Ripe • Overripe")
    k2.metric("Clean Unique Images", f"{audit['clean_total']:,}", f"from {audit['raw_total']:,} raw")
    k3.metric("Best 5-Fold CV Accuracy", f"{tuned_cv['accuracy_mean']*100:.1f}%", f"± {tuned_cv['accuracy_std']*100:.1f}% SD")
    k4.metric("Unripe Protection Recall", f"{tuned_test['per_class']['Unripe']['recall']*100:.1f}%", "Held-out test set")

    left, right = st.columns([1.35, 1.0], gap="large")
    with left:
        st.subheader("The Real-World Bottleneck")
        st.markdown(
            """
            Palm oil is the largest contributor to Malaysia's agricultural economy, yet harvesting
            **Fresh Fruit Bunches (FFB)** still depends on intensive manual labour. Harvesters must
            inspect every bunch individually to judge ripeness before cutting—slowing plantation
            operations, raising labour costs, and driving inconsistent crop yields.

            **What We Predict:** Given an RGB photograph of an oil palm fruit bunch, our AI model
            classifies it into one of three operational harvest stages:
            - **Unripe (*Belum Masak*):** Leave on the palm—too early to harvest.
            - **Ripe (*Masak*):** Optimal harvest window for peak Crude Palm Oil (CPO) yield.
            - **Overripe (*Terlalu Masak*):** Urgent harvest & priority milling before quality degrades.

            **What Decision It Changes:** Enables rapid mobile or ramp-side **triage grading**, helping
            estate supervisors avoid premature cutting, prioritize overripe batches for milling, and
            focus human inspectors only on borderline bunches.
            """
        )

        with st.expander("Why It Matters: The Operational Cost of a Wrong Prediction", expanded=True):
            st.markdown(
                """
                Not all misclassifications cost the same on a plantation:
                1. **Predicting *Ripe* when the bunch is actually *Unripe* (False Harvest):**
                   Harvesters cut prematurely, permanently locking in a low **Oil Extraction Rate (OER)**.
                   Once cut, an unripe bunch never ripens further.
                2. **Predicting *Unripe* when the bunch is actually *Ripe/Overripe* (Missed Harvest):**
                   The bunch stays on the tree past peak maturity, causing fruitlets to detach (labour-heavy
                   loose-fruit collection) and raising **Free Fatty Acid (FFA)** levels that lower CPO grade.
                3. **Confusing *Ripe* with *Overripe* (Adjacent-Stage Error):**
                   Less destructive—the bunch is harvested either way—though mill scheduling priority may shift.

                **How We Measure Success:** Because class costs are asymmetric and our cleaned dataset has mild
                imbalance (`27.9% / 36.1% / 36.0%`), we evaluate **Accuracy**, **Macro-F1**, **Per-Class Recall**
                (especially *Unripe* recall), and **Cross-Entropy Calibration Loss** across Stratified 5-Fold CV
                and an untouched 20% test set.
                """
            )

    with right:
        st.subheader("Target Malaysian Industry Stakeholders")
        st.markdown(
            """
            <div class="callout-box">
            <strong>Primary Beneficiaries (Proposal Stakeholders):</strong>
            <ul>
                <li><strong>Kuala Lumpur Kepong Berhad (KLK)</strong></li>
                <li><strong>IOI Corporation Berhad</strong></li>
                <li><strong>SDG Guthrie (Sime Darby Plantation)</strong></li>
                <li><strong>Johor Plantations Group Berhad (JPG)</strong></li>
                <li><strong>Hap Seng Plantations Holdings Bhd</strong></li>
            </ul>
            <em>Broader Impact:</em> Streamlining harvesting efficiency helps stabilize global palm oil
            supply and keep essential food oils affordable.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Project Team & Governance")
        members_df = pd.DataFrame(data["project"]["members"]).rename(
            columns={"name": "Student Name", "id": "Student ID"}
        )
        st.dataframe(members_df, width="stretch", hide_index=True)
        st.caption(
            "Constraint Compliance: Public Kaggle labelled image dataset (≥1,000 images, ≥100/class), "
            "Multinomial Logistic Regression baseline vs. PyTorch Fully Connected (Dense) Neural Network."
        )


# ==============================================================================
# STORY PAGE 2: DATA
# ==============================================================================
def page_data(data: Dict[str, Any]) -> None:
    render_banner(
        "2. Data — Auditing, Cleaning & Visual Exploration",
        "Inspecting 1,380 raw Kaggle field photos uncovered 158 hidden duplicates, 63 malformed EXIF headers, and 14 mixed resolutions.",
    )

    audit = data["audit_summary"]
    eda = data["eda_stats"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Kaggle Images", f"{audit['raw_total']:,}", "460 per folder")
    c2.metric(
        "Duplicates Removed",
        f"{audit['exact_duplicate_count'] + audit['pixel_duplicate_count']}",
        f"119 in Unripe alone!",
        delta_color="inverse",
    )
    c3.metric("Clean Unique Images", f"{audit['clean_total']:,}", "0 corrupt files")
    c4.metric("EXIF Headers Fixed", f"{audit['exif_warning_count']}", f"{audit['unique_resolutions']} native resolutions")

    st.markdown(
        """
        <div class="warn-box">
        <strong>Critical Discovery Before Modelling:</strong> On Kaggle, the dataset appears perfectly balanced
        (460 images per folder). However, running exact MD5 + pixel-hash deduplication <em>before splitting</em>
        exposed <strong>158 duplicate images (11.4%)</strong>—including <strong>25.9% of all raw Unripe files</strong>.
        Removing duplicates eliminated cross-split data leakage and revealed the true mild imbalance
        (<code>27.9% Unripe / 36.1% Ripe / 36.0% Overripe</code>). Each image represents a real field photograph
        of an oil palm bunch resized to <strong>32×32 RGB</strong> (3,072 normalized pixel values) via one shared
        reusable preprocessing function.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Interactive Class Sample Gallery (Required Interactive Element for Page 2!)
    st.subheader("Interactive Sample Gallery — Explore Images by Ripeness Class")
    ctrl1, ctrl2 = st.columns([2, 1])
    with ctrl1:
        selected_cls = st.radio(
            "Select a ripeness class to inspect representative field photos:",
            CLASS_NAMES,
            horizontal=True,
            key="data_class_selector",
        )
    with ctrl2:
        n_show = st.slider("Images to display", min_value=4, max_value=12, value=8, step=4)

    cls_descriptions = {
        "Unripe": "**Unripe (*Belum Masak*):** Dark purple-black fruitlets with low Red–Green warmth (`mean R−G = +0.030`).",
        "Ripe": "**Ripe (*Masak*):** Rich reddish-orange mesocarp (`mean R−G = +0.068`) with compact fruitlets and moderate brightness (`0.417`).",
        "Overripe": "**Overripe (*Terlalu Masak*):** Brighter orange-yellow tones (`mean brightness = 0.514`), visible bruised/detached fruitlets, and wider lighting variance.",
    }
    st.info(cls_descriptions[selected_cls])

    samples = data["sample_gallery"][selected_cls][:n_show]
    cols_per_row = 4
    for row_start in range(0, len(samples), cols_per_row):
        row_items = samples[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, row_items):
            img_path = ARTIFACTS_DIR / item["thumb"]
            if img_path.exists():
                col.image(
                    str(img_path),
                    caption=f"{item['filename']}\n{item['orig_size']} px | B={item['brightness']:.2f}",
                    width="stretch",
                )

    st.divider()

    # Key Exploratory Plots
    st.subheader("Key Exploratory Findings")
    plot_l, plot_r = st.columns(2)

    with plot_l:
        bar_df = pd.DataFrame({
            "Class": CLASS_NAMES * 2,
            "Count": [audit["raw_counts"][c] for c in CLASS_NAMES] + [audit["clean_counts"][c] for c in CLASS_NAMES],
            "Stage": ["Raw Dataset (N=1,380)"] * 3 + ["Clean Deduplicated (N=1,222)"] * 3,
        })
        fig_bal = px.bar(
            bar_df,
            x="Class",
            y="Count",
            color="Stage",
            barmode="group",
            text="Count",
            color_discrete_map={
                "Raw Dataset (N=1,380)": "#B0BEC5",
                "Clean Deduplicated (N=1,222)": "#2E7D32",
            },
            title="Class Balance Before vs. After Deduplication",
        )
        fig_bal.update_traces(textposition="outside")
        fig_bal.update_layout(height=380, margin=dict(t=45, b=20))
        st.plotly_chart(fig_bal, width="stretch")

    with plot_r:
        scatter_rows = []
        for cls in CLASS_NAMES:
            dist = eda["rgb_distributions"][cls]
            for b, rg in zip(dist["brightness"], dist["rg_diff"]):
                scatter_rows.append({"Class": cls, "Perceived Brightness": b, "Red-Green Warmth (R - G)": rg})
        sc_df = pd.DataFrame(scatter_rows)
        fig_col = px.scatter(
            sc_df,
            x="Perceived Brightness",
            y="Red-Green Warmth (R - G)",
            color="Class",
            color_discrete_map=CLASS_COLORS,
            opacity=0.6,
            title="Colour Signature: Brightness vs. Red–Green Warmth",
        )
        fig_col.update_layout(height=380, margin=dict(t=45, b=20))
        st.plotly_chart(fig_col, width="stretch")

    st.caption(
        "Takeaway: Unripe fruit separates fairly well via low Red–Green difference, while Ripe and Overripe "
        "overlap heavily in simple global colour averages—motivating a nonlinear neural network."
    )


# ==============================================================================
# STORY PAGE 3: MODELS
# ==============================================================================
def page_models(data: Dict[str, Any]) -> None:
    render_banner(
        "3. Models — Baseline vs. Fully Connected Neural Network",
        "Comparing Multinomial Logistic Regression against Unregularized and Systematically Tuned PyTorch Dense MLPs.",
    )

    models_dict = data["model_comparison"]
    model_names = list(models_dict.keys())

    # Summary Comparison Table (5-Fold CV Mean ± SD + Held-Out Test)
    st.subheader("Model Comparison Summary (Stratified 5-Fold CV & Untouched Held-Out Test Set)")
    rows = []
    for name in model_names:
        m = models_dict[name]
        cv = m["cv"]
        tst = m["test"]
        rows.append({
            "Model": name,
            "5-Fold CV Accuracy (Mean ± SD)": f"{cv['accuracy_mean']*100:.2f}% ± {cv['accuracy_std']*100:.2f}%",
            "5-Fold CV Macro-F1 (Mean ± SD)": f"{cv['macro_f1_mean']*100:.2f}% ± {cv['macro_f1_std']*100:.2f}%",
            "Test Accuracy": f"{tst['accuracy']*100:.2f}%",
            "Test Macro-F1": f"{tst['macro_f1']*100:.2f}%",
            "Test Loss (Calibration)": f"{tst['cross_entropy_loss']:.3f}",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    lr_cv = models_dict["Baseline: Multinomial Logistic Regression"]["cv"]["accuracy_mean"] * 100
    tuned_cv = models_dict["Tuned Regularized Dense MLP"]["cv"]["accuracy_mean"] * 100
    unreg_loss = models_dict["Unregularized Dense MLP (512-256)"]["test"]["cross_entropy_loss"]
    tuned_loss = models_dict["Tuned Regularized Dense MLP"]["test"]["cross_entropy_loss"]

    st.markdown(
        f"""
        <div class="callout-box">
        <strong>Plain-Language Verdict:</strong> The <strong>Tuned Regularized Dense MLP (256→128→3)</strong> is
        clearly our strongest model—outperforming the linear Logistic Regression baseline by
        <strong>+{tuned_cv - lr_cv:.2f} percentage points</strong> on 5-fold CV accuracy (meaningfully exceeding
        fold-to-fold variance of ±2.6%). Compared to the Unregularized MLP, regularization both raises accuracy and
        slashes test probability error (cross-entropy loss) by <strong>{(1 - tuned_loss/unreg_loss)*100:.1f}%</strong>
        (<code>{unreg_loss:.3f} → {tuned_loss:.3f}</code>), making confidence scores trustworthy for field triage.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Alternative Preprocessing Comparison Expander
    with st.expander("Input Representation Check: Why 32×32 Flattened Pixels? (32×32 vs 64×64 vs PCA-95%)"):
        alt_rows = []
        for rep_name, r in data["alternative_representations"].items():
            alt_rows.append({
                "Representation": rep_name,
                "Feature Dimensions": f"{r['avg_feature_dim']:,}",
                "5-Fold CV Accuracy": f"{r['accuracy_mean']*100:.2f}% ± {r['accuracy_std']*100:.2f}%",
                "5-Fold CV Macro-F1": f"{r['macro_f1_mean']*100:.2f}% ± {r['macro_f1_std']*100:.2f}%",
                "5-Fold Runtime (s)": r["runtime_sec"],
            })
        st.dataframe(pd.DataFrame(alt_rows), width="stretch", hide_index=True)
        st.caption(
            "32×32 flattened pixels achieved the best CV Macro-F1 (79.15%) and trained ~2× faster than 64×64 "
            "(where 12,288 inputs increased variance on N=977 training images)."
        )

    st.divider()

    # Interactive Model Selector -> Confusion Matrix + Per-Class Metrics + Misclassified Gallery
    st.subheader("Interactive Model Inspector — Confusion Matrix & Misclassified Images")
    selected_model = st.selectbox(
        "Choose a model to inspect its held-out test confusion matrix and real error examples:",
        model_names,
        index=2,
        key="models_inspector_select",
    )
    m_info = models_dict[selected_model]
    m_key = m_info["key"]
    tst = m_info["test"]
    st.caption(m_info["description"])

    col_cm, col_pc = st.columns([1.05, 1.0])
    with col_cm:
        cm_arr = np.array(tst["confusion_matrix"])
        fig_cm = px.imshow(
            cm_arr,
            x=CLASS_NAMES,
            y=CLASS_NAMES,
            text_auto=True,
            color_continuous_scale="Greens" if m_key == "tuned" else ("Oranges" if m_key == "unreg" else "Blues"),
            labels=dict(x="Predicted Ripeness", y="True Ripeness", color="Images"),
            title=f"Held-Out Test Confusion Matrix (N={data['project']['test_size']}, Acc={tst['accuracy']*100:.2f}%)",
        )
        fig_cm.update_traces(textfont_size=15)
        fig_cm.update_layout(height=380, margin=dict(t=45, b=20))
        st.plotly_chart(fig_cm, width="stretch")

    with col_pc:
        pc_rows = []
        for cls in CLASS_NAMES:
            for metric_name in ["precision", "recall", "f1"]:
                pc_rows.append({
                    "Class": cls,
                    "Metric": metric_name.capitalize(),
                    "Score (%)": round(tst["per_class"][cls][metric_name] * 100, 1),
                })
        fig_pc = px.bar(
            pd.DataFrame(pc_rows),
            x="Class",
            y="Score (%)",
            color="Metric",
            barmode="group",
            text="Score (%)",
            color_discrete_sequence=["#1E88E5", "#2E7D32", "#E65100"],
            title=f"Per-Class Test Precision, Recall & F1 — {selected_model}",
        )
        fig_pc.update_traces(textposition="outside")
        fig_pc.update_layout(yaxis_range=[0, 105], height=380, margin=dict(t=45, b=20))
        st.plotly_chart(fig_pc, width="stretch")

    # Misclassified Image Examples for the Selected Model
    pred_col = f"{m_key}_pred"
    conf_col = f"{m_key}_conf"
    misclassified = [
        item for item in data["test_metadata"] if item[pred_col] != item["true_label"]
    ]
    misclassified.sort(key=lambda x: x[conf_col], reverse=True)

    st.markdown(
        f"**Examples of Misclassified Held-Out Test Images ({len(misclassified)} errors out of {data['project']['test_size']} test images):**"
    )
    pair_filter = st.radio(
        "Filter errors by type:",
        ["All Errors (Highest Confidence)", "Ripe ↔ Overripe (Adjacent Boundary)", "Unripe Errors (Highest Cost)"],
        horizontal=True,
    )
    if pair_filter == "Ripe ↔ Overripe (Adjacent Boundary)":
        shown_mis = [
            x for x in misclassified
            if {x["true_label"], x[pred_col]} == {"Ripe", "Overripe"}
        ]
    elif pair_filter == "Unripe Errors (Highest Cost)":
        shown_mis = [
            x for x in misclassified
            if x["true_label"] == "Unripe" or x[pred_col] == "Unripe"
        ]
    else:
        shown_mis = misclassified

    if not shown_mis:
        st.success("No misclassified images in this category!")
    else:
        top_mis = shown_mis[:8]
        for r_start in range(0, len(top_mis), 4):
            cols = st.columns(4)
            for col, item in zip(cols, top_mis[r_start : r_start + 4]):
                img_path = ARTIFACTS_DIR / item["thumb"]
                if img_path.exists():
                    col.image(
                        str(img_path),
                        caption=(
                            f"True: {item['true_label']} | Pred: {item[pred_col]}\n"
                            f"Confidence: {item[conf_col]*100:.1f}%"
                        ),
                        width="stretch",
                    )
    st.caption(
        "Stakeholder Error Interpretation: Most mistakes occur between Ripe and Overripe bunches under harsh "
        "shadows or cluttered backgrounds, whereas severe Unripe ↔ Overripe confusion is rare (~2.9% for the Tuned MLP)."
    )


# ==============================================================================
# STORY PAGE 4: DIAGNOSIS
# ==============================================================================
def page_diagnosis(data: Dict[str, Any]) -> None:
    render_banner(
        "4. Diagnosis — Bias–Variance Analysis & Regularization Impact",
        "How epoch-by-epoch learning curves revealed severe overfitting—and how Dropout, AdamW L2, and Early Stopping fixed it.",
    )

    curves = data["diagnosis_curves"]
    regime_keys = ["underfit", "unregularized", "dropout_only", "l2_dropout", "tuned_early_stop"]
    key_to_label = {k: curves[k]["label"] for k in regime_keys}

    # Interactive Setting Selector (Required Interactive Element for Page 4!)
    st.subheader("Interactive Regularization & Capacity Explorer")
    c_sel, c_cmp = st.columns([2.2, 1.0])
    with c_sel:
        selected_key = st.select_slider(
            "Slide across precomputed bias–variance regimes (from Underfitting → Unregularized Overfitting → Final Tuned):",
            options=regime_keys,
            value="tuned_early_stop",
            format_func=lambda k: curves[k]["diagnosis_tag"],
        )
    with c_cmp:
        show_overlay = st.toggle(
            "Overlay Unregularized Baseline",
            value=True,
            help="Compare the selected regime directly against the unregularized overfitting MLP.",
        )

    cur = curves[selected_key]
    unreg = curves["unregularized"]

    st.markdown(f"**Selected Configuration:** `{cur['label']}`")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Diagnosis", cur["diagnosis_tag"])
    m2.metric("Train Accuracy", f"{cur['final_train_acc']*100:.1f}%", f"Best Epoch: {cur['best_epoch']}/{cur['stopped_epoch']}")
    m3.metric(
        "Validation Accuracy",
        f"{cur['final_val_acc']*100:.1f}%",
        f"Gap: {cur['generalization_gap_acc']*100:+.1f}%",
        delta_color="inverse",
    )
    m4.metric(
        "Validation Loss",
        f"{cur['final_val_loss']:.3f}",
        f"{cur['final_val_loss'] - unreg['final_val_loss']:+.3f} vs unreg",
        delta_color="inverse",
    )

    st.info(f"**What happened?** {cur['plain_summary']}")

    # Interactive Side-by-Side Loss & Accuracy Learning Curves
    hist = cur["history"]
    epochs = list(range(1, len(hist["train_loss"]) + 1))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Cross-Entropy Loss per Epoch", "Classification Accuracy per Epoch (%)"),
    )

    # Loss subplot
    fig.add_trace(
        go.Scatter(x=epochs, y=hist["train_loss"], mode="lines", name="Train Loss (Selected)",
                   line=dict(color="#546E7A", width=2, dash="dash")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=hist["val_loss"], mode="lines", name="Val Loss (Selected)",
                   line=dict(color="#2E7D32", width=3)),
        row=1, col=1,
    )
    if show_overlay and selected_key != "unregularized":
        u_eps = list(range(1, len(unreg["history"]["val_loss"]) + 1))
        fig.add_trace(
            go.Scatter(x=u_eps, y=unreg["history"]["val_loss"], mode="lines", name="Val Loss (Unregularized Overfit)",
                       line=dict(color="#D32F2F", width=2, dash="dot")),
            row=1, col=1,
        )
    fig.add_vline(x=cur["best_epoch"], line_dash="dot", line_color="#263238", row=1, col=1)

    # Accuracy subplot
    fig.add_trace(
        go.Scatter(x=epochs, y=[v * 100 for v in hist["train_acc"]], mode="lines", name="Train Acc (Selected)",
                   line=dict(color="#546E7A", width=2, dash="dash"), showlegend=False),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=[v * 100 for v in hist["val_acc"]], mode="lines", name="Val Acc (Selected)",
                   line=dict(color="#E65100", width=3)),
        row=1, col=2,
    )
    if show_overlay and selected_key != "unregularized":
        u_eps = list(range(1, len(unreg["history"]["val_acc"]) + 1))
        fig.add_trace(
            go.Scatter(x=u_eps, y=[v * 100 for v in unreg["history"]["val_acc"]], mode="lines",
                       name="Val Acc (Unregularized)", line=dict(color="#D32F2F", width=2, dash="dot")),
            row=1, col=2,
        )
    fig.add_vline(x=cur["best_epoch"], line_dash="dot", line_color="#263238", row=1, col=2)

    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Cross-Entropy Loss", range=[0, 2.0], row=1, col=1)
    fig.update_yaxes(title_text="Accuracy (%)", range=[50, 102], row=1, col=2)
    fig.update_layout(height=420, margin=dict(t=45, b=20), legend=dict(orientation="h", y=-0.22))
    st.plotly_chart(fig, width="stretch")

    # Systematic Hyperparameter Grid Search Summary
    st.divider()
    st.subheader("Before vs. After & Systematic Hyperparameter Tuning (5-Fold CV)")
    t_left, t_right = st.columns([1.2, 1.0])
    with t_left:
        tune_df = pd.DataFrame(data["tuning_results"]).sort_values("macro_f1_mean", ascending=False)
        tune_view = tune_df.assign(
            **{
                "CV Acc (Mean ± SD)": tune_df.apply(lambda r: f"{r['accuracy_mean']*100:.2f}% ± {r['accuracy_std']*100:.2f}%", axis=1),
                "CV Macro-F1 (Mean ± SD)": tune_df.apply(lambda r: f"{r['macro_f1_mean']*100:.2f}% ± {r['macro_f1_std']*100:.2f}%", axis=1),
                "Val Loss": tune_df["val_loss_mean"].map(lambda v: f"{v:.3f}"),
            }
        )[["architecture", "dropout", "lr", "weight_decay", "CV Acc (Mean ± SD)", "CV Macro-F1 (Mean ± SD)", "Val Loss"]]
        tune_view.columns = ["Hidden Units", "Dropout", "LR", "L2 Decay", "CV Accuracy", "CV Macro-F1", "Val Loss"]
        st.dataframe(tune_view, width="stretch", hide_index=True)

    with t_right:
        tune_plot = tune_df.copy()
        tune_plot["Config"] = tune_plot.apply(
            lambda r: f"{r['architecture']} (d={r['dropout']}, L2={r['weight_decay']:.0e})", axis=1
        )
        tune_plot["Macro-F1 (%)"] = tune_plot["macro_f1_mean"] * 100
        fig_tune = px.bar(
            tune_plot,
            x="Macro-F1 (%)",
            y="Config",
            orientation="h",
            color="val_loss_mean",
            color_continuous_scale="Tealgrn_r",
            labels={"val_loss_mean": "Val Loss"},
            title="Grid Search Macro-F1 by Architecture & Regularizer",
        )
        fig_tune.update_layout(
            xaxis_range=[74, 82],
            yaxis=dict(autorange="reversed"),
            height=355,
            margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig_tune, width="stretch")


# ==============================================================================
# STORY PAGE 5: INSIGHTS (UNSUPERVISED PCA & CLUSTERING)
# ==============================================================================
def page_insights(data: Dict[str, Any], npz: Dict[str, np.ndarray]) -> None:
    render_banner(
        "5. Insights — Unsupervised Structure via PCA & K-Means Clustering",
        "Discovering natural fruit ripeness groups without labels—and seeing how the neural network disentangles raw pixels.",
    )

    unsup = data["unsupervised"]

    # Interactive Controls (Required Interactive Element for Page 5: switch view AND choose k!)
    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.3, 1.0])
    with ctrl1:
        view_mode = st.radio(
            "Representation Space:",
            ["MLP Hidden-Layer Representations (128 dims)", "Raw Image Pixels (3,072 dims)"],
            horizontal=False,
        )
    with ctrl2:
        k_clusters = st.slider("Number of Unsupervised K-Means Clusters (k):", min_value=2, max_value=6, value=3, step=1)
    with ctrl3:
        color_by = st.radio("Color 2D PCA Plot By:", ["Unsupervised Cluster", "True Ripeness Class"])
        show_errors = st.checkbox("Highlight MLP Misclassified", value=True)

    space_key = "hidden" if "Hidden-Layer" in view_mode else "pixel"
    coords = npz["test_hid_pca"] if space_key == "hidden" else npz["test_pix_pca"]
    var_ratio = unsup["hidden_explained_var"] if space_key == "hidden" else unsup["pixel_explained_var"]
    clust_info = unsup["clustering"][space_key][str(k_clusters)]
    cluster_labels = np.array(clust_info["labels"])
    y_test = npz["y_test"]

    other_key = "pixel" if space_key == "hidden" else "hidden"
    other_k3 = unsup["clustering"][other_key][str(k_clusters)]

    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Adjusted Rand Index (ARI)",
        f"{clust_info['ari']:.3f}",
        f"{clust_info['ari'] - other_k3['ari']:+.3f} vs {'pixels' if space_key == 'hidden' else 'hidden'}",
    )
    m2.metric(
        "Unsupervised Cluster Purity",
        f"{clust_info['purity']*100:.1f}%",
        f"{(clust_info['purity'] - other_k3['purity'])*100:+.1f}% vs {'pixels' if space_key == 'hidden' else 'hidden'}",
    )
    m3.metric("Silhouette Score", f"{clust_info['silhouette']:.3f}", f"k = {k_clusters} clusters")
    m4.metric(
        "Variance in Top 2 / 10 PCs",
        f"{sum(var_ratio[:2])*100:.1f}% / {sum(var_ratio[:10])*100:.1f}%",
        "PCA compression",
    )

    # 2D PCA Scatter & Scree Plot Side-by-Side
    p_left, p_right = st.columns([1.35, 1.0])
    with p_left:
        plot_df = pd.DataFrame({
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "True Class": [IDX_TO_CLASS[int(y)] for y in y_test],
            "Cluster": [f"Cluster {c}" for c in cluster_labels],
            "Filename": [m["filename"] for m in data["test_metadata"]],
            "MLP Pred": [m["tuned_pred"] for m in data["test_metadata"]],
            "Error": ["Misclassified" if m["tuned_pred"] != m["true_label"] else "Correct" for m in data["test_metadata"]],
        })
        if color_by == "True Ripeness Class":
            fig_pca = px.scatter(
                plot_df, x="PC1", y="PC2", color="True Class",
                color_discrete_map=CLASS_COLORS,
                hover_data=["Filename", "Cluster", "MLP Pred"],
                title=f"2D PCA Projection ({view_mode.split(' (')[0]})",
                labels={"PC1": f"PC1 ({var_ratio[0]*100:.1f}% var)", "PC2": f"PC2 ({var_ratio[1]*100:.1f}% var)"},
            )
        else:
            fig_pca = px.scatter(
                plot_df, x="PC1", y="PC2", color="Cluster",
                hover_data=["Filename", "True Class", "MLP Pred"],
                title=f"2D PCA Projection — Unsupervised K-Means (k={k_clusters})",
                labels={"PC1": f"PC1 ({var_ratio[0]*100:.1f}% var)", "PC2": f"PC2 ({var_ratio[1]*100:.1f}% var)"},
            )
        if show_errors:
            err_df = plot_df[plot_df["Error"] == "Misclassified"]
            fig_pca.add_trace(
                go.Scatter(
                    x=err_df["PC1"], y=err_df["PC2"], mode="markers",
                    name="MLP Misclassified",
                    marker=dict(symbol="x", size=9, color="black", line=dict(width=1)),
                    hovertext=err_df["Filename"] + " (True: " + err_df["True Class"] + ", Pred: " + err_df["MLP Pred"] + ")",
                )
            )
        fig_pca.update_layout(height=420, margin=dict(t=45, b=20))
        st.plotly_chart(fig_pca, width="stretch")

    with p_right:
        # Scree Plot + Cluster Composition Tabs
        tab_comp, tab_scree = st.tabs(["Cluster Composition", "PCA Scree Plot"])
        with tab_comp:
            comp_rows = []
            for c_obj in clust_info["composition"]:
                for cls in CLASS_NAMES:
                    comp_rows.append({
                        "Cluster": f"Cluster {c_obj['cluster_id']} (n={c_obj['size']})",
                        "True Class": cls,
                        "Images": c_obj["class_counts"][cls],
                    })
            fig_comp = px.bar(
                pd.DataFrame(comp_rows),
                x="Cluster", y="Images", color="True Class",
                color_discrete_map=CLASS_COLORS, barmode="stack",
                title=f"True Ripeness Breakdown Inside Each Unsupervised Cluster (k={k_clusters})",
            )
            fig_comp.update_layout(height=360, margin=dict(t=45, b=20))
            st.plotly_chart(fig_comp, width="stretch")

        with tab_scree:
            pcs = list(range(1, 21))
            scree_df = pd.DataFrame({
                "PC": pcs * 2,
                "Cumulative Variance (%)": (
                    list(np.cumsum(unsup["pixel_explained_var"]) * 100)
                    + list(np.cumsum(unsup["hidden_explained_var"]) * 100)
                ),
                "Space": ["Raw Pixels"] * 20 + ["MLP Hidden Layer"] * 20,
            })
            fig_scree = px.line(
                scree_df, x="PC", y="Cumulative Variance (%)", color="Space", markers=True,
                color_discrete_map={"Raw Pixels": "#546E7A", "MLP Hidden Layer": "#E65100"},
                title="Cumulative Variance Explained (Pixels vs. Hidden Layer)",
            )
            fig_scree.update_layout(height=360, margin=dict(t=45, b=20))
            st.plotly_chart(fig_scree, width="stretch")

    # Plain-Language Stakeholder Interpretation
    if space_key == "hidden":
        st.markdown(
            """
            <div class="callout-box">
            <strong>What Hidden-Layer Clustering Reveals for Plantations:</strong> Without ever seeing class labels
            during K-Means, the neural network's hidden layer organizes fruit into clean biological phenotypes
            (at <code>k=3</code>: a <strong>~90%-pure Overripe cluster</strong>, a <strong>~79%-pure Unripe cluster</strong>,
            and a <strong>transitional Ripe/Overripe cluster</strong> where most model errors reside—boosting ARI more than
            <strong>3× over raw pixels</strong>). <em>How stakeholders can act:</em> Use cluster membership and prediction
            confidence together to flag bunches falling in the transitional cluster for quick human verification at the mill ramp.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="warn-box">
            <strong>Why Raw Pixels Struggle Without a Neural Network:</strong> In raw pixel space, PCA and K-Means group
            photos primarily by <em>overall illumination and background brightness</em> rather than fruit ripeness
            (<code>k=3 ARI = 0.093, Purity = 51.8%</code>). Switching to the <strong>MLP Hidden-Layer view</strong> above
            shows how the trained dense layers filter out background lighting noise to isolate ripeness colour structure!
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Example Images per Cluster (Required Content for Page 5!)
    st.subheader(f"Representative Example Images per Cluster (k = {k_clusters})")
    for c_obj in clust_info["composition"]:
        cid = c_obj["cluster_id"]
        member_idx = np.where(cluster_labels == cid)[0]
        if len(member_idx) == 0:
            continue
        dom_cls = c_obj["dominant_class"]
        dom_pct = 100.0 * c_obj["class_counts"][dom_cls] / max(c_obj["size"], 1)
        centroid = coords[member_idx, :2].mean(axis=0)
        dists = np.linalg.norm(coords[member_idx, :2] - centroid, axis=1)
        rep_indices = member_idx[np.argsort(dists)[:4]]

        st.markdown(
            f"**Cluster {cid}** — `n = {c_obj['size']}` images | Dominant: **{dom_cls}** ({dom_pct:.0f}% pure) | "
            f"Mix: Unripe {c_obj['class_counts']['Unripe']}, Ripe {c_obj['class_counts']['Ripe']}, Overripe {c_obj['class_counts']['Overripe']}"
        )
        cols = st.columns(4)
        for col, pos in zip(cols, rep_indices):
            meta = data["test_metadata"][int(pos)]
            img_path = ARTIFACTS_DIR / meta["thumb"]
            if img_path.exists():
                col.image(
                    str(img_path),
                    caption=f"True: {meta['true_label']} | Pred: {meta['tuned_pred']}",
                    width="stretch",
                )


# ==============================================================================
# STORY PAGE 6: RECOMMENDATION & "TRY IT" LIVE INFERENCE
# ==============================================================================
def page_recommendation(data: Dict[str, Any]) -> None:
    render_banner(
        "6. Recommendation & Live Ripeness Predictor",
        "Evidence-based roadmap for Malaysian palm oil estates—plus a live 'Try It' panel powered by our saved PyTorch neural network.",
    )

    tuned_cv = data["model_comparison"]["Tuned Regularized Dense MLP"]["cv"]
    tuned_test = data["model_comparison"]["Tuned Regularized Dense MLP"]["test"]
    lr_cv = data["model_comparison"]["Baseline: Multinomial Logistic Regression"]["cv"]
    unreg_test = data["model_comparison"]["Unregularized Dense MLP (512-256)"]["test"]
    unsup_h = data["unsupervised"]["clustering"]["hidden"]["3"]
    unsup_p = data["unsupervised"]["clustering"]["pixel"]["3"]

    # Executive Findings & Actionable Recommendations
    rec_left, rec_right = st.columns([1.2, 1.0], gap="large")
    with rec_left:
        st.subheader("Executive Summary & Recommendation")
        st.markdown(
            f"""
            **Should KLK, IOI, SDG Guthrie, JPG, and Hap Seng deploy this model?**
            **Yes—as a Phase-1 Human-in-the-Loop Triage Tool**, backed by four quantified findings:

            1. **Clear Gain Over Linear Baselines:** Our Tuned Regularized Dense MLP achieves
               **{tuned_cv['accuracy_mean']*100:.2f}% ± {tuned_cv['accuracy_std']*100:.2f}%** 5-fold CV accuracy
               (**{tuned_cv['macro_f1_mean']*100:.2f}%** Macro-F1) and **{tuned_test['accuracy']*100:.2f}%** held-out
               test accuracy—beating Multinomial Logistic Regression by **+{(tuned_cv['accuracy_mean']-lr_cv['accuracy_mean'])*100:.2f}%** on CV.
            2. **Strong Protection Against Costly Unripe Cutting:** Reaches **{tuned_test['per_class']['Unripe']['recall']*100:.1f}%**
               recall and **{tuned_test['per_class']['Unripe']['precision']*100:.1f}%** precision on *Unripe* bunches,
               with `<3%` extreme *Unripe → Overripe* errors.
            3. **Calibrated Confidence Scores:** Regularization (Dropout `0.4`, AdamW L2 `2e-2`, Early Stopping) slashed
               test cross-entropy loss by **{(1 - tuned_test['cross_entropy_loss']/unreg_test['cross_entropy_loss'])*100:.1f}%**
               (`{unreg_test['cross_entropy_loss']:.3f} → {tuned_test['cross_entropy_loss']:.3f}`), enabling reliable confidence gating.
            4. **Clear Boundary Identification:** Hidden-layer clustering boosted ARI **{unsup_h['ari']/max(unsup_p['ari'],1e-6):.1f}×**
               (`{unsup_p['ari']:.3f} → {unsup_h['ari']:.3f}`) and pinpointed *Ripe ↔ Overripe* transition bunches for human review.
            """
        )

    with rec_right:
        st.subheader("Limitations & Phased Next Steps")
        st.markdown(
            """
            <div class="warn-box">
            <strong>Honest Limits to Communicate:</strong>
            <ul>
                <li><strong>Dense MLP Spatial Limit:</strong> Flattening 32×32 pixels discards local spatial textures,
                making subtle <em>Ripe vs. Overripe</em> loose-fruitlet cues harder to separate (69.3% Overripe recall).</li>
                <li><strong>Outdoor Lighting Variance:</strong> Harsh canopy shadows or direct sun glare still cause errors.</li>
                <li><strong>Three-Class Scope:</strong> MPOB grading standards include additional categories (e.g., Under-ripe, Empty Bunch).</li>
            </ul>
            </div>
            <div class="callout-box">
            <strong>Recommended Next Steps:</strong>
            <ol>
                <li><strong>Immediate Pilot (0–3 Months):</strong> Deploy confidence-gated mobile triage (auto-flag
                <code>&lt;70%</code> confidence predictions for supervisor check at collection ramps).</li>
                <li><strong>Phase 2 Upgrade (3–9 Months):</strong> Upgrade from Dense MLP to a lightweight edge CNN
                (MobileNetV3) trained on multi-estate Malaysian imagery with lighting augmentation.</li>
            </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # "Try It" Live Inference Panel (Required Interactive Element for Page 6!)
    st.subheader("🧪 Try It Live — Oil Palm Fruit Ripeness Predictor")
    st.markdown(
        "Upload any oil palm fruit photo **or** click a held-out test sample below to run live inference "
        "through our reloaded PyTorch model (`artifacts/best_mlp_model.pt`)."
    )

    model, scaler, img_size, ckpt_meta = load_saved_neural_network()

    up_col, demo_col = st.columns([1.15, 1.0], gap="large")
    selected_image = None
    image_source_caption = ""

    with up_col:
        uploaded = st.file_uploader(
            "Upload an oil palm fruit image (JPG / PNG / WEBP):",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            selected_image, _ = safe_open_rgb(Image.open(uploaded))
            image_source_caption = f"Uploaded file: {uploaded.name}"

    with demo_col:
        st.markdown("**Or select a held-out test sample (unseen during training):**")
        demo_samples = data["demo_samples"]
        demo_titles = ["-- Choose a held-out test sample --"] + [
            f"{d['title']} (True: {d['true_label']})" for d in demo_samples
        ]
        chosen_demo = st.selectbox("Quick-load demo image:", demo_titles, index=1 if uploaded is None else 0)
        if uploaded is None and chosen_demo != demo_titles[0]:
            demo_idx = demo_titles.index(chosen_demo) - 1
            demo_obj = demo_samples[demo_idx]
            demo_path = ARTIFACTS_DIR / demo_obj["path"]
            if demo_path.exists():
                selected_image, _ = safe_open_rgb(demo_path)
                image_source_caption = f"Held-out Test Image: {demo_obj['filename']} (Ground Truth: {demo_obj['true_label']})"

    if selected_image is not None:
        # Run exact same single reusable preprocessing function + reloaded PyTorch Dense MLP
        x_vec = preprocess_image(selected_image, img_size=img_size, flatten=True, assume_rgb=True)[None, :]
        preds, probs, _ = predict_mlp(model, scaler, x_vec)
        pred_idx = int(preds[0])
        pred_cls = IDX_TO_CLASS[pred_idx]
        conf = float(probs[0][pred_idx])
        action = HARVEST_ACTIONS[pred_cls]

        res_img, res_out = st.columns([0.9, 1.3], gap="large")
        with res_img:
            st.image(selected_image, caption=image_source_caption, width="stretch")
            st.caption(f"Preprocessed via `preprocess_image()` → {img_size[0]}×{img_size[1]} RGB ({img_size[0]*img_size[1]*3:,} features)")

        with res_out:
            st.markdown(
                f"""
                <div style="background:{action['bg']};border-left:6px solid {action['color']};
                            padding:1rem 1.25rem;border-radius:0 10px 10px 0;margin-bottom:0.8rem;">
                    <div style="font-size:0.85rem;font-weight:700;color:{action['color']};letter-spacing:0.04em;">
                        {action['badge']}
                    </div>
                    <div style="font-size:1.75rem;font-weight:800;color:#212121;margin:0.15rem 0;">
                        Predicted: {pred_cls} ({conf*100:.1f}% Confidence)
                    </div>
                    <div style="font-size:0.95rem;color:#37474F;">{action['advice']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if conf < 0.70:
                st.warning(
                    "⚠️ **Confidence below 70% triage threshold:** Route this bunch for rapid human "
                    "supervisor verification (likely a transitional ripeness stage or challenging lighting)."
                )

            prob_df = pd.DataFrame({
                "Ripeness Class": CLASS_NAMES,
                "Probability (%)": [round(float(p) * 100, 2) for p in probs[0]],
            })
            fig_prob = px.bar(
                prob_df,
                x="Probability (%)",
                y="Ripeness Class",
                orientation="h",
                text="Probability (%)",
                color="Ripeness Class",
                color_discrete_map=CLASS_COLORS,
                title="Calibrated Softmax Class Probabilities",
            )
            fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_prob.update_layout(
                xaxis_range=[0, 112],
                showlegend=False,
                height=250,
                margin=dict(t=40, b=10, l=10, r=20),
            )
            st.plotly_chart(fig_prob, width="stretch")


# ==============================================================================
# MAIN APPLICATION ROUTER & SIDEBAR
# ==============================================================================
def main() -> None:
    data = load_precomputed_results()
    npz = load_embeddings_npz()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = STORY_PAGES[0]

    with st.sidebar:
        st.markdown("## 🌴 SunwayOilPalmers")
        st.caption("Group 6 • BAI1033 Final Project\nSunway University (Sep 2026)")
        st.divider()

        st.markdown("**Story Page Navigation**")
        selected_page = st.radio(
            "Walk through in presentation order:",
            STORY_PAGES,
            index=STORY_PAGES.index(st.session_state["nav_page"]),
            key="sidebar_radio",
        )
        st.session_state["nav_page"] = selected_page

        st.divider()
        st.markdown("**Model Status**")
        st.success("PyTorch Dense MLP Loaded (`256→128→3`)")
        st.caption(
            f"Reload Verified: `{data['project']['reload_verified']}`\n"
            f"Seed: `{data['project']['seed']}` | Input: `32×32 RGB`"
        )
        st.markdown("**Team Members**")
        for m in data["project"]["members"]:
            st.caption(f"• {m['name']} ({m['id']})")

    page_idx = STORY_PAGES.index(selected_page)
    if page_idx == 0:
        page_problem_and_stakeholder(data)
    elif page_idx == 1:
        page_data(data)
    elif page_idx == 2:
        page_models(data)
    elif page_idx == 3:
        page_diagnosis(data)
    elif page_idx == 4:
        page_insights(data, npz)
    elif page_idx == 5:
        page_recommendation(data)

    render_page_nav_footer(page_idx)


if __name__ == "__main__":
    main()
