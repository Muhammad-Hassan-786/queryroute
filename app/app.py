"""QueryRoute: Banking Customer Query Intent Classification & Support Queue Router."""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
REPORT_DIR = BASE_DIR / "report"
FIGURES_DIR = REPORT_DIR / "figures"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predictor import QueryRoutePredictor  # noqa: E402
from routing import DEFAULT_CONFIDENCE_THRESHOLD, INTENT_TO_QUEUE, QUEUE_SLA  # noqa: E402

st.set_page_config(
    page_title="QueryRoute | Banking Intent Router",
    page_icon="🏦",
    layout="wide",
)

EXAMPLE_QUERIES = [
    ("Card Delivery", "I ordered my physical card two weeks ago and it still has not arrived."),
    ("Fraud / Compromised", "There is a transaction on my account that I did not make."),
    ("Extra Fee", "Why was I charged an extra fee when paying with my card abroad?"),
    ("Pending Transfer", "My bank transfer has been pending since yesterday, when will it clear?"),
    ("Identity Check", "The app keeps rejecting my passport photo when verifying my identity."),
    ("ATM Cash Issue", "The ATM only gave me half of the cash I requested."),
    ("Ambiguous Query", "I lost something on the train and need urgent help with my account."),
]


def format_intent(intent: str) -> str:
    """Convert snake_case BANKING77 label into readable Title Case."""
    return intent.replace("_", " ").rstrip("?").title()


@st.cache_resource
def load_predictor() -> QueryRoutePredictor:
    """Load the MiniLM encoder + Logistic Regression bundle once per server session."""
    return QueryRoutePredictor()


@st.cache_data
def load_report_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load saved validation/test evaluation CSVs from report/."""
    comp = pd.read_csv(REPORT_DIR / "model_comparison.csv")
    per_class = pd.read_csv(REPORT_DIR / "final_minilm_test_per_class.csv")
    confused = pd.read_csv(REPORT_DIR / "final_minilm_test_confused_pairs.csv")
    return comp, per_class, confused


def render_sidebar(predictor: QueryRoutePredictor) -> float:
    """Render the How It Works sidebar and confidence threshold control."""
    with st.sidebar:
        st.header("How QueryRoute Works")
        st.markdown(
            """
            **Pipeline:**
            1. **Minimal Cleaning:** Lowercase & whitespace normalization (preserving negations and context).
            2. **Semantic Encoding:** `all-MiniLM-L6-v2` maps the query to a 384-dimensional normalized vector.
            3. **Intent Classification:** Tuned Multinomial Logistic Regression predicts across **77 banking intents**.
            4. **Queue Routing:** Maps the predicted intent to **5 support desks**, or escalates to **Manual Triage** if confidence is low.
            """
        )
        st.divider()
        threshold = st.slider(
            "Low-Confidence Triage Threshold",
            min_value=0.15,
            max_value=0.75,
            value=float(DEFAULT_CONFIDENCE_THRESHOLD),
            step=0.05,
            help="Predictions below this probability are flagged and routed to Manual Triage.",
        )
        st.divider()
        test_acc = predictor.test_metrics.get("accuracy")
        test_f1 = predictor.test_metrics.get("macro_f1")
        st.caption(
            f"**Active Model:** `{predictor.model_name}`\n\n"
            f"**Held-Out Test Accuracy:** `{test_acc:.4f}` | **Macro-F1:** `{test_f1:.4f}`"
            if test_acc is not None and test_f1 is not None
            else f"**Active Model:** `{predictor.model_name}`"
        )
    return threshold


def render_router_tab(predictor: QueryRoutePredictor, threshold: float) -> None:
    """Render the interactive query prediction and routing flow."""
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = EXAMPLE_QUERIES[0][1]
    if "run_prediction" not in st.session_state:
        st.session_state["run_prediction"] = False

    st.subheader("Try Example Customer Queries")
    cols = st.columns(len(EXAMPLE_QUERIES))
    for col, (label, sample_text) in zip(cols, EXAMPLE_QUERIES):
        if col.button(label, key=f"ex_{label}", width="stretch"):
            st.session_state["query_input"] = sample_text
            st.session_state["run_prediction"] = True

    with st.form("query_form"):
        query_text = st.text_area(
            "Enter a customer banking query:",
            key="query_input",
            height=90,
            placeholder="e.g., My card was declined at a store even though I have enough balance.",
        )
        submitted = st.form_submit_button("Predict Intent & Route Query", type="primary")

    if submitted or st.session_state.get("run_prediction", False):
        st.session_state["run_prediction"] = False
        cleaned = query_text.strip()
        if not cleaned:
            st.warning("Please enter a customer query before running prediction.")
            return

        result = predictor.predict(cleaned, top_k=3, confidence_threshold=threshold)

        if result.is_low_confidence:
            st.warning(
                f"Low confidence ({result.confidence:.1%} < {threshold:.0%} threshold). "
                "Routed to **Manual Triage (Low Confidence)** for human review—inspect the top 3 candidates below."
            )
        else:
            st.success(f"Routed to **{result.support_queue}** ({result.sla_priority}).")

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Intent", format_intent(result.predicted_intent), delta=result.predicted_intent, delta_color="off")
        m2.metric("Confidence", f"{result.confidence:.1%}")
        m3.metric("Support Queue", result.support_queue, delta=result.sla_priority, delta_color="off")

        st.progress(min(max(result.confidence, 0.0), 1.0))

        st.subheader("Top-3 Intent Candidates")
        top_df = pd.DataFrame(
            [
                {
                    "Intent": format_intent(intent),
                    "Raw Label": intent,
                    "Support Queue": INTENT_TO_QUEUE.get(intent, "Manual Triage"),
                    "Confidence": prob,
                    "Confidence (%)": f"{prob:.1%}",
                }
                for intent, prob in result.top_k
            ]
        )

        chart = (
            alt.Chart(top_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Confidence:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Intent:N", sort="-x", title=None),
                color=alt.Color("Support Queue:N", legend=alt.Legend(orient="bottom")),
                tooltip=["Intent", "Raw Label", "Support Queue", "Confidence (%)"],
            )
            .properties(height=180)
        )
        st.altair_chart(chart, width="stretch")
        st.dataframe(top_df[["Intent", "Raw Label", "Support Queue", "Confidence (%)"]], width="stretch", hide_index=True)


def render_performance_tab() -> None:
    """Render saved model comparison metrics, confusion matrix, and error breakdown."""
    comp_df, per_class_df, confused_df = load_report_tables()

    st.subheader("Model Comparison (Validation & Held-Out Test)")
    st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    val_chart = FIGURES_DIR / "model_comparison_val.png"
    test_cm = FIGURES_DIR / "final_minilm_test_confusion_matrix.png"
    with c1:
        if val_chart.exists():
            st.image(str(val_chart), caption="Validation Comparison: TF-IDF Baselines vs. MiniLM Embeddings", width="stretch")
    with c2:
        if test_cm.exists():
            st.image(str(test_cm), caption="Held-Out Test Confusion Matrix (all-MiniLM-L6-v2 + Logistic Regression)", width="stretch")

    st.subheader("Held-Out Test Error Insights")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**10 Lowest-F1 Intents (Test Set)**")
        st.dataframe(per_class_df.head(10), width="stretch", hide_index=True)
    with e2:
        st.markdown("**Top 10 Confused Intent Pairs (Test Set)**")
        st.dataframe(confused_df.head(10), width="stretch", hide_index=True)


def render_queues_tab() -> None:
    """Display the 77-intent to banking support queue routing directory."""
    st.subheader("Operational Support Queue Mapping (77 BANKING77 Intents)")
    rows = [
        {
            "Intent Label": intent,
            "Readable Name": format_intent(intent),
            "Support Queue": queue,
            "SLA Priority": QUEUE_SLA[queue],
        }
        for intent, queue in sorted(INTENT_TO_QUEUE.items())
    ]
    df = pd.DataFrame(rows)
    selected_queue = st.selectbox("Filter by Support Queue", ["All Queues"] + sorted(df["Support Queue"].unique().tolist()))
    if selected_queue != "All Queues":
        df = df[df["Support Queue"] == selected_queue]
    st.caption(f"Showing {len(df)} intents")
    st.dataframe(df, width="stretch", hide_index=True)


def main() -> None:
    st.title("QueryRoute: Intelligent Banking Query Router")
    st.caption("AI2002 Semester Project (Path A) — BANKING77 Intent Classification with `all-MiniLM-L6-v2` + Logistic Regression")

    predictor = load_predictor()
    threshold = render_sidebar(predictor)

    tab_router, tab_perf, tab_queues = st.tabs(
        ["Live Query Router", "Model Performance", "Support Queues (77 Intents)"]
    )
    with tab_router:
        render_router_tab(predictor, threshold)
    with tab_perf:
        render_performance_tab()
    with tab_queues:
        render_queues_tab()


if __name__ == "__main__":
    main()
