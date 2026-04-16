"""
Stage 5 — Streamlit Dashboard (FIXED)
"""

import json
import random
import statistics
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="FinBench — Fintech LLM Evaluation",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace !important; }
.stTabs [data-baseweb="tab"] { font-family: 'IBM Plex Mono', monospace; font-size: 13px; }
</style>
""", unsafe_allow_html=True)

RESULTS_DIR = Path("results")

TASK_EMOJIS = {}

STRATEGY_COLORS = {
    "zero_shot": "#60a5fa",
    "few_shot": "#a78bfa",
    "chain_of_thought": "#34d399",
    "role_prompted": "#fbbf24",
}

STRATEGY_LABELS = {
    "zero_shot": "Zero-Shot",
    "few_shot": "Few-Shot",
    "chain_of_thought": "Chain-of-Thought",
    "role_prompted": "Role-Prompted",
}


def generate_demo_data() -> dict:
    random.seed(42)
    tasks = ["loan_eligibility", "emi_calculation", "insurance_simplification", "fraud_reasoning", "credit_score"]
    models = ["gemini-1.5-flash", "llama-3.1-8b-instant", "llama-3.3-70b-versatile"]
    model_display = {
        "gemini-1.5-flash": "Gemini 1.5 Flash",
        "llama-3.1-8b-instant": "Llama 3.1 8B",
        "llama-3.3-70b-versatile": "Llama 3.3 70B",
    }
    strategies = ["zero_shot", "few_shot", "chain_of_thought", "role_prompted"]
    model_profiles = {
        "gemini-1.5-flash":        {"base": 0.72, "variance": 0.06},
        "llama-3.1-8b-instant":    {"base": 0.63, "variance": 0.08},
        "llama-3.3-70b-versatile": {"base": 0.68, "variance": 0.07},
    }
    strategy_boosts   = {"zero_shot": 0.0, "few_shot": 0.04, "chain_of_thought": 0.07, "role_prompted": 0.09}
    task_difficulty   = {"loan_eligibility": 0.0, "emi_calculation": -0.05, "insurance_simplification": 0.03,
                         "fraud_reasoning": 0.02, "credit_score": 0.01}
    raw_results = []
    for task in tasks:
        for case_idx in range(17):
            for model in models:
                for strategy in strategies:
                    p = model_profiles[model]
                    base = p["base"] + strategy_boosts[strategy] + task_difficulty[task] + random.gauss(0, p["variance"])
                    raw_results.append({
                        "task": task, "case_index": case_idx,
                        "model": model, "model_display": model_display[model], "strategy": strategy,
                        "input": f"[Demo] Test case {case_idx+1} for {task.replace('_',' ')}",
                        "reference": f"[Demo] Reference answer for case {case_idx+1}",
                        "response": f"[Demo] LLM response from {model_display[model]} using {strategy}",
                        "faithfulness_score": round(max(0.2, min(0.98, base + random.gauss(0, 0.03))), 3),
                        "hallucination_risk":  round(max(0.02, min(0.6, 0.3 - base*0.25 + random.gauss(0, 0.05))), 3),
                        "composite_score":     round(max(0.2, min(0.98, base)), 3),
                        "uncertainty_score":   round(random.uniform(0.3, 0.9), 3),
                        "grounding_score":     round(random.uniform(0.2, 0.8), 3),
                        "sensitivity_score":   round(max(0.1, min(0.9, 0.4 + random.gauss(0, 0.12))), 3),
                        "hallucination_flags": [],
                    })
    return {"metadata": {"demo_mode": True}, "raw_results": raw_results, "failure_examples": []}


@st.cache_data
def load_data() -> tuple[pd.DataFrame, list, bool]:
    """
    Returns (df_raw, failure_examples, is_demo).
    Leaderboard is always rebuilt from df_raw so it works with any result file.
    """
    result_files = sorted(RESULTS_DIR.glob("eval_*.json"), reverse=True) if RESULTS_DIR.exists() else []

    if result_files:
        with open(result_files[0]) as f:
            data = json.load(f)
        raw = data.get("raw_results", [])
        failures = data.get("failure_examples", [])
        is_demo = False
    else:
        data = generate_demo_data()
        raw = data["raw_results"]
        failures = []
        is_demo = True

    if not raw:
        return pd.DataFrame(), [], is_demo

    df = pd.DataFrame(raw)

    # Ensure model_display column exists (derive from model id if missing)
    if "model_display" not in df.columns:
        df["model_display"] = df["model"]

    # Ensure all score columns exist
    for col in ["composite_score", "faithfulness_score", "hallucination_risk",
                "uncertainty_score", "grounding_score", "sensitivity_score"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df, failures, is_demo


# ── Load everything ──────────────────────────────────────────────────────────
df_raw, failures, is_demo = load_data()


def build_leaderboard(df: pd.DataFrame) -> list[dict]:
    """Always build leaderboard fresh from df so filters apply correctly."""
    if df.empty:
        return []
    agg = (
        df.groupby(["model", "model_display", "strategy"])
        .agg(
            composite_score   =("composite_score",    "mean"),
            faithfulness      =("faithfulness_score", "mean"),
            halluc_mean       =("hallucination_risk",  "mean"),
            sensitivity       =("sensitivity_score",   "mean"),
        )
        .reset_index()
    )
    agg["hallucination_safety"] = (1 - agg["halluc_mean"]).round(3)
    agg["composite_score"]      = agg["composite_score"].round(3)
    agg["faithfulness"]         = agg["faithfulness"].round(3)
    agg["sensitivity"]          = agg["sensitivity"].round(3)
    return agg.drop(columns=["halluc_mean"]).sort_values("composite_score", ascending=False).to_dict(orient="records")


# ── Header ────────────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.markdown("## FinBench")
    st.markdown("**Fintech LLM Evaluation & Prompt Optimization Harness**")
with col_badge:
    if is_demo:
        st.info("Demo Mode\n\nRun `python run_evaluation.py` with real API keys.")
    else:
        st.success(f"Live Results\n\n{len(df_raw):,} evaluations loaded")

st.divider()

# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.markdown("### Filters")

all_models     = sorted(df_raw["model_display"].unique().tolist()) if not df_raw.empty else []
all_tasks      = sorted(df_raw["task"].unique().tolist())          if not df_raw.empty else []
all_strategies = sorted(df_raw["strategy"].unique().tolist())      if not df_raw.empty else []

selected_models     = st.sidebar.multiselect("Models",     all_models,     default=all_models)
selected_tasks      = st.sidebar.multiselect(
    "Tasks", all_tasks, default=all_tasks,
    format_func=lambda t: f"{TASK_EMOJIS.get(t,'')} {t.replace('_',' ').title()}")
selected_strategies = st.sidebar.multiselect(
    "Strategies", all_strategies, default=all_strategies,
    format_func=lambda s: STRATEGY_LABELS.get(s, s))

# ── Apply filters ─────────────────────────────────────────────────────────────
if not df_raw.empty:
    df = df_raw[
        df_raw["model_display"].isin(selected_models) &
        df_raw["task"].isin(selected_tasks) &
        df_raw["strategy"].isin(selected_strategies)
    ].copy()
else:
    df = df_raw.copy()

leaderboard = build_leaderboard(df)

# ── Top-level metrics ─────────────────────────────────────────────────────────
if not df.empty:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Evaluations",   f"{len(df):,}")
    c2.metric("Avg Composite Score", f"{df['composite_score'].mean():.3f}")
    c3.metric("Avg Faithfulness",    f"{df['faithfulness_score'].mean():.3f}")
    avg_h = df["hallucination_risk"].mean()
    c4.metric("Halluc. Risk", f"{avg_h:.3f}", delta=f"{0.3 - avg_h:+.3f} vs baseline")
    if leaderboard:
        best = leaderboard[0]
        c5.metric("Best Combo",
                  best.get("model_display", best["model"])[:14],
                  delta=STRATEGY_LABELS.get(best["strategy"], best["strategy"]))

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Leaderboard", "Score Breakdown",
    "Prompt Strategy Analysis", "Failure Examples", "Sensitivity Analysis",
])

# ─── TAB 1: LEADERBOARD ───────────────────────────────────────────────────────
with tab1:
    st.markdown("### Overall Leaderboard — Model × Prompt Strategy")
    st.caption("Ranked by composite score (50% faithfulness + 30% hallucination safety + 20% calibration)")

    if leaderboard:
        lb_df = pd.DataFrame(leaderboard)
        lb_df = lb_df.sort_values("composite_score", ascending=False).reset_index(drop=True)
        lb_df.index += 1

        display_df = lb_df.rename(columns={
            "model_display":       "Model",
            "strategy":            "Strategy",
            "composite_score":     "Composite ↑",
            "faithfulness":        "Faithfulness ↑",
            "hallucination_safety":"Halluc. Safety ↑",
            "sensitivity":         "Sensitivity",
        })
        display_df["Strategy"] = display_df["Strategy"].map(STRATEGY_LABELS).fillna(display_df["Strategy"])
        show_cols = ["Model", "Strategy", "Composite ↑", "Faithfulness ↑", "Halluc. Safety ↑", "Sensitivity"]
        display_df = display_df[[c for c in show_cols if c in display_df.columns]]

        st.dataframe(
            display_df.style
                .background_gradient(subset=["Composite ↑"],     cmap="RdYlGn", vmin=0.3, vmax=0.95)
                .background_gradient(subset=["Faithfulness ↑"],  cmap="Blues",  vmin=0.3, vmax=0.95)
                .background_gradient(subset=["Halluc. Safety ↑"],cmap="RdYlGn", vmin=0.3, vmax=0.95)
                .format({"Composite ↑": "{:.3f}", "Faithfulness ↑": "{:.3f}",
                         "Halluc. Safety ↑": "{:.3f}", "Sensitivity": "{:.3f}"}),
            use_container_width=True, height=460,
        )

        st.markdown("#### Composite Score Comparison")
        fig = go.Figure()
        for strategy in all_strategies:
            sub = lb_df[lb_df["strategy"] == strategy]
            if sub.empty:
                continue
            fig.add_trace(go.Bar(
                name=STRATEGY_LABELS.get(strategy, strategy),
                x=sub["model_display"],
                y=sub["composite_score"],
                marker_color=STRATEGY_COLORS.get(strategy, "#888"),
                text=sub["composite_score"].round(3),
                textposition="outside",
            ))
        fig.update_layout(
            barmode="group",
            plot_bgcolor="#0f1117", paper_bgcolor="#0f1117", font_color="#e2e8f0",
            xaxis=dict(gridcolor="#2d2d2d"),
            yaxis=dict(gridcolor="#2d2d2d", range=[0, 1.1], title="Composite Score"),
            legend=dict(bgcolor="#1a1a2e"),
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data matches the current filters. Try selecting more models or strategies in the sidebar.")

# ─── TAB 2: SCORE BREAKDOWN ───────────────────────────────────────────────────
with tab2:
    st.markdown("### Score Breakdown by Task")
    if not df.empty:
        task_model = (
            df.groupby(["task", "model_display"])
            .agg(composite=("composite_score","mean"),
                 faithfulness=("faithfulness_score","mean"),
                 halluc_risk=("hallucination_risk","mean"))
            .round(3).reset_index()
        )
        for metric_col, metric_name, cscale in [
            ("composite",    "Composite Score",             "RdYlGn"),
            ("faithfulness", "Faithfulness (BERTScore)",    "Blues"),
            ("halluc_risk",  "Hallucination Risk (lower=better)", "RdYlGn_r"),
        ]:
            pivot = task_model.pivot(index="model_display", columns="task", values=metric_col)
            pivot.columns = [f"{TASK_EMOJIS.get(c,'')} {c.replace('_',' ').title()}" for c in pivot.columns]
            fig = px.imshow(pivot, text_auto=".3f", color_continuous_scale=cscale,
                            zmin=0.0, zmax=1.0, title=metric_name, aspect="auto")
            fig.update_layout(plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
                              font_color="#e2e8f0", height=230, margin=dict(t=40,b=10))
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data to display. Adjust sidebar filters.")

# ─── TAB 3: PROMPT STRATEGY ANALYSIS ─────────────────────────────────────────
with tab3:
    st.markdown("### Prompt Strategy Performance")
    if not df.empty:
        strategy_task = (
            df.groupby(["strategy","task"])
            .agg(composite=("composite_score","mean"))
            .round(3).reset_index()
        )
        best_per_task = strategy_task.loc[strategy_task.groupby("task")["composite"].idxmax()]

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Best Strategy per Task")
            for _, row in best_per_task.iterrows():
                label  = f"{TASK_EMOJIS.get(row['task'],'')} {row['task'].replace('_',' ').title()}"
                slabel = STRATEGY_LABELS.get(row['strategy'], row['strategy'])
                color  = STRATEGY_COLORS.get(row['strategy'], '#888')
                st.markdown(
                    f"**{label}**  \n"
                    f"<span style='color:{color};font-weight:600;'>{slabel}</span>"
                    f" — score: `{row['composite']:.3f}`",
                    unsafe_allow_html=True)
                st.divider()

        with col_b:
            st.markdown("#### Strategy Radar")
            if "uncertainty_score" in df.columns and "grounding_score" in df.columns:
                s_overall = (
                    df.groupby("strategy")
                    .agg(composite=("composite_score","mean"),
                         faithfulness=("faithfulness_score","mean"),
                         halluc_safety=("hallucination_risk", lambda x: 1-x.mean()),
                         uncertainty=("uncertainty_score","mean"),
                         grounding=("grounding_score","mean"))
                    .reset_index()
                )
                cats = ["Composite","Faithfulness","Halluc. Safety","Uncertainty","Grounding"]
                fig = go.Figure()
                for _, row in s_overall.iterrows():
                    vals = [row["composite"], row["faithfulness"], row["halluc_safety"],
                            row["uncertainty"], row["grounding"]]
                    fig.add_trace(go.Scatterpolar(
                        r=vals+[vals[0]], theta=cats+[cats[0]], fill='toself',
                        name=STRATEGY_LABELS.get(row["strategy"], row["strategy"]),
                        line_color=STRATEGY_COLORS.get(row["strategy"],"#888"), opacity=0.7))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True,range=[0,1],gridcolor="#2d2d2d",color="#888"),
                               angularaxis=dict(gridcolor="#2d2d2d",color="#888"), bgcolor="#0f1117"),
                    plot_bgcolor="#0f1117", paper_bgcolor="#0f1117", font_color="#e2e8f0",
                    legend=dict(bgcolor="#1a1a2e"), height=380)
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Strategy Comparison Across Tasks")
        fig2 = px.line(
            strategy_task.assign(
                task_label=strategy_task["task"].apply(lambda t: f"{TASK_EMOJIS.get(t,'')} {t.replace('_',' ').title()}"),
                strategy_label=strategy_task["strategy"].map(STRATEGY_LABELS),
            ),
            x="task_label", y="composite", color="strategy_label", markers=True,
            color_discrete_map={v: STRATEGY_COLORS[k] for k,v in STRATEGY_LABELS.items()},
            labels={"composite":"Composite Score","task_label":"Task","strategy_label":"Strategy"},
        )
        fig2.update_layout(plot_bgcolor="#0f1117", paper_bgcolor="#0f1117", font_color="#e2e8f0",
                           xaxis=dict(gridcolor="#2d2d2d"), yaxis=dict(gridcolor="#2d2d2d",range=[0,1.0]),
                           height=360)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No data to display.")

# ─── TAB 4: FAILURE EXAMPLES ──────────────────────────────────────────────────
with tab4:
    st.markdown("### Worst-Performing Examples")
    st.caption("Examples with the lowest composite scores")

    # Build failure list from df if the JSON's failure_examples list is empty / missing
    if not failures and not df.empty:
        worst = df.nsmallest(20, "composite_score")
        failures = worst[[
            "task","model_display","strategy","input","response","reference",
            "composite_score","faithfulness_score","hallucination_flags"
            if "hallucination_flags" in df.columns else "composite_score"
        ]].rename(columns={"model_display":"model"}).to_dict(orient="records")

    if failures:
        fail_df = pd.DataFrame(failures)
        # normalise model column
        if "model_display" in fail_df.columns and "model" not in fail_df.columns:
            fail_df["model"] = fail_df["model_display"]

        # filter
        if selected_models and "model" in fail_df.columns:
            fail_df = fail_df[fail_df["model"].isin(selected_models)]
        if selected_tasks and "task" in fail_df.columns:
            fail_df = fail_df[fail_df["task"].isin(selected_tasks)]

        fail_df = fail_df.sort_values("composite_score").head(15)

        for _, row in fail_df.iterrows():
            score = row.get("composite_score", 0)
            with st.expander(
                f"{TASK_EMOJIS.get(row['task'],'')} {row['task'].replace('_',' ').title()} — "
                f"{row.get('model','?')} / {STRATEGY_LABELS.get(row.get('strategy',''),'?')} — "
                f"Score: {score:.3f}"
            ):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Input:**");   st.info(str(row.get("input","—"))[:400])
                    st.markdown("**Reference:**"); st.success(str(row.get("reference","—"))[:300])
                with c2:
                    st.markdown("**Response:**"); st.error(str(row.get("response","—"))[:500])
                    flags = row.get("hallucination_flags", [])
                    if flags:
                        st.warning(f"Flags: {', '.join(str(f) for f in flags)}")
                    m1, m2 = st.columns(2)
                    m1.metric("Composite",   f"{score:.3f}")
                    m2.metric("Faithfulness",f"{row.get('faithfulness_score',0):.3f}")
    else:
        st.info("No failure examples available.")

# ─── TAB 5: SENSITIVITY ANALYSIS ─────────────────────────────────────────────
with tab5:
    st.markdown("### Prompt Sensitivity Analysis")
    st.caption("Lower sensitivity = model gives consistent answers regardless of prompt style.")

    if not df.empty and "sensitivity_score" in df.columns:
        sens = df.dropna(subset=["sensitivity_score"])
        if not sens.empty:
            fig = px.box(sens, x="model_display", y="sensitivity_score", color="model_display",
                         labels={"sensitivity_score":"Sensitivity (0=stable, 1=volatile)","model_display":"Model"},
                         points="outliers")
            fig.update_layout(plot_bgcolor="#0f1117", paper_bgcolor="#0f1117", font_color="#e2e8f0",
                               xaxis=dict(gridcolor="#2d2d2d"), yaxis=dict(gridcolor="#2d2d2d"),
                               showlegend=False, height=360)
            st.plotly_chart(fig, use_container_width=True)

            scatter_df = (
                sens.groupby(["model_display","strategy"])
                .agg(sensitivity=("sensitivity_score","mean"), composite=("composite_score","mean"))
                .reset_index()
            )
            scatter_df["strategy_label"] = scatter_df["strategy"].map(STRATEGY_LABELS)
            fig2 = px.scatter(scatter_df, x="sensitivity", y="composite",
                              color="model_display", symbol="strategy_label", text="strategy_label",
                              labels={"sensitivity":"Avg Sensitivity","composite":"Avg Composite Score",
                                      "model_display":"Model","strategy_label":"Strategy"})
            fig2.update_traces(textposition="top center", marker=dict(size=10))
            fig2.update_layout(plot_bgcolor="#0f1117", paper_bgcolor="#0f1117", font_color="#e2e8f0",
                               xaxis=dict(gridcolor="#2d2d2d"), yaxis=dict(gridcolor="#2d2d2d"), height=420)
            st.plotly_chart(fig2, use_container_width=True)

            c1, c2 = st.columns(2)
            most_sens  = sens.groupby("task")["sensitivity_score"].mean().idxmax()
            least_sens = sens.groupby("task")["sensitivity_score"].mean().idxmin()
            c1.info(f"**Most sensitive task:** {TASK_EMOJIS.get(most_sens,'')} "
                    f"{most_sens.replace('_',' ').title()}\n\nPrompt engineering has high leverage here.")
            c2.success(f"**Most stable task:** {TASK_EMOJIS.get(least_sens,'')} "
                       f"{least_sens.replace('_',' ').title()}\n\nModel is consistent regardless of prompt style.")
    else:
        st.info("Sensitivity data not available in this result file.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center;color:#555;font-size:12px;font-family:IBM Plex Mono,monospace;'>"
    f"FinBench — Fintech LLM Evaluation Harness | "
    f"{'Demo Data' if is_demo else f'Live Results — {len(df_raw):,} evaluations'}"
    "</div>", unsafe_allow_html=True)