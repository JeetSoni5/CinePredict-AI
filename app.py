import json
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
)

from ml_pipeline import train_models, load_models, predict, dataset_summary, FEATURES, model_status

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "movie_dataset.csv"
MODELS = ROOT / "models"

st.set_page_config(page_title="CinePredict AI", page_icon="🎬", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Oswald:wght@400;500;600&display=swap');
.stApp{background:radial-gradient(circle at 80% 0%,#26344c 0%,#0c1320 38%,#070a11 80%);color:#f5f1e8}
h1,h2,h3{font-family:Oswald,sans-serif!important;letter-spacing:.4px}
h1{color:#e9bd69!important}
[data-testid="stSidebar"]{background:#0b111d;border-right:1px solid #2b3a51}
[data-testid="stMetric"]{background:linear-gradient(145deg,#19263a,#101725);border:1px solid #34445d;padding:15px;border-radius:14px}
[data-testid="stMetricValue"]{color:#f0c46f}
div.stButton>button,div.stDownloadButton>button{background:linear-gradient(90deg,#bd8431,#efc66f);color:#10131b;border:0;border-radius:9px;font-weight:700}
.block-container{padding-top:1.6rem;padding-bottom:2.5rem}
[data-testid="stCaptionContainer"]{color:#aab5c5}
</style>
""", unsafe_allow_html=True)


def load_metrics():
    path = MODELS / "metrics.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def inr(value):
    return f"INR {value:,.0f}"


def pdf_report(inputs, result):
    """Build a compact, print-friendly report. INR text avoids missing-glyph boxes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=17 * mm, leftMargin=17 * mm,
        topMargin=15 * mm, bottomMargin=15 * mm,
        title="CinePredict AI - Production Forecast",
        author="CinePredict AI",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="Brand", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=22, leading=25, textColor=colors.HexColor("#B88736"),
        alignment=TA_CENTER, spaceAfter=2,
    ))
    styles.add(ParagraphStyle(
        name="SubBrand", parent=styles["Normal"], fontSize=9,
        leading=12, textColor=colors.HexColor("#526071"),
        alignment=TA_CENTER, spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="SectionCP", parent=styles["Heading2"], fontSize=12,
        leading=15, textColor=colors.HexColor("#172337"),
        spaceBefore=9, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="SmallCP", parent=styles["BodyText"], fontSize=8,
        leading=11, textColor=colors.HexColor("#485465"),
    ))
    styles.add(ParagraphStyle(
        name="KpiLabel", parent=styles["Normal"], fontSize=8,
        textColor=colors.HexColor("#536174"), alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        name="KpiValue", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=13, leading=16, textColor=colors.HexColor("#172337"),
        alignment=TA_CENTER,
    ))

    metrics = load_metrics()
    story = [
        Paragraph("CINEPREDICT AI", styles["Brand"]),
        Paragraph("INDIAN CINEMA · PRODUCTION FORECAST", styles["SubBrand"]),
    ]

    details = [["GENRE", str(inputs.get("Genre", "—")), "RELEASE PERIOD", str(inputs.get("Release Period", "—"))],
               ["REMAKE", str(inputs.get("Whether Remake", "—")), "FRANCHISE", str(inputs.get("Whether Franchise", "—"))]]
    detail_table = Table(details, colWidths=[25*mm, 55*mm, 32*mm, 55*mm])
    detail_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F1F4F8")),
        ("TEXTCOLOR", (0,0), (0,-1), colors.HexColor("#6B7280")),
        ("TEXTCOLOR", (2,0), (2,-1), colors.HexColor("#6B7280")),
        ("FONTNAME", (0,0), (-1,-1), "Helvetica"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("LEFTPADDING", (0,0), (-1,-1), 7),
        ("RIGHTPADDING", (0,0), (-1,-1), 7),
        ("TOPPADDING", (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#D8DEE8")),
    ]))
    story += [detail_table, Paragraph("FORECAST SUMMARY", styles["SectionCP"])]

    kpis = [
        [Paragraph("PREDICTED PRODUCTION BUDGET", styles["KpiLabel"]),
         Paragraph("PREDICTED THEATRICAL REVENUE", styles["KpiLabel"]),
         Paragraph("REVENUE / BUDGET", styles["KpiLabel"])],
        [Paragraph(inr(result["budget"]), styles["KpiValue"]),
         Paragraph(inr(result["revenue"]), styles["KpiValue"]),
         Paragraph(f'{result["ratio"]:.2f}x', styles["KpiValue"])],
    ]
    kt = Table(kpis, colWidths=[56*mm, 56*mm, 55*mm], rowHeights=[9*mm, 13*mm])
    kt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F5F7FA")),
        ("BOX", (0,0), (-1,-1), .6, colors.HexColor("#D5DCE6")),
        ("INNERGRID", (0,0), (-1,-1), .4, colors.HexColor("#D5DCE6")),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]))
    story += [kt, Spacer(1, 4),
              Paragraph(f'<b>Revenue less production budget:</b> {inr(result["profit"])}', styles["SmallCP"]),
              Paragraph("This is a simple comparison, not producer profit or a return guarantee.", styles["SmallCP"]),
              Paragraph("ESTIMATED BUDGET BREAKDOWN", styles["SectionCP"])]

    breakdown_rows = [["Cost category", "Share", "Estimated allocation"]]
    shares = {
        "Cast & talent": 24, "Crew & operations": 18, "Locations & permissions": 12,
        "Equipment & technology": 13, "Art, costume & makeup": 10,
        "Transport & accommodation": 9, "Food & logistics": 6, "Contingency": 8,
    }
    for label, amount in result["breakdown"].items():
        breakdown_rows.append([label, f"{shares.get(label, 0)}%", inr(amount)])
    bt = Table(breakdown_rows, colWidths=[83*mm, 25*mm, 59*mm], repeatRows=1)
    bt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#19263A")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTNAME", (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("ALIGN", (1,1), (-1,-1), "RIGHT"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F4F6F9")]),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#D6DCE5")),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]))
    story += [bt, Paragraph("MODEL EVALUATION", styles["SectionCP"])]

    if metrics and metrics.get("models"):
        eval_rows = [["Target", "MAE (INR)", "RMSE (INR)", "R²"]]
        for key, label in (("budget", "Production budget"), ("revenue", "Theatrical revenue")):
            m = metrics["models"].get(key)
            if m:
                eval_rows.append([label, f'{m["mae_inr"]:,.0f}', f'{m["rmse_inr"]:,.0f}', f'{m["r2"]:.3f}'])
        et = Table(eval_rows, colWidths=[62*mm, 42*mm, 42*mm, 21*mm])
        et.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E8EDF4")),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTSIZE", (0,0), (-1,-1), 7.5),
            ("ALIGN", (1,1), (-1,-1), "RIGHT"),
            ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#D6DCE5")),
            ("TOPPADDING", (0,0), (-1,-1), 5),
            ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ]))
        story += [et, Paragraph(
            f'Evaluation uses a random 80/20 holdout split ({metrics.get("train_rows", "—")} training rows; '
            f'{metrics.get("test_rows", "—")} test rows). Results are indicative and may be optimistic '
            'when related films, directors or stars appear in both sets.', styles["SmallCP"])]
    else:
        story.append(Paragraph("Model evaluation metrics were not available when this report was generated.", styles["SmallCP"]))

    story += [Paragraph("IMPORTANT NOTES", styles["SectionCP"]), Paragraph(
        "Forecasts are estimates based on the supplied historical movie dataset. The budget breakdown is a "
        "planning allocation, not a separately trained model. Revenue is not producer share or net profit; "
        "marketing, distribution, taxes, financing and revenue-sharing are excluded. Shooting duration and "
        "production-delay predictions are not available because the dataset has no corresponding target records.",
        styles["SmallCP"]), Spacer(1, 7), Paragraph(
        f"Generated by CinePredict AI · {date.today().isoformat()} · For planning and academic demonstration only",
        ParagraphStyle("FooterCP", parent=styles["SmallCP"], alignment=TA_CENTER, textColor=colors.HexColor("#7B8492"))) ]

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


with st.sidebar:
    st.markdown("# 🎬 CinePredict AI")
    st.caption("INDIAN CINEMA · PRODUCTION ANALYTICS")
    page = st.radio("MENU", ["Prediction Studio", "What-if Simulator", "Model Lab", "Dataset Insights"])
    st.markdown("---")
    if model_status(MODELS):
        st.success("Budget & revenue models ready")
    else:
        st.warning("Models not trained yet")

st.title("CinePredict AI")
st.caption("Explore movie budget and theatrical revenue estimates from historical cinema data.")
st.markdown("---")

if not DATA.exists():
    st.error("Dataset not found. Confirm that data/movie_dataset.csv is included in the project.")
    st.stop()

df = pd.read_csv(DATA)


def form_inputs(key_prefix="movie"):
    c1, c2, c3 = st.columns(3)
    with c1:
        genre = st.selectbox("Genre", sorted(df["Genre"].dropna().astype(str).unique()), key=f"{key_prefix}_genre")
        release = st.selectbox("Release period", sorted(df["Release Period"].dropna().astype(str).unique()), key=f"{key_prefix}_release")
        remake = st.selectbox("Remake", ["No", "Yes"], key=f"{key_prefix}_remake")
        franchise = st.selectbox("Franchise", ["No", "Yes"], key=f"{key_prefix}_franchise")
    with c2:
        new_actor = st.selectbox("New actor", ["No", "Yes"], key=f"{key_prefix}_actor")
        new_director = st.selectbox("New director", ["No", "Yes"], key=f"{key_prefix}_director_new")
        new_music = st.selectbox("New music director", ["No", "Yes"], key=f"{key_prefix}_music_new")
        screens = st.number_input("Planned number of screens", 1, 10000, 500, 25, key=f"{key_prefix}_screens")
    with c3:
        lead = st.selectbox("Lead star", ["Unknown"] + sorted(df["Lead Star"].dropna().astype(str).unique().tolist()), key=f"{key_prefix}_lead")
        director = st.selectbox("Director", ["Unknown"] + sorted(df["Director"].dropna().astype(str).unique().tolist()), key=f"{key_prefix}_director")
        music = st.selectbox("Music director", ["Unknown"] + sorted(df["Music Director"].dropna().astype(str).unique().tolist()), key=f"{key_prefix}_music")
    return {
        "Release Period": release, "Whether Remake": remake, "Whether Franchise": franchise,
        "Genre": genre, "New Actor": new_actor, "New Director": new_director,
        "New Music Director": new_music, "Lead Star": lead, "Director": director,
        "Music Director": music, "Number of Screens": screens,
    }


if page == "Prediction Studio":
    st.subheader("Movie forecast")
    with st.form("forecast"):
        inputs = form_inputs("forecast")
        go = st.form_submit_button("GENERATE FORECAST", use_container_width=True)
    if go:
        try:
            result = predict(inputs, MODELS)
            st.session_state["inputs"] = inputs
            st.session_state["result"] = result
        except Exception as exc:
            st.error(f"Unable to generate forecast. Train the models in Model Lab first. Details: {exc}")
    if "result" in st.session_state:
        result = st.session_state["result"]
        inputs = st.session_state["inputs"]
        st.markdown("---")
        st.subheader("Forecast results")
        a, b, c = st.columns(3)
        a.metric("Production budget", f"INR {result['budget']/1e7:.2f} Cr")
        b.metric("Theatrical revenue", f"INR {result['revenue']/1e7:.2f} Cr")
        c.metric("Revenue / budget", f"{result['ratio']:.2f}x")
        st.caption(f"Revenue less production budget: INR {result['profit']/1e7:.2f} Cr. This is not net profit.")
        left, right = st.columns(2)
        with left:
            st.markdown("#### Estimated budget breakdown")
            st.bar_chart(pd.DataFrame({"Share (INR)": result["breakdown"]}).sort_values("Share (INR)", ascending=False))
        with right:
            st.markdown("#### Forecast inputs")
            st.write(f"**Genre:** {inputs['Genre']}")
            st.write(f"**Release period:** {inputs['Release Period']}")
            st.write(f"**Planned screens:** {inputs['Number of Screens']:,}")
            st.caption("Budget and revenue are model estimates based on historical movie records.")
        with st.expander("Forecast scope and important notes"):
            st.write("The budget breakdown is a planning allocation, not a separately trained model. Revenue is not producer share or net profit. Shooting-day and delay-risk predictions are not supported by the current dataset.")
        st.download_button(
            "DOWNLOAD FORECAST REPORT (PDF)", pdf_report(inputs, result),
            file_name="CinePredict_Forecast.pdf", mime="application/pdf", use_container_width=True,
        )

elif page == "What-if Simulator":
    st.subheader("What-if simulator")
    st.caption("Save a baseline, adjust the assumptions, then compare the two forecasts.")
    with st.form("whatif_base"):
        base_inputs = form_inputs("baseline")
        save_base = st.form_submit_button("SAVE BASELINE", use_container_width=True)
    if save_base:
        try:
            st.session_state["whatif_baseline_inputs"] = base_inputs
            st.session_state["whatif_baseline"] = predict(base_inputs, MODELS)
            st.success("Baseline saved.")
        except Exception as exc:
            st.error(f"Unable to save baseline. Train models first. Details: {exc}")
    if "whatif_baseline" in st.session_state:
        st.markdown("---")
        st.markdown("#### Adjust scenario")
        with st.form("whatif_scenario_form"):
            scenario_inputs = form_inputs("scenario")
            run_scenario = st.form_submit_button("COMPARE SCENARIO", use_container_width=True)
        if run_scenario:
            try:
                st.session_state["whatif_scenario_inputs"] = scenario_inputs
                st.session_state["whatif_scenario"] = predict(scenario_inputs, MODELS)
            except Exception as exc:
                st.error(f"Unable to compare scenario. Details: {exc}")
        if "whatif_scenario" in st.session_state:
            baseline = st.session_state["whatif_baseline"]
            scenario = st.session_state["whatif_scenario"]
            cols = st.columns(2)
            cols[0].metric("Baseline budget", f"INR {baseline['budget']/1e7:.2f} Cr")
            cols[1].metric("Scenario budget", f"INR {scenario['budget']/1e7:.2f} Cr", delta=f"{(scenario['budget']-baseline['budget'])/1e7:+.2f} Cr")
            cols = st.columns(2)
            cols[0].metric("Baseline revenue", f"INR {baseline['revenue']/1e7:.2f} Cr")
            cols[1].metric("Scenario revenue", f"INR {scenario['revenue']/1e7:.2f} Cr", delta=f"{(scenario['revenue']-baseline['revenue'])/1e7:+.2f} Cr")
            comparison = pd.DataFrame({
                "Baseline": [baseline["budget"]/1e7, baseline["revenue"]/1e7],
                "Scenario": [scenario["budget"]/1e7, scenario["revenue"]/1e7],
            }, index=["Budget (INR Cr)", "Revenue (INR Cr)"])
            st.bar_chart(comparison)
            st.caption("Changes reflect model estimates only. They do not quantify schedule or delay effects.")
        if st.button("CLEAR BASELINE AND SCENARIO"):
            for key in ("whatif_baseline", "whatif_baseline_inputs", "whatif_scenario", "whatif_scenario_inputs"):
                st.session_state.pop(key, None)
            st.rerun()

elif page == "Model Lab":
    st.subheader("Model lab")
    st.caption(f"Training dataset: {len(df):,} movie records · {len(df.columns)} columns")
    if st.button("TRAIN / RETRAIN MODELS", use_container_width=True):
        try:
            with st.spinner("Training budget and revenue models..."):
                metrics = train_models(df, MODELS)
            st.success("Training completed successfully.")
        except Exception as exc:
            st.exception(exc)
    metrics = load_metrics()
    if metrics:
        st.markdown("#### Latest held-out evaluation")
        st.caption(f"Rows used: {metrics.get('rows_used', 0):,} · Training: {metrics.get('train_rows', 0):,} · Test: {metrics.get('test_rows', 0):,}")
        metric_rows = []
        for key, label in (("budget", "Production budget"), ("revenue", "Theatrical revenue")):
            m = metrics.get("models", {}).get(key, {})
            if m:
                metric_rows.append({"Model target": label, "MAE (INR)": f"{m['mae_inr']:,.0f}", "RMSE (INR)": f"{m['rmse_inr']:,.0f}", "R²": f"{m['r2']:.3f}"})
        if metric_rows:
            st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Train the models to view evaluation results.")
    with st.expander("Training data preview"):
        st.dataframe(df.head(10), use_container_width=True)
    st.warning("Only budget and revenue models are supported. The dataset has no shooting-duration or production-delay labels.")
    st.caption("Evaluation uses a random holdout split. Shared directors, stars or franchises across train and test sets may make results optimistic.")

elif page == "Dataset Insights":
    st.subheader("Dataset insights")
    info = dataset_summary(df)
    a, b, c = st.columns(3)
    a.metric("Movie records", f"{info['rows']:,}")
    b.metric("Columns", str(len(df.columns)))
    c.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    st.markdown("#### Genre distribution")
    st.bar_chart(df["Genre"].fillna("Unknown").value_counts())
    st.markdown("#### Budget and revenue overview")
    st.dataframe(df[["Number of Screens", "Revenue(INR)", "Budget(INR)"]].describe().T, use_container_width=True)
    with st.expander("Column quality and missing values"):
        audit = pd.DataFrame({"Column": df.columns, "Missing values": df.isna().sum().values, "Data type": df.dtypes.astype(str).values})
        st.dataframe(audit, use_container_width=True, hide_index=True)
        st.success("Supported ML Predictions: Production Budget and Theatrical Revenue.")
    st.warning("Not supported: shooting duration and production-delay risk. No corresponding target labels exist in this dataset.")
    st.caption("Before academic or public use, document the dataset source, usage permission, currency definitions and revenue scope.")
