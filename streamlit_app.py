"""Dashboard: Explainable & Fair Student Dropout Prediction (CS455). It only reads the files that the notebook saved in data/."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

D = Path(__file__).parent / "data"
BLUE, GREY, ORANGE, RED = "#4C78A8", "#B0B0B0", "#F58518", "#E45756"
st.set_page_config("Student dropout prediction", "🎓", layout="wide")


@st.cache_data
def load():
    t = {p.stem: pd.read_csv(p) for p in D.glob("*.csv") if p.stat().st_size > 1}
    return t, json.loads((D / "summary.json").read_text())


T, S = load()
res = T["model_results"].set_index("model")
base, prop = [next(m for m in res.index if m.startswith(k)) for k in ("Baseline", "Proposed")]
risk = T["at_risk_students"]

st.title("Explainable & Fair Student Dropout Prediction")
st.caption(f"Predicting who will withdraw later, from the first {S['cutoff_day']} days of a course. Data: Open University Learning Analytics Dataset (OULAD). Test set: {len(risk):,} enrolments that the model never saw.")
tabs = st.tabs(["Overview", "At-risk students", "Why? (SHAP)", "Is it fair?", "Big data"])

with tabs[0]:
    a, b, c, d = st.columns(4)
    a.metric("Click rows processed", f"{S['click_rows'] / 1e6:.1f} million")
    b.metric("Enrolments on day 30", f"{S['enrolments']:,}", f"{S['later_dropouts'] / S['enrolments']:.1%} withdraw later", delta_color="off", delta_arrow="off")
    c.metric("ROC AUC", f"{res.roc_auc[prop]:.2f}", f"{res.roc_auc[prop] - res.roc_auc[base]:+.2f} vs baseline")
    d.metric("Dropouts found in the top 20%", f"{res.recall_top20pct[prop]:.0%}", f"{(res.recall_top20pct[prop] - res.recall_top20pct[base]) * 100:+.0f} points vs baseline")
    l, r = st.columns([3, 2])
    m = res.drop(index="Always answer 'No'")[["recall", "precision", "f1", "roc_auc", "recall_top20pct"]].rename(columns={"f1": "F1", "roc_auc": "ROC AUC", "recall_top20pct": "recall in top 20%"})
    m = m.rename(index=lambda i: i.split(",")[0]).reset_index().melt("model", var_name="metric", value_name="value")
    f = px.bar(m, x="metric", y="value", color="model", barmode="group", text_auto=".2f", color_discrete_sequence=[GREY, "#72B7B2", BLUE], title="Models on the test set")
    f.update_layout(legend=dict(orientation="h", y=-0.2, title=""), yaxis_range=[0, 1], xaxis_title="", yaxis_title=""); l.plotly_chart(f)
    q = T["dropout_by_course"].sort_values("mean"); q["pct"] = q["mean"] * 100
    f = px.bar(q, x="pct", y="code_module", orientation="h", text_auto=".0f", title="Later dropout by course (%)", color_discrete_sequence=[BLUE]); f.update_layout(xaxis_title="% who withdraw after day 30", yaxis_title=""); r.plotly_chart(f)
    st.info(f"**Why not just look at accuracy?** Always answering \"No\" is right {res.accuracy.iloc[0]:.1%} of the time but finds no one. Our model is right {res.accuracy[prop]:.1%} of the time and finds {res.recall[prop]:.1%} of the students who really drop out. About {res.precision[prop]:.1%} of the students it flags do drop out.")

with tabs[1]:
    st.subheader("Students to contact first")
    c1, c2, c3 = st.columns([2, 2, 2])
    course = c1.multiselect("Course", sorted(risk.course.unique()), placeholder="All courses")
    cap = c2.slider("How many students can advisers contact?", 10, 1000, 100, 10)
    truth = c3.toggle("Show what really happened", help="Only possible because this is past data")
    v = (risk[risk.course.isin(course)] if course else risk).head(cap)
    pool = risk[risk.course.isin(course)] if course else risk
    cols = {"student": "Student", "course": "Course", "risk_score": "Risk score", "main_reasons": "Main reasons"}
    if truth:
        cols["really_dropped_out"] = "Dropped out"
        st.write(f"Of these {len(v)} students, **{v.really_dropped_out.sum()}** really dropped out ({v.really_dropped_out.mean():.0%}). Picking {len(v)} at random would find about {pool.really_dropped_out.mean() * len(v):.0f}.")
    show = v[list(cols)].rename(columns=cols)
    if truth: show["Dropped out"] = show["Dropped out"].map({1: "Yes", 0: "No"})
    st.dataframe(show, hide_index=True, height=460, column_config={"Risk score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"), "Main reasons": st.column_config.TextColumn(width="large")})
    st.caption("The score ranks students. It is not a percentage chance: 0.5 is an average student. Student codes are hashed. A high score should lead to an offer of help, never a penalty.")

with tabs[2]:
    sv, fv, imp = T["shap_values"], T["feature_values"], T["shap_importance"]
    l, r = st.columns(2)
    top = imp.head(12).iloc[::-1]
    f = px.bar(top, x="importance", y="feature", orientation="h", title="What matters most overall", color_discrete_sequence=[BLUE]); f.update_layout(xaxis_title="average push on the score (up or down)", yaxis_title="", height=560); l.plotly_chart(f)
    feats = [x for x in imp.feature.head(12) if x != "Which course (module)"]
    smp = sv.sample(min(1200, len(sv)), random_state=1).index; rng = np.random.default_rng(0); f = go.Figure()
    for k, x in enumerate(feats[::-1]):
        rank = fv.loc[smp, x].rank(pct=True)
        f.add_scatter(x=sv.loc[smp, x], y=k + rng.uniform(-.28, .28, len(smp)), mode="markers", showlegend=False, customdata=fv.loc[smp, x], hovertemplate=f"{x}: %{{customdata}}<br>push: %{{x:.3f}}<extra></extra>",
                      marker=dict(size=4, color=rank, colorscale=[[0, "#1E88E5"], [1, "#FF0D57"]], cmin=0, cmax=1, opacity=.6, showscale=k == 0, colorbar=dict(title="value", tickvals=[0, 1], ticktext=["low", "high"])))
    f.update_yaxes(tickvals=list(range(len(feats))), ticktext=feats[::-1]); f.add_vline(0, line_color="grey")
    f.update_layout(title="SHAP summary: each dot is one student", xaxis_title="pushes the score down  ←   →  pushes the score up", height=560); r.plotly_chart(f)
    st.divider(); st.subheader("Explain one student")
    who = st.selectbox("Student (highest risk first)", range(min(500, len(risk))), format_func=lambda i: f"{risk.student[i]} · {risk.course[i]} · score {risk.risk_score[i]:.2f}")
    one = sv.loc[who]; keep = one.abs().nlargest(9).index; keep = one[keep].sort_values(ascending=False).index; rest = one.drop(keep).sum()
    def val(x):
        if x == "Which course (module)": return risk.course[who].split()[0]
        if x == "Days submitted before the deadline" and fv["Assignments submitted"][who] == 0: return "nothing submitted"
        if x == "Days since last click" and fv["Total clicks"][who] == 0: return "never logged in"
        return f"{fv[x][who]:g}"
    names = ["Average student"] + [f"{x} = {val(x)}" for x in keep] + ["All other features", "This student's score"]
    f = go.Figure(go.Waterfall(orientation="h", y=names, x=[S["shap_base"], *one[keep], rest, 0], measure=["absolute"] + ["relative"] * (len(keep) + 1) + ["total"],
                               text=[f"{S['shap_base']:.2f}"] + [f"{z:+.3f}" for z in [*one[keep], rest]] + [f"{S['shap_base'] + one.sum():.2f}"], textposition="outside",
                               increasing_marker_color=RED, decreasing_marker_color=BLUE, totals_marker_color="#7F7F7F"))
    f.update_yaxes(autorange="reversed"); f.update_layout(height=500, xaxis_title="risk score", xaxis_range=[0, 1], title="Red pushes the score up, blue pushes it down"); st.plotly_chart(f)
    st.caption("SHAP explains the model, not the real world. It does not prove that any of these things cause dropout.")

with tabs[3]:
    fair, gaps, cost = T["fairness_by_group"], T["fairness_gaps"], T["fairness_cost"].set_index("version")
    st.write("The model never sees gender, age, disability or deprivation. But other features can carry the same information, so we check each group.")
    names = {"recall": "Recall: share of real dropouts we found", "accuracy": "Accuracy", "false_alarm_rate": "False alarms: share of staying students we flagged", "precision": "Precision: share of flagged students who dropped out"}
    pick = st.radio("Measure", list(names), format_func=names.get, horizontal=True)
    f = px.bar(fair, x="group", y=pick, color="version", barmode="group", facet_col="attribute", text_auto=".2f", color_discrete_map={"before": GREY, "after": BLUE}, category_orders={"version": ["before", "after"]}, hover_data=["students", "dropouts"])
    f.update_xaxes(matches=None, title=""); f.for_each_annotation(lambda a: a.update(text=a.text.split("=")[1])); f.update_layout(yaxis_range=[0, 1], yaxis_title="", legend_title="fairness fix", height=430); st.plotly_chart(f)
    l, r = st.columns([3, 2]); f = go.Figure()
    for ver, col, off in (("before", GREY, .14), ("after", BLUE, -.14)):
        g = gaps[gaps.version == ver].reset_index(drop=True)
        f.add_scatter(x=g.recall_gap * 100, y=[len(g) - 1 - i + off for i in g.index], mode="markers", name=ver, marker=dict(size=11, color=col), error_x=dict(type="data", symmetric=False, array=(g.high - g.recall_gap) * 100, arrayminus=(g.recall_gap - g.low) * 100))
    g = gaps[gaps.version == "before"]; f.update_yaxes(tickvals=list(range(len(g)))[::-1], ticktext=list(g.comparison)); f.add_vline(0, line_color=RED, line_dash="dash")
    f.update_layout(title="Recall gap in percentage points, with 95% range", xaxis_title="left of the line: this group is missed more often", height=380); l.plotly_chart(f)
    r.markdown("**How to read it**\n\nIf the bar touches the red line, the gap could be luck.")
    for _, x in gaps.pivot(index="comparison", columns="version", values=["recall_gap", "clear_gap"]).iterrows():
        if x["clear_gap", "before"] == "yes": r.markdown(f"- **{x.name.replace(' minus everyone else', '')}:** gap went from {x['recall_gap', 'before'] * 100:+.0f} to {x['recall_gap', 'after'] * 100:+.0f} points" + (". Still a clear gap." if x["clear_gap", "after"] == "yes" else ". No longer a clear gap."))
    r.markdown(f"**Cost of the fix:** F1 went from {cost.f1['before']:.2f} to {cost.f1['after']:.2f}, and the share of students flagged from {cost.flagged['before']:.0%} to {cost.flagged['after']:.0%}.")
    st.caption("The fix gives each gender and age group its own cut-off (Fairlearn ThresholdOptimizer). It needs to know those two facts about a student, which is not always allowed.")

with tabs[4]:
    e, bm = S["environment"], T["benchmark"]; order = ["25%", "50%", "100%", "200%", "400%", "800%"]
    bm = bm.assign(pos=bm.data.map(order.index)).sort_values(["engine", "workers", "pos"])
    a, b, c, d = st.columns(4)
    a.metric("Raw data", f"{S['raw_MB']:.0f} MB"); b.metric("Click rows", f"{S['click_rows']:,}"); c.metric("Spark jobs / tasks", f"{S['jobs']} / {S['tasks']}"); d.metric("Machine", f"{e['cores']} cores, {e['ram_gb']:.0f} GB")
    l, r = st.columns(2)
    w = bm[(bm.engine == "spark") & bm.data.isin(order[:3])].assign(workers=lambda z: z.workers.astype(str) + " worker(s)")
    f = px.line(w, x="data", y="seconds", color="workers", markers=True, category_orders={"data": order}, color_discrete_sequence=["#9ECAE9", BLUE, "#1B3A5C"], title="Spark: more workers"); f.update_xaxes(type="category", categoryorder="array", categoryarray=order[:3]); f.update_layout(yaxis_rangemode="tozero", xaxis_title="share of the click data"); l.plotly_chart(f)
    z = bm[(bm.engine == "pandas") | (bm.workers == e["cores"])].assign(GB=lambda q: q.peak_memory_mb / 1000, engine=lambda q: q.engine.str.capitalize())
    what = r.radio("Pandas against Spark", ["seconds", "GB"], format_func={"seconds": "Time", "GB": "Peak memory"}.get, horizontal=True)
    f = px.line(z, x="data", y=what, color="engine", markers=True, category_orders={"data": order}, color_discrete_map={"Pandas": ORANGE, "Spark": BLUE}); f.update_xaxes(type="category", categoryorder="array", categoryarray=order); f.update_layout(yaxis_rangemode="tozero", xaxis_title="data size (above 100% is copied data, only for this test)"); r.plotly_chart(f)
    fl = T.get("benchmark_failed", pd.DataFrame())
    for _, x in fl.iterrows(): r.error(f"{x.engine.capitalize()} could not finish at {x.data}: {x.status.lower()}")
    st.caption("A worker is one Spark task slot on one machine, not a separate computer. Times are the middle of three runs, up to 100%.")
    l, r = st.columns(2); l.markdown("**Rows in each table**"); l.dataframe(T["row_counts"][["table", "rows", "partitions"]], hide_index=True); r.markdown("**What happened to the enrolments**"); r.dataframe(T["cleaning_steps"], hide_index=True)
