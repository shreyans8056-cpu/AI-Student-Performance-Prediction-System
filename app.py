"""AI Student Performance Prediction System (Streamlit app).

Same logic as the Colab notebook: synthetic student data -> Linear Regression and
Random Forest (score) + Random Forest classifier (Pass/Fail) -> grade and advice.
The models are trained once at start-up and cached, so no .pkl file is needed.
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="AI Student Performance Predictor", page_icon="🎓", layout="wide")

FEATURES = ["study_hours", "attendance", "previous_score", "assignments_done", "sleep_hours", "parental_support"]
LABELS = {"study_hours": "Study hours per day", "attendance": "Attendance (%)", "previous_score": "Previous exam score (%)",
          "assignments_done": "Assignments completed (of 10)", "sleep_hours": "Sleep hours per day",
          "parental_support": "Parental support (1 low - 5 high)"}


# ------------------------------------------------------------------ data + models
@st.cache_data
def make_data(n=500):
    np.random.seed(42)
    d = pd.DataFrame({
        "study_hours": np.round(np.random.uniform(1, 10, n), 1),
        "attendance": np.round(np.random.uniform(50, 100, n), 1),
        "previous_score": np.round(np.random.uniform(35, 95, n), 1),
        "assignments_done": np.random.randint(0, 11, n),
        "sleep_hours": np.round(np.random.uniform(4, 9, n), 1),
        "parental_support": np.random.randint(1, 6, n),
    })
    d["final_score"] = (4.0 * d.study_hours + 0.25 * d.attendance + 0.35 * d.previous_score + 1.5 * d.assignments_done
                        + 1.0 * d.sleep_hours + 1.2 * d.parental_support - 22 + np.random.normal(0, 4, n))
    d["final_score"] = d["final_score"].clip(0, 100).round(1)
    d["result"] = np.where(d["final_score"] >= 50, "Pass", "Fail")
    return d


@st.cache_resource(show_spinner="Training models...")
def train():
    data = make_data()
    X, ys, yc = data[FEATURES], data["final_score"], data["result"]
    Xtr, Xte, ystr, yste, yctr, ycte = train_test_split(X, ys, yc, test_size=0.2, random_state=42, stratify=yc)
    lin = LinearRegression().fit(Xtr, ystr)
    rfr = RandomForestRegressor(n_estimators=200, random_state=42).fit(Xtr, ystr)
    clf = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xtr, yctr)
    rows = []
    for name, m in [("Linear Regression", lin), ("Random Forest", rfr)]:
        p = m.predict(Xte)
        rows.append({"Model": name, "MAE": mean_absolute_error(yste, p),
                     "RMSE": float(np.sqrt(mean_squared_error(yste, p))), "R²": r2_score(yste, p)})
    perf = pd.DataFrame(rows).set_index("Model")
    best = lin if perf.loc["Linear Regression", "R²"] >= perf.loc["Random Forest", "R²"] else rfr
    pc = clf.predict(Xte)
    return {"best": best, "best_name": type(best).__name__, "clf": clf, "perf": perf,
            "acc": accuracy_score(ycte, pc),
            "cm": pd.DataFrame(confusion_matrix(ycte, pc, labels=["Fail", "Pass"]),
                               index=["Actual Fail", "Actual Pass"], columns=["Predicted Fail", "Predicted Pass"]),
            "imp": pd.Series(rfr.feature_importances_, index=FEATURES).sort_values(),
            "corr": data.drop(columns="result").corr()["final_score"].drop("final_score").sort_values(),
            "means": data[FEATURES].mean(), "n": len(data)}


M = train()


def grade(s):
    return "A+" if s >= 90 else "A" if s >= 80 else "B" if s >= 70 else "C" if s >= 60 else "D" if s >= 50 else "F"


def predict(sh, at, ps, ad, sl, pr):
    row = pd.DataFrame([[sh, at, ps, ad, sl, pr]], columns=FEATURES)
    score = float(np.clip(M["best"].predict(row)[0], 0, 100))
    prob = float(M["clf"].predict_proba(row)[0][list(M["clf"].classes_).index("Pass")])
    tips = []
    if sh < 4: tips.append("Increase daily study time to at least 4 hours.")
    if at < 75: tips.append("Improve attendance. Aim for 75% or more.")
    if ad < 7: tips.append("Complete more assignments (target 7+ out of 10).")
    if sl < 6: tips.append("Get 6-8 hours of sleep for better focus.")
    return {"score": round(score, 1), "grade": grade(score), "result": "Pass" if prob >= .5 else "Fail",
            "prob": round(prob * 100, 1), "tips": tips or ["Great habits. Keep it up!"]}


# ------------------------------------------------------------------ images (SVG, no external files)
import base64

ICON_COLORS = {"study_hours": "#3b82f6", "attendance": "#10b981", "previous_score": "#f59e0b",
               "assignments_done": "#8b5cf6", "sleep_hours": "#6366f1", "parental_support": "#ec4899"}
ICON_SHAPES = {
    "study_hours": '<path d="M8 18 Q20 12 32 18 V50 Q20 44 8 50Z" fill="#fff"/><path d="M56 18 Q44 12 32 18 V50 Q44 44 56 50Z" fill="#fff" fill-opacity=".8"/>',
    "attendance": '<rect x="10" y="14" width="44" height="40" rx="5" fill="#fff"/><rect x="10" y="14" width="44" height="10" rx="5" fill="#fff" fill-opacity=".6"/><path d="M22 38 l7 7 l13 -14" stroke="{c}" stroke-width="5" fill="none" stroke-linecap="round"/>',
    "previous_score": '<rect x="14" y="8" width="36" height="48" rx="4" fill="#fff"/><text x="32" y="40" font-size="20" font-weight="bold" font-family="Arial" text-anchor="middle" fill="{c}">A+</text>',
    "assignments_done": '<rect x="14" y="10" width="36" height="46" rx="4" fill="#fff"/><path d="M20 24 l4 4 l7 -8 M20 40 l4 4 l7 -8" stroke="{c}" stroke-width="3.5" fill="none" stroke-linecap="round"/><path d="M36 26h10M36 42h10" stroke="{c}" stroke-width="3.5" stroke-linecap="round"/>',
    "sleep_hours": '<path d="M40 10 A22 22 0 1 0 54 42 A17 17 0 1 1 40 10Z" fill="#fff"/>',
    "parental_support": '<path d="M32 54 C8 38 10 16 23 16 C28 16 31 19 32 23 C33 19 36 16 41 16 C54 16 56 38 32 54Z" fill="#fff"/>',
}


def icon_uri(key):
    c = ICON_COLORS[key]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><circle cx="32" cy="32" r="32" fill="{c}"/>'
           f'<g transform="translate(6 6) scale(.81)">{ICON_SHAPES[key].replace("{c}", c)}</g></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


HERO_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 280 170">'
            '<rect x="20" y="110" width="34" height="50" rx="4" fill="#fca311" fill-opacity=".55"/>'
            '<rect x="66" y="88" width="34" height="72" rx="4" fill="#fca311" fill-opacity=".7"/>'
            '<rect x="112" y="64" width="34" height="96" rx="4" fill="#fca311" fill-opacity=".85"/>'
            '<rect x="158" y="40" width="34" height="120" rx="4" fill="#fca311"/>'
            '<polygon points="215,30 262,48 215,66 168,48" fill="#e5e5e5"/>'
            '<path d="M190 58 v16 q25 12 50 0 v-16 l-25 10z" fill="#bfc4cf"/>'
            '<line x1="262" y1="48" x2="262" y2="78" stroke="#fca311" stroke-width="3"/>'
            '<circle cx="262" cy="82" r="5" fill="#fca311"/>'
            '<path d="M24 100 L78 80 L124 56 L172 30" stroke="#fff" stroke-width="3" fill="none" stroke-dasharray="6 5"/></svg>')
HERO_URI = "data:image/svg+xml;base64," + base64.b64encode(HERO_SVG.encode()).decode()

st.markdown("""<style>
.hero{background:#14213d;border-radius:16px;padding:1.6rem 2rem;display:flex;align-items:center;gap:1.5rem;margin-bottom:1rem}
.hero h1{margin:0 0 .3rem;padding:0;color:#fff;font-size:2rem}.hero p{margin:0;color:#c9d3ea;font-size:1rem;max-width:34rem}
.hero img{height:150px;margin-left:auto}.pill{display:inline-block;background:#fca311;color:#14213d;font-weight:700;
font-size:.72rem;padding:2px 10px;border-radius:999px;margin-bottom:.5rem}
.fcard{border:1px solid rgba(128,128,128,.3);border-radius:14px;padding:.7rem .5rem;text-align:center;background:rgba(128,128,128,.07)}
.fcard img{width:46px;height:46px}.fcard .lb{font-size:.78rem;opacity:.75;margin-top:.3rem}
.fcard .vl{font-size:1.25rem;font-weight:700}.chip{display:inline-block;font-size:.7rem;padding:1px 9px;border-radius:999px}
.good{background:rgba(34,197,94,.25)}.low{background:rgba(239,68,68,.25)}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ state, presets, callbacks
ss = st.session_state
DEFAULTS = {"sh": 5.0, "at": 75, "ps": 60, "ad": 6, "sl": 6.5, "pr": 3}
PRESETS = {"Custom (use the sliders)": None, "Hard-working student": (8.0, 95, 85, 10, 7.5, 5),
           "Average student": (5.0, 75, 60, 6, 6.5, 3), "At-risk student": (1.5, 55, 40, 1, 4.5, 1)}
for k, v in DEFAULTS.items():
    ss.setdefault(k, v)
ss.setdefault("class_list", [])
KEYS = ["sh", "at", "ps", "ad", "sl", "pr"]


def apply_preset():
    vals = PRESETS[ss.preset]
    if vals:
        for k, v in zip(KEYS, vals):
            ss[k] = v


def values():
    return [ss[k] for k in KEYS]


def add_to_class():
    res = predict(*values())
    name = ss.get("name", "").strip() or f"Student {len(ss.class_list) + 1}"
    ss.class_list.append({"Name": name, "Reg No": ss.get("regno", "").strip() or "-", "Department": ss.get("dept"),
                          "Semester": ss.get("sem"), "Predicted score": res["score"], "Grade": res["grade"],
                          "Result": res["result"], "Pass probability %": res["prob"]})
    st.toast(f"Added {name} to the class list", icon="✅")


def report_text(res):
    lines = ["STUDENT PERFORMANCE REPORT", "=" * 30, f"Name: {ss.get('name') or '-'}", f"Register No.: {ss.get('regno') or '-'}",
             f"Department: {ss.get('dept')}   Semester: {ss.get('sem')}", "",
             f"Predicted score : {res['score']} / 100", f"Grade           : {res['grade']}",
             f"Result          : {res['result']} ({res['prob']}% pass probability)", "", "Inputs:"]
    lines += [f"  - {LABELS[f]}: {v}" for f, v in zip(FEATURES, values())]
    return "\n".join(lines + ["", "Advice:"] + [f"  - {t}" for t in res["tips"]])


# ------------------------------------------------------------------ hero
st.markdown(f'<div class="hero"><div><div class="pill">MACHINE LEARNING</div><h1>AI Student Performance Prediction System</h1>'
            '<p>Enter a student\'s study habits and see the predicted score, grade, pass probability and personal advice instantly.</p></div>'
            f'<img src="{HERO_URI}" alt="Rising scores"/></div>', unsafe_allow_html=True)

# live factor cards (they read the current slider values)
RULES = {"sh": lambda v: v >= 4, "at": lambda v: v >= 75, "ps": lambda v: v >= 50, "ad": lambda v: v >= 7,
         "sl": lambda v: v >= 6, "pr": lambda v: v >= 3}
SHORT = {"study_hours": "Study hours", "attendance": "Attendance", "previous_score": "Previous score",
         "assignments_done": "Assignments", "sleep_hours": "Sleep hours", "parental_support": "Support"}
UNITS = {"sh": " h", "at": "%", "ps": "%", "ad": "/10", "sl": " h", "pr": "/5"}
for col, f, k in zip(st.columns(6), FEATURES, KEYS):
    ok = RULES[k](ss[k])
    col.markdown(f'<div class="fcard"><img src="{icon_uri(f)}" alt="{f}"/><div class="vl">{ss[k]}{UNITS[k]}</div>'
                 f'<div class="lb">{SHORT[f]}</div><span class="chip {"good" if ok else "low"}">{"On track" if ok else "Needs work"}</span></div>',
                 unsafe_allow_html=True)
st.write("")

tab_pred, tab_what, tab_class, tab_batch, tab_model, tab_about = st.tabs(
    ["🎯 Predict", "🔁 What-if", "🏫 Class list", "📁 Batch (CSV)", "📊 Model performance", "📚 About"])

# ------------------------------- predict
with tab_pred:
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.subheader("Student details")
        i1, i2 = st.columns(2)
        i1.text_input("Student name", key="name", placeholder="e.g. Asha Rao")
        i2.text_input("Register No.", key="regno", placeholder="e.g. 22CS101")
        i3, i4 = st.columns(2)
        i3.selectbox("Department", ["CSE", "IT", "ECE", "EEE", "Mechanical", "Civil", "Other"], key="dept")
        i4.selectbox("Semester", list(range(1, 9)), key="sem")
        st.selectbox("Quick profile", list(PRESETS), key="preset", on_change=apply_preset,
                     help="Fills the sliders with a sample student. You can still adjust them.")
        st.slider(LABELS["study_hours"], 1.0, 10.0, step=0.5, key="sh")
        st.slider(LABELS["attendance"], 50, 100, key="at")
        st.slider(LABELS["previous_score"], 35, 95, key="ps")
        st.slider(LABELS["assignments_done"], 0, 10, key="ad")
        st.slider(LABELS["sleep_hours"], 4.0, 9.0, step=0.5, key="sl")
        st.slider(LABELS["parental_support"], 1, 5, key="pr")
    sh, at, ps, ad, sl, pr = values()
    r = predict(sh, at, ps, ad, sl, pr)
    with right:
        who = ss.get("name", "").strip() or "The student"
        st.subheader("Prediction")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted score", f"{r['score']} / 100")
        c2.metric("Grade", r["grade"])
        c3.metric("Result", r["result"])
        st.progress(int(r["prob"]), text=f"Pass probability: {r['prob']}%")
        (st.success if r["result"] == "Pass" else st.error)(f"{who} is predicted to **{r['result']}** with a score of about **{r['score']}**.")
        st.markdown("**Advice**")
        for t in r["tips"]:
            st.write("•", t)
        st.markdown("**Student vs dataset average (as % of the maximum)**")
        mx = [10, 100, 100, 10, 9, 5]
        cmp_df = pd.DataFrame({"This student": [v / m * 100 for v, m in zip([sh, at, ps, ad, sl, pr], mx)],
                               "Dataset average": [v / m * 100 for v, m in zip(M["means"].values, mx)]},
                              index=[SHORT[f] for f in FEATURES])
        st.bar_chart(cmp_df)
        b1, b2 = st.columns(2)
        b1.button("➕ Add to class list", on_click=add_to_class, width="stretch")
        b2.download_button("⬇️ Download report", report_text(r), f"{(ss.get('regno') or 'student')}_report.txt", width="stretch")

# ------------------------------- what-if
with tab_what:
    st.write("See how small changes to the student on the Predict tab would change the outcome.")
    w1, w2, w3, w4 = st.columns(4)
    d_sh = w1.slider("Extra study hours", 0.0, 4.0, 1.0, 0.5)
    d_at = w2.slider("Extra attendance (%)", 0, 30, 10)
    d_ad = w3.slider("Extra assignments", 0, 5, 2)
    d_sl = w4.slider("Extra sleep hours", 0.0, 3.0, 0.5, 0.5)
    new = predict(min(sh + d_sh, 10), min(at + d_at, 100), ps, min(ad + d_ad, 10), min(sl + d_sl, 9), pr)
    a, b, c = st.columns(3)
    a.metric("New predicted score", new["score"], f"{new['score'] - r['score']:+.1f}")
    b.metric("New pass probability", f"{new['prob']}%", f"{new['prob'] - r['prob']:+.1f}%")
    c.metric("New grade", new["grade"], f"was {r['grade']}", delta_color="off")
    st.bar_chart(pd.DataFrame({"Score": [r["score"], new["score"]]}, index=["Current", "With changes"]))

# ------------------------------- class list
with tab_class:
    cl = pd.DataFrame(ss.class_list)
    if cl.empty:
        st.info("No students yet. Fill in the details on the Predict tab and press **Add to class list**.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Students", len(cl))
        k2.metric("Average predicted score", f"{cl['Predicted score'].mean():.1f}")
        k3.metric("Predicted pass rate", f"{(cl['Result'] == 'Pass').mean() * 100:.0f}%")
        st.dataframe(cl, width="stretch", hide_index=True)
        st.bar_chart(cl.assign(Label=[f"{i + 1}. {n}" for i, n in enumerate(cl["Name"])]).set_index("Label")["Predicted score"])
        d1, d2 = st.columns(2)
        d1.download_button("Download class list (CSV)", cl.to_csv(index=False), "class_list.csv", "text/csv", width="stretch")
        d2.button("Clear list", on_click=ss.class_list.clear, width="stretch")

# ------------------------------- batch
with tab_batch:
    st.write("Upload a CSV with these columns to predict many students at once:")
    st.code(",".join(FEATURES))
    template = pd.DataFrame([[8, 95, 85, 10, 7.5, 5], [1.5, 55, 40, 1, 4.5, 1]], columns=FEATURES)
    st.download_button("Download template CSV", template.to_csv(index=False), "students_template.csv", "text/csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up:
        df = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            X = df[FEATURES]
            df["predicted_score"] = np.clip(M["best"].predict(X), 0, 100).round(1)
            df["grade"] = df["predicted_score"].map(grade)
            df["pass_probability_%"] = (M["clf"].predict_proba(X)[:, list(M["clf"].classes_).index("Pass")] * 100).round(1)
            df["result"] = np.where(df["pass_probability_%"] >= 50, "Pass", "Fail")
            st.dataframe(df, width="stretch")
            st.caption(f"{(df['result'] == 'Fail').sum()} of {len(df)} students are predicted to fail.")
            st.download_button("Download predictions", df.to_csv(index=False), "predictions.csv", "text/csv")

# ------------------------------- model
with tab_model:
    k1, k2 = st.columns(2)
    k1.metric("Best regression model", M["best_name"])
    k2.metric("Pass/Fail classifier accuracy", f"{M['acc'] * 100:.1f}%")
    st.markdown("**Regression results on the test set (20% of the data)**")
    st.dataframe(M["perf"].round(3), width="stretch")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Feature importance (Random Forest)**")
        st.bar_chart(M["imp"].rename(index=LABELS))
    with g2:
        st.markdown("**Correlation with final score**")
        st.bar_chart(M["corr"].rename(index=LABELS))
    st.markdown("**Confusion matrix (classifier)**")
    st.dataframe(M["cm"], width="content")

# ------------------------------- about
with tab_about:
    st.markdown(f"""
**How it works**
1. A dataset of **{M['n']} students** with six inputs is generated: study hours, attendance, previous score, assignments, sleep and parental support.
2. **Linear Regression** and **Random Forest** predict the final score. The one with the better R² is used.
3. A **Random Forest classifier** predicts Pass or Fail (pass mark 50) and its probability.
4. The score is converted to a grade (A+ to F) and rule-based advice is added for weak areas.

**Important:** the data is *synthetic*, produced from a formula plus random noise, so the high accuracy shows the pipeline works,
not that it would be this accurate on real students. With real college data the same code can be retrained.
""")
