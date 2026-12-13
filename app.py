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


# ------------------------------------------------------------------ layout
st.title("🎓 AI Student Performance Prediction System")
st.caption("Enter a student's habits to predict the final score, grade, pass probability and get improvement advice.")
tab_pred, tab_what, tab_batch, tab_model, tab_about = st.tabs(
    ["🎯 Predict", "🔁 What-if", "📁 Batch (CSV)", "📊 Model performance", "📚 About"])

# ------------------------------- predict
with tab_pred:
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.subheader("Student details")
        sh = st.slider(LABELS["study_hours"], 1.0, 10.0, 5.0, 0.5, key="sh")
        at = st.slider(LABELS["attendance"], 50, 100, 75, key="at")
        ps = st.slider(LABELS["previous_score"], 35, 95, 60, key="ps")
        ad = st.slider(LABELS["assignments_done"], 0, 10, 6, key="ad")
        sl = st.slider(LABELS["sleep_hours"], 4.0, 9.0, 6.5, 0.5, key="sl")
        pr = st.slider(LABELS["parental_support"], 1, 5, 3, key="pr")
    r = predict(sh, at, ps, ad, sl, pr)
    with right:
        st.subheader("Prediction")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted score", f"{r['score']} / 100")
        c2.metric("Grade", r["grade"])
        c3.metric("Result", r["result"])
        st.progress(int(r["prob"]), text=f"Pass probability: {r['prob']}%")
        (st.success if r["result"] == "Pass" else st.error)(
            f"The student is predicted to **{r['result']}** with a score of about **{r['score']}**.")
        st.markdown("**Advice**")
        for t in r["tips"]:
            st.write("•", t)
        st.markdown("**Compared with the average student in the dataset**")
        st.dataframe(pd.DataFrame({"This student": [sh, at, ps, ad, sl, pr], "Dataset average": M["means"].round(1).values},
                                  index=[LABELS[f] for f in FEATURES]), use_container_width=True)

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
            st.dataframe(df, use_container_width=True)
            st.caption(f"{(df['result'] == 'Fail').sum()} of {len(df)} students are predicted to fail.")
            st.download_button("Download predictions", df.to_csv(index=False), "predictions.csv", "text/csv")

# ------------------------------- model
with tab_model:
    k1, k2 = st.columns(2)
    k1.metric("Best regression model", M["best_name"])
    k2.metric("Pass/Fail classifier accuracy", f"{M['acc'] * 100:.1f}%")
    st.markdown("**Regression results on the test set (20% of the data)**")
    st.dataframe(M["perf"].round(3), use_container_width=True)
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Feature importance (Random Forest)**")
        st.bar_chart(M["imp"].rename(index=LABELS))
    with g2:
        st.markdown("**Correlation with final score**")
        st.bar_chart(M["corr"].rename(index=LABELS))
    st.markdown("**Confusion matrix (classifier)**")
    st.dataframe(M["cm"], use_container_width=False)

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
