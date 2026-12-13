import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Review triage desk", layout="wide")
st.title("Which reviews need action today?")
st.caption("Business First ML | Session 4 | Linear SVM on 80,000 Amazon grocery reviews")

pipe = joblib.load("model.joblib")
scores = pd.read_csv("scores.csv")

st.header("1. How does the model read a review?")
text = st.text_area("Paste or type a review", "The pack smelled stale and there were tiny insects inside.")
if text.strip():
    s = pipe.decision_function([text])[0]
    st.metric("Model score (above 0 means needs action)", f"{s:+.2f}", "NEEDS ACTION" if s > 0 else "no action",
              delta_color="inverse" if s > 0 else "normal")
    vec, svm = pipe.named_steps["tfidf"], pipe.named_steps["svm"]
    row = vec.transform([text])
    words = np.array(vec.get_feature_names_out())[row.indices]
    push = pd.Series(row.data * svm.coef_[0][row.indices], index=words).sort_values()
    if len(push):
        st.write("Words that pushed the score up (towards action) and down:")
        st.bar_chart(push)

st.header("2. How many reviews should the team read?")
c1, c2 = st.columns(2)
per_day = c1.number_input("Reviews arriving per day", 100, 100000, 2000, step=100)
share = c2.slider("Share the team can read (%)", 1, 50, 20) / 100

order = np.argsort(-scores["score"].values)
k = int(share * len(order))
read = scores.iloc[order[:k]]
prec = read["action"].mean()
rec = read["action"].sum() / scores["action"].sum()
safe = read["safety"].sum() / max(scores["safety"].sum(), 1)

m1, m2, m3 = st.columns(3)
m1.metric("Reviews read per day", f"{int(per_day * share):,}")
m2.metric("Precision: read reviews that need action", f"{prec:.0%}")
m3.metric("Recall: complaints that get read", f"{rec:.0%}")
n1, n2 = st.columns(2)
n1.metric("Safety complaints that get read", f"{safe:.0%}")
n2.metric("Complaints left unread per day", f"{int(per_day * scores['action'].mean() * (1 - rec)):,}")

grid = np.arange(1, 51) / 100
curve = pd.DataFrame({
    "precision": [scores.iloc[order[: int(g * len(order))]]["action"].mean() for g in grid],
    "recall": [scores.iloc[order[: int(g * len(order))]]["action"].sum() / scores["action"].sum() for g in grid],
    "safety complaints read": [scores.iloc[order[: int(g * len(order))]]["safety"].sum() / scores["safety"].sum() for g in grid],
}, index=(grid * 100).astype(int))
st.line_chart(curve)
if safe < 0.9:
    st.warning("At this capacity, more than one in ten safety complaints is not read. Consider a safety word rule on top of the model.")
