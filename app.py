import pandas as pd
import streamlit as st

from model import COLUMNS, train

st.title("Network Attack Detector")
st.caption("A learning project trained on the NSL-KDD research dataset.")


@st.cache_resource(show_spinner="Training the model...")
def get_model():
    return train()


model, scores, matrix, importance, x_test = get_model()

for box, (name, value) in zip(st.columns(3), scores.items()):
    box.metric(name, f"{value:.1%}")

st.subheader("Results on unseen test data")
st.table(pd.DataFrame(matrix, index=["Actual normal", "Actual attack"],
                      columns=["Predicted normal", "Predicted attack"]))

st.subheader("Features the model relies on most (overall)")
st.bar_chart(importance)

st.subheader("Check network records")
file = st.file_uploader("Upload a CSV with the NSL-KDD column names (optional)", type="csv")
records = pd.read_csv(file) if file else x_test.sample(20, random_state=1)
if set(COLUMNS) <= set(records.columns):
    result = records[COLUMNS].copy()
    chance = model.predict_proba(result)[:, 1]
    result.insert(0, "Attack score", chance.round(2))
    result.insert(0, "Result", ["ATTACK" if c >= 0.5 else "normal" for c in chance])
    st.dataframe(result)
else:
    st.error("The CSV is missing some columns.")
