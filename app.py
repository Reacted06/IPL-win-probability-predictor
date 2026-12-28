import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IPL Win Probability Predictor", layout="centered")
st.title("IPL Win Probability Predictor")

teams = [
    "Chennai Super Kings",
    "Deccan Chargers",
    "Delhi Capitals",
    "Delhi Daredevils",
    "Kings XI Punjab",
    "Kolkata Knight Riders",
    "Mumbai Indians",
    "Rajasthan Royals",
    "Royal Challengers Bangalore",
    "Sunrisers Hyderabad",
]

cities = [
    "Abu Dhabi",
    "Ahmedabad",
    "Bangalore",
    "Bengaluru",
    "Bloemfontein",
    "Cape Town",
    "Centurion",
    "Chandigarh",
    "Chennai",
    "Cuttack",
    "Delhi",
    "Dharamsala",
    "Durban",
    "East London",
    "Hyderabad",
    "Indore",
    "Jaipur",
    "Johannesburg",
    "Kimberley",
    "Kolkata",
    "Mohali",
    "Mumbai",
    "Nagpur",
    "Port Elizabeth",
    "Pune",
    "Raipur",
    "Ranchi",
    "Sharjah",
    "Visakhapatnam",
]


@st.cache_resource
def load_pipe():
    with open("pipe.pkl", "rb") as f:
        return pickle.load(f)

pipe = load_pipe()

col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox("Batting Team", sorted(teams))
with col2:
    bowling_team = st.selectbox("Bowling Team", sorted([t for t in teams if t != batting_team]))

selected_city = st.selectbox("Host City", sorted(cities))
target = st.number_input("Target Score", min_value=1, max_value=400, step=1)

col3, col4, col5 = st.columns(3)
with col3:
    score = st.number_input("Current Score", min_value=0, max_value=400, step=1)
with col4:
    overs = st.number_input("Overs Completed", min_value=0.0, max_value=20.0, step=0.1, format="%.1f")
with col5:
    wickets_fallen = st.number_input("Wickets Out", min_value=0, max_value=10, step=1)

if st.button("Predict Win Probability"):
    balls_completed = int(overs) * 6 + round((overs - int(overs)) * 10)
    balls_left = max(0, 120 - balls_completed)
    runs_left = target - score
    wickets_left = 10 - wickets_fallen

    crr = (score * 6 / balls_completed) if balls_completed > 0 else 0.0
    rrr = (runs_left * 6 / balls_left) if balls_left > 0 else 0.0

    input_df = pd.DataFrame([{
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "city": selected_city,
        "runs_left": runs_left,
        "balls_left": balls_left,
        "wickets": wickets_left,
        "total_runs_x": target,
        "crr": crr,
        "rrr": rrr,
    }])

    probs = pipe.predict_proba(input_df)[0]
    lose_prob, win_prob = probs[0] * 100, probs[1] * 100

    st.subheader("Prediction")
    st.metric(f"{batting_team} Win Probability", f"{win_prob:.1f}%")
    st.metric(f"{bowling_team} Win Probability", f"{lose_prob:.1f}%")
