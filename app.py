"""Can you predict tomorrow's electricity price? Companion app of the time-series project."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
BLUE, ORANGE, INK, GREY, LINE = "#257de0", "#d9541a", "#191919", "#666666", "#e7e7e7"
MODELS = {
    "Final model": "The average of ARMA, GRU and Chronos, each told the weather forecast and the public holidays.",
    "GRU": "A small neural network trained on French prices and grid data. It is not told the weather forecast.",
    "Chronos": "A foundation model trained on many other time series. It is not told the weather forecast.",
    "ARMA": "The classic model: weekday effects plus the last few price changes.",
    "VAR": "Price, weather and grid modelled together, using their past week.",
    "Same as yesterday": "No model at all: tomorrow's price is today's price. This is the score to beat.",
}

st.set_page_config(page_title="Tomorrow's electricity price", page_icon="⚡", layout="centered")


@st.cache_data
def load():
    daily = pd.read_csv(DATA / "daily.csv", index_col="date", parse_dates=True)
    forecasts = pd.read_csv(DATA / "forecasts_2026.csv", index_col="date", parse_dates=True)
    return daily, forecasts


daily, forecasts = load()
price = daily["price"]
truth = price.loc[forecasts.index]
before = price.shift(1).loc[forecasts.index]
wild = (truth - before).abs() >= (truth - before).abs().quantile(0.9)


def euros(value):
    return f"{value:,.0f}\u00a0€".replace("-", "−")      # a space that never breaks across lines


def day_name(day):
    return f"{day:%A} {day.day} {day:%B %Y}"


def style(fig, height=360, ytitle="€ per MWh"):
    fig.update_layout(
        height=height, margin=dict(l=8, r=12, t=36, b=8), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=INK, size=14), hoverlabel=dict(bgcolor="white", font_color=INK),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, xanchor="left"))
    fig.update_xaxes(showgrid=False, tickfont_color=GREY, title_font_color=GREY)
    fig.update_yaxes(gridcolor=LINE, zeroline=True, zerolinecolor="#b5b5b5", tickfont_color=GREY,
                     title_font_color=GREY, title_text=ytitle)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------- the game
def new_day():
    seen = st.session_state.setdefault("seen", [])
    left = [d for d in forecasts.index if d not in seen]
    if not left:
        seen.clear()
        left = list(forecasts.index)
    day = left[np.random.default_rng().integers(len(left))]
    seen.append(day)
    st.session_state.update(day=day, revealed=False, guess=int(round(before[day])))


def reveal():
    day = st.session_state.day
    st.session_state.revealed = True
    st.session_state.setdefault("scores", []).append({
        "You": abs(st.session_state.guess - truth[day]),
        "Final model": abs(forecasts.at[day, "Final model"] - truth[day]),
        "Same as yesterday": abs(before[day] - truth[day])})


def game():
    if "day" not in st.session_state:
        new_day()
    day, revealed = st.session_state.day, st.session_state.revealed
    st.subheader(f"What did electricity cost on {day_name(day)}?")
    st.write(
        f"The day before, it cost **{euros(before[day])}** per MWh. The weather forecast says "
        f"**{forecasts.at[day, 'temperature_forecast']:.0f} °C** and wind of "
        f"**{forecasts.at[day, 'wind_speed_forecast']:.0f} km/h** "
        f"(the 2026 average is {forecasts['wind_speed_forecast'].mean():.0f} km/h).")

    past = price.loc[day - pd.Timedelta(days=21):day - pd.Timedelta(days=1)]
    guess, model, real = st.session_state.guess, forecasts.at[day, "Final model"], truth[day]
    fig = go.Figure(go.Scatter(x=past.index, y=past, mode="lines+markers", line=dict(color=BLUE, width=2),
                               marker_size=6, name="Price so far",
                               hovertemplate="%{x|%a %d %b}: %{y:.0f} €<extra></extra>"))
    points = [("Your guess", guess, "circle-open", INK)]
    if revealed:
        points += [("Final model", model, "diamond", ORANGE), ("Real price", real, "circle", BLUE)]
    for name, value, symbol, color in points:
        fig.add_scatter(x=[day], y=[value], mode="markers", name=name,
                        marker=dict(symbol=symbol, size=14, color=color, line=dict(width=2, color=color)),
                        hovertemplate=f"{name}: %{{y:.0f}} €<extra></extra>")
    style(fig, 340)
    fig.update_xaxes(range=[past.index[0] - pd.Timedelta(hours=12), day + pd.Timedelta(days=1)], tickformat="%d %b")
    show(fig)

    st.slider("Your guess, in € per MWh", -50, 420, key="guess", disabled=revealed)
    if not revealed:
        st.button("Reveal the price", type="primary", on_click=reveal)
        return

    mine, its = abs(guess - real), abs(model - real)
    verdict = "You beat the model." if mine < its else "The model was closer." if its < mine else "It's a tie."
    st.markdown(f"#### The real price was {euros(real)}. {verdict}")
    st.write(f"You were off by {euros(mine)}, and the model by {euros(its)}.")
    st.button("Try another day", type="primary", on_click=new_day)

    scores = pd.DataFrame(st.session_state.scores)
    if len(scores) > 1:
        st.write(f"**Average error after {len(scores)} days**")
        with st.container(horizontal=True, gap="large"):
            for name, value in scores.mean().items():
                st.metric(name, f"{value:.1f} €", width="content")
    if len(scores) < 10:
        st.caption("A few days are mostly luck. Over all of 2026, the final model was off by "
                   f"{(forecasts['Final model'] - truth).abs().mean():.1f} € on average.")


# ---------------------------------------------------------------- the models
def models():
    st.subheader("How close did each model get in 2026?")
    name = st.selectbox("Model", list(MODELS))
    st.write(MODELS[name])
    forecast = forecasts[name]
    error = (forecast - truth).abs()

    with st.container(horizontal=True, gap="large"):
        st.metric("Average error", f"{error.mean():.1f} €", width="content")
        st.metric("Typical day (median)", f"{error.median():.1f} €", width="content")
        st.metric("Wildest 10% of days", f"{error[wild].mean():.1f} €", width="content")

    months = ["All of 2026"] + [f"{m:%B}" for m in pd.date_range("2026-01-01", "2026-12-01", freq="MS")]
    month = st.selectbox("Period", months)
    keep = slice(None) if month == months[0] else truth.index.month == months.index(month)
    fig = go.Figure()
    fig.add_scatter(x=truth[keep].index, y=truth[keep], name="Real price", line=dict(color=BLUE, width=2),
                    hovertemplate="%{y:.0f} €")
    fig.add_scatter(x=truth[keep].index, y=forecast[keep], name=name, line=dict(color=ORANGE, width=2, dash="dot"),
                    hovertemplate="%{y:.0f} €")
    style(fig, 380)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(tickformat="%b" if month == months[0] else "%d %b", hoverformat="%a %d %b %Y")
    show(fig)

    st.write("**Average error of every model**")
    mae = forecasts[list(MODELS)].sub(truth, axis=0).abs().mean().sort_values(ascending=False)
    bars = go.Figure(go.Bar(
        x=mae, y=mae.index, orientation="h", width=0.55, text=[f"{v:.1f} €" for v in mae],
        textposition="outside", cliponaxis=False, marker_color=[BLUE if m == name else "#b9cfe8" for m in mae.index],
        hovertemplate="%{y}: %{x:.1f} €<extra></extra>"))
    style(bars, 290, None)
    bars.update_layout(margin=dict(t=4, r=60))
    bars.update_xaxes(visible=False)
    bars.update_yaxes(tickfont_color=INK, showgrid=False)
    show(bars)
    st.caption("Every day was predicted using only earlier days, plus the weather forecast for the final model. "
               "The idea of adding the weather came after seeing the first 2026 results, so this is not a perfectly clean test.")


# ---------------------------------------------------------------- the weather
def weather():
    st.subheader("Does the weather move the price?")
    choices = {"Wind": ("Wind power", "wind_gw", "GW"), "Solar": ("Solar power", "solar_gw", "GW"),
               "Demand": ("Demand", "demand_gw", "GW"), "Temperature": ("Temperature", "temperature", "°C")}
    pick = st.segmented_control("Compare the price with", list(choices), default="Wind", required=True)
    name, column, unit = choices[pick]
    recent = daily.loc["2023":"2025"].copy()
    recent["ratio"] = (100 * price / price.rolling(31, center=True).mean()).loc["2023":"2025"]
    rank = recent[column].groupby(recent.index.to_period("M")).rank(pct=True)
    thirds = pd.cut(rank, [0, 1 / 3, 2 / 3, 1], labels=["Low", "Medium", "High"])
    level = recent["ratio"].groupby(thirds, observed=True).mean()

    st.write(f"On the days with the highest {name.lower()} of each month, electricity costs "
             f"**{level['High']:.0f}%** of its usual monthly price. On the days with the lowest, it costs **{level['Low']:.0f}%**.")
    bars = go.Figure(go.Bar(x=level.index.astype(str), y=level, width=0.5, marker_color=BLUE,
                            text=[f"{v:.0f}" for v in level], textposition="outside", cliponaxis=False,
                            hovertemplate="%{x}: %{y:.0f}<extra></extra>"))
    bars.add_hline(y=100, line=dict(color=GREY, width=1, dash="dash"))
    style(bars, 300, "Usual monthly price = 100")
    bars.update_yaxes(range=[0, 140])
    bars.update_xaxes(title_text=f"{name} that day")
    show(bars)

    st.write("**Every day from 2023 to 2025**")
    dots = go.Figure(go.Scatter(
        x=recent[column], y=recent["price"], mode="markers", marker=dict(color=BLUE, size=7, opacity=0.4),
        customdata=recent.index.strftime("%a %d %b %Y"),
        hovertemplate=f"%{{customdata}}<br>{name}: %{{x:.1f}} {unit}<br>Price: %{{y:.0f}} €<extra></extra>"))
    style(dots, 380)
    dots.update_xaxes(title_text=f"{name} ({unit})")
    show(dots)
    notes = {
        "Wind power": "The price cannot change the wind, so this link is easier to read as cause and effect than most.",
        "Solar power": "Sunny days are often less windy, and a daily average hides the cheap hours around midday.",
        "Demand": "Part of this is the working week: weekends have both lower demand and lower prices.",
        "Temperature": "Cold weather raises demand because many French homes use electric heating."}
    st.caption(notes[name])


# ---------------------------------------------------------------- the history
def history():
    st.subheader("Twelve years of prices")
    first, last = st.slider("Years", 2015, 2026, (2015, 2026))
    part = price.loc[str(first):str(last)]
    below = part[part < 0]
    fig = go.Figure(go.Scatter(x=part.index, y=part, line=dict(color=BLUE, width=1.2), name="Daily price",
                               hovertemplate="%{x|%a %d %b %Y}: %{y:.0f} €<extra></extra>"))
    if len(below):
        fig.add_scatter(x=below.index, y=below, mode="markers", name="Below zero",
                        marker=dict(color=ORANGE, size=9, line=dict(color="white", width=1)),
                        hovertemplate="%{x|%a %d %b %Y}: %{y:.0f} €<extra></extra>")
    style(fig, 420)
    show(fig)
    with st.container(horizontal=True, gap="large"):
        st.metric("Average", euros(part.mean()), width="content")
        st.metric("Highest", euros(part.max()), help=day_name(part.idxmax()), width="content")
        st.metric("Lowest", euros(part.min()), help=day_name(part.idxmin()), width="content")
        st.metric("Days below zero", len(below), width="content")
    st.caption("A negative price means that producers pay to have their electricity taken.")


# Streamlit forgets a slider that is not on screen: keep the guess while visiting other sections
if "guess" in st.session_state:
    st.session_state.guess = st.session_state.guess

st.title("Can you predict tomorrow's electricity price?")
st.write("France's wholesale price has gone from −40\u00a0€ to 740\u00a0€ per MWh. Make a guess with the same kind "
         "of information as our model, then see who was closer.")

# Pages rather than tabs: only the one on screen is computed
pages = {"Guess": game, "Models": models, "Weather": weather, "History": history}
choice = st.segmented_control("Section", list(pages), default="Guess", required=True,
                              label_visibility="collapsed", key="page")
pages[choice]()

st.divider()
st.caption("Daily average day-ahead prices, not household bills. Data: Ember (prices), RTE éCO2mix (grid), "
           "Open-Meteo (weather), up to 23 December 2026. A student project, not trading advice.")
