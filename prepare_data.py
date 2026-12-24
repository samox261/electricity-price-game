"""Gathers the project's saved results into the small files the app reads.

Run from the project's app folder, only when the project's results change.
"""
from pathlib import Path

import pandas as pd

APP = Path(__file__).parent
DATA = APP.parent / "data"


def read(name):
    return pd.read_csv(DATA / f"{name}.csv", index_col="date", parse_dates=True)


price = read("prices")["France"].asfreq("D").interpolate()
grid, weather = read("grid"), read("weather")
daily = pd.DataFrame({
    "price": price, "wind_gw": grid["wind"] / 1000, "solar_gw": grid["solar"] / 1000,
    "demand_gw": grid["load"] / 1000, "temperature": weather["temperature"]})
daily.round(3).to_csv(APP / "data" / "daily.csv", index_label="date")

classic, gru, chronos = (read(f"forecasts/{n}") for n in ["classic", "gru", "chronos"])
arma2, gru2, chronos2 = (read(f"forecasts/improved_{n}_2026") for n in ["arma", "gru", "chronos"])
best = pd.concat([arma2["ARMA + both"], gru2["GRU + both"], chronos2["Chronos + both"]], axis=1)
forecasts = pd.DataFrame({
    "Final model": best.mean(axis=1),
    "GRU": gru["GRU, price and grid"],
    "Chronos": chronos["Chronos, price and grid"],
    "ARMA": classic["ARMA"],
    "VAR": classic["VAR"],
    "Same as yesterday": classic["Same as yesterday"]})
expected = read("weather_forecast")
forecasts["temperature_forecast"] = expected["temperature"]
forecasts["wind_speed_forecast"] = expected["wind_speed"]
assert forecasts.notna().all().all() and daily.notna().all().all()
forecasts.round(3).to_csv(APP / "data" / "forecasts_2026.csv", index_label="date")
print(len(daily), len(forecasts), forecasts.iloc[:, :6].sub(price["2026"], axis=0).abs().mean().round(1).to_dict())
