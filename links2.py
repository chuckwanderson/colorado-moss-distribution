import pandas as pd
import streamlit as st

df = pd.DataFrame({
    "Name": [f"Item {i}" for i in range(1, 51)],
    "Links": ["https://www.google.com, https://github.com"] * 50,
})

def make_links(cell):
    urls = [u.strip() for u in cell.split(",")]
    return " · ".join(f"[{u}]({u})" for u in urls)

df["Links"] = df["Links"].apply(make_links)

st.table(df, height=400)  # scrolls past 400 px
