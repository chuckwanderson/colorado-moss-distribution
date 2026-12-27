import pandas as pd
import streamlit as st

df = pd.DataFrame({
    "Name": ["Search", "Dev"],
    "Links": [
        "https://www.google.com, https://www.bing.com",
        "https://github.com, https://stackoverflow.com",
    ],
})

def make_links(cell):
    urls = [u.strip() for u in cell.split(",")]
    return "<br>".join(f'<a href="{u}" target="_blank">{u}</a>' for u in urls)

df["Links"] = df["Links"].apply(make_links)

st.markdown(df.to_html(escape=False, index=False), unsafe_allow_html=True)
