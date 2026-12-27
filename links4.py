import pandas as pd
import streamlit as st

# 1. Sample data with multiple links per row
df = pd.DataFrame(
    {
        "Project": ["Streamlit", "Pandas", "Plotly"],
        "Links": [
            [
                ("COLO", "https://docs.streamlit.io"),
                ("DBG", "https://github.com/streamlit/streamlit"),
            ],
            [
                ("OH", "https://pydata.org"),
                ("DUKE", "https://github.com"),
            ],
            [("Website", "https://plotly.com")],
        ],
    }
)


# 2. Convert each list of (label, url) pairs into a single Markdown string
def format_markdown_links(link_list):
  return " • ".join(f"[{label}]({url})" for label, url in link_list)


df["Links"] = df["Links"].apply(format_markdown_links)

# 3. Render with MarkdownColumn
st.dataframe(
    df,
    column_config={
        "Links": st.column_config.MarkdownColumn(
            label="Resources",
            help="Click any cell to open clickable links",
            width="large",
        )
    },
    hide_index=True,
)
