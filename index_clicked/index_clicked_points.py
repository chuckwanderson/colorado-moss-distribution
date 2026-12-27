import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("points.csv", sep='\t')   # needs "lat" and "lon" columns

df = load_data()

fig = go.Figure(go.Scattermap(
    lat=df["lat"],
    lon=df["lon"],
    mode="markers",
    marker={"size": 10, "color": 'Blue'},
    customdata=df.index,
    hovertemplate="Row %{customdata}<extra></extra>",
))
fig.update_layout(
    map_style="open-street-map",
    map_zoom=10,
    map_center={"lat": df["lat"].mean(), "lon": df["lon"].mean()},
    margin={"l": 0, "r": 0, "t": 0, "b": 0},
    height=500,
)

# Render the chart and capture click/selection events
event = st.plotly_chart(
    fig,
    on_select="rerun",          # rerun the script when a point is clicked
    selection_mode="points",
    key="map",
    use_container_width=True,
)

# Map the clicked point(s) back to dataframe rows
points = event.selection["points"]
selected_pos = [p["point_index"] for p in points]   # positions in the trace == df row positions

if selected_pos:
    st.subheader("Selected row")
    st.dataframe(df.iloc[selected_pos])
    st.caption(f"Spreadsheet row number: {selected_pos[0] + 2} (header is row 1)")
else:
    st.info("Click a point on the map to select its row.")

# Full table with the selected row highlighted
def highlight(row):
    color = "background-color: #ffe08a; color: black" if row.name in df.index[selected_pos] else ""
    return [color] * len(row)

st.subheader("All data")
st.dataframe(df.style.apply(highlight, axis=1), use_container_width=True)
