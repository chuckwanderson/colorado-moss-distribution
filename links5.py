import pandas as pd
import streamlit as st

df = pd.DataFrame({
    "Name": ["Moss 1",
             "Moss 2"],
    "Links": [
        [("BRIT", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2508919"),
         ("DUKE", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=3156276"),
         ("DUKE", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=3188968"),
         ("DUKE", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=3322001"),
         ("F", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2314287"),
         ("F", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2314291"),
         ("F", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2314295"),
         ("FH", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=3709960"),
         ("FH", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=3709962"),
         ("MIN", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=3448087"),
         ("MIN", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=3448980")],
        
        [("PH", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2862148"),
         ("PH", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2862152"),
         ("PH", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2862153"),
         ("TENN", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2471139"),
         ("TENN", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2471140"),
         ("US", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=7124635"),
         ("US", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=7203366"),
         ("WIS", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=2466588"),
         ("WTU", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=1375990"),
         ("WTU", "https://bryophyteportal.org/portal/collections/individual/index.php?occid=1375992")]]})

@st.dialog("Links")
def show_links(links):
    st.markdown(" ".join(f"[{label}]({url})" for label, url in links))

# @st.dialog("Links")
# def show_links(links):
#     for label, url in links:
#         st.markdown(f"[{label}]({url})")

def remember_row():
    st.session_state.selected_row = st.session_state.links_click["row"]

view = df.assign(Links="click here")

st.dataframe(
    view,
    column_config={
        "Links": st.column_config.ButtonColumn(
            "Links", type="tertiary", on_click=remember_row, key="links_click"
        )
    },
    hide_index=True,
    height="content",
)

if "selected_row" in st.session_state:
    row = st.session_state.pop("selected_row")
    print('selected_row', df['Links'].iloc[row])
    show_links(df["Links"].iloc[row])
