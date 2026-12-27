"""Entry point: streamlit run streamlitapp.py"""

import plotly.io as pio
import streamlit as st
from urllib.parse import quote

from moss_app.config import (COUNTIES_EACH_SPECIES_FILE, DEDUPLICATED_FILE, PAGE_TITLE,
                             PLOTLY_TEMPLATE, TIMELINE_FIRST_YEAR, TIMELINE_LAST_YEAR, TIMELINE_MIN_DATE)
from moss_app.data_loading import load_deduplicated, load_pickle
from moss_app.figures import (make_ncounties_each_species_fig, make_species_counts_fig,
                              make_species_each_county_fig, make_timeline_fig)
from moss_app.filters import render_sidebar
from moss_app.map_view import render_map_tab
from moss_app.stats import make_species_counts, make_ncounties_each_species, make_species_each_county, make_count_by_year

pio.templates.default = PLOTLY_TEMPLATE

st.set_page_config(layout='wide')
st.title(PAGE_TITLE)
st.warning(body='*:red[Warning: This web page and associated data are under development.]*',
           icon=':material/warning:')

to = "chuck.anderson@colostate.edu"
subject = "Moss List question, request, or comment"
url = f"mailto:{quote(to, safe='@,')}?subject={quote(subject)}"
st.link_button("*:red[Click here to send questions and suggestions by email.]*", url, icon=":material/mail:")


# Data
# DEDUPLICATED_FILE = "j.tab"
deduplicated = load_deduplicated(DEDUPLICATED_FILE)
# deduplicated['eventDateFixed'].unique()

# import numpy as np
# print(f"{np.unique(deduplicated.columns, return_counts=True)=}")

print('A', len(deduplicated['species'].unique()))

    # Sidebar filters -> samples used by every tab
selected, year_range = render_sidebar(deduplicated)
## print('selected--', len(selected)) # ['gps_source'].head())

print('B', len(selected['species'].unique()))

map_tab, species_tab, county_tab, counties_species_tab, timeline_tab = st.tabs(
    ('Map and Table', 'Samples Each Species', 'Species Each County',
     'Counties each Species', 'Timeline'))

with map_tab:
    selected, map_selected = render_map_tab(selected)

print('C', len(selected['species'].unique()))

print(f'SHAPE {selected.shape=}')
print(f'COL {selected.columns=}')
print(f"{len(selected['species'].unique())=}")


species_counts = make_species_counts(selected)
# print(f'{species_counts=}')
species_each_county = make_species_each_county(selected).sort_values(by='Number of Species', ascending=True)
# print(f'{species_each_county=}')
ncounties_each_species = make_ncounties_each_species(selected)
# print(f'NCOUNTIES {ncounties_each_species=}')
count_by_year = make_count_by_year(selected, year_range)

# Charts follow the map selection if one was made, otherwise the sidebar filters.
# chart_samples = selected_these if map_selected else selected

with species_tab:
    st.markdown(':green[Click and drag on chart to see more species.]')
    fig = make_species_counts_fig(species_counts)
    fig.update_layout(dragmode="pan")
    # fig.update_yaxes(fixedrange=False)
    st.plotly_chart(fig,
                    # config={'displayModeBar': True,
                    #         # 'responsive': True,
                    #         'displaylogo': False,
                    #         'scrollZoom': True,
                    #         'modeBarButtonsToRemove': [
                    #             'select2d',
                    #             'lasso2d',
                    #             'autoScale2d',
                    #             'toImage']
                    #         },
                    # height='stretch'
                    )

with county_tab:
    st.markdown(':green[Click and drag on chart to see more counties.]')
    st.plotly_chart(make_species_each_county_fig(species_each_county), config={'displayModeBar': True})

with counties_species_tab:
    st.markdown(':green[Click and drag on chart to see more species.]')
    st.plotly_chart(make_ncounties_each_species_fig(ncounties_each_species), config={'displayModeBar': True})

with timeline_tab:
    st.markdown(':green[Click and drag on chart to zoom in]')
    st.plotly_chart(make_timeline_fig(count_by_year), config={'displayModeBar': True})
