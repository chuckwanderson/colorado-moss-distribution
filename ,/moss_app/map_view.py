"""The 'Map and Table' tab."""

import json

import plotly.graph_objects as go
import streamlit as st
import ast
import numpy as np  # remove

from .config import (DEFAULT_TABLE_COLUMNS, DOWNLOAD_FILENAME, MAP_CENTER, MAP_HEIGHT,
                     MAP_ZOOM, USGS_TILES)
from .geo import get_county_boundaries

def plottable(samples):
    use_this = samples['use_this_gps']
    return samples[(use_this != 'none') & (use_this != '') & (use_this != '(0, 0)')]

def build_map_figure(samples):
    valid = plottable(samples)
    gps = valid['use_this_gps'].apply(ast.literal_eval)
    lat = gps.str[0]
    lon = gps.str[1]

    # lat = gps.apply(lambda x: eval(x)[0])
    # lon = gps.apply(lambda x: eval(x)[1])

    fig = go.Figure(go.Scattermap(  # black outline under the yellow dots
        lat=lat, lon=lon, mode='markers',
        marker={'color': 'Black', 'size': 8},
        hoverinfo='skip', showlegend=False))


    # Must include every point so selected indices map back to the table rows.
    fig.add_trace(go.Scattermap(
        lat=lat, lon=lon, mode='markers',
        marker={'color': 'Yellow', 'size': 6},
        selected=dict(marker=dict(color='yellow', opacity=1.0, size=6)),
        unselected=dict(marker=dict(color='orange', opacity=0.05, size=6)),
        customdata=valid[['species', 'recordedBy', 'countyFixed', 'eventDateFixed']],
        hovertemplate=("%{customdata[0]}<br>"
                       "%{customdata[1]}<br>"
                       "%{customdata[2]}<br>"
                       "%{customdata[3]}"
                       "<extra></extra>")))

    counties = get_county_boundaries()
    fig.update_layout(
        map_layers=[
            {'below': 'traces', 'sourcetype': 'raster',
             'sourceattribution': 'United States Geological Survey',
             'source': [USGS_TILES], 'opacity': 0.3},
            {'source': json.loads(counties.geometry.to_json()), 'below': 'traces',
             'type': 'line', 'color': 'black', 'line': {'width': 0.5}},
        ],
        hovermode='closest', showlegend=False, height=MAP_HEIGHT,
        map=dict(bearing=0, center=go.layout.map.Center(**MAP_CENTER),
                 style='open-street-map', pitch=0, zoom=MAP_ZOOM),
    )
    return fig


## Following functions for creating and showing active packet links

def make_links(row):
    # row like [('CINC', 'https://bryophyteportal.org/portal/collections/individual/index.php?occid=6132572'), ('CINC', 'https://bryophyteportal.org/portal/collections/individual/index.php?occid=6132595')

    print('Start of MAKE_LINKS  row=', row)
    if isinstance(row, str):
        # print('row is a str')
        if ', ' in row:
            result = [(x[:x.index(':')], x[x.index(':') + 2:]) for x in row.split(', ')]
            print('MAKE LINKS', result)
        else:
            result = row
            print('MAKE LINKS single', result)
    else:
        # print('row is not a str')
        result = [(x[:x.index(':')], x[x.index(':') + 2:]) for x in row[0].split(', ')]
        print('MAKE LINKS from row not a str ', result)
    # except:
    #     print('ERROR', row)
    #     print('row[0]', row[0])
    return result

@st.dialog("packets")
def show_links(links):
    links = ast.literal_eval(links)
    print('links', links)
    # print('paired', [(a, b) for a, b in links])
    for z in links:
        print(z)
    st.markdown(" ".join(f"[{label}]({url})" for (label, url) in links))

def remember_row():
    st.session_state.selected_row = st.session_state.links_click["row"]
    print(f'REMEMBER ROW {st.session_state.selected_row=}')


## end of packet link functions


def render_map_tab(samples):
    """Draw the map and table. Returns (samples_in_table, map_was_used_to_select)."""
    st.text('Use the box or lasso selection tools to select samples to appear in the '
            'table below the map. Double click on the map to clear your current selection.')

    samples.to_csv('samples.tsv', sep='\t')
    # print(f"{np.unique(samples['gps_source'], return_counts=True)=}")

    event = st.plotly_chart(build_map_figure(samples), on_select='rerun',
                            key='selected_points',
                            selection_mode=('points', 'box', 'lasso'),
                            width='content',
                            config={'displayModeBar': True})

    picked = event.selection['points']  # _indices']
    selected_positions = sorted([p['point_index'] for p in picked if p['curve_number'] == 1])
    # print(f'{picked=}')
    # if len() > 0:
    #     print('picked', f'{samples.iloc[picked[0]['point_index']]=}')

    map_selected = len(selected_positions) > 0
    shown = plottable(samples).iloc[selected_positions] if map_selected else samples
    # shown = shown.rename(columns={'references': 'packets'})
    
    # shown.to_csv('shown.csv')
    # print(f"{picked=} {shown['use_this_gps']=}")

    columns = st.multiselect('Columns', shown.columns, default=DEFAULT_TABLE_COLUMNS)

    table = shown[columns]

    st.write(f'Selected {table.shape[0]:,d} samples.  Scroll down in the table to see all '
             'samples. Click on a column heading to sort by that column.')

    # print('COLUMNS', columns)
    if 'packets' in columns:
        # create links for packets
        # print('table packets', table['packets'])
        # table['packets'].to_csv('first.csv')
        # table['packets'] = table['packets'].apply(make_links)
        # table['packets'].to_csv('second.csv')

        view = table.assign(packets="click here")

        st.dataframe(
            view,
            column_config={
                "packets": st.column_config.ButtonColumn(
                    "packets", type="tertiary", on_click=remember_row, key="links_click"
                )
            },
            hide_index=True,
            # height="content",
        )

        if "selected_row" in st.session_state:
            row = st.session_state.pop("selected_row")
            print('SELECTED_ROW', table['packets'].iloc[row])
            show_links(table["packets"].iloc[row])

    else:
        st.dataframe(table, hide_index=True)
        # st.dataframe(table, hide_index=True,
        #              column_config={'packets': st.column_config.LinkColumn(
        #                  'links to packets', display_text='packet')})

    st.download_button(label=f'**Download this table to {DOWNLOAD_FILENAME}**',
                       data=table.to_csv(index=False).encode('utf-8'),
                       file_name=DOWNLOAD_FILENAME, mime='text/csv')

    return samples, map_selected
    # return table, map_selected
