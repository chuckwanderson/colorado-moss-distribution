"""Plotly bar-chart builders for the summary tabs."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# from .config import TIMELINE_FIRST_YEAR, TIMELINE_LAST_YEAR, TIMELINE_MIN_DATE

height = 600

def _style_horizontal_bar(fig, categoryorder=None):
    # yaxis = {'automargin': True, 'dtick': 1, 'title': None}
    yaxis = {'automargin': True, 'title': None}
    if categoryorder:
        yaxis['categoryorder'] = categoryorder
    fig.update_layout(yaxis=yaxis, xaxis={'fixedrange': True}, dragmode='pan')
    # fig.update_layout(xaxis={'fixedrange': True}, dragmode='pan')
    return fig


def make_species_counts_fig(counts):
    # counts = make_species_counts(df)
    total = counts['Number of Samples'].sum()
    fig = px.bar(counts, y='Species', x='Number of Samples', orientation='h',
                 title=f'Number of samples for each species. '
                       f'Totals of {len(counts)} species and {total:,} samples.',
                 # range_y=[total - 0.5 - total / 10, total - 0.5],
                 barmode='overlay',
                 height=height,
                 # range_y=[total * 0.2, total])  #, height="stretch")  # height=1000,
                 )
    return _style_horizontal_bar(fig, categoryorder='total ascending')


def make_species_each_county_fig(species_each_county):
    # per_county = make_species_in_each_county(df).sort_values(by='Number of Species', ascending=True)
    fig = px.bar(species_each_county, x='Number of Species', y='County',
                 # title=f'Number of Species (out of {n_species}) in Each County',
                 title=f'Number of Species',
                 orientation='h', height=height, barmode='overlay')
    return _style_horizontal_bar(fig, categoryorder='total descending')


def make_ncounties_each_species_fig(ncounties_each_species):
    # ncounties_each_species['Species'] = ncounties_each_species['Species'].apply(lambda n: ' '.join(n.split()[:2]))
    ncounties_each_species = ncounties_each_species.sort_values(by='Number of Counties', ascending=True)
    print(f' NCOUNTIES {ncounties_each_species}') 
    high = float(len(ncounties_each_species)) + 1
    low = high - high * 0.05
    fig = px.bar(ncounties_each_species, x='Number of Counties', y='Species',
                 title='Number of Counties With Each Species',
                 orientation='h', height=height, barmode='overlay')  #  range_y=[low, high],
    return _style_horizontal_bar(fig, categoryorder='total descending')


@st.cache_data
def make_timeline_fig(counts_by_year):
    fig = px.bar(x=counts_by_year['count'], y=counts_by_year['Date'], height=height,
                 barmode='overlay',
                 labels={'x': 'Number of Collections', 'y': 'Year'})
    # fig.update_yaxes(type='category')  # , dtick=1)
    # fig.update_xaxes(tickangle=45)
    return _style_horizontal_bar(fig) #, categoryorder='total descending')
