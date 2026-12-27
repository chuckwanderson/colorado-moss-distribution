"""Summary tables computed from sample dataframes."""

import datetime as dt
import numpy as np
import pandas as pd
from .config import TIMELINE_FIRST_YEAR, TIMELINE_LAST_YEAR, TIMELINE_MIN_DATE

def make_species_counts(df):
    """Number of samples for each accepted name, most common first."""
    # species = df['acceptedNameWithAuth'].apply(lambda n: ' '.join(n.split()[:2]))
    species = df['species']
    uniqs, counts = np.unique(species, return_counts=True)
    result = pd.DataFrame(zip(uniqs, counts), columns=('Species', 'Number of Samples'))
    return result.sort_values(by='Number of Samples', ascending=False)


def make_species_each_county(df):
    """Number of distinct species in each county."""
    df['countyFixed'] = df['countyFixed'].fillna(' ')
    rows = []
    for county in np.unique(df['countyFixed']):
        in_county = df[df['countyFixed'] == county]
        rows.append([county, len(np.unique(in_county['acceptedNameWithAuth']))])
    return pd.DataFrame(rows, columns=('County', 'Number of Species'))


def make_ncounties_each_species(df):
    """Offline helper that builds counties_each_species.pkl (not used by the running app)."""
    groups = df.groupby('species')
    # print(f'NC {len(list(groups))=}')
    counts = [len(g['countyFixed'].unique()) for n, g in groups]
    # print('NC', counts)
    result = [(n, len(g['countyFixed'].unique())) for n, g in df.groupby('species')]
    # print('NC', result)
    # result = []
    # print(f"{len(df.groupby('species'))=}")
    # for specie, group_df in df.groupby('species'):
    #     result.append([specie, len(group_df['countyFixed'].unique())])
    return pd.DataFrame(result, columns=('Species', 'Number of Counties'))


# def _valid_event_dates(event_dates):
#     valid = []
#     for d in event_dates:
#         if pd.isna(d):
#             continue
#         try:
#             print(f'EVEMT DATES {d}')
#             z = dt.datetime.strptime(d, '%Y-%m-%d')
#             print(f'Z {z}')
#         except ValueError:
#             continue
#         if d > TIMELINE_MIN_DATE:
#             valid.append(d)
#     return np.array(valid)

def make_count_by_year(df, year_range):
    event_dates = df['eventDateFixed']
    # print(f'MAKE_COUNT_BY_YEAR {event_dates=}')
    # valid = _valid_event_dates(event_dates)
    valid = event_dates
    # print(f'valid MAKE_COUNT_BY_YEAR {valid=}')
    # years = [d[:4] for d in valid]
    years = [int(d[:4]) for d in valid]
    rows = [[str(y), years.count(y)] for y in range(year_range[0], year_range[1] + 1)]  # min(years), max(years) + 1)]
    return pd.DataFrame(rows, columns=('Date', 'count'))

