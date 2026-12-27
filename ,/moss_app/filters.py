"""Sidebar widgets. Each function narrows the dataframe and returns it."""

import pandas as pd
import streamlit as st
from .stats import make_species_counts

def _reset_sidebar_selections():
    st.session_state['sidebar_version'] += 1


# def _fix_date_string(dstr):
#     """Repair malformed date strings such as 20070114, 0000-.., or ..-00-00."""
#     if dstr[4] != '-':
#         dstr = dstr[:4] + '-' + dstr[5:]
#     if len(dstr) == 8:  # 20070114
#         dstr = dstr[:4] + '-' + dstr[4:6] + '-' + dstr[6:8]
#     if dstr.startswith('0000'):
#         dstr = '2000' + dstr[4:]
#     if dstr.endswith('00-00'):
#         dstr = dstr[:4] + '-01-01'
#     if dstr.endswith('00'):
#         dstr = dstr[:8] + '01'
#     if dstr[5:7] == '00':
#         dstr = dstr[:5] + '01' + dstr[7:]
#     return dstr


# def _with_valid_gps(df):
#     gps = df['use_this_gps']
#     return df[(~pd.isna(gps)) & (gps != (0, 0)) & (gps != (-1, -1))]


def _species_filter(selected, key):
    chosen = st.multiselect('Species', sorted(selected['species'].unique()), key=f'selected_species_{key}')
    if chosen:
        selected = selected[selected['species'].isin(chosen)]
    return selected


def _times_collected_filter(selected, key):  # , species_counts, key):
    # print(f"TIMES_COLLECTED {selected.shape=}")
    species_counts = make_species_counts(selected)
    # print(f'in _times_collected_filter {species_counts.columns=}')
    counts = species_counts['Number of Samples']
    # print('counts', counts)
    minv, maxv = counts.min(), counts.max()
    if minv == maxv:
        maxv += 1
    use_ntimes = st.slider(
        'Select a range of number of times species collected:',
        min_value=minv, max_value=maxv,
        value=(minv, maxv),
        key=f'selected_times_collected_{key}')

    # print(f'{use_ntimes=}')
    # print(f'{len(counts)=}')
    # print(f'{counts.between(*use_ntimes)=}')

    if use_ntimes:

        in_range = species_counts[counts.between(*use_ntimes)]
        selected = selected[selected['species'].isin(in_range['Species'])]        
        # print('USE_NTIMES',  use_ntimes)
        # print(f"{len(in_range)=}")
        # print(f'{selected.shape=}')

    # # print('lo, hi', lo, hi)
    # # print('sum', sum((lo <= species_counts['count']) & (species_counts['count'] <= hi)))
    
    # in_range = species_counts[(lo <= species_counts['count']) & (species_counts['count'] <= hi)]
    # # print('in_range', in_range)
    # # print('in times_collected', f"{selected['eventDateFixed'].unique()}")
    # # print('-'*70)
    # # print("selected:", repr(selected['species'].dropna().unique()[:5]))
    # # print("in_range:", repr(in_range['species'].dropna().unique()[:5]))
    # # print('-'*70)


    # keepers = selected['acceptedNameWithAuth']
    # selected = selected[selected['species'].isin(in_range['acceptedNameWithAuth'])]
    # # print('in2 times_collected', len(selected), f"{selected['eventDateFixed'].unique()}")

    return selected


def _county_filter(selected, key):
    counties = [c for c in selected['countyFixed'].unique() if isinstance(c, str)]
    chosen = st.multiselect('Counties', sorted(counties), key=f'selected_counties_{key}')
    if chosen:
        selected = selected[selected['countyFixed'].isin(chosen)]
    return selected



def fix_dates_00(date):
    if date == '':
        return '1999-09-09'
    # print('---date is', date)
    year, month, day = date.split('-')
    month = '01' if int(month) > 12 else month  # in case month is like 1913
    month = '01' if month == '00' else month
    day = '01' if day == '00' else day
    return year + '-' + month + '-' + day

def _date_filter(selected, key):
    # df = df[df['eventDateFixed'].notna()]
    # df = df[df['eventDateFixed'].str.count('-') == 2].copy()
    # df['eventDateFixed'] = df['eventDateFixed'].apply(_fix_date_string)
    # print('dates.py', selected['eventDateFixed'].unique())
    print(f'{selected['eventDateFixed']=}')
    selected['eventDateFixed'] = selected['eventDateFixed'].apply(fix_dates_00)
    dates_datetime = pd.to_datetime(selected['eventDateFixed'], format='mixed')
    years = dates_datetime.dt.year
    print(f'{years=}')
    min_y, max_y = int(years.min()), int(years.max())
    if min_y == max_y:
        max_y += 1

    # dates = selected['eventDateFixed']
    # dates = [d for d in dates.to_pydatetime() if not (isinstance(d, float) and d != '?')]
    # Pd.DataFrame(dates).to_csv('junk.csv')
    # min_d = min(dates)
    # max_d = max(dates)
    
    # selected['eventDateFixed'] = pd.to_datetime(selected['eventDateFixed'], format='mixed')

    # dates = selected['eventDateFixed'].unique()  # .to_pydatetime()
    use_years = st.slider(
        "Select a range of years:",
        min_value = min_y, max_value = max_y,
        value=(min_y, max_y),
        key=f'selected_dates_{key}')
    # use_dates = st.session_state.selected_dates
    if use_years:
        selected = selected[years.between(*use_years)]
        # selected_with_date = selected[selected['eventDateFixed'].notna()]
        # selected = selected[(use_dates[0] <= selected['eventDateFixed']) &
        #                     (selected['eventDateFixed'] <= use_dates[1])]
    return selected, use_years

def _collector_filter(selected, key):
    name = st.text_input('Enter a name of a collector.', '', key=f'selected_recordedBy_{key}')
    if name != '':
        recorded_by = selected['recordedBy']
        # selected = selected[pd.notna(recorded_by) & recorded_by.str.contains(name)]
        selected = selected[selected['recordedBy'].str.contains(name)]
    return selected


# def _duplicates_filter(selected, key):
#     n = selected['# duplicates'].unique()
#     lo, hi = st.slider('Select a range of number of duplicates:',
#                        min_value=min(n), max_value=max(n), value=(min(n), max(n)),
#                        key=f'selected_num_duplicates_{key}')
#     # st.text_area(selected['# duplicates'])
#     return selected[(lo <= selected['# duplicates']) & (selected['# duplicates'] <= hi)]

def _elevation_filter(selected, key):  # , species_counts, key):
    # keep rows with missing elevations until elevation range actually changed
    notna = selected['elevationInMeters'] != ''
    selected_notna = selected[notna]
    elevations = selected_notna['elevationInMeters'].astype(float)
    print('minmax', elevations.min(), elevations.max())
    m = elevations.min()
    minv = 0.0 if m == '' else float(m)
    m = elevations.max()
    maxv = 5000 if m == '' else float(m)
    print(minv, maxv)
    if minv == maxv:
        maxv += 1
    use_elevations = st.slider(
        'Select a range of elevations in meters:',
        min_value=minv, max_value=maxv,
        value=(minv, maxv),
        key=f'selected_elevations_{key}')
    if use_elevations != (minv, maxv):
        selected = selected_notna[elevations.between(*use_elevations)]
    return selected

def render_sidebar(deduplicated):
    """Draw the sidebar and return the samples that pass every filter."""
    if 'sidebar_version' not in st.session_state:
        st.session_state['sidebar_version'] = 0
    key = st.session_state['sidebar_version']  # bumping this resets all widgets

    with st.sidebar:
        st.title('Map and Table Selections')

        selected = deduplicated  # _with_valid_gps(deduplicated)
        print('1 ', selected.shape, selected.columns) #, f"{selected['eventDateFixed'].unique()}")

        selected = _species_filter(selected, key)
        print('2 ', selected.shape, selected.columns)  # , f"{selected['eventDateFixed'].unique()}")

        selected = _times_collected_filter(selected, key)
        print('3 ', selected.shape, selected.columns)  # , f"{selected['eventDateFixed'].unique()}")

        selected = _elevation_filter(selected, key)
        print('4 ', selected.shape, selected.columns)  # , f"{selected['eventDateFixed'].unique()}")

        selected = _county_filter(selected, key)
        print('5 ', selected.shape, selected.columns)  # , f"{selected['eventDateFixed'].unique()}")

        selected, years_range = _date_filter(selected, key)
        print('6 ', selected.shape, selected.columns)  # , f"{selected['eventDateFixed'].unique()}")

        selected = _collector_filter(selected, key)
        print('7 ', selected.shape, selected.columns)

        # selected = _duplicates_filter(selected, key)
        # print('6 ', selected.shape, selected.columns)

        st.button('Clear all selections', on_click=_reset_sidebar_selections)

    return selected, years_range
