import pandas as pd
import streamlit as st

selected = pd.read_csv('deduplicated_updated.tab', sep='\t')
key = 0
print('before', selected.shape)
#def _elevation_filter(selected, key):  # , species_counts, key):
elevations = selected['elevationInMeters']
elevations.to_csv('junk.csv')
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
    print(' CHANGED')

    print(f'{use_elevations=}')

    if use_elevations:
        selected = selected[elevations.between(*use_elevations)]
        # selected_with_date = selected[selected['eventDateFixed'].notna()]
        # selected = selected[(use_dates[0] <= selected['eventDateFixed']) &
        #                     (selected['eventDateFixed'] <= use_dates[1])]

print('after', selected.shape)
    #return selected


