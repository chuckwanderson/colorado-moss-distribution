"""Loading data files and choosing the best GPS coordinates for each sample."""

import ast
import math
import pickle
import ftfy

import pandas as pd
import streamlit as st

# to be
@st.cache_data
def load_pickle(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)


# def _pick_gps(row):
#     """Return [(lat, lon), source] using packet > verbatim > llm > county."""
#     packet = ast.literal_eval(row['packet'])
#     if packet != (0, 0):
#         return [packet, 'packet']
#     verbatim = ast.literal_eval(row['verbatim'])
#     if verbatim != (0, 0):
#         return [verbatim, 'verbatim']
#     lat, lon = row['llm']
#     if not (math.isnan(lat) and math.isnan(lon)):
#         if lat < -10:  # latitude entered with the wrong sign
#             lat = -lat
#         return [(lat, lon), 'llm']
#     return [ast.literal_eval(row['county']), 'county']


def add_best_gps(df):
    """Add 'use_this_gps' and 'gps_source' columns."""
    # candidates = pd.DataFrame({
    #     'packet': df['gps_packet'],
    #     'county': df['gps_county'],
    #     'verbatim': df['gps_verbatim'],
    #     'llm': df.apply(lambda r: (r['latitude_llm'], r['longitude_llm']), axis=1),
    # })
    # df[['use_this_gps', 'gps_source']] = candidates.apply(_pick_gps, axis=1, result_type='expand')
    # index, cols = pd.factorize(df['gps_source'])

    df['gps_col_name'] = 'gps_' + df['gps_source'].astype(str)
    # print(df[df['gps_col_name'] == 'gps_'][['gps_packet', 'gps_llm', 'gps_source']])
    df['use_this_gps'] = df.apply(lambda row: row[row['gps_col_name']] if row['gps_col_name'] != 'gps_' else 'none', axis=1)

    # df['use_this_gps'] = df.reindex(cols, axis=1).to_numpy()[np.arangecandidates.apply(_pick_gps, axis=1, result_type='expand')

    good = sum(df['use_this_gps'].apply(lambda gps: gps != 'none'))
    print(f'{good} good gps values out of {df.shape[0]}')
    return df


@st.cache_data
def load_deduplicated(filename):
    df = pd.read_csv(filename, sep='\t', keep_default_na=False)
    df = df.map(lambda x: ftfy.fix_text(x) if isinstance(x, str) else x)

    print('TOP', df['packets'].loc[0])

    # species = genus + epithet, without authority
    nameAuth = df['acceptedNameWithAuth']
    colon_index = nameAuth.str.find(':')
    df['species'] = [name[:i] if i != -1 else name for name, i in zip(nameAuth, colon_index)]
    # df['species'] = df['acceptedNameWithAuth'].apply(lambda name: ' '.join(name.split()[:2]).replace(':', ''))
    df = add_best_gps(df)
    # cols = ['species', 'recordedBy', 'countyFixed', 'eventDateFixed']
    # df["hovertext"] = df[cols].apply(
    #     lambda row: "; ".join(str(v) for v in row if (v != '' and pd.notna(v))), axis=1)
    # df['hovertext'] = df['species'].astype(str)  + '\n' + df['recordedBy'].astype(str) + '\n' + df['countyFixed'].astype(str)
    return df
