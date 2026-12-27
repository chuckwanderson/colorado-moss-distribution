"""County boundary download and caching."""

import pickle
import urllib.parse
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import requests
import streamlit as st

from .config import CENSUS_COUNTY_URL, COUNTY_BOUNDARIES_CACHE, FIPS_CODES, STATE_NAME


def _download_all_us_counties():
    """Download (if needed) and read the census county shapefile; returns a GeoDataFrame in EPSG:4326."""
    zip_path = Path.cwd() / urllib.parse.urlparse(CENSUS_COUNTY_URL).path.split('/')[-1]
    if not zip_path.exists():
        response = requests.get(CENSUS_COUNTY_URL, stream=True)
        with open(zip_path, 'wb') as fd:
            for chunk in response.iter_content(chunk_size=128):
                fd.write(chunk)

    with ZipFile(zip_path) as zf:
        zf.extractall(zip_path.parent / zip_path.stem)
        shp_name = next(i.filename for i in zf.infolist() if Path(i.filename).suffix == '.shp')

    gdf = gpd.read_file(zip_path.parent / zip_path.stem / shp_name)
    return gdf.to_crs('EPSG:4326')


@st.cache_data
def get_county_boundaries(state_name=STATE_NAME):
    """County boundaries for one state, cached on disk in COUNTY_BOUNDARIES_CACHE."""
    cache = Path(COUNTY_BOUNDARIES_CACHE)
    if cache.exists():
        with open(cache, 'rb') as f:
            return pickle.load(f)

    gdf = _download_all_us_counties()
    gdf = gdf[gdf['STATEFP'] == FIPS_CODES[state_name]]
    with open(cache, 'wb') as f:
        pickle.dump(gdf, f)
    return gdf
