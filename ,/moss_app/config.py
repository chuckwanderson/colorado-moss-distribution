"""Constants shared across the app."""

PAGE_TITLE = 'Exploring Colorado Bryophytes'
PLOTLY_TEMPLATE = 'seaborn'

# Data files
DEDUPLICATED_FILE = 'deduplicated_updated.tab'  # 'j.tab'
SPECIES_EACH_COUNTY_FILE = 'species_each_county.pkl'
COUNTIES_EACH_SPECIES_FILE = 'counties_each_species.pkl'
COUNTY_BOUNDARIES_CACHE = 'gdf.pkl'
CENSUS_COUNTY_URL = 'https://www2.census.gov/geo/tiger/GENZ2018/shp/cb_2018_us_county_5m.zip'

# FIPS codes from https://www.census.gov/library/reference/code-lists/ansi/ansi-codes-for-states.html
FIPS_CODES = {'Colorado': '08', 'New Mexico': '35', 'Arizona': '04'}
STATE_NAME = 'Colorado'

# Map
MAP_CENTER = {'lat': 39, 'lon': -105.545167}
MAP_ZOOM = 5.5
MAP_HEIGHT = 800
USGS_TILES = 'https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}'

# Table
DEFAULT_TABLE_COLUMNS = ['acceptedNameWithAuth', 'eventDateFixed', 'recordedBy', 'countyFixed',
                         'elevationInMeters']
                         # 'use_this_gps', 'gps_source']
DOWNLOAD_FILENAME = 'moss_results.csv'

# Timeline
TIMELINE_FIRST_YEAR = 1850
TIMELINE_LAST_YEAR = 2023
TIMELINE_MIN_DATE = '1805'  # some dates are 0003-01-01, 1800-01-01
