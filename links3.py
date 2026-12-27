import streamlit as st

import pandas as pd

# Dictionary data

car_data = {

'https://www.toyota.com': 'Camry',

'https://www.honda.com': 'Civic',

'https://www.ford.com': 'Mustang',

'https://www.bmw.com': 'X5'
}

df = pd.DataFrame(list(car_data.items()), columns=['URL', 'Model'])

df['Model'] = df['URL'] + '#' + df['Model'] # Add Model to the URL

del (df['URL']) # We don't need it anymore

st.title('Car Models')

st.dataframe(df,column_config={'Model': st.column_config.LinkColumn('Car Model', display_text= r'https://.\*?#(.\*)$')}, hide_index=True)    # This extracts anything in the URL after '#'
