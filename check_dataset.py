# check_dataset.py
import pandas as pd

df = pd.read_csv('water_quality_data.csv')
print("Dataset Summary:")
print(f"Total samples: {len(df)}")
print("\nClass distribution:")
print(df['actual_water_type'].value_counts())
print("\nTDS range by class:")
print(df.groupby('actual_water_type')['tds'].describe())