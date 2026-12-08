
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
data = pd.read_csv("used_cars_100_clean_rows.csv")
data = data.dropna(subset=['Price'])
numeric_text_columns = ['Engine', 'Max Power', 'Max Torque']
for col in numeric_text_columns:
    data[col] = pd.to_numeric(
        data[col].astype(str).str.extract(r'(\d+\.?\d*)')[0],
        errors='coerce'
    )
x = data.drop(columns=['Price'])
y = data['Price']
categorical_columns = [
    'Make', 'Model', 'Fuel Type', 'Transmission',
    'Location', 'Color', 'Owner', 'Seller Type', 'Drivetrain'
]
numerical_columns = [
    'Year', 'Kilometer', 'Engine', 'Max Power', 'Max Torque',
    'Length', 'Width', 'Height', 'Seating Capacity',
    'Fuel Tank Capacity'
]
numeric_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])
categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])
ct = ColumnTransformer(transformers=[
    ('num', numeric_pipeline, numerical_columns),
    ('cat', categorical_pipeline, categorical_columns)
])

x_processed = ct.fit_transform(x)
if hasattr(x_processed, "toarray"):
    x_processed = x_processed.toarray()
feature_names = ct.get_feature_names_out()
processed_data = pd.DataFrame(
    x_processed,
    columns=feature_names
)
processed_data['Price'] = y.reset_index(drop=True)
processed_data.to_csv("preprocessed_cars.csv", index=False)
print("Preprocessing completed!")
print("Final dataset shape:", processed_data.shape)
print("Saved as preprocessed_cars.csv")
