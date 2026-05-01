import nbformat as nbf

nb = nbf.v4.new_notebook()

text_cells = [
    "# YouTube Ad Revenue Prediction - EDA and Modeling\n\nThis notebook performs data exploration, preprocessing, and model training to predict YouTube Ad Revenue.",
    "## 1. Import Libraries"
]

code_cells = [
"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Set plot style
plt.style.use('ggplot')
sns.set_palette('viridis')
"""
]

text_cells.append("## 2. Load the Dataset")
code_cells.append(
"""df = pd.read_csv('YouTube_Monetization_Modeler.csv')
print(f"Dataset shape: {df.shape}")
df.head()
""")

text_cells.append("## 3. Exploratory Data Analysis (EDA)")
code_cells.append(
"""# Basic Information
df.info()

# Missing values
print("\\nMissing Values:\\n", df.isnull().sum())

# Duplicates
print(f"\\nDuplicates: {df.duplicated().sum()}")
""")

code_cells.append(
"""# Visualizing Distributions
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.histplot(df['ad_revenue_usd'], bins=50, ax=axes[0,0], kde=True).set_title('Ad Revenue Distribution')
sns.histplot(np.log1p(df['views']), bins=50, ax=axes[0,1], kde=True).set_title('Log Views Distribution')
sns.boxplot(x='category', y='ad_revenue_usd', data=df, ax=axes[1,0]).set_title('Revenue by Category')
axes[1,0].tick_params(axis='x', rotation=45)
sns.boxplot(x='device', y='ad_revenue_usd', data=df, ax=axes[1,1]).set_title('Revenue by Device')
plt.tight_layout()
plt.show()
""")

code_cells.append(
"""# Correlation Heatmap
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
plt.figure(figsize=(10, 8))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()
""")

text_cells.append("## 4. Data Preprocessing & Feature Engineering")
code_cells.append(
"""# Remove duplicates
df = df.drop_duplicates().reset_index(drop=True)
print(f"Shape after duplicate removal: {df.shape}")

# Feature Engineering
# Engagement Rate = (likes + comments) / views
# Note: Handle missing values temporarily for engineering, or do it after imputation
# It's better to do it within the pipeline or manually before. Let's do it manually withfillna for this feature.
likes_filled = df['likes'].fillna(0)
comments_filled = df['comments'].fillna(0)
df['engagement_rate'] = (likes_filled + comments_filled) / df['views'].replace(0, 1)

# Drop redundant or non-predictive columns
# Date and video_id are not useful for direct revenue prediction here
df = df.drop(['video_id', 'date'], axis=1)

# Separate features and target
X = df.drop('ad_revenue_usd', axis=1)
y = df['ad_revenue_usd']

# Define categorical and numerical features
categorical_features = ['category', 'device', 'country']
numerical_features = ['views', 'likes', 'comments', 'watch_time_minutes', 'video_length_minutes', 'subscribers', 'engagement_rate']

# Create preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])
""")

text_cells.append("## 5. Model Building & Evaluation")
code_cells.append(
"""# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(),
    'Lasso Regression': Lasso(alpha=0.1),
    'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
}

results = {}
best_model = None
best_r2 = -float('inf')
best_model_name = ""

for name, model in models.items():
    print(f"Training {name}...")
    # Create a pipeline with preprocessor and the model
    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('model', model)])
    
    # Train
    pipeline.fit(X_train, y_train)
    
    # Predict
    y_pred = pipeline.predict(X_test)
    
    # Evaluate
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    results[name] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
    print(f"{name} - R2: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}\\n")
    
    if r2 > best_r2:
        best_r2 = r2
        best_model = pipeline
        best_model_name = name
""")

code_cells.append(
"""# Summary of Results
results_df = pd.DataFrame(results).T
display(results_df.sort_values(by='R2', ascending=False))

print(f"\\nBest Model: {best_model_name} with R2 = {best_r2:.4f}")
""")

text_cells.append("## 6. Model Export\nSave the best model for use in the Streamlit app.")
code_cells.append(
"""# Save the best model
joblib.dump(best_model, 'best_model.pkl')
print(f"Model {best_model_name} successfully saved to best_model.pkl")

# Also let's save the categorical/numerical feature names to a simple json to help streamlit app if needed
import json
feature_info = {
    'categorical_features': categorical_features,
    'numerical_features': numerical_features,
    'categories': {
        'category': list(X['category'].unique()),
        'device': list(X['device'].unique()),
        'country': list(X['country'].unique())
    }
}
with open('feature_info.json', 'w') as f:
    json.dump(feature_info, f)
print("Feature info saved to feature_info.json")
""")

# Interleave text and code cells
cells = []
text_idx = 0
for code in code_cells:
    if text_idx < len(text_cells):
        cells.append(nbf.v4.new_markdown_cell(text_cells[text_idx]))
        text_idx += 1
    cells.append(nbf.v4.new_code_cell(code))

# Append remaining text cells
while text_idx < len(text_cells):
    cells.append(nbf.v4.new_markdown_cell(text_cells[text_idx]))
    text_idx += 1

nb['cells'] = cells

with open('analysis.ipynb', 'w') as f:
    nbf.write(nb, f)
    
print("Notebook analysis.ipynb generated successfully.")
