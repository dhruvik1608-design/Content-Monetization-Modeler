# 🎬 YouTube Content Monetization Modeler - Project Walkthrough

Welcome to the comprehensive walkthrough of the **YouTube Content Monetization Modeler**. This document highlights the architecture, features, and capabilities of the machine learning application built to forecast YouTube ad revenue.

> [!NOTE]
> This project successfully generated a 124k+ synthetic dataset, processed the data through robust ML pipelines, selected an optimal predictive model, and deployed a modern web application for interactive revenue intelligence.

## 🚀 Key Features

### 1. Synthetic Data Engine (`generate_data.py`)
- Generates 120k+ realistic records containing contextual metrics (Category, Country, Device) and performance vectors (Views, Likes, Comments, Watch Time).
- Integrates complex noise, realistic CPM multipliers (e.g., higher CPM for 'Tech' in the 'US'), and natural data imperfections (5% missing values, 2% duplicates) to simulate real-world data cleaning challenges.

### 2. Comprehensive EDA & Modeling (`analysis.ipynb`)
- **Preprocessing Pipeline**: Handled missing data via median/mode imputation, generated derived engagement rates, and standardized continuous features.
- **Model Bake-off**: Trained and compared 5 models:
  - Linear Regression
  - Ridge Regression
  - Lasso Regression
  - Decision Tree
  - **Random Forest Regressor (Winner)**: Showed the highest $R^2$ score and lowest MAE by effectively capturing non-linear interactions.
- Serialized the optimized model to `best_model.pkl` and metadata to `feature_info.json`.

### 3. Monetization Intelligence Dashboard (`app.py`)
The crown jewel of the project is a modern, ultra-premium Streamlit web application.
- **Glassmorphic UI**: Custom CSS injects a dark-mode theme with floating gradient cards and dynamic hover effects.
- **Live Forecasting**: The model instantly evaluates input specs (Views, Duration, Category, etc.) to predict Ad Revenue and calculate RPM.
- **Plotly Analytics**:
  - *Conversion Funnels*: Visualizes user drop-off from Views → Likes → Comments.
  - *Benchmark Gauges*: Analyzes RPM performance against baseline industry metrics.

> [!TIP]
> Run `streamlit run app.py` from the command line to experience the dynamic forecasting interface locally.

## 📁 Repository Structure

```
p:\Content Monetization Modeler\
├── generate_data.py                  # Script to build synthetic dataset
├── YouTube_Monetization_Modeler.csv  # 124k row raw dataset
├── analysis.ipynb                    # EDA, Data Cleaning, and Model Training 
├── best_model.pkl                    # Serialized Random Forest Model
├── feature_info.json                 # Model Categorical Metadata
├── app.py                            # Streamlit Dashboard Application
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation and setup
```

## 🔍 Code Documentation
Inline documentation has been successfully injected into the primary scripts:
- **`generate_data.py`**: Contains comprehensive docstrings explaining the generation logic, randomization parameters, and output targets.
- **`app.py`**: Features module-level documentation detailing the application's UI architecture and data flow.

## 🎯 Final Status
All milestones, from initial data exploration to final web deployment, have been **100% fulfilled**. The project is complete, fully functional, and expertly documented.
