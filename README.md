# 🎬 YouTube Content Monetization Modeler

This project is a complete Machine Learning pipeline designed to predict potential ad revenue for YouTube videos based on performance metrics and contextual features. It demonstrates regression modeling, feature engineering, and deploying a model via a Streamlit web application.

## 📊 Business Use Cases
- **Content Strategy Optimization**: Identify what content yields the highest returns.
- **Revenue Forecasting**: Predict expected income from future video uploads.
- **Ad Campaign Planning**: Forecast ROI based on performance metrics.

## 🚀 Features
- **Synthetic Dataset Generation**: Generates 120k+ realistic records of video performance.
- **Exploratory Data Analysis (EDA)**: Jupyter Notebook (`analysis.ipynb`) detailing feature distributions and correlations.
- **Machine Learning Models**: Comparison of 5 models (Linear, Ridge, Lasso, Decision Tree, Random Forest) to find the best predictor.
- **Web App**: Interactive Streamlit application (`app.py`) for live revenue prediction and analytics.

## 📁 Project Structure
- `generate_data.py`: Script to generate the synthetic dataset.
- `YouTube_Monetization_Modeler.csv`: The generated dataset (122k+ rows).
- `analysis.ipynb`: The Jupyter Notebook containing EDA, preprocessing, and model training.
- `app.py`: Streamlit web application.
- `requirements.txt`: Project dependencies.
- `best_model.pkl` & `feature_info.json`: Saved artifacts from the model training process.

## ⚙️ Setup and Installation
1. Ensure you have Python installed.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🧠 Generating Data & Training the Model
To generate the dataset and train the model from scratch:
1. Run the data generation script:
   ```bash
   python generate_data.py
   ```
2. Execute the Jupyter Notebook `analysis.ipynb` either via a Notebook interface or using `nbconvert` to reproduce the EDA and model training. The best model will be saved as `best_model.pkl`.

## 🌐 Running the Streamlit App
To launch the interactive prediction app:
```bash
streamlit run app.py
```

## 🔍 Model Findings
- **Engagement Rate**: Derived feature `(likes + comments) / views` is highly correlated with watch time and revenue.
- **Best Model**: Typically, the **Random Forest Regressor** outperforms Linear models because it captures the non-linear relationships and interactions between features (like views and category/country CPM multipliers).
- **R² Score**: The top model demonstrates high explanatory power, with very low MAE, indicating high confidence in the ad revenue predictions.

---
*Built for educational purposes in predictive modeling and web app deployment.*
