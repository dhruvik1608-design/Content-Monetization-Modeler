import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_dataset(num_rows=122000):
    """
    Generates a synthetic dataset for the YouTube Content Monetization Modeler.
    
    This function creates a realistic dataset reflecting YouTube video performance metrics
    and their corresponding ad revenue. It simulates distributions for views, likes, 
    comments, watch time, and revenue based on country and category CPM multipliers.
    
    It also introduces real-world data imperfections, such as ~5% missing values in 
    specific columns and ~2% duplicate rows, to prepare the data for cleaning and EDA.
    
    Args:
        num_rows (int): The base number of records to generate. Default is 122,000.
        
    Returns:
        None. The generated dataset is saved to 'YouTube_Monetization_Modeler.csv'.
    """
    np.random.seed(42)
    random.seed(42)
    
    print(f"Generating {num_rows} base records...")
    
    # Generate dates (last 3 years)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=3*365)
    dates = [start_date + timedelta(days=random.randint(0, 3*365)) for _ in range(num_rows)]
    
    # Video IDs (can repeat since it's daily performance)
    video_ids = [f"VID_{str(i).zfill(5)}" for i in np.random.randint(1, 10000, num_rows)]
    
    # Categories, Devices, Countries
    categories = ['Gaming', 'Education', 'Entertainment', 'Tech', 'Vlogs', 'Music', 'News', 'Sports']
    devices = ['Mobile', 'Desktop', 'Tablet', 'TV']
    countries = ['US', 'IN', 'UK', 'BR', 'CA', 'AU', 'DE', 'FR']
    
    df = pd.DataFrame({
        'video_id': video_ids,
        'date': dates,
        'category': np.random.choice(categories, num_rows),
        'device': np.random.choice(devices, num_rows, p=[0.6, 0.25, 0.1, 0.05]),
        'country': np.random.choice(countries, num_rows, p=[0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05])
    })
    
    # Content length (2 to 60 mins)
    df['video_length_minutes'] = np.random.lognormal(mean=2.5, sigma=0.8, size=num_rows)
    df['video_length_minutes'] = np.clip(df['video_length_minutes'], 2, 60).round(2)
    
    # Subscribers (1k to 10M)
    df['subscribers'] = np.random.lognormal(mean=11.5, sigma=1.5, size=num_rows).astype(int)
    df['subscribers'] = np.clip(df['subscribers'], 1000, 10000000)
    
    # Views (highly dependent on subscribers and some randomness)
    base_views = df['subscribers'] * np.random.lognormal(mean=-3, sigma=1.5, size=num_rows)
    df['views'] = np.clip(base_views, 10, None).astype(int)
    
    # Likes and comments (dependent on views)
    like_rate = np.random.normal(loc=0.04, scale=0.01, size=num_rows)
    df['likes'] = (df['views'] * np.clip(like_rate, 0.01, 0.1)).astype(int)
    
    comment_rate = np.random.normal(loc=0.005, scale=0.002, size=num_rows)
    df['comments'] = (df['views'] * np.clip(comment_rate, 0.001, 0.02)).astype(int)
    
    # Watch time (dependent on views and video length)
    avg_view_duration = df['video_length_minutes'] * np.random.beta(a=2, b=5, size=num_rows)
    df['watch_time_minutes'] = (df['views'] * avg_view_duration).round(2)
    
    # Target: Ad Revenue (dependent on views, watch time, country, category)
    # CPM (Cost per 1000 views) varies by country and category
    country_cpm_multiplier = {'US': 1.5, 'AU': 1.4, 'CA': 1.3, 'UK': 1.2, 'DE': 1.1, 'FR': 1.0, 'BR': 0.4, 'IN': 0.2}
    category_cpm_multiplier = {'Tech': 1.8, 'Education': 1.5, 'Gaming': 1.2, 'Sports': 1.1, 'Entertainment': 1.0, 'News': 0.9, 'Music': 0.7, 'Vlogs': 0.8}
    
    base_rpm = 3.0 # Revenue per 1000 views
    
    cpm_factor = df['country'].map(country_cpm_multiplier) * df['category'].map(category_cpm_multiplier)
    
    # Adding noise to revenue
    revenue_noise = np.random.normal(loc=1.0, scale=0.2, size=num_rows)
    
    df['ad_revenue_usd'] = ((df['views'] / 1000) * base_rpm * cpm_factor * revenue_noise).round(2)
    df['ad_revenue_usd'] = np.clip(df['ad_revenue_usd'], 0, None)
    
    # Introduce ~5% missing values in key columns
    print("Introducing missing values...")
    cols_with_missing = ['likes', 'comments', 'watch_time_minutes', 'subscribers']
    for col in cols_with_missing:
        mask = np.random.rand(num_rows) < 0.05
        df.loc[mask, col] = np.nan
        
    # Introduce ~2% duplicates
    print("Introducing duplicates...")
    num_duplicates = int(num_rows * 0.02)
    duplicate_indices = np.random.choice(df.index, size=num_duplicates, replace=False)
    duplicates = df.loc[duplicate_indices].copy()
    
    df = pd.concat([df, duplicates], ignore_index=True)
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save to CSV
    output_file = 'YouTube_Monetization_Modeler.csv'
    df.to_csv(output_file, index=False)
    print(f"Dataset saved to {output_file}. Shape: {df.shape}")

if __name__ == "__main__":
    generate_dataset()
