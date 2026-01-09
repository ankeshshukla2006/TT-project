import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import seaborn as sns

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. Generate sample temperature data (or load from file)
def generate_sample_data(days=90):
    """Generate synthetic daily temperature data"""
    np.random.seed(42)  # For reproducibility
    
    start_date = datetime(2024, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # Create seasonal pattern with some randomness
    base_temp = 15 + 10 * np.sin(2 * np.pi * np.arange(days) / 365)
    daily_variation = np.random.normal(0, 3, days)
    temperatures = base_temp + daily_variation
    
    # Add some extreme weather days
    extreme_indices = np.random.choice(days, size=5, replace=False)
    temperatures[extreme_indices] += np.random.uniform(8, 15, 5)
    
    return pd.DataFrame({
        'date': dates,
        'temperature': temperatures,
        'temp_min': temperatures - np.random.uniform(2, 5, days),
        'temp_max': temperatures + np.random.uniform(2, 5, days)
    })

# 2. Load or create data
df = generate_sample_data(90)
print("First few rows of data:")
print(df.head())
print(f"\nData shape: {df.shape}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")

# 3. Calculate weekly averages
df['week'] = df['date'].dt.isocalendar().week
df['week_start'] = df['date'] - pd.to_timedelta(df['date'].dt.weekday, unit='d')

weekly_avg = df.groupby('week_start').agg({
    'temperature': 'mean',
    'temp_min': 'min',
    'temp_max': 'max'
}).reset_index()
weekly_avg.columns = ['week_start', 'weekly_avg_temp', 'weekly_min', 'weekly_max']

print("\nWeekly averages:")
print(weekly_avg.head())

# 4. Calculate monthly averages
df['month'] = df['date'].dt.month
df['month_name'] = df['date'].dt.strftime('%B')

monthly_avg = df.groupby('month').agg({
    'temperature': ['mean', 'min', 'max', 'std'],
    'date': 'first'
}).reset_index()
monthly_avg.columns = ['month', 'monthly_avg', 'monthly_min', 'monthly_max', 'monthly_std', 'month_date']

# Add month names
month_names = ['January', 'February', 'March', 'April', 'May', 'June', 
               'July', 'August', 'September', 'October', 'November', 'December']
monthly_avg['month_name'] = monthly_avg['month'].apply(lambda x: month_names[x-1])

print("\nMonthly statistics:")
print(monthly_avg[['month_name', 'monthly_avg', 'monthly_std']])

# 5. Visualization
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Temperature Data Analysis Dashboard', fontsize=16, fontweight='bold')

# Plot 1: Daily temperature variation
ax1 = axes[0, 0]
ax1.plot(df['date'], df['temperature'], 'b-', alpha=0.7, linewidth=1, label='Daily Temp')
ax1.fill_between(df['date'], df['temp_min'], df['temp_max'], alpha=0.2, color='blue', label='Min-Max Range')
ax1.set_title('Daily Temperature Variation')
ax1.set_xlabel('Date')
ax1.set_ylabel('Temperature (°C)')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.tick_params(axis='x', rotation=45)

# Plot 2: Weekly averages
ax2 = axes[0, 1]
bars = ax2.bar(range(len(weekly_avg)), weekly_avg['weekly_avg_temp'], 
               color=plt.cm.viridis(np.linspace(0, 1, len(weekly_avg))))
ax2.errorbar(range(len(weekly_avg)), weekly_avg['weekly_avg_temp'], 
             yerr=[weekly_avg['weekly_avg_temp'] - weekly_avg['weekly_min'], 
                   weekly_avg['weekly_max'] - weekly_avg['weekly_avg_temp']],
             fmt='none', color='black', capsize=3, alpha=0.7)
ax2.set_title('Weekly Average Temperatures with Min-Max Range')
ax2.set_xlabel('Week Starting')
ax2.set_ylabel('Temperature (°C)')
ax2.set_xticks(range(len(weekly_avg)))
ax2.set_xticklabels([d.strftime('%m/%d') for d in weekly_avg['week_start']], rotation=45)

# Plot 3: Monthly averages with error bars
ax3 = axes[1, 0]
months = monthly_avg['month_name']
x_pos = np.arange(len(months))
ax3.bar(x_pos, monthly_avg['monthly_avg'], 
        yerr=monthly_avg['monthly_std'], 
        capsize=5, alpha=0.7, color='skyblue')
ax3.set_title('Monthly Average Temperatures with Standard Deviation')
ax3.set_xlabel('Month')
ax3.set_ylabel('Temperature (°C)')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(months, rotation=45)

# Add value labels on bars
for i, v in enumerate(monthly_avg['monthly_avg']):
    ax3.text(i, v + 0.5, f'{v:.1f}°C', ha='center', va='bottom', fontsize=9)

# Plot 4: Heatmap of temperatures by day of week and week number
ax4 = axes[1, 1]
df['day_of_week'] = df['date'].dt.dayofweek
df['day_name'] = df['date'].dt.day_name()
df['week_num'] = df['date'].dt.isocalendar().week

# Create pivot table for heatmap
heatmap_data = df.pivot_table(values='temperature', 
                              index='day_name', 
                              columns='week_num', 
                              aggfunc='mean')

# Reorder days
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
heatmap_data = heatmap_data.reindex(day_order)

im = ax4.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
ax4.set_title('Temperature Heatmap by Day of Week and Week Number')
ax4.set_xlabel('Week Number')
ax4.set_ylabel('Day of Week')
ax4.set_xticks(range(len(heatmap_data.columns)))
ax4.set_xticklabels(heatmap_data.columns, rotation=45)
ax4.set_yticks(range(len(heatmap_data.index)))
ax4.set_yticklabels(heatmap_data.index)

# Add colorbar
plt.colorbar(im, ax=ax4, label='Temperature (°C)')

# Add text annotations in heatmap
for i in range(len(heatmap_data.index)):
    for j in range(len(heatmap_data.columns)):
        text = ax4.text(j, i, f'{heatmap_data.iloc[i, j]:.0f}',
                       ha="center", va="center", 
                       color="black" if heatmap_data.iloc[i, j] > np.nanmean(heatmap_data.values) else "white",
                       fontsize=8)

plt.tight_layout()
plt.subplots_adjust(top=0.93)
plt.show()

# 6. Additional analysis: Trend line
fig, ax = plt.subplots(figsize=(12, 6))

# Plot daily temperatures
ax.plot(df['date'], df['temperature'], 'o-', markersize=3, alpha=0.5, label='Daily Temperature')

# Add 7-day moving average
df['7day_avg'] = df['temperature'].rolling(window=7, center=True).mean()
ax.plot(df['date'], df['7day_avg'], 'r-', linewidth=2, label='7-Day Moving Average')

# Add linear trend line
x_numeric = np.arange(len(df))
z = np.polyfit(x_numeric, df['temperature'], 1)
p = np.poly1d(z)
ax.plot(df['date'], p(x_numeric), 'g--', linewidth=2, label=f'Trend: {z[0]:.3f}°C/day')

ax.set_title('Temperature Trend Analysis with Moving Average')
ax.set_xlabel('Date')
ax.set_ylabel('Temperature (°C)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 7. Statistical summary
print("\n" + "="*50)
print("TEMPERATURE DATA STATISTICAL SUMMARY")
print("="*50)

print(f"\nOverall Statistics:")
print(f"Mean temperature: {df['temperature'].mean():.2f}°C")
print(f"Minimum temperature: {df['temperature'].min():.2f}°C")
print(f"Maximum temperature: {df['temperature'].max():.2f}°C")
print(f"Standard deviation: {df['temperature'].std():.2f}°C")

print(f"\nMonthly Breakdown:")
for _, row in monthly_avg.iterrows():
    print(f"{row['month_name']:12} - Avg: {row['monthly_avg']:.1f}°C, "
          f"Range: {row['monthly_min']:.1f}°C to {row['monthly_max']:.1f}°C")

# 8. Save data to CSV (optional)
df.to_csv('temperature_data_analysis.csv', index=False)
weekly_avg.to_csv('weekly_temperature_averages.csv', index=False)
monthly_avg.to_csv('monthly_temperature_averages.csv', index=False)

print("\nData saved to CSV files:")
print("- temperature_data_analysis.csv")
print("- weekly_temperature_averages.csv")
print("- monthly_temperature_averages.csv")
