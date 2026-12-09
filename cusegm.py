import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import seaborn as sns
import matplotlib.pyplot as plt


df = pd.read_csv(r"C:\Users\acer\Downloads\customer_shopping_behavior.csv")
# print(df)

print(df.head())
print(df.info())
print(df.tail())
print(df.columns)

# print(df.shape)
# print(df.describe())
# print(df.duplicated().sum())
# print(df.isnull())
# print(df.isnull().sum())


print("Duplicate rows:",
      df.duplicated().sum())
df['Purchase Date'] = pd.to_datetime(
    df['Purchase Date'],
    format='%d-%m-%Y'
)

print(df['Purchase Date'].head())

df['Online Store'] = df['Online Store'].fillna('Not Applicable')

df['Size'] = df['Size'].fillna('Not Applicable')

df['Festival/Sale'] = df['Festival/Sale'].fillna('No Sale')

df['Delivery Speed'] = df['Delivery Speed'].fillna('Not Applicable')

print(df.isnull().sum())


# EDA:
sns.countplot(data=df, x='Gender')

plt.title('Customer Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Number of Transactions')

plt.show()

plt.figure(figsize=(10,5))

sns.countplot(
    data=df,
    x='Category'
)

plt.title('Product Category Distribution')
plt.xticks(rotation=45)

plt.show()

plt.figure(figsize=(8,5))

sns.histplot(
    data=df,
    x='Purchase Amount (₹)',
    bins=30,
    kde=True
)

plt.title('Purchase Amount Distribution')

plt.show()

# Customer-level data preparation
# This is a very important step in our project.

# Your dataset contains 10,000 transactions but only 2,581 unique customers. Therefore, we should combine the transactions belonging to each customer.

# We will use RFM analysis:
# Feature	Meaning
# Recency	How recently the customer purchased
# Frequency	How many transactions the customer made
# Monetary	How much money the customer spent

# Use this code:

df['Purchase Date'] = pd.to_datetime(
    df['Purchase Date'],
    dayfirst=True
)

reference_date = df['Purchase Date'].max() + pd.Timedelta(days=1)

customer_data = df.groupby('Customer ID').agg({
    'Purchase Date': lambda x: (reference_date - x.max()).days,
    'Transaction ID': 'count',
    'Purchase Amount (₹)': 'sum'
})

customer_data.columns = [
    'Recency',
    'Frequency',
    'Monetary'
]

# print(customer_data.head())

# We should also check the number of unique customers and the date conversion.

print("Total customers:", len(customer_data))

print("Latest purchase date:",
      df['Purchase Date'].max())

print("RFM missing values:")
print(customer_data.isnull().sum())

print(customer_data.describe())
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
sns.histplot(customer_data['Recency'], kde=True)
plt.title('Customer Recency')

plt.subplot(1, 3, 2)
sns.histplot(customer_data['Frequency'], kde=True)
plt.title('Purchase Frequency')

plt.subplot(1, 3, 3)
sns.histplot(customer_data['Monetary'], kde=True)
plt.title('Customer Spending')

plt.tight_layout()
plt.show()
# Feature Scaling:
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

scaled_data = scaler.fit_transform(customer_data)

print("Scaled Data:")
print(scaled_data[:5])

# Elbow Method:

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

wcss = []

for k in range(2, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(scaled_data)

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))

plt.plot(range(2, 11), wcss, marker='o')

plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')

plt.show()

# Silhouette Score:
from sklearn.metrics import silhouette_score

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(scaled_data)

    score = silhouette_score(
        scaled_data,
        labels
    )

    print(
        "Clusters:", k,
        "Silhouette Score:", round(score, 3)
    )

    # Build the K-Means model:
    kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

customer_data['Cluster'] = kmeans.fit_predict(
    scaled_data
)

print(customer_data.head(10))

# Count customers in each cluster:
print(customer_data['Cluster'].value_counts())

# Understand customer groups:

cluster_analysis = customer_data.groupby('Cluster').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean'
})

print(cluster_analysis)

# Visualize customer segmentation:

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=customer_data,
    x='Frequency',
    y='Monetary',
    hue='Cluster',
    palette='viridis',
    s=60
)

plt.title('Customer Segmentation Using K-Means')
plt.xlabel('Purchase Frequency')
plt.ylabel('Total Spending')

plt.show()

# Save your final dataset:

customer_data.to_csv(
    'Customer_Segmentation_Result.csv'
)

print("Customer segmentation completed successfully!")



# ==========================================
# FINAL PROFESSIONAL CUSTOMER DASHBOARD
# ==========================================

# Professional theme
sns.set_theme(
    style="whitegrid",
    context="notebook",
    font_scale=1.0
)

# ------------------------------------------
# 1. CUSTOMER SEGMENT INFORMATION
# ------------------------------------------

cluster_analysis = customer_data.groupby('Cluster').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean'
}).round(2)

cluster_counts = customer_data['Cluster'].value_counts().sort_index()

high_cluster = cluster_analysis['Monetary'].idxmax()

segment_names = {
    c: (
        'High-Value / Loyal'
        if c == high_cluster
        else 'Regular / Low-Value'
    )
    for c in cluster_analysis.index
}

plot_data = customer_data.copy()

plot_data['Segment'] = plot_data['Cluster'].map(segment_names)

segment_palette = {
    segment_names[c]: color
    for c, color in zip(
        cluster_analysis.index,
        ['#4E79A7', '#F28E2B']
    )
}

# ------------------------------------------
# 2. KPI CALCULATIONS
# ------------------------------------------

total_customers = len(customer_data)

total_transactions = len(df)

average_spending = customer_data['Monetary'].mean()

total_segments = len(cluster_analysis)

# ------------------------------------------
# 3. ADDITIONAL BUSINESS ANALYSIS
# ------------------------------------------

# Monthly revenue
monthly_revenue = (
    df.groupby(df['Purchase Date'].dt.to_period('M'))
    ['Purchase Amount (₹)'].sum()
)

monthly_revenue.index = monthly_revenue.index.to_timestamp()

# Revenue by product category
category_revenue = (
    df.groupby('Category')['Purchase Amount (₹)']
    .sum()
    .sort_values(ascending=False)
    .head(8)
)

# ------------------------------------------
# 4. CREATE DASHBOARD
# ------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(20, 13)
)

fig.patch.set_facecolor('#F4F7FB')

fig.suptitle(
    'CUSTOMER BEHAVIOUR & BUSINESS INSIGHTS',
    fontsize=24,
    fontweight='bold',
    color='#243447',
    y=0.985
)

fig.text(
    0.5, 0.945,
    'RFM ANALYSIS  |  K-MEANS CLUSTERING  |  BUSINESS PERFORMANCE',
    ha='center',
    fontsize=11,
    color='#64748B'
)

# ------------------------------------------
# 5. KPI CARDS
# ------------------------------------------

kpis = [
    ('TOTAL CUSTOMERS', f'{total_customers:,}'),
    ('TOTAL TRANSACTIONS', f'{total_transactions:,}'),
    ('AVG. CUSTOMER SPENDING', f'₹{average_spending:,.2f}'),
    ('CUSTOMER SEGMENTS', str(total_segments))
]

kpi_positions = [0.13, 0.38, 0.63, 0.88]

for (label, value), x in zip(kpis, kpi_positions):

    fig.text(
        x, 0.865,
        f'{label}\n{value}',
        ha='center',
        va='center',
        fontsize=12,
        fontweight='bold',
        color='#243447',
        bbox=dict(
            boxstyle='round,pad=0.8',
            facecolor='#E8F0FA',
            edgecolor='#4E79A7',
            linewidth=1.5
        )
    )

# ------------------------------------------
# 6. CUSTOMER DISTRIBUTION - DONUT CHART
# ------------------------------------------

ax = axes[0, 0]

ax.pie(
    cluster_counts.values,
    labels=[
        segment_names[c] for c in cluster_counts.index
    ],
    autopct='%1.1f%%',
    startangle=90,
    colors=[
        segment_palette[segment_names[c]]
        for c in cluster_counts.index
    ],
    wedgeprops=dict(
        width=0.42,
        edgecolor='white',
        linewidth=2
    ),
    textprops={'fontsize': 9}
)

ax.set_title(
    'Customer Distribution',
    fontsize=14,
    fontweight='bold'
)

# ------------------------------------------
# 7. MONTHLY REVENUE - LINE CHART
# ------------------------------------------

ax = axes[0, 1]

ax.plot(
    monthly_revenue.index,
    monthly_revenue.values,
    marker='o',
    linewidth=2,
    markersize=4,
    color='#4E79A7'
)

ax.set_title(
    'Monthly Revenue Trend',
    fontsize=14,
    fontweight='bold'
)

ax.set_ylabel('Revenue (₹)')

ax.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, pos: f'₹{x/1000:.0f}K')
)

ax.tick_params(axis='x', rotation=45)

# ------------------------------------------
# 8. CATEGORY PERFORMANCE - HORIZONTAL BAR
# ------------------------------------------

ax = axes[0, 2]

sns.barplot(
    x=category_revenue.values,
    y=category_revenue.index,
    color='#59A14F',
    ax=ax
)

ax.set_title(
    'Top Product Categories by Revenue',
    fontsize=14,
    fontweight='bold'
)

ax.set_xlabel('Revenue (₹)')
ax.set_ylabel('Product Category')

ax.xaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, pos: f'₹{x/1000:.0f}K')
)

# ------------------------------------------
# 9. CUSTOMER BEHAVIOUR - SCATTER PLOT
# ------------------------------------------

ax = axes[1, 0]

sns.scatterplot(
    data=plot_data,
    x='Frequency',
    y='Monetary',
    hue='Segment',
    palette=segment_palette,
    alpha=0.65,
    s=45,
    ax=ax
)

ax.set_title(
    'Customer Purchase Behaviour',
    fontsize=14,
    fontweight='bold'
)

ax.set_xlabel('Purchase Frequency')
ax.set_ylabel('Total Spending (₹)')

ax.legend(
    title='Customer Segment',
    fontsize=8
)

# ------------------------------------------
# 10. SPENDING DISTRIBUTION - BOX PLOT
# ------------------------------------------

ax = axes[1, 1]

sns.boxplot(
    data=plot_data,
    x='Segment',
    y='Monetary',
    hue='Segment',
    palette=segment_palette,
    showfliers=False,
    legend=False,
    ax=ax
)

ax.set_title(
    'Customer Spending Distribution',
    fontsize=14,
    fontweight='bold'
)

ax.set_xlabel('Customer Segment')
ax.set_ylabel('Total Spending (₹)')

ax.tick_params(axis='x', rotation=10)

# ------------------------------------------
# 11. RFM ANALYSIS - HEATMAP
# ------------------------------------------

ax = axes[1, 2]

from sklearn.preprocessing import StandardScaler

rfm_profile = cluster_analysis.copy()

# Higher recency score means more recent customers
rfm_profile['Recency'] = -rfm_profile['Recency']

# Standardize the RFM metrics
heatmap_data = pd.DataFrame(
    StandardScaler().fit_transform(rfm_profile),
    columns=rfm_profile.columns,
    index=[
        segment_names[c] for c in rfm_profile.index
    ]
)

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt='.2f',
    cmap='RdYlGn',
    center=0,
    linewidths=1,
    linecolor='white',
    cbar_kws={'label': 'Standardized Score'},
    ax=ax
)

ax.set_title(
    'Customer RFM Profile',
    fontsize=14,
    fontweight='bold'
)

ax.set_xlabel('RFM Metrics')
ax.set_ylabel('Customer Segment')

# ------------------------------------------
# 12. PROFESSIONAL FORMATTING
# ------------------------------------------

for ax in axes.flat:

    ax.set_facecolor('white')

    ax.title.set_color('#243447')

    ax.title.set_fontweight('bold')

    ax.tick_params(
        axis='both',
        labelsize=9
    )

# Better chart spacing
plt.subplots_adjust(
    left=0.07,
    right=0.97,
    top=0.76,
    bottom=0.12,
    wspace=0.40,
    hspace=0.55
)

# Save dashboard
plt.savefig(
    'Customer_Segmentation_Dashboard.png',
    dpi=300,
    bbox_inches='tight',
    facecolor=fig.get_facecolor()
)

plt.show()

# ------------------------------------------
# 13. FINAL CUSTOMER SEGMENTATION RESULTS
# ------------------------------------------

print('\nFINAL CUSTOMER SEGMENTATION RESULTS')

final_results = cluster_analysis.copy()

final_results.index = [
    segment_names[c] for c in final_results.index
]

print(final_results)

print('\nCUSTOMER COUNT BY SEGMENT')

for cluster, count in cluster_counts.items():

    print(
        segment_names[cluster],
        ':',
        count
    )

print('\nDashboard saved successfully!')
