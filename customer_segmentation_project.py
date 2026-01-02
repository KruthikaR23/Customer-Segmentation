

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# -------------------------
# Step 1: Create or Load Dataset
# -------------------------
# Simulated realistic customer dataset
np.random.seed(42)
data = {
    'CustomerID': range(1, 51),
    'Age': np.random.randint(18, 65, 50),
    'Annual Income (k$)': np.random.randint(15, 140, 50),
    'Spending Score (1-100)': np.random.randint(1, 100, 50)
}
df = pd.DataFrame(data)

print("\n✅ First 5 Rows of Customer Dataset:")
print(df.head())

# Check for missing values
print("\n🔍 Missing Values:")
print(df.isnull().sum())

# Basic statistics
print("\n📊 Dataset Description:")
print(df.describe())

# -------------------------
# Step 2: Exploratory Data Analysis (EDA)
# -------------------------

# Age distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], kde=True, bins=15, color='lightblue')
plt.title('Age Distribution of Customers')
plt.show()

# Annual Income distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Annual Income (k$)'], kde=True, bins=15, color='salmon')
plt.title('Annual Income Distribution')
plt.show()

# Spending Score distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Spending Score (1-100)'], kde=True, bins=15, color='green')
plt.title('Spending Score Distribution')
plt.show()

# Correlation heatmap
plt.figure(figsize=(6,4))
sns.heatmap(df[['Age','Annual Income (k$)','Spending Score (1-100)']].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# -------------------------
# Step 3: Data Normalization and Scaling
# -------------------------
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']])
print("\n✅ Data Scaled Successfully!")

# -------------------------
# Week 2: K-Means Clustering & Optimal Cluster Determination
# -------------------------

# Elbow Method
inertia = []
K = range(1, 10)
for k in K:
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(scaled_features)
    inertia.append(model.inertia_)

plt.figure(figsize=(8,5))
plt.plot(K, inertia, 'bo-')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.show()

# Silhouette Score
silhouette_scores = []
for k in range(2, 9):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(scaled_features)
    silhouette_scores.append(silhouette_score(scaled_features, labels))

plt.figure(figsize=(8,5))
plt.plot(range(2,9), silhouette_scores, 'ro-')
plt.title('Silhouette Score for Optimal k')
plt.xlabel('Number of Clusters')
plt.ylabel('Silhouette Score')
plt.show()

# Choose k=4 based on both methods
optimal_k = 4
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df['Cluster'] = kmeans.fit_predict(scaled_features)

# -------------------------
# Visualization (Scatter + PCA)
# -------------------------
plt.figure(figsize=(8,6))
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)',
                hue='Cluster', data=df, palette='viridis', s=100)
plt.title('Customer Segments Based on Income and Spending')
plt.show()

# PCA for better visualization
pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaled_features)

plt.figure(figsize=(8,6))
plt.scatter(pca_data[:, 0], pca_data[:, 1], c=df['Cluster'], cmap='rainbow', s=100)
plt.title('PCA Projection of Customer Clusters')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.show()

# -------------------------
# Week 3: Cluster Profiling & Marketing Strategies
# -------------------------
cluster_profile = df.groupby('Cluster')[['Age','Annual Income (k$)','Spending Score (1-100)']].mean()
print("\n🧩 Cluster Profile Summary (Average Values):")
print(cluster_profile)

# Interpret and recommend strategies
print("\n💡 Marketing Recommendations:")
for cluster_id, row in cluster_profile.iterrows():
    income, spend = row['Annual Income (k$)'], row['Spending Score (1-100)']
    print(f"\nCluster {cluster_id}:")
    print(f" - Avg Income: {income:.2f}k$")
    print(f" - Avg Spending Score: {spend:.2f}")
    if income > 90 and spend > 70:
        print("   👉 High-income, high-spending premium customers — Offer exclusive memberships and luxury deals.")
    elif income < 50 and spend > 60:
        print("   👉 Budget-conscious yet active spenders — Use promotions and loyalty discounts.")
    elif spend < 40:
        print("   👉 Low engagement group — Focus on reactivation campaigns and personalized offers.")
    else:
        print("   👉 Moderate income/spending group — Promote seasonal campaigns and family deals.")

# -------------------------
# Week 4: Final Reporting and Summary
# -------------------------
# Cluster boxplots
plt.figure(figsize=(10,6))
sns.boxplot(x='Cluster', y='Spending Score (1-100)', data=df, palette='coolwarm')
plt.title('Spending Score by Cluster')
plt.show()

plt.figure(figsize=(10,6))
sns.boxplot(x='Cluster', y='Annual Income (k$)', data=df, palette='Spectral')
plt.title('Annual Income by Cluster')
plt.show()

# Final summary report
print("\n📘 Final Project Deliverables:")
print("""
1️⃣ Cleaned & preprocessed dataset with scaling and EDA.
2️⃣ Optimal cluster count determined using Elbow and Silhouette methods.
3️⃣ Cluster visualization using scatter plots and PCA.
4️⃣ Cluster profiles and tailored marketing recommendations.
5️⃣ Ready-to-present results with charts and tables.
""")

# Save processed data
df.to_csv("customer_clusters.csv", index=False)
print("\n💾 Processed dataset saved as 'customer_clusters.csv'")
