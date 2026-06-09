import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load data
df = pd.read_excel("customer_data.xlsx")

# Features
X = df[['Annual Income', 'Spending Score']]

# KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

df.to_excel("customer_segmented_data.xlsx", index=False)
print("Segmented data saved successfully!")

# Plot
plt.scatter(
    df['Annual Income'],
    df['Spending Score'],
    c=df['Cluster']
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")
plt.savefig("customer_segmentation.png")
plt.show()