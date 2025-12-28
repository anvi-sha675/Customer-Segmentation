from preprocessing import load_and_preprocess
from kmeans_model import elbow_method, train_kmeans
from evaluation import calculate_silhouette
from visualization import plot_elbow, plot_clusters


# CONFIGURATION
FILE_PATH = "CustomerData.csv"
AGE_COL = 2
INCOME_COL = 3
RATING_COL = 4
CLUSTERS = 4

# FUNCTION TO RUN CLUSTERING
def run_clustering(feature_cols, title_prefix):
    print(f"Running K-Means Clustering for: {title_prefix}")

    # Load and preprocess
    data, X_scaled = load_and_preprocess(FILE_PATH, feature_cols)
    print(f"Data loaded successfully. Shape: {X_scaled.shape}")

    # Elbow Method
    print("Computing WCSS for Elbow Method...")
    wcss = elbow_method(X_scaled)
    print("Plotting Elbow Graph...")
    plot_elbow(wcss, f"Elbow Method ({title_prefix})")

    # Train K-Means
    print(f"Training K-Means with {CLUSTERS} clusters...")
    kmeans, labels = train_kmeans(X_scaled, CLUSTERS)
    data["Cluster"] = labels

    # Silhouette Score
    score = calculate_silhouette(X_scaled, labels)
    print(f"Silhouette Score ({title_prefix}): {score:.3f}")

    # Cluster Visualization
    print("Plotting Cluster Graph...")
    plot_clusters(X_scaled, labels, kmeans, f"K-Means Clustering: {title_prefix}")

    # Cluster Summary
    print(f"\nCluster Summary ({title_prefix}):")
    print(data.groupby("Cluster").mean(numeric_only=True))
    print("\nClustering Completed Successfully!\n")

# User Menu
print("CUSTOMER SEGMENTATION USING K-MEANS")
print("Choose the customer segmentation analysis to perform:")
print("1. Age vs Rating")
print("2. Income vs Rating")
print("3. Both Age vs Rating AND Income vs Rating")
choice = input("Enter 1, 2, or 3: ")

if choice == "1":
    run_clustering([AGE_COL, RATING_COL], "Age vs Rating")
elif choice == "2":
    run_clustering([INCOME_COL, RATING_COL], "Income vs Rating")
elif choice == "3":
    run_clustering([AGE_COL, RATING_COL], "Age vs Rating")
    run_clustering([INCOME_COL, RATING_COL], "Income vs Rating")
else:
    print("Invalid choice! Please enter 1, 2, or 3.")

print("\nAMAZON USER SEGMENTATION EXECUTED SUCCESSFULLY")
