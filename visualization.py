import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def plot_elbow(wcss, title):
    plt.plot(range(1, 11), wcss)
    plt.title(title)
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")
    plt.show()
    plt.close()


def plot_clusters(X, labels, kmeans, title):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    centroids = pca.transform(kmeans.cluster_centers_)

    for i in range(len(set(labels))):
        plt.scatter(
            X_pca[labels == i, 0],
            X_pca[labels == i, 1],
            s=100,
            label=f"Cluster {i}"
        )

    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        s=300,
        c='black',
        label='Centroids'
    )

    plt.title(title)
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.show()
    plt.close()
