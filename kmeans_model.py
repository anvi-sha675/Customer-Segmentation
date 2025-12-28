from sklearn.cluster import KMeans

def elbow_method(X):
    wcss = []
    for k in range(1, 11):
        km = KMeans(
            n_clusters=k,
            init='k-means++',
            n_init=10,
            max_iter=300,
            random_state=42
        )
        km.fit(X)
        wcss.append(km.inertia_)
    return wcss


def train_kmeans(X, n_clusters):
    km = KMeans(
        n_clusters=n_clusters,
        init='k-means++',
        n_init=10,
        max_iter=300,
        random_state=42
    )
    labels = km.fit_predict(X)
    return km, labels
