import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


class MzansiSegmenter:
    def __init__(self, X_scaled):
        self.X = np.asarray(X_scaled)
        if self.X.ndim != 2 or self.X.shape[0] < 2:
            raise ValueError("X_scaled must contain at least two rows of features.")
        if not np.isfinite(self.X).all():
            raise ValueError("X_scaled must contain only finite values.")
        self.optimal_k = None

    def find_optimal_k_elbow(self, k_range=range(2, 11)):
        """Runs K-Means++ and captures inertia for each requested cluster count."""
        inertias = {}
        for k in k_range:
            if not isinstance(k, (int, np.integer)) or k < 1:
                raise ValueError("Every value in k_range must be a positive integer.")
            if k > self.X.shape[0]:
                raise ValueError("The number of clusters cannot exceed the number of samples.")
            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=10,
                random_state=42,
            )
            model.fit(self.X)
            inertias[k] = model.inertia_
        if not inertias:
            raise ValueError("k_range must contain at least one cluster count.")
        return inertias

    def validate_with_silhouette(self, k_range=range(2, 11)):
        """Scores each feasible K and records the K with the best silhouette score."""
        scores = {}
        for k in k_range:
            if not isinstance(k, (int, np.integer)) or k < 2:
                raise ValueError("Silhouette analysis requires integer cluster counts of at least 2.")
            if k >= self.X.shape[0]:
                continue
            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=10,
                random_state=42,
            )
            labels = model.fit_predict(self.X)
            if 1 < np.unique(labels).size < self.X.shape[0]:
                scores[k] = silhouette_score(self.X, labels)
        if not scores:
            raise ValueError("No requested cluster count produced a valid silhouette score.")
        self.optimal_k = max(scores, key=scores.get)
        return scores

    def build_hierarchical_tree(self, linkage_method="ward"):
        """Builds an agglomerative tree and evaluates cophenetic correlation."""
        tree = linkage(self.X, method=linkage_method)
        cophenetic_score, _ = cophenet(tree, pdist(self.X))
        print(f"Cophenetic correlation coefficient: {cophenetic_score:.4f}")
        return tree, cophenetic_score

    def slice_dendrogram(self, n_clusters=None, distance_threshold=None):
        """Extracts flat cluster assignments from the hierarchy."""
        if (n_clusters is None) == (distance_threshold is None):
            raise ValueError("Provide exactly one of n_clusters or distance_threshold.")
        if n_clusters is not None and (
            not isinstance(n_clusters, (int, np.integer))
            or n_clusters < 1
            or n_clusters > self.X.shape[0]
        ):
            raise ValueError("n_clusters must be an integer between 1 and the number of samples.")
        if distance_threshold is not None and distance_threshold < 0:
            raise ValueError("distance_threshold must be non-negative.")

        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            distance_threshold=distance_threshold,
            linkage="ward",
            compute_full_tree=distance_threshold is not None,
        )
        return model.fit_predict(self.X)


def main():
    data = pd.read_csv("mzansi_customers.csv")
    numeric_data = data.select_dtypes(include=np.number)
    feature_columns = [
        column
        for column in numeric_data.columns
        if column.lower() not in {"id", "customer_id", "customerid"}
    ]
    if not feature_columns:
        raise ValueError("mzansi_customers.csv must contain numeric customer features.")

    features = numeric_data[feature_columns]
    if features.shape[0] < 3:
        raise ValueError("At least three customer rows are required.")
    features = features.fillna(features.median())
    X_scaled = StandardScaler().fit_transform(features)
    segmenter = MzansiSegmenter(X_scaled)

    inertias = segmenter.find_optimal_k_elbow()
    print("K-Means inertia by cluster count:", inertias)
    scores = segmenter.validate_with_silhouette()
    print("Silhouette score by cluster count:", scores)
    print(f"Optimal K by silhouette analysis: {segmenter.optimal_k}")

    segmenter.build_hierarchical_tree()
    labels = segmenter.slice_dendrogram(n_clusters=segmenter.optimal_k)
    cluster_sizes = pd.Series(labels).value_counts().sort_index().to_dict()
    print(f"Hierarchical cluster sizes: {cluster_sizes}")


if __name__ == "__main__":
    main()
