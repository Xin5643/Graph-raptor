import numpy as np
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
import igraph as ig
import leidenalg


def _build_knn_graph(embeddings: np.ndarray, k: int = 20) -> ig.Graph:
    X = normalize(embeddings)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(X)), metric="cosine").fit(X)
    distances, indices = nn.kneighbors(X)

    edges = []
    weights = []
    for i, (dist_row, nbrs) in enumerate(zip(distances, indices)):
        for d, j in zip(dist_row[1:], nbrs[1:]):
            u, v = (i, j) if i < j else (j, i)
            edges.append((u, v))
            weights.append(1.0 - d)

    edge_map = {}
    for (u, v), w in zip(edges, weights):
        if (u, v) not in edge_map or w > edge_map[(u, v)]:
            edge_map[(u, v)] = w

    unique_edges = list(edge_map.keys())
    unique_weights = list(edge_map.values())

    g = ig.Graph(n=len(X), edges=unique_edges, directed=False)
    g.es["weight"] = unique_weights
    return g


def leiden_cluster(embeddings: np.ndarray, k: int = 20, resolution: float = 1.0) -> np.ndarray:
    g = _build_knn_graph(embeddings, k=k)
    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights=g.es["weight"],
        resolution_parameter=resolution,
    )
    labels = np.zeros(len(embeddings), dtype=int)
    for cid, comm in enumerate(partition):
        for vid in comm:
            labels[vid] = cid
    return labels


def perform_clustering(embeddings: np.ndarray, method: str = "leiden", **kwargs) -> np.ndarray:
    k = kwargs.get("k", 20)
    resolution = kwargs.get("resolution", 1.0)
    if method == "leiden":
        return leiden_cluster(embeddings, k=k, resolution=resolution)
    else:
        raise ValueError(f"Unsupported clustering method: {method}")