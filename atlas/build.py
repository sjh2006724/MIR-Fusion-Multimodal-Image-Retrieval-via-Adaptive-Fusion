"""Build and report a Flickr30K high-dimensional semantic atlas."""

import argparse
from collections import Counter
from time import perf_counter

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from atlas.structure import Atlas, exact_neighbors, neighbor_graph
from config import Settings
from evaluation.runs import Run, common_options, gallery_info, get_bundle, sample_rows


def communities(graph, vectors, seed):
    from scipy.sparse import triu

    try:
        import igraph
        import leidenalg
    except ImportError:
        from sklearn.cluster import KMeans

        labels = KMeans(n_clusters=min(24, max(2, len(vectors) // 20)), n_init=5, random_state=seed).fit_predict(vectors)
        return labels, "KMeans", None, None
    upper = triu(graph, k=1, format="coo")
    edges = zip(upper.row.tolist(), upper.col.tolist(), strict=True)
    net = igraph.Graph(n=len(vectors), edges=list(edges), directed=False)
    if not net.ecount():
        return np.arange(len(vectors), dtype=np.int32), "Leiden", None, None
    weights = upper.data.tolist()
    partition = leidenalg.find_partition(net, leidenalg.ModularityVertexPartition, weights=weights, seed=seed)
    alternate = leidenalg.find_partition(net, leidenalg.ModularityVertexPartition, weights=weights, seed=seed + 1)
    from sklearn.metrics import adjusted_rand_score

    return (np.asarray(partition.membership, dtype=np.int32), "Leiden", float(partition.quality()),
            float(adjusted_rand_score(partition.membership, alternate.membership)))


def layout(vectors, rows, cosine, seed, enabled):
    if enabled:
        try:
            from umap import UMAP
        except ImportError:
            pass
        else:
            neighbors = np.column_stack([np.arange(len(rows), dtype=np.int32), rows])
            distances = np.column_stack([np.zeros(len(rows), dtype=np.float32), 1 - cosine])
            reducer = UMAP(n_neighbors=rows.shape[1] + 1, metric="cosine", random_state=seed,
                           n_jobs=1, precomputed_knn=(neighbors, distances, None))
            return reducer.fit_transform(vectors), "UMAP"
    from sklearn.decomposition import PCA

    return PCA(n_components=2, random_state=seed).fit_transform(vectors), "PCA"


def build(settings, args):
    from sklearn.metrics import silhouette_score

    faiss.omp_set_num_threads(args.threads)
    bundle = get_bundle(settings, args.split)
    vectors = np.ascontiguousarray(bundle.images)
    config = {"gallery": gallery_info(bundle), "seed": args.seed, "k": args.k, "profile": args.profile,
              "threads": args.threads, "layout_requested": "PCA" if args.pca_layout else "UMAP",
              "setting": "gallery-local unsupervised transductive", "graph": "symmetric union, max(sim, 0)"}
    with Run(settings.results, "atlas", config, args.output, args.resume) as run, threadpool_limits(limits=args.threads):
        began = perf_counter()
        rows, cosine = exact_neighbors(vectors, args.k)
        graph = neighbor_graph(rows, cosine)
        graph_ms = (perf_counter() - began) * 1000
        print(f"Atlas {args.split}: {graph.nnz} CSR entries", flush=True)
        began = perf_counter()
        labels, method, modularity, stability = communities(graph, vectors, args.seed)
        cluster_ms = (perf_counter() - began) * 1000
        density = cosine.mean(axis=1)
        boundary = (labels[:, None] != labels[rows]).mean(axis=1)
        representative = np.zeros(len(rows), dtype=bool)
        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            center = vectors[members].mean(axis=0)
            representative[members[np.argmax(vectors[members] @ center)]] = True
        sampled = sample_rows(len(rows), 1000, args.seed)
        check = np.unique(labels[sampled])
        silhouette = float(silhouette_score(vectors[sampled], labels[sampled], metric="cosine")) if 1 < len(check) < len(sampled) else None
        began = perf_counter()
        xy, layout_method = layout(vectors, rows, cosine, args.seed, not args.pca_layout)
        if not np.isfinite(xy).all():
            raise RuntimeError("Atlas layout returned nonfinite coordinates")
        layout_ms = (perf_counter() - began) * 1000
        atlas = Atlas(bundle.manifest["key"], np.asarray([record.id for record in bundle.records]),
                      rows, cosine, graph.indptr, graph.indices, graph.data, labels, density, boundary, xy,
                      representative, method, layout_method, args.seed)
        path = atlas.save(settings.indexes)
        sizes = Counter(map(int, labels))
        for community, count in sorted(sizes.items()):
            if str(community) in run.rows:
                continue
            members = labels == community
            run.add(str(community), support=count, density=float(density[members].mean()),
                    boundary=float(boundary[members].mean()),
                    representative_id=atlas.image_ids[np.flatnonzero(members & representative)[0]].item())
        run.finish(sample_count=len(rows), failure_count=0, graph_nnz=int(graph.nnz), community_count=len(sizes),
                   community_method=method, layout_method=layout_method, modularity=modularity,
                   alternate_seed_ari=stability, silhouette_sample=silhouette,
                   timing_ms={"graph": graph_ms, "community": cluster_ms, "layout": layout_ms},
                   cache=f"{bundle.manifest['key']}/{path.name}", storage_bytes=path.stat().st_size,
                   timing_boundary="CPU exact neighbors, Leiden/KMeans and 2D layout, separately")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--split", choices=("test", "validation", "all"))
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--pca-layout", action="store_true")
    args = parser.parse_args()
    if args.k < 2 or args.threads < 1 or args.seed < 0:
        parser.error("Invalid k, threads or seed")
    args.split = args.split or ("all" if args.profile == "full" else "test")
    build(Settings.from_env(), args)


if __name__ == "__main__":
    main()
