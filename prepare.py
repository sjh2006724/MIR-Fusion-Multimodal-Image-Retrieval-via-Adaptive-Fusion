import argparse

from config import SPLITS, Settings
from models.blip_reranker import BlipReranker
from retrieval.bm25 import load_or_build_bm25
from retrieval.index_builder import BuildOptions, default_nlist
from retrieval.index_manager import load_or_build
from utils.cache import prepare_embeddings


def main():
    parser = argparse.ArgumentParser(description="提取 Flickr30K 图文向量并缓存 FAISS 与 BM25 索引")
    parser.add_argument("--split", choices=("all", *SPLITS), default="test")
    parser.add_argument("--limit", type=int, help="限制图库图片数，用于快速检查")
    parser.add_argument("--batch-size", type=int, default=32, help="图像编码批量大小")
    parser.add_argument("--text-batch-size", type=int, default=128)
    parser.add_argument("--with-blip", action="store_true", help="同时预下载并检查 BLIP ITM 模型")
    args = parser.parse_args()
    settings = Settings.from_env()
    try:
        bundle = prepare_embeddings(settings, args.split, args.limit, args.batch_size, args.text_batch_size)
        builds = (
            BuildOptions("Flat"),
            BuildOptions("IVF-Flat", nlist=default_nlist(len(bundle.records))),
            BuildOptions("HNSW", m=16, ef_construction=80),
        )
        for build in builds:
            print(f"准备 {build.algorithm}", flush=True)
            load_or_build(settings.indexes, bundle, build)
        print("准备 BM25", flush=True)
        load_or_build_bm25(settings.indexes, bundle)
        print(f"缓存已就绪 · {bundle.path}")
        if args.with_blip:
            model = BlipReranker(settings)
            print(f"BLIP ITM 已就绪 · {model.source} · {model.device}")
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"初始化失败：{exc}\n请查看 README.md 的环境配置和初始化说明。\n")


if __name__ == "__main__":
    main()
