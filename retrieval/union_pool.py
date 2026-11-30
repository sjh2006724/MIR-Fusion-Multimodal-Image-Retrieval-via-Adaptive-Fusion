import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple, Any

@dataclass
class PoolCandidate:
    image_id: int           # 对应图库的真实 ID
    score_C: float          # CSMCIR 分数
    score_Q: float          # Qwen 分数
    rank_C: int             # CSMCIR 全库排名 (1-indexed)
    rank_Q: int             # Qwen 全库排名 (1-indexed)
    is_C_top100: bool       # 是否在 C 的 Top100 内
    is_Q_top100: bool       # 是否在 Q 的 Top100 内
    s_C_tilde: float = 0.0  # 校准后的分数
    s_Q_tilde: float = 0.0  # 校准后的分数
    s_fusion: float = 0.0   # 融合分数

class UnionPoolRetriever:
    def __init__(self, csmcir_encoder, qwen_encoder, index_C, index_Q, 
                 build_opts_C, build_opts_Q, query_opts_C, query_opts_Q, 
                 calibrator_C, calibrator_Q, alpha=0.15):
        """
        注意：calibrator 可以是一个包含 median 和 iqr 统计量的类或字典
        """
        self.encoder_C = csmcir_encoder
        self.encoder_Q = qwen_encoder
        self.index_C = index_C
        self.index_Q = index_Q
        self.opts = {
            'C': (build_opts_C, query_opts_C),
            'Q': (build_opts_Q, query_opts_Q)
        }
        self.calib_C = calibrator_C
        self.calib_Q = calibrator_Q
        self.alpha = alpha

    def retrieve(self, ref_image, mod_text, K_retrieve=100) -> List[PoolCandidate]:
        # 1. 编码查询
        q_C = self.encoder_C.encode_query(ref_image, mod_text) # 返回 256 维 (若多向量，后续特殊处理)
        q_Q = self.encoder_Q.encode_query(ref_image, mod_text) # 返回 2048 维

        # 2. 双路独立检索 (假设底层调用了原来的 search_vectors 函数)
        # 这里需要返回 (row_id, score) 列表，row_id 即 image_id
        hits_C = self._search_single(self.index_C, q_C, 'C', K_retrieve)
        hits_Q = self._search_single(self.index_Q, q_Q, 'Q', K_retrieve)

        dict_C = {hit[0]: hit[1] for hit in hits_C}
        dict_Q = {hit[0]: hit[1] for hit in hits_Q}

        # 3. 并集去重
        union_ids = set(dict_C.keys()).union(set(dict_Q.keys()))
        
        pool = []
        for img_id in union_ids:
            # 4. 补算缺失分数与记录截断排名
            # 分数补算
            s_C = dict_C.get(img_id)
            if s_C is None:
                s_C = self._compute_csmcir_score(q_C, img_id) # 单点补算 MaxSim
            
            s_Q = dict_Q.get(img_id)
            if s_Q is None:
                s_Q = self._compute_qwen_score(q_Q, img_id)   # 单点补算内积
            
            # 排名记录 (如果在 Top-K 外，统一记为 K+1)
            r_C = next((i+1 for i, hit in enumerate(hits_C) if hit[0] == img_id), K_retrieve + 1)
            r_Q = next((i+1 for i, hit in enumerate(hits_Q) if hit[0] == img_id), K_retrieve + 1)

            # 5. 分数校准 (基于全库统计量)
            s_C_tilde = (s_C - self.calib_C['median']) / (self.calib_C['iqr'] + 1e-6)
            s_Q_tilde = (s_Q - self.calib_Q['median']) / (self.calib_Q['iqr'] + 1e-6)

            # 6. 基础分数融合
            s_fusion = s_C_tilde + self.alpha * s_Q_tilde

            pool.append(PoolCandidate(
                image_id=img_id, score_C=s_C, score_Q=s_Q,
                rank_C=r_C, rank_Q=r_Q,
                is_C_top100=(r_C <= K_retrieve), is_Q_top100=(r_Q <= K_retrieve),
                s_C_tilde=s_C_tilde, s_Q_tilde=s_Q_tilde, s_fusion=s_fusion
            ))

        # 7. 按照融合分数排序返回
        pool.sort(key=lambda x: (-x.s_fusion, x.image_id))
        return pool

    def _search_single(self, index, vector, model_type, k):
        # 调用你原有的底层 FAISS search_vectors
        # 注意：如果是 CSMCIR 多向量，这里可能需要视你的索引构建方式而定
        # 如果 CSMCIR 也是建的单向量索引（聚合后），直接搜；若是多向量，需聚合
        return search_vectors(vector, index, self.opts[model_type][0], self.opts[model_type][1], k)

    def _compute_csmcir_score(self, q_C, img_id) -> float:
        # 从离线的 embeddings 中取 img_id 对应的 32x256 向量
        z_vectors = load_csmcir_embedding(img_id) 
        # 如果是 32 个向量的 MaxSim
        if z_vectors.ndim == 2:
            return float(np.max(q_C @ z_vectors.T))
        # 如果是聚合后的单向量
        return float(q_C @ z_vectors)

    def _compute_qwen_score(self, q_Q, img_id) -> float:
        u_vector = load_qwen_embedding(img_id) # 2048 维
        return float(q_Q @ u_vector)