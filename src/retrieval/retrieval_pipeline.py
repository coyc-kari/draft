"""End-to-end retrieval pipeline: pre -> retrieval -> post."""

from __future__ import annotations

from src.retrieval.pre_retrieval.hyde import HyDEProcessor
from src.retrieval.pre_retrieval.multi_query import MultiQueryProcessor
from src.retrieval.pre_retrieval.query_reformulation import QueryReformulationProcessor
from src.retrieval.pre_retrieval.query_expansion import QueryExpansionProcessor
from src.retrieval.pre_retrieval.pipeline import PreRetrievalPipeline
from src.retrieval.retrieval.factory import create_retriever
from src.retrieval.post_retrieval.pipeline import PostRetrievalPipeline
from src.retrieval.post_retrieval.reranker import Reranker
from src.retrieval.post_retrieval.parent_fetcher import ParentFetcher
from src.retrieval.post_retrieval.mmr_filter import MMRFilter


class RetrievalPipeline:
    def __init__(self, pre_pipeline, retriever, post_pipeline, config: dict):
        self.pre_pipeline = pre_pipeline
        self.retriever = retriever
        self.post_pipeline = post_pipeline
        self.config = config

    @classmethod
    def from_config(cls, config: dict, embedder, qdrant_client):
        pre_cfg = config.get("pre_retrieval", {})
        ret_cfg = config.get("retrieval", {})
        post_cfg = config.get("post_retrieval", {})

        pre_processors = []
        if pre_cfg.get("enabled", False):
            llm_url = pre_cfg.get("llm_url", "http://localhost:11434")
            llm_model = pre_cfg.get("llm_model", "qwen2.5:7b")
            methods = pre_cfg.get("methods", [])
            if "hyde" in methods:
                pre_processors.append(HyDEProcessor(llm_url=llm_url, llm_model=llm_model))
            if "reformulation" in methods:
                pre_processors.append(
                    QueryReformulationProcessor(llm_url=llm_url, llm_model=llm_model)
                )
            if "multi_query" in methods:
                pre_processors.append(
                    MultiQueryProcessor(
                        llm_url=llm_url,
                        llm_model=llm_model,
                        n=int(pre_cfg.get("multi_query_n", 3)),
                    )
                )
            if "expansion" in methods:
                pre_processors.append(QueryExpansionProcessor())
        pre_pipeline = PreRetrievalPipeline(pre_processors)

        retriever = create_retriever(ret_cfg, embedder, qdrant_client)

        post_processors = []
        if post_cfg.get("enabled", False):
            if post_cfg.get("reranker_enabled", True):
                post_processors.append(Reranker(top_n=int(post_cfg.get("reranker_top_n", 5))))
            if post_cfg.get("parent_fetch_enabled", False):
                post_processors.append(ParentFetcher())
            if post_cfg.get("mmr_enabled", False):
                post_processors.append(MMRFilter(lambda_param=float(post_cfg.get("mmr_lambda", 0.7))))
        post_pipeline = PostRetrievalPipeline(post_processors)
        return cls(pre_pipeline, retriever, post_pipeline, config)

    def run(self, query: str, top_k: int = 10) -> dict:
        queries = self.pre_pipeline.run(query)
        all_results = []
        for q in queries:
            all_results.extend(self.retriever.retrieve(q, limit=top_k))

        by_chunk_id = {}
        for item in all_results:
            current = by_chunk_id.get(item.chunk_id)
            if current is None or item.score > current.score:
                by_chunk_id[item.chunk_id] = item
        merged = list(by_chunk_id.values())
        merged.sort(key=lambda x: x.score, reverse=True)
        merged = merged[:top_k]

        final_results = self.post_pipeline.run(query, merged)
        debug = {
            "query_original": query,
            "queries_used": queries,
            "results_before_post": len(merged),
            "results_after_post": len(final_results),
        }
        return {"results": final_results, "debug": debug}
