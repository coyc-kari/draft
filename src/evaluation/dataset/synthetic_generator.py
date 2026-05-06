"""Generate synthetic Q&A pairs from corpus using RAGAS TestsetGenerator."""
import csv
from pathlib import Path
from loguru import logger

def generate_testset(
    documents: list[str],
    output_path: str | Path,
    n_questions: int = 50,
    llm_model: str = None,
    embedder_model: str = None,
) -> Path:
    """
    Generate synthetic test set using RAGAS.
    documents: list of raw text strings
    output_path: CSV file path
    Returns path to generated CSV.
    """
    try:
        from ragas.testset.generator import TestsetGenerator
        from ragas.testset.evolutions import simple, reasoning, multi_context
        from langchain_community.document_loaders import TextLoader
        from langchain.schema import Document as LCDocument
        
        # Build LangChain documents
        lc_docs = [LCDocument(page_content=text) for text in documents]
        
        generator = TestsetGenerator.with_openai()  # or custom LLM
        testset = generator.generate_with_langchain_docs(
            lc_docs,
            test_size=n_questions,
            distributions={simple: 0.5, reasoning: 0.25, multi_context: 0.25},
        )
        df = testset.to_pandas()
        df.to_csv(output_path, index=False, encoding="utf-8")
        logger.info(f"Synthetic testset saved: {output_path} ({len(df)} rows)")
        return Path(output_path)
    except ImportError as e:
        logger.error(f"RAGAS not available: {e}")
        raise
    except Exception as e:
        logger.error(f"Synthetic generation failed: {e}")
        raise