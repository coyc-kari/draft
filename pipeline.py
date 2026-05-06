"""CLI — ручной запуск пайплайна индексации.

Использование:
    python pipeline.py --help
    python pipeline.py index --all
    python pipeline.py index --source-id <uuid>
    python pipeline.py index --url <url>
    python pipeline.py scrape --url <url>
    python pipeline.py stats
"""
import sys
import os
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

from loguru import logger


def cmd_stats(args):
    """Show DB and index statistics."""
    from src.storage.db_client import ping, get_session
    from src.storage import sources_repo, chunks_repo
    
    print(f"PostgreSQL: {'✅' if ping() else '❌'}")
    
    try:
        from src.indexing.qdrant_client import HseQdrantClient
        q = HseQdrantClient()
        count = q.count()
        print(f"Qdrant vectors: {count}")
    except Exception as e:
        print(f"Qdrant: ❌ {e}")
    
    with get_session() as session:
        stats = sources_repo.count_by_status(session)
    print(f"Sources: {stats}")


def cmd_index(args):
    """Run indexing pipeline."""
    import yaml
    
    # Load configs
    cfg_chunking = yaml.safe_load((PROJECT_ROOT / "config" / "chunking.yaml").read_text()) if (PROJECT_ROOT / "config" / "chunking.yaml").exists() else {}
    cfg_embedding = yaml.safe_load((PROJECT_ROOT / "config" / "embedding.yaml").read_text()) if (PROJECT_ROOT / "config" / "embedding.yaml").exists() else {}
    cfg_embedding.setdefault("model", os.getenv("EMBEDDING_MODEL", "e5"))
    cfg_embedding.setdefault("device", "cpu")
    
    from src.embedding.factory import create_embedder
    from src.indexing.qdrant_client import HseQdrantClient
    from src.indexing.postgres_client import IndexingPostgresClient
    from src.indexing.index_builder import IndexBuilder
    
    logger.info("Loading embedder...")
    embedder = create_embedder(cfg_embedding)
    qdrant = HseQdrantClient(dim=embedder.get_dimension())
    qdrant.ensure_collection()
    pg = IndexingPostgresClient()
    builder = IndexBuilder(embedder, qdrant, pg, cfg_chunking)
    
    if args.all:
        result = builder.build_all_pending()
        print(f"Done: {result}")
    elif args.source_id:
        from src.storage.db_client import get_session
        from src.storage import sources_repo, chunks_repo
        with get_session() as session:
            src = sources_repo.get_by_id(session, args.source_id)
            if not src:
                logger.error(f"Source not found: {args.source_id}")
                sys.exit(1)
            raw_chunks = chunks_repo.get_by_source(session, src.id)
            text = raw_chunks[0].text if raw_chunks else ""
            meta = src.metadata_ or {}
        count = builder.build_source(args.source_id, text, meta)
        print(f"Indexed {count} chunks for source {args.source_id[:8]}")
    elif args.url:
        from src.ingestion.web_scraper import HSEScraper
        from src.ingestion.metadata_extractor import MetadataExtractor
        from src.storage.db_client import get_session
        from src.storage import sources_repo
        
        scraper = HSEScraper()
        extractor = MetadataExtractor()
        
        logger.info(f"Scraping: {args.url}")
        page = scraper.scrape(args.url)
        meta = extractor.extract_for_page(page)
        
        with get_session() as session:
            existing = sources_repo.get_by_url(session, args.url)
            if not existing:
                src = sources_repo.create(session, source_type="url", url=args.url,
                                          title=page.title, metadata=meta)
                source_id = src.id
            else:
                source_id = existing.id
        
        count = builder.build_source(source_id, page.text, meta)
        print(f"Indexed {count} chunks")
    else:
        print("Specify --all, --source-id, or --url")
        sys.exit(1)


def cmd_scrape(args):
    """Scrape a URL and save to DB without indexing."""
    from src.ingestion.web_scraper import HSEScraper
    from src.ingestion.metadata_extractor import MetadataExtractor
    from src.storage.db_client import get_session
    from src.storage import sources_repo
    
    scraper = HSEScraper()
    extractor = MetadataExtractor()
    
    logger.info(f"Scraping: {args.url}")
    page = scraper.scrape(args.url)
    meta = extractor.extract_for_page(page)
    
    with get_session() as session:
        existing = sources_repo.get_by_url(session, args.url)
        if existing:
            print(f"Already exists: {existing.id[:8]}")
        else:
            src = sources_repo.create(session, source_type="url", url=args.url,
                                      title=page.title, metadata=meta)
            print(f"Saved: {src.id[:8]} | {len(page.text)} chars")


def main():
    parser = argparse.ArgumentParser(description="RAG HSE Pipeline CLI")
    sub = parser.add_subparsers(dest="command")
    
    # stats
    sub.add_parser("stats", help="Show statistics")
    
    # index
    p_index = sub.add_parser("index", help="Run indexing pipeline")
    p_index.add_argument("--all", action="store_true", help="Index all pending sources")
    p_index.add_argument("--source-id", help="Index specific source by ID")
    p_index.add_argument("--url", help="Scrape and index a URL")
    
    # scrape
    p_scrape = sub.add_parser("scrape", help="Scrape URL and save to DB")
    p_scrape.add_argument("--url", required=True, help="URL to scrape")
    
    args = parser.parse_args()
    
    if args.command == "stats":
        cmd_stats(args)
    elif args.command == "index":
        cmd_index(args)
    elif args.command == "scrape":
        cmd_scrape(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()