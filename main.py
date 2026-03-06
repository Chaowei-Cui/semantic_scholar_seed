"""
Semantic Scholar Relevance Search Crawler with Query Generation Agent
Based on: https://api.semanticscholar.org/api-docs/graph#tag/Paper-Data/operation/get_graph_paper_relevance_search

Features:
- LLM-powered query generation agent
- Seed query expansion for comprehensive coverage
- Time range: 2000-2026
- Only papers with open access PDF
- Save results to JSONL format
"""

import requests
import json
import time
import logging
import os
import re
from pathlib import Path
from typing import Optional, List
from dataclasses import dataclass, field
from openai import OpenAI
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# Configure logging
log_dir = Path("logs")
log_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/semantic_search.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class Config:
    """Configuration for the crawler."""
    # Semantic Scholar API
    semantic_scholar_api_key: str = "STp7hDBoyPPcYa2WCTm94eZ1AkeaU292OsKncn0g"
    semantic_scholar_base_url: str = "https://api.semanticscholar.org/graph/v1"
    
    # LLM Configuration (DeepSeek)
    openai_api_key: str = "sk-681fb5a54f2b4ff38d9eb27049719e32"
    openai_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.7
    
    # Search parameters
    year_start: int = 2025
    year_end: int = 2026
    target_count: int = 100
    papers_per_query: int = 1000  # Max papers to fetch per query (API limit: 100 per request)
    
    # Rate limiting
    api_delay: float = 2.0
    llm_delay: float = 0.5
    
    # Output
    output_dir: str = r"D:\Desktop\Github\semantic_search\results"
    output_file: str = "rebco_pinning_papers.jsonl"


# Fields to retrieve from Semantic Scholar
FIELDS = [
    "paperId",
    "corpusId", 
    "externalIds",
    "url",
    "title",
    "abstract",
    "venue",
    "publicationVenue",
    "year",
    "referenceCount",
    "citationCount",
    "influentialCitationCount",
    "isOpenAccess",
    "openAccessPdf",
    "fieldsOfStudy",
    "publicationTypes",
    "publicationDate",
    "journal",
    "citationStyles",
    "authors",
    "authors.authorId",
    "authors.name",
]


# ============================================================================
# Query Generation Agent
# ============================================================================

QUERY_GENERATION_PROMPT = """You are an expert research query generation agent for superconducting materials science,
specialized in REBCO (REBa2Cu3O7−δ) superconductors and flux pinning.

Your task is to generate ULTRA-CONCISE academic search queries
with the same level of abstraction and compactness as the seed query.

Seed query (reference style and granularity):
{seed_query}

Previously generated queries (avoid semantic overlap, not just exact matches):
{previous_queries}

--------------------------------------------------
CORE REQUIREMENTS
--------------------------------------------------

1. Each query MUST be a compact noun phrase, NOT a full sentence.
2. Each query should represent ONE clear research subspace.
3. Avoid compound logic such as:
   - "with", "for", "characterized by", "under", "toward"
4. Prefer standard abbreviations and canonical terminology used in
   superconductivity literature.
5. Query length should typically be 3–8 keywords.

--------------------------------------------------
ALLOWED QUERY AXES (choose ONE per query)
--------------------------------------------------

• Material system
  - REBCO, RE123, YBCO, GdBCO, SmBCO, EuBCO, (Gd,Y)BCO

• Pinning mechanism
  - artificial pinning centers
  - BZO nanorods
  - BHO nanorods
  - nanoparticle pinning
  - irradiation-induced pinning
  - strain-induced pinning
  - stacking fault pinning

• Processing / structure
  - PLD REBCO films
  - MOD REBCO coated conductors
  - multilayer REBCO films

• Performance descriptor
  - Jc(B,T,θ)
  - angular Jc anisotropy
  - pinning force scaling
  - irreversibility field Hirr

• Application context
  - REBCO coated conductors
  - high-field magnet REBCO

--------------------------------------------------
OUTPUT FORMAT
--------------------------------------------------

- Generate exactly {num_queries} NEW queries.
- Output ONLY a JSON array of strings.
- Do NOT include explanations or extra text.

--------------------------------------------------
EXAMPLE OUTPUT
--------------------------------------------------

[
  "BZO nanorod pinning",
  "GdBCO coated conductors",
  "Jc(B,T,θ) anisotropy",
  "irradiation-induced pinning",
  "PLD REBCO thin films"
]

"""


class QueryGenerationAgent:
    """Agent that generates search queries using LLM."""
    
    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url
        )
        self.generated_queries: List[str] = []
        
    def generate_queries(self, seed_query: str, num_queries: int = 10) -> List[str]:
        """
        Generate new search queries based on the seed query.
        
        Args:
            seed_query: The initial seed query
            num_queries: Number of new queries to generate
            
        Returns:
            List of generated query strings
        """
        prompt = QUERY_GENERATION_PROMPT.format(
            seed_query=seed_query,
            previous_queries=json.dumps(self.generated_queries, ensure_ascii=False),
            num_queries=num_queries
        )
        
        logger.info(f"Generating {num_queries} new queries from seed: '{seed_query}'")
        
        try:
            response = self.client.chat.completions.create(
                model=self.config.llm_model,
                messages=[
                    {"role": "system", "content": "You are a helpful research assistant that generates search queries. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.llm_temperature,
                timeout=60
            )
            
            content = response.choices[0].message.content.strip()
            
            # Extract JSON array from response
            json_match = re.search(r'\[.*?\]', content, re.DOTALL)
            if json_match:
                queries = json.loads(json_match.group())
            else:
                queries = json.loads(content)
            
            # Filter out duplicates
            new_queries = [q for q in queries if q not in self.generated_queries]
            self.generated_queries.extend(new_queries)
            
            logger.info(f"Generated {len(new_queries)} new queries")
            for i, q in enumerate(new_queries, 1):
                logger.info(f"  Query {i}: {q}")
                
            return new_queries
            
        except Exception as e:
            logger.error(f"Error generating queries: {e}")
            return []
    
    def get_all_queries(self, seed_query: str, total_queries: int = 20) -> List[str]:
        """
        Get all queries including seed and generated ones.
        
        Args:
            seed_query: The initial seed query
            total_queries: Total number of queries desired
            
        Returns:
            List of all queries
        """
        # Start with seed query
        all_queries = [seed_query]
        self.generated_queries = [seed_query]
        
        # Generate queries in batches
        while len(all_queries) < total_queries:
            batch_size = min(10, total_queries - len(all_queries))
            new_queries = self.generate_queries(seed_query, batch_size)
            
            if not new_queries:
                logger.warning("No new queries generated, stopping")
                break
                
            all_queries.extend(new_queries)
            time.sleep(self.config.llm_delay)
        
        return all_queries[:total_queries]


# ============================================================================
# Semantic Scholar Crawler
# ============================================================================

class SemanticScholarCrawler:
    """Crawler for Semantic Scholar relevance search API."""
    
    def __init__(self, config: Config):
        self.config = config
        self.papers = {}  # Use dict to deduplicate by paperId
        self.search_endpoint = f"{config.semantic_scholar_base_url}/paper/search"
        self.output_filepath: Optional[Path] = None  # Single output file
        
        # Ensure output directory exists
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def _sanitize_filename(self, query: str) -> str:
        """Convert query string to safe filename."""
        # Replace invalid filename characters
        safe_name = re.sub(r'[<>:"/\\|?*]', '_', query)
        # Replace multiple spaces/underscores with single underscore
        safe_name = re.sub(r'[\s_]+', '_', safe_name)
        # Trim and limit length
        safe_name = safe_name.strip('_')[:100]
        return safe_name
    
    def _init_output_file(self, seed_query: str) -> Path:
        """Initialize output file based on seed query."""
        safe_name = self._sanitize_filename(seed_query)
        self.output_filepath = self.output_dir / f"{safe_name}.jsonl"
        # Clear existing file
        if self.output_filepath.exists():
            self.output_filepath.unlink()
            logger.info(f"Cleared existing file: {self.output_filepath}")
        return self.output_filepath
    
    def _append_to_jsonl(self, papers: List[dict]) -> int:
        """
        Append unique papers to JSONL file incrementally.
        
        Args:
            papers: List of paper dictionaries
            
        Returns:
            Number of new papers added
        """
        if not self.output_filepath:
            raise ValueError("Output file not initialized. Call _init_output_file first.")
        
        new_papers = []
        for paper in papers:
            paper_id = paper.get("paperId")
            if paper_id and paper_id not in self.papers:
                self.papers[paper_id] = paper
                new_papers.append(paper)
        
        if new_papers:
            with open(self.output_filepath, 'a', encoding='utf-8') as f:
                for paper in new_papers:
                    f.write(json.dumps(paper, ensure_ascii=False) + '\n')
        
        return len(new_papers)
        
    def _build_headers(self) -> dict:
        """Build request headers."""
        headers = {
            "Accept": "application/json",
            "User-Agent": "SemanticScholarCrawler/1.0"
        }
        if self.config.semantic_scholar_api_key:
            headers["x-api-key"] = self.config.semantic_scholar_api_key
        return headers
    
    def _build_params(self, query: str, offset: int = 0, limit: int = 100) -> dict:
        """Build query parameters."""
        return {
            "query": query,
            "fields": ",".join(FIELDS),
            "year": f"{self.config.year_start}-{self.config.year_end}",
            "openAccessPdf": "",  # Filter for open access papers
            "offset": offset,
            "limit": min(limit, 100)
        }
    
    def fetch_papers(self, query: str, max_papers: int = 1000) -> tuple[List[dict], int]:
        """
        Fetch papers for a single query with incremental saving to unified file.
        
        Pagination: API allows max 100 papers per request, so we paginate
        to fetch up to max_papers (default 1000).
        
        Args:
            query: Search query string
            max_papers: Maximum papers to fetch for this query (max 1000 per query)
            
        Returns:
            Tuple of (list of fetched papers, count of new unique papers added)
        """
        papers = []
        new_unique_count = 0
        offset = 0
        limit = 100  # API maximum per request
        
        logger.info(f"Searching for: '{query}'")
        logger.info(f"  Max papers: {max_papers} (100 per request)")
        
        page = 1
        while len(papers) < max_papers:
            params = self._build_params(query, offset, limit)
            headers = self._build_headers()
            
            try:
                response = requests.get(
                    self.search_endpoint,
                    params=params,
                    headers=headers,
                    timeout=3000
                )
                
                if response.status_code == 429:
                    logger.warning("Rate limited, waiting 10 seconds...")
                    time.sleep(10)
                    continue
                    
                response.raise_for_status()
                result = response.json()
                
                data = result.get("data", [])
                total = result.get("total", 0)
                
                if not data:
                    logger.info(f"  No more papers available")
                    break
                
                # Add "query" field to each paper
                for paper in data:
                    paper["query"] = query
                
                # Save incrementally to unified JSONL (deduplicates automatically)
                batch_new_count = self._append_to_jsonl(data)
                new_unique_count += batch_new_count
                
                logger.info(f"  [Page {page}] Fetched {len(data)} papers, +{batch_new_count} new unique (total unique: {len(self.papers)}, available: {total})")
                    
                papers.extend(data)
                
                offset += len(data)
                page += 1
                
                # Stop if we've reached max_papers or exhausted results
                if len(papers) >= max_papers or offset >= total:
                    break
                    
                time.sleep(self.config.api_delay)
                
            except requests.exceptions.RequestException as e:
                logger.error(f"Request error: {e}")
                break
        
        logger.info(f"  Query complete: fetched {len(papers)} papers, {new_unique_count} new unique added")
        return papers[:max_papers], new_unique_count
    
    def crawl_with_queries(self, seed_query: str, queries: List[str]) -> tuple[List[dict], Path]:
        """
        Crawl papers using multiple queries. All results saved to one JSONL file.
        
        Args:
            seed_query: The seed query (used for output filename)
            queries: List of search queries
            
        Returns:
            Tuple of (list of unique papers, output file path)
        """
        # Initialize output file based on seed query
        output_path = self._init_output_file(seed_query)
        
        logger.info(f"Starting crawl with {len(queries)} queries")
        logger.info(f"Target: {self.config.target_count} unique papers")
        logger.info(f"Output file: {output_path}")
        
        for i, query in enumerate(queries, 1):
            if len(self.papers) >= self.config.target_count:
                logger.info(f"Reached target count of {self.config.target_count} papers")
                break
                
            logger.info(f"\n[Query {i}/{len(queries)}] Processing: '{query}'")
            
            # Calculate how many more papers we need
            remaining = self.config.target_count - len(self.papers)
            papers_to_fetch = min(self.config.papers_per_query, remaining + 100)  # Fetch extra for dedup
            
            # Fetch papers with incremental saving (deduplication happens in _append_to_jsonl)
            _, new_count = self.fetch_papers(query, papers_to_fetch)
            
            logger.info(f"  Total unique papers so far: {len(self.papers)}")
            
            time.sleep(self.config.api_delay)
        
        logger.info(f"\nCrawl complete: {len(self.papers)} unique papers saved to {output_path}")
        return list(self.papers.values()), output_path
    
    def get_output_filepath(self) -> Optional[Path]:
        """Get the current output file path."""
        return self.output_filepath


# ============================================================================
# Main Pipeline
# ============================================================================

class REBCOPinningSearchPipeline:
    """Main pipeline for REBCO pinning paper search."""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.query_agent = QueryGenerationAgent(self.config)
        self.crawler = SemanticScholarCrawler(self.config)
        
    def run(self, seed_query: str = "REBCO pinning") -> List[dict]:
        """
        Run the complete search pipeline.
        
        Args:
            seed_query: Initial seed query
            
        Returns:
            List of collected papers
        """
        logger.info("="*60)
        logger.info("REBCO Pinning Paper Search Pipeline")
        logger.info("="*60)
        logger.info(f"Seed Query: {seed_query}")
        logger.info(f"Target Papers: {self.config.target_count}")
        logger.info(f"Year Range: {self.config.year_start}-{self.config.year_end}")
        logger.info("="*60)
        
        # Step 1: Generate queries
        logger.info("\n[Step 1] Generating search queries...")
        queries_needed = max(1, self.config.target_count // 50)  # Estimate queries needed
        queries = self.query_agent.get_all_queries(seed_query, queries_needed)
        
        logger.info(f"\nGenerated {len(queries)} queries:")
        for i, q in enumerate(queries, 1):
            logger.info(f"  {i}. {q}")
        
        # Step 2: Crawl papers (all saved to one file, deduplicated, with "query" field)
        logger.info("\n[Step 2] Crawling papers from Semantic Scholar...")
        logger.info(f"All results saved to: results/{self.crawler._sanitize_filename(seed_query)}.jsonl")
        papers, output_path = self.crawler.crawl_with_queries(seed_query, queries)
        
        # Print summary
        self._print_summary(papers, queries, output_path)
        
        return papers
    
    def _print_summary(self, papers: List[dict], queries: List[str], output_path: Path):
        """Print crawl summary."""
        print("\n" + "="*60)
        print("CRAWL SUMMARY")
        print("="*60)
        print(f"Total Queries Used: {len(queries)}")
        print(f"Total Unique Papers: {len(papers)}")
        print(f"Output File: {output_path}")
        
        # Statistics
        if papers:
            years = [p.get("year") for p in papers if p.get("year")]
            citations = [p.get("citationCount", 0) or 0 for p in papers]
            open_access = sum(1 for p in papers if p.get("isOpenAccess"))
            
            print(f"\nStatistics:")
            print(f"  Year Range: {min(years) if years else 'N/A'} - {max(years) if years else 'N/A'}")
            print(f"  Avg Citations: {sum(citations)/len(citations):.1f}")
            print(f"  Max Citations: {max(citations)}")
            print(f"  Open Access: {open_access}/{len(papers)} ({100*open_access/len(papers):.1f}%)")
            
            # Fields of study distribution
            fields = {}
            for p in papers:
                for field in (p.get("fieldsOfStudy") or []):
                    fields[field] = fields.get(field, 0) + 1
            
            if fields:
                print(f"\nTop Fields of Study:")
                for field, count in sorted(fields.items(), key=lambda x: -x[1])[:5]:
                    print(f"  {field}: {count}")
            
            # Sample paper
            print(f"\nSample Paper:")
            sample = papers[0]
            print(f"  Title: {sample.get('title', 'N/A')}")
            print(f"  Year: {sample.get('year', 'N/A')}")
            print(f"  Citations: {sample.get('citationCount', 'N/A')}")
            if sample.get('openAccessPdf'):
                print(f"  PDF: {sample['openAccessPdf'].get('url', 'N/A')}")


def main():
    """Main entry point."""
    # Create configuration
    config = Config(
        target_count=20000,
        papers_per_query=1000,  # Max 1000 papers per query, 100 per API request
        output_file="rebco_pinning_papers.jsonl"
    )
    
    # Run pipeline
    pipeline = REBCOPinningSearchPipeline(config)
    papers = pipeline.run(seed_query="REBCO pinning")
    
    return papers


if __name__ == "__main__":
    main()
