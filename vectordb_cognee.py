"""
RAG-based Vector Database Setup for Argument Mining using Cognee GraphRAG
Replaces ChromaDB with Cognee's hybrid knowledge graph + vector search
"""

import json
import asyncio
import os
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from difflib import SequenceMatcher

# ============================================================
# Configure Cognee to use local Ollama (MUST be set before import)
# This matches your existing Ollama setup at localhost:11434
# Cognee uses LiteLLM internally, which needs:
#   - model format: "ollama/<model_name>"
#   - endpoint WITHOUT /v1 (LiteLLM uses native Ollama API)
# ============================================================
os.environ.setdefault("LLM_PROVIDER", "ollama")
os.environ.setdefault("LLM_MODEL", "ollama/gpt-oss:20b")  # LiteLLM format
os.environ.setdefault("LLM_ENDPOINT", "http://localhost:11434")  # No /v1 for LiteLLM
os.environ.setdefault("LLM_API_KEY", "ollama")  # Placeholder required by Cognee
os.environ.setdefault("COGNEE_SKIP_CONNECTION_TEST", "true")  # Bypass 30s timeout while model loads

# NOTE: Do NOT set EMBEDDING_PROVIDER alone — Cognee requires all 4 embedding
# env vars together. Cognee defaults to fastembed (local) which needs no config.

# Cognee imports (after env vars are set)
import cognee
from cognee import SearchType


class ArgumentMiningCogneeDB:
    """
    Cognee GraphRAG database for storing and retrieving argument mining examples.
    Uses knowledge graphs + vector search for hybrid similarity retrieval.
    
    Drop-in replacement for ArgumentMiningVectorDB (ChromaDB version).
    """
    
    def __init__(self, dataset_name: str = "argument_examples",
                 llm_model: str = "gpt-oss:20b",
                 llm_endpoint: str = "http://localhost:11434"):
        """
        Initialize Cognee GraphRAG configuration.
        
        Args:
            dataset_name: Name of the Cognee dataset to store examples
            llm_model: Ollama model name (must match your running Ollama model)
            llm_endpoint: Ollama API endpoint URL (without /v1)
        """
        self.dataset_name = dataset_name
        
        # Configure Cognee to use local Ollama LLM
        cognee.config.set_llm_config({
            "llm_provider": "ollama",
            "llm_model": f"ollama/{llm_model}",
            "llm_endpoint": llm_endpoint,
            "llm_api_key": "ollama",
        })
        
        # In-memory mapping: paragraph_text -> full example dict
        # Used to map Cognee search results back to complete training examples
        self._paragraph_to_example: Dict[str, Dict] = {}
        
        # Track total examples added
        self._total_examples = 0
        
        print(f"✓ Cognee GraphRAG initialized (LLM: {llm_model} @ {llm_endpoint})")
        print(f"✓ Dataset: {dataset_name}")
    
    def _get_or_create_event_loop(self):
        """Get existing event loop or create a new one for sync wrappers."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            return loop
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop
    
    def _run_async(self, coro):
        """Run an async coroutine synchronously."""
        try:
            loop = asyncio.get_running_loop()
            # If we're already in an async context, we can't use run_until_complete
            # Use nest_asyncio or create a new thread
            import nest_asyncio
            nest_asyncio.apply()
            return loop.run_until_complete(coro)
        except RuntimeError:
            # No running loop, safe to use asyncio.run
            return asyncio.run(coro)
    
    def load_json_data(self, file_path: str) -> List[Dict]:
        """Load JSON data from file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    async def _add_examples_async(self, examples: List[Dict]):
        """
        Async implementation: Add examples to Cognee.
        Each example's paragraph is added as a text document,
        then cognify builds the knowledge graph + vector index.
        """
        import time
        
        print(f"\n{'='*80}")
        print(f"📊 Adding {len(examples)} examples to Cognee GraphRAG")
        print(f"{'='*80}\n")
        
        # Phase 1: Build paragraph -> example mapping and add texts to Cognee
        print("Phase 1/2: Adding texts to Cognee...")
        start_add = time.time()
        
        for example in tqdm(examples, desc="  └─ Adding to Cognee", unit="ex"):
            paragraph = example["paragraph"]
            example_id = example["id"]
            
            # Store mapping for later retrieval
            self._paragraph_to_example[paragraph] = example
            
            # Add paragraph text to Cognee with dataset tagging
            # We prefix with the ID to help with identification
            tagged_text = f"[EXAMPLE_ID:{example_id}]\n{paragraph}"
            await cognee.add(tagged_text, dataset_name=self.dataset_name)
        
        add_time = time.time() - start_add
        self._total_examples = len(examples)
        print(f"  ✓ Added {len(examples)} texts in {add_time:.2f}s\n")
        
        # Phase 2: Cognify - build knowledge graph + vector index
        print("Phase 2/2: Running Cognee cognify (building knowledge graph + vector index)...")
        print("  └─ This may take a while for large datasets...")
        start_cognify = time.time()
        
        await cognee.cognify()
        
        cognify_time = time.time() - start_cognify
        total_time = add_time + cognify_time
        
        print(f"\n{'='*80}")
        print(f"✅ Cognee GraphRAG Database Creation Complete!")
        print(f"{'='*80}")
        print(f"  Total examples added: {len(examples)}")
        print(f"  Add time: {add_time:.2f}s")
        print(f"  Cognify time: {cognify_time:.2f}s")
        print(f"  Total time: {total_time:.2f}s")
        print(f"  Average speed: {len(examples)/total_time:.1f} examples/sec")
        print(f"{'='*80}\n")
    
    def add_examples(self, examples: List[Dict], batch_size: int = 100):
        """
        Add examples to the Cognee GraphRAG database (sync wrapper).
        
        Args:
            examples: List of argument mining examples
            batch_size: Kept for API compatibility (Cognee handles batching internally)
        """
        # Store examples in memory mapping
        for example in examples:
            self._paragraph_to_example[example["paragraph"]] = example
        self._total_examples = len(examples)
        
        # Run async add + cognify
        self._run_async(self._add_examples_async(examples))
    
    async def _query_similar_async(self, query_paragraph: str, n_results: int = 4) -> List[Dict]:
        """
        Async implementation: Query Cognee for similar examples using GraphRAG.
        
        Uses SearchType.CHUNKS for vector similarity search (closest to ChromaDB behavior),
        then maps results back to full training examples.
        """
        # Use CHUNKS search type for vector-based similarity (like ChromaDB)
        results = await cognee.search(
            query_text=query_paragraph,
            query_type=SearchType.CHUNKS,
            top_k=n_results * 3  # Fetch extra to allow for deduplication
        )
        
        # Map search results back to full training examples
        matched_examples = []
        seen_ids = set()
        
        if results:
            for result in results:
                # Extract the text content from the result
                result_text = ""
                if hasattr(result, 'text'):
                    result_text = result.text
                elif hasattr(result, 'content'):
                    result_text = result.content
                elif isinstance(result, str):
                    result_text = result
                elif isinstance(result, dict):
                    result_text = result.get('text', result.get('content', str(result)))
                else:
                    result_text = str(result)
                
                # Try to find the best matching example from our mapping
                best_match = None
                best_score = 0.0
                
                for paragraph, example in self._paragraph_to_example.items():
                    # Check if the result text is contained in or similar to a stored paragraph
                    if paragraph in result_text or result_text in paragraph:
                        score = 1.0
                    else:
                        score = SequenceMatcher(None, result_text[:200], paragraph[:200]).ratio()
                    
                    if score > best_score:
                        best_score = score
                        best_match = example
                
                # Accept matches above a reasonable threshold
                if best_match and best_score > 0.3 and best_match['id'] not in seen_ids:
                    matched_examples.append(best_match)
                    seen_ids.add(best_match['id'])
                
                if len(matched_examples) >= n_results:
                    break
        
        return matched_examples
    
    def query_similar_examples(self, 
                               query_paragraph: str, 
                               n_results: int = 4,
                               filter_dict: Dict = None) -> List[Dict]:
        """
        Query the database for similar examples (sync wrapper).
        
        Args:
            query_paragraph: The paragraph to find similar examples for
            n_results: Number of similar examples to return
            filter_dict: Optional filters (kept for API compatibility)
        
        Returns:
            List of similar examples in original format
        """
        return self._run_async(self._query_similar_async(query_paragraph, n_results))
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        return {
            "total_examples": self._total_examples,
            "collection_name": self.dataset_name
        }
    
    def clear_collection(self):
        """Clear all data from Cognee"""
        self._run_async(cognee.prune.prune_data())
        self._paragraph_to_example.clear()
        self._total_examples = 0
        print(f"✓ Cognee dataset '{self.dataset_name}' cleared")


def build_cognee_db(train_path: str, 
                    dev_path: str, 
                    dataset_name: str = "argument_examples"):
    """
    Main function to build the Cognee GraphRAG database from training and dev data.
    
    Args:
        train_path: Path to training JSON file
        dev_path: Path to dev JSON file  
        dataset_name: Name of the Cognee dataset
    """
    print("="*80)
    print("Building Cognee GraphRAG Database for Argument Mining")
    print("="*80)
    
    # Initialize Cognee DB
    cognee_db = ArgumentMiningCogneeDB(dataset_name)
    
    # Load training data
    print(f"\n📂 Loading training data from: {train_path}")
    train_data = cognee_db.load_json_data(train_path)
    print(f"✓ Loaded {len(train_data)} training examples")
    
    # Load dev data
    print(f"\n📂 Loading dev data from: {dev_path}")
    dev_data = cognee_db.load_json_data(dev_path)
    print(f"✓ Loaded {len(dev_data)} dev examples")
    
    # Combine both datasets
    all_data = train_data + dev_data
    print(f"\n📊 Total examples to index: {len(all_data)}")
    
    # Add to Cognee GraphRAG database
    cognee_db.add_examples(all_data)
    
    # Display statistics
    stats = cognee_db.get_collection_stats()
    print(f"\n{'='*80}")
    print("Database Statistics:")
    print(f"{'='*80}")
    print(f"Total examples indexed: {stats['total_examples']}")
    print(f"Dataset name: {stats['collection_name']}")
    print(f"{'='*80}")
    
    # Test query
    print("\n🔍 Testing GraphRAG similarity search with first example...")
    test_paragraph = all_data[0]["paragraph"]
    print(f"Query paragraph ID: {all_data[0]['id']}")
    print(f"Query text (first 100 chars): {test_paragraph[:100]}...")
    
    similar = cognee_db.query_similar_examples(test_paragraph, n_results=3)
    print(f"\n✓ Found {len(similar)} similar examples:")
    for i, ex in enumerate(similar, 1):
        print(f"  {i}. {ex['id']} (Components: {len(ex['components'])}, Relations: {len(ex['relations'])})")
    
    print("\n✅ Cognee GraphRAG database created successfully!")
    
    return cognee_db


if __name__ == "__main__":
    # Paths to your data files
    TRAIN_PATH = "/workspace/ashish98/ashish_ug/ayush/TANL/discourse_graph/datasets/aaec_para/aaec_para_train.json"
    DEV_PATH = "/workspace/ashish98/ashish_ug/ayush/TANL/discourse_graph/datasets/aaec_para/aaec_para_dev.json"
    
    # Build the Cognee GraphRAG database
    cognee_db = build_cognee_db(
        train_path=TRAIN_PATH,
        dev_path=DEV_PATH,
        dataset_name="argument_examples"
    )
