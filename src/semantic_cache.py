"""
Semantic Cache Module - Advanced Extension (Bonus)
============================================================
Implements semantic caching to avoid redundant LLM calls for similar queries.

Features:
1. Caches responses based on semantic similarity (not exact match)
2. Configurable similarity threshold
3. Cache hit/miss statistics for monitoring
4. TTL (time-to-live) support for cache entries
5. Integration with the multi-agent system

This improves:
- Response latency (cache hits are instant)
- API cost efficiency (fewer LLM calls)
- System scalability (handles repeated similar queries)

Usage:
    from semantic_cache import SemanticCache
    cache = SemanticCache(similarity_threshold=0.85)
    
    # Check cache before LLM call
    cached = cache.get("How do I reset my password?")
    if cached:
        return cached['response']
    else:
        response = call_llm(query)
        cache.set(query, response, metadata={'category': 'account'})
"""

import json
import hashlib
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np

# Use sentence-transformers for semantic similarity
try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    print("Warning: sentence-transformers not available. Using fallback similarity.")


@dataclass
class CacheEntry:
    """A single cache entry"""
    cache_id: str
    query: str
    query_embedding: List[float]
    response: str
    metadata: Dict
    hit_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_accessed: str = field(default_factory=lambda: datetime.now().isoformat())
    ttl_hours: int = 24  # Default TTL of 24 hours


@dataclass
class CacheStats:
    """Cache statistics for monitoring"""
    total_queries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    total_entries: int = 0
    avg_similarity_on_hit: float = 0.0
    estimated_api_calls_saved: int = 0
    
    @property
    def hit_rate(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return self.cache_hits / self.total_queries
    
    def to_dict(self) -> Dict:
        return {
            "total_queries": self.total_queries,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": f"{self.hit_rate:.2%}",
            "total_entries": self.total_entries,
            "avg_similarity_on_hit": f"{self.avg_similarity_on_hit:.3f}",
            "estimated_api_calls_saved": self.estimated_api_calls_saved
        }


class SemanticCache:
    """
    Semantic Cache for LLM responses.
    
    Uses embedding similarity to find cached responses for semantically
    similar queries, avoiding redundant API calls.
    """
    
    def __init__(
        self,
        db_path: str = "./cache_db/semantic_cache.db",
        similarity_threshold: float = 0.85,
        embedding_model: str = "all-MiniLM-L6-v2",
        default_ttl_hours: int = 24,
        max_entries: int = 1000
    ):
        """
        Initialize the semantic cache.
        
        Args:
            db_path: Path to SQLite database for persistent cache
            similarity_threshold: Minimum cosine similarity for cache hit (0-1)
            embedding_model: Sentence transformer model for embeddings
            default_ttl_hours: Default time-to-live for cache entries
            max_entries: Maximum number of entries before eviction
        """
        self.db_path = db_path
        self.similarity_threshold = similarity_threshold
        self.default_ttl_hours = default_ttl_hours
        self.max_entries = max_entries
        
        # Initialize embedding model
        if EMBEDDINGS_AVAILABLE:
            self.model = SentenceTransformer(embedding_model)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
        else:
            self.model = None
            self.embedding_dim = 384  # Default for MiniLM
        
        # In-memory cache for fast access
        self._memory_cache: Dict[str, CacheEntry] = {}
        
        # Statistics
        self.stats = CacheStats()
        
        # Initialize database
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
        self._load_from_db()
    
    def _init_database(self):
        """Initialize SQLite database for persistent cache"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_id TEXT PRIMARY KEY,
                    query TEXT,
                    query_embedding TEXT,
                    response TEXT,
                    metadata TEXT,
                    hit_count INTEGER DEFAULT 0,
                    created_at TEXT,
                    last_accessed TEXT,
                    ttl_hours INTEGER
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS cache_stats (
                    id INTEGER PRIMARY KEY,
                    total_queries INTEGER DEFAULT 0,
                    cache_hits INTEGER DEFAULT 0,
                    cache_misses INTEGER DEFAULT 0,
                    similarity_sum REAL DEFAULT 0.0,
                    updated_at TEXT
                )
            """)
            
            # Initialize stats row if not exists
            cursor.execute("SELECT COUNT(*) FROM cache_stats")
            if cursor.fetchone()[0] == 0:
                cursor.execute(
                    "INSERT INTO cache_stats (id, updated_at) VALUES (1, ?)",
                    (datetime.now().isoformat(),)
                )
            
            conn.commit()
    
    def _load_from_db(self):
        """Load cache entries from database into memory"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Load stats
            cursor.execute("SELECT total_queries, cache_hits, cache_misses, similarity_sum FROM cache_stats WHERE id = 1")
            row = cursor.fetchone()
            if row:
                self.stats.total_queries = row[0] or 0
                self.stats.cache_hits = row[1] or 0
                self.stats.cache_misses = row[2] or 0
                self.stats.estimated_api_calls_saved = row[1] or 0
                if row[1] and row[1] > 0:
                    self.stats.avg_similarity_on_hit = (row[3] or 0) / row[1]
            
            # Load entries (excluding expired)
            now = datetime.now()
            cursor.execute("SELECT * FROM cache_entries")
            for row in cursor.fetchall():
                created = datetime.fromisoformat(row[6])
                ttl = row[8] or self.default_ttl_hours
                if created + timedelta(hours=ttl) > now:
                    entry = CacheEntry(
                        cache_id=row[0],
                        query=row[1],
                        query_embedding=json.loads(row[2]),
                        response=row[3],
                        metadata=json.loads(row[4]) if row[4] else {},
                        hit_count=row[5],
                        created_at=row[6],
                        last_accessed=row[7],
                        ttl_hours=ttl
                    )
                    self._memory_cache[entry.cache_id] = entry
            
            self.stats.total_entries = len(self._memory_cache)
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for text"""
        if self.model:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        else:
            # Fallback: simple hash-based pseudo-embedding
            hash_val = hashlib.md5(text.lower().encode()).digest()
            return [float(b) / 255.0 for b in hash_val] * 24  # Pad to 384 dim
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        a = np.array(vec1)
        b = np.array(vec2)
        
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)
    
    def _generate_cache_id(self, query: str) -> str:
        """Generate unique cache ID"""
        hash_val = hashlib.sha256(query.lower().strip().encode()).hexdigest()[:16]
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")[:18]
        return f"CACHE-{hash_val}-{timestamp}"
    
    def get(self, query: str, category: Optional[str] = None) -> Optional[Dict]:
        """
        Get cached response for a query.
        
        Args:
            query: The query to look up
            category: Optional category filter
        
        Returns:
            Dict with 'response', 'similarity', 'cache_id' if found, else None
        """
        self.stats.total_queries += 1
        
        query_embedding = self._get_embedding(query)
        
        best_match: Optional[CacheEntry] = None
        best_similarity = 0.0
        
        # Search through cache entries
        for entry in self._memory_cache.values():
            # Category filter
            if category and entry.metadata.get('category') != category:
                continue
            
            # Check TTL
            created = datetime.fromisoformat(entry.created_at)
            if created + timedelta(hours=entry.ttl_hours) < datetime.now():
                continue
            
            # Calculate similarity
            similarity = self._cosine_similarity(query_embedding, entry.query_embedding)
            
            if similarity > best_similarity and similarity >= self.similarity_threshold:
                best_similarity = similarity
                best_match = entry
        
        if best_match:
            # Cache hit!
            self.stats.cache_hits += 1
            self.stats.estimated_api_calls_saved += 1
            
            # Update running average similarity
            total_sim = self.stats.avg_similarity_on_hit * (self.stats.cache_hits - 1)
            self.stats.avg_similarity_on_hit = (total_sim + best_similarity) / self.stats.cache_hits
            
            # Update entry
            best_match.hit_count += 1
            best_match.last_accessed = datetime.now().isoformat()
            self._update_entry_in_db(best_match)
            self._save_stats()
            
            return {
                "response": best_match.response,
                "similarity": best_similarity,
                "cache_id": best_match.cache_id,
                "original_query": best_match.query,
                "hit_count": best_match.hit_count,
                "metadata": best_match.metadata
            }
        
        # Cache miss
        self.stats.cache_misses += 1
        self._save_stats()
        return None
    
    def set(
        self,
        query: str,
        response: str,
        metadata: Optional[Dict] = None,
        ttl_hours: Optional[int] = None
    ) -> str:
        """
        Store a response in cache.
        
        Args:
            query: The query
            response: The response to cache
            metadata: Optional metadata (category, etc.)
            ttl_hours: Optional TTL override
        
        Returns:
            Cache ID of the stored entry
        """
        # Evict if at capacity
        if len(self._memory_cache) >= self.max_entries:
            self._evict_oldest()
        
        cache_id = self._generate_cache_id(query)
        query_embedding = self._get_embedding(query)
        
        entry = CacheEntry(
            cache_id=cache_id,
            query=query,
            query_embedding=query_embedding,
            response=response,
            metadata=metadata or {},
            ttl_hours=ttl_hours or self.default_ttl_hours
        )
        
        self._memory_cache[cache_id] = entry
        self._save_entry_to_db(entry)
        self.stats.total_entries = len(self._memory_cache)
        
        return cache_id
    
    def _save_entry_to_db(self, entry: CacheEntry):
        """Save entry to database"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO cache_entries
                (cache_id, query, query_embedding, response, metadata, 
                 hit_count, created_at, last_accessed, ttl_hours)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entry.cache_id,
                entry.query,
                json.dumps(entry.query_embedding),
                entry.response,
                json.dumps(entry.metadata),
                entry.hit_count,
                entry.created_at,
                entry.last_accessed,
                entry.ttl_hours
            ))
            conn.commit()
    
    def _update_entry_in_db(self, entry: CacheEntry):
        """Update entry in database"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE cache_entries
                SET hit_count = ?, last_accessed = ?
                WHERE cache_id = ?
            """, (entry.hit_count, entry.last_accessed, entry.cache_id))
            conn.commit()
    
    def _save_stats(self):
        """Save stats to database"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE cache_stats
                SET total_queries = ?, cache_hits = ?, cache_misses = ?,
                    similarity_sum = ?, updated_at = ?
                WHERE id = 1
            """, (
                self.stats.total_queries,
                self.stats.cache_hits,
                self.stats.cache_misses,
                self.stats.avg_similarity_on_hit * self.stats.cache_hits,
                datetime.now().isoformat()
            ))
            conn.commit()
    
    def _evict_oldest(self):
        """Evict oldest/least used entries"""
        if not self._memory_cache:
            return
        
        # Sort by last_accessed (oldest first)
        sorted_entries = sorted(
            self._memory_cache.items(),
            key=lambda x: x[1].last_accessed
        )
        
        # Remove oldest 10%
        to_remove = max(1, len(sorted_entries) // 10)
        for cache_id, _ in sorted_entries[:to_remove]:
            del self._memory_cache[cache_id]
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM cache_entries WHERE cache_id = ?", (cache_id,))
                conn.commit()
        
        self.stats.total_entries = len(self._memory_cache)
    
    def invalidate(self, cache_id: str) -> bool:
        """Invalidate a specific cache entry"""
        if cache_id in self._memory_cache:
            del self._memory_cache[cache_id]
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM cache_entries WHERE cache_id = ?", (cache_id,))
                conn.commit()
            self.stats.total_entries = len(self._memory_cache)
            return True
        return False
    
    def invalidate_by_category(self, category: str) -> int:
        """Invalidate all entries with a specific category"""
        to_remove = [
            cid for cid, entry in self._memory_cache.items()
            if entry.metadata.get('category') == category
        ]
        
        for cache_id in to_remove:
            del self._memory_cache[cache_id]
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "DELETE FROM cache_entries WHERE json_extract(metadata, '$.category') = ?",
                (category,)
            )
            conn.commit()
        
        self.stats.total_entries = len(self._memory_cache)
        return len(to_remove)
    
    def clear(self):
        """Clear all cache entries"""
        self._memory_cache.clear()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM cache_entries")
            conn.commit()
        self.stats.total_entries = 0
    
    def get_stats(self) -> Dict:
        """Get cache statistics"""
        return self.stats.to_dict()
    
    def get_similar_queries(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Find similar cached queries (useful for debugging/analysis).
        
        Args:
            query: Query to compare
            top_k: Number of similar queries to return
        
        Returns:
            List of similar queries with similarity scores
        """
        query_embedding = self._get_embedding(query)
        
        similarities = []
        for entry in self._memory_cache.values():
            sim = self._cosine_similarity(query_embedding, entry.query_embedding)
            similarities.append({
                "cache_id": entry.cache_id,
                "query": entry.query,
                "similarity": sim,
                "hit_count": entry.hit_count,
                "category": entry.metadata.get('category', 'N/A')
            })
        
        # Sort by similarity descending
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        return similarities[:top_k]


class CachedAgentWrapper:
    """
    Wrapper that adds semantic caching to the agent system.
    
    Integrates with the AdaptiveAgentWrapper to cache responses.
    """
    
    def __init__(
        self,
        adaptive_agent,
        cache: Optional[SemanticCache] = None,
        similarity_threshold: float = 0.90  # Higher threshold for agent responses
    ):
        """
        Initialize cached agent wrapper.
        
        Args:
            adaptive_agent: The AdaptiveAgentWrapper to wrap
            cache: Optional pre-configured cache
            similarity_threshold: Similarity threshold for cache hits
        """
        self.agent = adaptive_agent
        self.cache = cache or SemanticCache(
            similarity_threshold=similarity_threshold,
            default_ttl_hours=48  # Longer TTL for IT support responses
        )
    
    def process_with_caching(
        self,
        ticket_id: str,
        user_email: str,
        description: str,
        category: str,
        priority: str,
        use_cache: bool = True
    ) -> Dict:
        """
        Process ticket with semantic caching.
        
        Args:
            ticket_id: Ticket ID
            user_email: User email
            description: Issue description
            category: Issue category
            priority: Ticket priority
            use_cache: Whether to use cache (can disable for testing)
        
        Returns:
            Result dict with 'from_cache' indicator
        """
        # Build cache query from description + category
        cache_query = f"{category}: {description}"
        
        # Check cache first
        if use_cache:
            cached = self.cache.get(cache_query, category=category)
            if cached:
                print(f"\n[CACHE HIT] Similarity: {cached['similarity']:.3f}")
                print(f"  Original query: {cached['original_query'][:100]}...")
                print(f"  Hit count: {cached['hit_count']}")
                
                return {
                    "ticket_id": ticket_id,
                    "final_response": cached['response'],
                    "from_cache": True,
                    "cache_info": {
                        "cache_id": cached['cache_id'],
                        "similarity": cached['similarity'],
                        "original_query": cached['original_query'],
                        "hit_count": cached['hit_count']
                    },
                    "metrics": {
                        "groundedness_score": 1.0,  # Cached response was verified
                        "from_cache": True
                    }
                }
        
        # Cache miss - process normally
        print(f"\n[CACHE MISS] Processing ticket through agent pipeline...")
        result = self.agent.process_with_adaptation(
            ticket_id=ticket_id,
            user_email=user_email,
            description=description,
            category=category,
            priority=priority
        )
        
        # Store successful responses in cache
        if result.get('metrics', {}).get('verification_passed', False):
            cache_id = self.cache.set(
                query=cache_query,
                response=result['final_response'],
                metadata={
                    'category': category,
                    'priority': priority,
                    'groundedness': result.get('metrics', {}).get('groundedness_score', 0)
                }
            )
            print(f"  Response cached with ID: {cache_id}")
            result['cache_id'] = cache_id
        
        result['from_cache'] = False
        return result
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics"""
        return self.cache.get_stats()
    
    def warm_cache(self, queries_and_responses: List[Dict]):
        """
        Warm up cache with known good responses.
        
        Args:
            queries_and_responses: List of {query, response, category} dicts
        """
        for item in queries_and_responses:
            self.cache.set(
                query=item['query'],
                response=item['response'],
                metadata={'category': item.get('category', 'general')}
            )
        print(f"Cache warmed with {len(queries_and_responses)} entries")


def demonstrate_cache():
    """Demonstrate semantic cache functionality"""
    print("=" * 60)
    print("SEMANTIC CACHE DEMONSTRATION")
    print("=" * 60)
    
    # Create cache
    cache = SemanticCache(
        similarity_threshold=0.80,
        default_ttl_hours=24
    )
    
    # Store some responses
    queries = [
        {
            "query": "I cannot login to my computer, it says password is wrong",
            "response": "This appears to be an account lockout issue. I've unlocked your account.",
            "category": "account_management"
        },
        {
            "query": "VPN connection fails with authentication error",
            "response": "Please check your VPN credentials and ensure you're connected to the internet.",
            "category": "network"
        },
        {
            "query": "How do I reset my password?",
            "response": "You can reset your password through the self-service portal at password.company.com",
            "category": "account_management"
        }
    ]
    
    print("\n1. Storing responses in cache...")
    for q in queries:
        cache_id = cache.set(q['query'], q['response'], {'category': q['category']})
        print(f"  Stored: {q['query'][:50]}... -> {cache_id}")
    
    print(f"\n2. Cache stats after storing:")
    print(f"  {cache.get_stats()}")
    
    # Test cache hits with similar queries
    test_queries = [
        "My password isn't working, can't login",  # Similar to query 1
        "Password reset needed",  # Similar to query 3
        "Printer not working"  # No match expected
    ]
    
    print("\n3. Testing cache retrieval with similar queries...")
    for tq in test_queries:
        result = cache.get(tq)
        if result:
            print(f"\n  Query: '{tq}'")
            print(f"  CACHE HIT (similarity: {result['similarity']:.3f})")
            print(f"  Original: '{result['original_query'][:50]}...'")
            print(f"  Response: {result['response'][:80]}...")
        else:
            print(f"\n  Query: '{tq}'")
            print(f"  CACHE MISS - No similar query found above threshold")
    
    print(f"\n4. Final cache stats:")
    stats = cache.get_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")
    
    return cache


if __name__ == "__main__":
    demonstrate_cache()
