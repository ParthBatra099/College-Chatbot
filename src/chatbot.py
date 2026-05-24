"""
JIIT Chatbot - FINAL PRODUCTION V7.7
Features: Enhanced Short Query Matching | Category-Wise Scoring | Detailed Responses
"""

import os
import sys
import json
import math
import hashlib
import time
import uuid
import re
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple, Generator
from pathlib import Path
from collections import OrderedDict
import threading

# ============================================
# OPTIONAL DEPENDENCIES WITH FALLBACK
# ============================================

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.intent_detector import IntentDetector
from src.retriever import DocumentRetriever
from src.llm_handler import OllamaHandler
from src.data_loader import DataLoader


# ============================================
# RATE LIMITER (TOKEN BUCKET)
# ============================================

class TokenBucket:
    def __init__(self, capacity: int = 20, refill_rate: float = 2.0):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill = time.time()
        self._lock = threading.Lock()
    
    def _refill(self):
        now = time.time()
        elapsed = now - self.last_refill
        new_tokens = elapsed * self.refill_rate
        self.tokens = min(self.capacity, self.tokens + new_tokens)
        self.last_refill = now
    
    def consume(self, tokens: int = 1) -> bool:
        with self._lock:
            self._refill()
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False
    
    def get_remaining(self) -> float:
        with self._lock:
            self._refill()
            return self.tokens


class RateLimiter:
    def __init__(self, default_capacity: int = 20, default_refill: float = 2.0):
        self.default_capacity = default_capacity
        self.default_refill = default_refill
        self.limiters: Dict[str, TokenBucket] = {}
        self._lock = threading.Lock()
    
    def get_limiter(self, user_id: str) -> TokenBucket:
        with self._lock:
            if user_id not in self.limiters:
                self.limiters[user_id] = TokenBucket(
                    capacity=self.default_capacity,
                    refill_rate=self.default_refill
                )
            return self.limiters[user_id]
    
    def consume(self, user_id: str, tokens: int = 1) -> Tuple[bool, float]:
        limiter = self.get_limiter(user_id)
        allowed = limiter.consume(tokens)
        remaining = limiter.get_remaining()
        return allowed, remaining


# ============================================
# NAMESPACED CACHE (REDIS + MEMORY FALLBACK)
# ============================================

class NamespacedCache:
    CACHE_NAMESPACE = "jiit_bot"
    
    def __init__(self, ttl: int = 3600, max_size: int = 100):
        self.ttl = ttl
        self.max_size = max_size
        self._local_cache = OrderedDict()
        self._timestamps = {}
        self._lock = threading.RLock()
        self._redis_client = None
        
        if REDIS_AVAILABLE:
            try:
                self._redis_client = redis.Redis(
                    host=os.getenv("REDIS_HOST", "localhost"),
                    port=int(os.getenv("REDIS_PORT", 6379)),
                    decode_responses=True
                )
                self._redis_client.ping()
                print(f"✅ Redis cache connected")
            except:
                self._redis_client = None
                print("⚠️ Redis connection failed. Using in-memory cache.")
    
    def _get_namespaced_key(self, key: str) -> str:
        return f"{self.CACHE_NAMESPACE}:{key}"
    
    def get(self, key: str) -> Optional[str]:
        namespaced_key = self._get_namespaced_key(key)
        
        with self._lock:
            if self._redis_client:
                value = self._redis_client.get(namespaced_key)
                if value:
                    return value
            
            if key in self._local_cache:
                value, timestamp = self._local_cache[key]
                if time.time() - timestamp < self.ttl:
                    self._local_cache.move_to_end(key)
                    return value
                else:
                    del self._local_cache[key]
                    del self._timestamps[key]
            return None
    
    def set(self, key: str, value: str):
        namespaced_key = self._get_namespaced_key(key)
        
        with self._lock:
            if self._redis_client:
                self._redis_client.setex(namespaced_key, self.ttl, value)
            
            self._local_cache[key] = (value, time.time())
            self._timestamps[key] = time.time()
            self._local_cache.move_to_end(key)
            
            if len(self._local_cache) > self.max_size:
                oldest = next(iter(self._local_cache))
                del self._local_cache[oldest]
                del self._timestamps[oldest]
    
    def clear(self):
        with self._lock:
            if self._redis_client:
                pattern = f"{self.CACHE_NAMESPACE}:*"
                for key in self._redis_client.scan_iter(match=pattern):
                    self._redis_client.delete(key)
            self._local_cache.clear()
            self._timestamps.clear()
    
    def size(self) -> int:
        with self._lock:
            return len(self._local_cache)


# ============================================
# CROSS-ENCODER RERANKER
# ============================================

class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = None
        self.available = False
        
        if CROSS_ENCODER_AVAILABLE:
            try:
                print(f"🔄 Loading cross-encoder model...")
                self.model = CrossEncoder(model_name)
                self.available = True
                print("✅ Cross-encoder reranker loaded")
            except Exception as e:
                print(f"⚠️ Failed to load cross-encoder: {e}")
    
    def rerank(self, query: str, documents: List[Dict], top_k: int = 3) -> List[Dict]:
        if not self.available or not documents:
            return documents[:top_k]
        
        try:
            pairs = [(query, doc.get('question', '') + " " + doc.get('answer', '')) 
                     for doc in documents]
            scores = self.model.predict(pairs)
            scored_docs = list(zip(documents, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            return [doc for doc, _ in scored_docs[:top_k]]
        except Exception as e:
            print(f"⚠️ Reranking failed: {e}")
            return documents[:top_k]


# ============================================
# HYBRID RETRIEVER (FAISS + BM25)
# ============================================

class HybridRetriever:
    def __init__(self, retriever, qa_pairs: List[Dict]):
        self.retriever = retriever
        self.qa_pairs = qa_pairs
        self.bm25 = None
        self.bm25_available = BM25_AVAILABLE
        self.reranker = Reranker()
        
        if self.bm25_available and qa_pairs:
            self.tokenized_docs = [
                self._tokenize(qa['question'] + " " + qa['answer'])
                for qa in qa_pairs
            ]
            self.bm25 = BM25Okapi(self.tokenized_docs)
            print("✅ BM25 index initialized")
    
    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()
    
    def _normalize_bm25_scores(self, scores: List[float]) -> List[float]:
        if not scores:
            return []
        min_score = min(scores)
        max_score = max(scores)
        if max_score == min_score:
            return [0.5] * len(scores)
        return [(s - min_score) / (max_score - min_score) for s in scores]
    
    def hybrid_search(self, query: str, top_k: int = 10, alpha: float = 0.5) -> List[Tuple[Dict, float]]:
        faiss_results = self.retriever.retrieve_with_distances(query, top_k=top_k * 2)
        faiss_scores = {}
        for qa, distance in faiss_results:
            similarity = math.exp(-distance)
            faiss_scores[qa.get('question', '')] = similarity
        
        bm25_scores = {}
        if self.bm25:
            tokenized_query = self._tokenize(query)
            raw_bm25_scores = self.bm25.get_scores(tokenized_query)
            normalized_bm25 = self._normalize_bm25_scores(raw_bm25_scores)
            for i, qa in enumerate(self.qa_pairs):
                bm25_scores[qa.get('question', '')] = normalized_bm25[i]
        
        all_results = []
        all_questions = set(faiss_scores.keys()) | set(bm25_scores.keys())
        
        for question in all_questions:
            faiss_score = faiss_scores.get(question, 0)
            bm25_score = bm25_scores.get(question, 0)
            combined = (alpha * faiss_score) + ((1 - alpha) * bm25_score)
            
            for qa in self.qa_pairs:
                if qa.get('question', '') == question:
                    all_results.append((qa, combined))
                    break
        
        all_results.sort(key=lambda x: x[1], reverse=True)
        
        if self.reranker.available and all_results:
            reranked = self.reranker.rerank(query, [r[0] for r in all_results], top_k=top_k)
            reranked_results = []
            for doc in reranked:
                for original, score in all_results:
                    if original.get('question') == doc.get('question'):
                        reranked_results.append((original, score))
                        break
            return reranked_results[:top_k]
        
        return all_results[:top_k]


# ============================================
# STRUCTURED LOGGER
# ============================================

class StructuredLogger:
    def __init__(self, log_dir: str = "logs"):
        Path(log_dir).mkdir(exist_ok=True)
        self.log_file = os.path.join(log_dir, f"chatbot_{datetime.now().strftime('%Y%m%d')}.log")
        self.current_request_id = None
    
    def set_request_id(self, request_id: str):
        self.current_request_id = request_id
    
    def log(self, level: str, message: str, **kwargs):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] [{level}] [{self.current_request_id}] {message}"
        if kwargs:
            log_entry += f" | {kwargs}"
        
        with open(self.log_file, "a", encoding='utf-8') as f:
            f.write(log_entry + "\n")
        
        if level == "ERROR":
            print(f"❌ {message}")
        elif level == "WARNING":
            print(f"⚠️ {message}")
        else:
            print(f"📌 {message}")
    
    def info(self, message: str, **kwargs):
        self.log("INFO", message, **kwargs)
    
    def error(self, message: str, **kwargs):
        self.log("ERROR", message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        self.log("WARNING", message, **kwargs)


# ============================================
# MAIN CHATBOT CLASS
# ============================================

class JIITChatbot:
    
    VERSION = "7.7.0"
    
    # Set this to False to disable cache for debugging
    USE_CACHE = False  # CHANGE TO True to re-enable cache
    
    def __init__(self, max_history: int = 20):
        print("\n" + "="*60)
        print("🏫 JIIT REGISTRY CHATBOT - FINAL V7.7")
        print("Features: Enhanced Short Query Matching | Category Scoring")
        print(f"Cache Enabled: {self.USE_CACHE}")
        print("="*60)
        
        self.max_history = max_history
        self.data_version = self._get_data_version()
        
        self.data_loader = DataLoader()
        self.intent_detector = IntentDetector()
        self.retriever = DocumentRetriever()
        self.llm = OllamaHandler()
        
        self.semantic_threshold = 0.25
        
        self.cache = NamespacedCache(ttl=3600, max_size=100)
        self.rate_limiter = RateLimiter(default_capacity=20, default_refill=2.0)
        self.enable_rate_limit = False
        self.hybrid_retriever = None
        
        # Initialize quick answer mapping for common queries
        self._init_quick_answer_map()
        
        self.metrics = {
            'total_queries': 0,
            'exact_matches': 0,
            'intent_matches': 0,
            'keyword_matches': 0,
            'semantic_matches': 0,
            'compulsory_matches': 0,
            'quick_answers': 0,
            'fallbacks': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'rate_limited': 0,
            'avg_response_time': 0,
            'response_times': []
        }
        
        self.structured_logger = StructuredLogger()
        
        print("\n📚 Loading database...")
        self.qa_pairs = self.data_loader.load_qa_pairs()
        self.quick_answers = self.data_loader.load_quick_answers()
        
        self.question_index = self._build_question_index()
        self.keyword_index = self._build_keyword_index()
        self.category_index = self._build_category_index()
        
        if self.qa_pairs:
            self.retriever.qa_pairs = self.qa_pairs
            self.retriever.initialize(self.qa_pairs)
            self.hybrid_retriever = HybridRetriever(self.retriever, self.qa_pairs)
        
        print(f"\n✅ Chatbot initialized")
        print(f"✅ Database: {len(self.qa_pairs)} Q&A pairs")
        print(f"✅ Semantic Threshold: {self.semantic_threshold}")
        print(f"✅ Quick Answer Map: {len(self.quick_answer_map)} patterns")
        
        # Run debug check on startup
        self._debug_compulsory_check()
        
        print("="*60)
    
    def _init_quick_answer_map(self):
        """Initialize mapping from query patterns to quick answer keys"""
        self.quick_answer_map = {
            # Address/Location queries
            'address': ['address', 'location', 'where is jiit', 'jiit address', 'campus address', 'college address', 'jiit located'],
            # Fee queries
            'fee_cse': ['btech fee', 'cse fee', 'btech cse fee', 'fee for cse', 'cse fees', 'computer science fee'],
            'fee': ['fee structure', 'tuition fee', 'course fee', 'fees', 'cost of btech', 'total fee'],
            # Hostel queries
            'hostel_compulsory': ['hostel compulsory', 'compulsory hostel', 'is hostel compulsory', 'hostel mandatory', 'must stay in hostel'],
            'hostel': ['hostel fee', 'hostel details', 'accommodation', 'hostel facilities', 'room rent', 'mess fee'],
            # Cutoff queries
            'cutoff_cse': ['cutoff cse', 'jee cutoff cse', 'cse cutoff', 'cutoff for cse', 'cse closing rank'],
            'cutoff': ['cutoff', 'jee cutoff', 'closing rank', 'selection rank', 'rank required'],
            # Eligibility queries
            'eligibility_btech': ['eligibility btech', 'btech eligibility', 'eligible for btech', 'btech criteria', 'btech requirements'],
            'eligibility': ['eligibility', 'eligible', 'qualification', 'criteria', 'minimum marks required'],
            # Placement queries
            'placement_avg': ['average package', 'placement package', 'average placement', 'placement average', 'avg salary'],
            'placement': ['placement record', 'placement statistics', 'companies visiting', 'recruiters', 'job offers'],
            # Courses queries
            'courses': ['courses available', 'what courses', 'courses offered', 'branches available', 'programs offered', 'btech branches'],
            # Security queries
            'security': ['security', 'safe', 'cctv', 'campus security', 'girl safety', 'safe for girls', 'ragging', 'women safety'],
            # Attendance queries
            'attendance': ['attendance policy', 'attendance rule', 'attendance percentage', '75% attendance', 'attendance requirement'],
            # Contact queries
            'contact': ['contact number', 'phone number', 'helpline', 'email id', 'contact info', 'college phone', 'jiit contact']
        }
    
    def _get_data_version(self) -> str:
        try:
            with open("data/jiit_database.json", "rb") as f:
                return hashlib.md5(f.read()).hexdigest()[:8]
        except:
            return "unknown"
    
    def _build_question_index(self) -> Dict[str, Dict]:
        index = {}
        for qa in self.qa_pairs:
            question = qa.get('question', '').lower().strip()
            index[question] = qa
        return index
    
    def _build_keyword_index(self) -> Dict[str, List[Dict]]:
        stopwords = {'what', 'is', 'are', 'the', 'of', 'to', 'and', 'for', 'in', 'on', 'at', 'by', 'with', 'from', 'how', 'can', 'does', 'do', 'i', 'you', 'we', 'they', 'he', 'she', 'it', 'a', 'an', 'be', 'have', 'this', 'that', 'these', 'those', 'about', 'tell', 'me', 'jiit', 'please'}
        
        index = {}
        for qa in self.qa_pairs:
            question = qa.get('question', '').lower()
            answer = qa.get('answer', '').lower()
            combined = question + " " + answer
            
            words = set(combined.split())
            for word in words:
                if word not in stopwords and len(word) > 2:
                    if word not in index:
                        index[word] = []
                    if qa not in index[word]:
                        index[word].append(qa)
        return index
    
    def _build_category_index(self) -> Dict[str, List[Dict]]:
        index = {}
        for qa in self.qa_pairs:
            category = qa.get('category', 'general')
            if category not in index:
                index[category] = []
            index[category].append(qa)
        return index
    
    def _debug_compulsory_check(self):
        """Debug function to check if compulsory data exists in database"""
        print("\n" + "="*60)
        print("🔍 DEBUG: Checking for 'compulsory' in database")
        print("="*60)
        
        found = []
        for qa in self.qa_pairs:
            q = qa.get('question', '').lower()
            a = qa.get('answer', '').lower()
            
            if 'compulsory' in q or 'mandatory' in q or 'compulsory' in a:
                found.append({
                    'question': qa.get('question', ''),
                    'answer_preview': a[:100] + "..." if len(a) > 100 else a
                })
        
        if found:
            print(f"✅ Found {len(found)} Q&A pair(s) with 'compulsory':")
            for i, item in enumerate(found[:3]):
                print(f"\n   {i+1}. Q: {item['question']}")
                print(f"      A: {item['answer_preview']}")
        else:
            print("❌ NO 'compulsory' found in database!")
            print("\n   You need to add this Q&A pair to your database:")
            print("""
   {
       "question": "Is hostel compulsory at JIIT?",
       "answer": "Yes, hostel is compulsory for all first-year BTech students at JIIT Noida. From second year onwards, students can become day scholars with parent permission and local address proof.",
       "category": "jiit_hostel"
   }
            """)
        
        print("="*60)
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract meaningful keywords from query - ENHANCED for better matching"""
        stopwords = {
            'what', 'is', 'are', 'the', 'of', 'to', 'and', 'for', 'in', 'on', 'at', 'by', 'with', 
            'from', 'how', 'can', 'does', 'do', 'i', 'you', 'we', 'they', 'he', 'she', 'it', 
            'a', 'an', 'be', 'have', 'this', 'that', 'these', 'those', 'about', 'tell', 'me', 
            'jiit', 'please', 'could', 'would', 'should', 'may', 'might', 'must', 'has', 'had', 
            'was', 'were', 'been', 'being', 'am', 'are', 'is', 'was', 'were', 'my', 'your', 'his', 
            'her', 'its', 'our', 'their', 'then', 'than', 'so', 'too', 'very', 'just', 'but', 
            'not', 'now', 'then', 'only', 'more', 'most', 'such', 'each', 'every', 'both', 'all', 
            'some', 'any', 'no', 'other', 'over', 'under', 'between', 'through', 'during', 
            'without', 'against', 'among', 'throughout', 'before', 'after', 'above', 'below', 
            'between', 'behind', 'below', 'beneath', 'beside', 'beyond', 'circa', 'except'
        }
        words = query.lower().split()
        keywords = []
        
        for word in words:
            clean_word = re.sub(r'[^\w]', '', word)
            if len(clean_word) > 2 and clean_word not in stopwords:
                keywords.append(clean_word)
        
        return keywords
    
    def _extract_intent_from_query(self, query: str) -> str:
        query_lower = query.lower()
        
        intent_keywords = {
            'hostel': ['hostel', 'room', 'accommodation', 'mess', 'stay'],
            'admission': ['admission', 'apply', 'jee', 'cutoff', 'eligibility', 'rank'],
            'fee': ['fee', 'cost', 'tuition', 'fees', 'payment'],
            'placement': ['placement', 'package', 'salary', 'company', 'job'],
            'courses': ['course', 'branch', 'cse', 'it', 'ece', 'btech', 'mtech'],
            'campus': ['campus', 'address', 'location', 'metro', 'sector'],
            'attendance': ['attendance', 'percentage', '75%', 'biometric'],
            'security': ['security', 'safety', 'cctv', 'ragging'],
            'exam': ['exam', 'semester', 'backlog', 'grade', 'cgpa'],
            'internship': ['internship', 'intern', 'stipend', 'ppo'],
            'scholarship': ['scholarship', 'financial aid', 'merit'],
            'erp': ['erp', 'portal', 'login'],
            'contact': ['contact', 'phone', 'email', 'helpline']
        }
        
        for intent, keywords in intent_keywords.items():
            for keyword in keywords:
                if keyword in query_lower:
                    return intent
        return 'general'
    
    def _check_quick_answer(self, query: str) -> Optional[Dict[str, Any]]:
        """Check if query matches any quick answer pattern"""
        query_lower = query.lower().strip()
        
        for answer_key, patterns in self.quick_answer_map.items():
            for pattern in patterns:
                if pattern in query_lower or query_lower in pattern:
                    if answer_key in self.quick_answers:
                        return self.quick_answers[answer_key]
        
        for key, value in self.quick_answers.items():
            if key in query_lower:
                return value
        
        return None
    
    def _calculate_keyword_match_score(self, qa: Dict, query_keywords: List[str]) -> int:
        question = qa.get('question', '').lower()
        answer = qa.get('answer', '').lower()
        
        score = 0
        for keyword in query_keywords:
            if keyword in question:
                score += 10
            if keyword in answer:
                score += 3
        return score
    
    def _get_cache_key(self, query: str, user_id: str, history_hash: str) -> str:
        combined = f"v7|{user_id}|{query}|{history_hash}|{self.data_version}"
        return hashlib.md5(combined.encode()).hexdigest()
    
    def normalize_query(self, query: str) -> str:
        normalized = query.lower().strip()
        normalized = re.sub(r'[^\w\s]', '', normalized)
        normalized = re.sub(r'\s+', ' ', normalized)
        return normalized
    
    def _add_emoji(self, answer: str, query: str) -> str:
        query_lower = query.lower()
        
        emoji_map = [
            ('address', '📍'), ('location', '📍'),
            ('fee', '💰'), ('cost', '💰'), ('tuition', '💰'),
            ('hostel', '🏠'), ('room', '🏠'), ('accommodation', '🏠'),
            ('placement', '💼'), ('package', '💼'), ('salary', '💼'),
            ('security', '🔒'), ('safe', '🔒'),
            ('admission', '📋'), ('cutoff', '📋'), ('eligibility', '📋'),
            ('course', '📚'), ('branch', '📚'), ('cse', '💻'), ('it', '💻'),
            ('attendance', '📊'), ('exam', '📝'),
            ('contact', '📞'), ('phone', '📞'), ('email', '📞'),
            ('internship', '💼'), ('scholarship', '🎓')
        ]
        
        for keyword, emoji in emoji_map:
            if keyword in query_lower:
                if not answer.startswith(emoji):
                    return f"{emoji} {answer}"
                return answer
        
        return answer
    
    def get_answer(self, query: str, chat_history: List[Dict] = None, user_id: str = "default") -> Dict[str, Any]:
        start_time = time.time()
        self.metrics['total_queries'] += 1
        self.structured_logger.set_request_id(str(uuid.uuid4())[:8])
        
        # Rate limiting
        # Rate limiting
        if self.enable_rate_limit:
            allowed, remaining = self.rate_limiter.consume(user_id)

            if not allowed:
                self.metrics['rate_limited'] += 1
                return {
                    'answer': "⚠️ Rate limit exceeded. Please wait.",
                    'confidence': 0,
                    'source': 'rate_limited',
                    'response_time': 0
        }
        
        if not query or not query.strip():
            return {
                'answer': "Please ask a question. I'm here to help!",
                'confidence': 0,
                'source': 'error'
            }
        
        query_lower = query.lower().strip()
        normalized_query = self.normalize_query(query_lower)
        keywords = self._extract_keywords(normalized_query)
        
        print(f"\n🔍 Q: {query_lower[:80]}...")
        print(f"   Keywords: {keywords[:5]}")
        
        if 'compulsory' in normalized_query:
            print(f"   🔴 CRITICAL QUERY: 'compulsory' detected - using strict matching")
        
        self.structured_logger.info(f"Processing query", query=query_lower[:50])
        
        # ============================================
        # CACHE CHECK
        # ============================================
        if self.USE_CACHE:
            history_hash = hashlib.md5(str(chat_history[-5:] if chat_history else "").encode()).hexdigest()
            cache_key = self._get_cache_key(normalized_query, user_id, history_hash)
            
            cached_response = self.cache.get(cache_key)
            if cached_response:
                self.metrics['cache_hits'] += 1
                print(f"⚡ Cache hit!")
                return {
                    'answer': cached_response,
                    'confidence': 0.9,
                    'source': 'cache',
                    'response_time': 0.01
                }
            else:
                self.metrics['cache_misses'] += 1
        else:
            print("   🔄 Cache disabled (USE_CACHE=False)")
        
        # ============================================
        # STAGE 0: QUICK ANSWERS
        # ============================================
        quick_answer = self._check_quick_answer(query_lower)
        if quick_answer:
            self.metrics['quick_answers'] += 1
            if isinstance(quick_answer, dict):
                answer = quick_answer.get('answer', '')
            else:
                answer = str(quick_answer)
            print(f"⚡ Quick answer found!")
            
            final_answer = self._add_emoji(answer, query_lower)
            
            if self.USE_CACHE:
                self.cache.set(cache_key, final_answer)
            
            response_time = time.time() - start_time
            self.metrics['response_times'].append(response_time)
            self.metrics['avg_response_time'] = sum(self.metrics['response_times'][-100:]) / min(len(self.metrics['response_times']), 100)
            
            return {
                'answer': final_answer,
                'confidence': 0.95,
                'source': 'quick_answer',
                'response_time': round(response_time, 3)
            }
        
        # ============================================
        # STAGE 1: EXACT MATCH
        # ============================================
        if normalized_query in self.question_index:
            self.metrics['exact_matches'] += 1
            qa = self.question_index[normalized_query]
            answer = qa.get('answer', '')
            print(f"✅ Exact match found!")
            
            final_answer = self._add_emoji(answer, query_lower)
            
            if self.USE_CACHE:
                self.cache.set(cache_key, final_answer)
            
            response_time = time.time() - start_time
            self.metrics['response_times'].append(response_time)
            self.metrics['avg_response_time'] = sum(self.metrics['response_times'][-100:]) / min(len(self.metrics['response_times']), 100)
            
            return {
                'answer': final_answer,
                'confidence': 0.95,
                'source': 'exact_match',
                'response_time': round(response_time, 3)
            }
        
        # ============================================
        # STAGE 2: INTENT MATCH - ENHANCED FOR SHORT QUERIES
        # ============================================
        intent = self._extract_intent_from_query(normalized_query)
        
        # Special handling for compulsory questions
        if 'compulsory' in normalized_query:
            intent = 'hostel'
            print(f"   🎯 Forced intent: {intent} (due to 'compulsory')")
            
            if intent in self.category_index:
                candidates = self.category_index[intent]
                compulsory_matches = []
                
                print(f"   🔍 Checking {len(candidates)} {intent} questions for 'compulsory'...")
                
                for qa in candidates:
                    q_text = qa.get('question', '').lower()
                    a_text = qa.get('answer', '').lower()
                    
                    if 'compulsory' in q_text or 'mandatory' in q_text or 'compulsory' in a_text:
                        compulsory_matches.append(qa)
                        print(f"   ✅ Found: {q_text[:60]}...")
                
                print(f"   📊 Compulsory matches found: {len(compulsory_matches)}")
                
                if compulsory_matches:
                    best_match = compulsory_matches[0]
                    answer = best_match.get('answer', '')
                    self.metrics['compulsory_matches'] += 1
                    print(f"✅ Forced compulsory match found!")
                    
                    final_answer = self._add_emoji(answer, query_lower)
                    
                    if self.USE_CACHE:
                        self.cache.set(cache_key, final_answer)
                    
                    response_time = time.time() - start_time
                    self.metrics['response_times'].append(response_time)
                    self.metrics['avg_response_time'] = sum(self.metrics['response_times'][-100:]) / min(len(self.metrics['response_times']), 100)
                    
                    return {
                        'answer': final_answer,
                        'confidence': 0.95,
                        'source': 'compulsory_match',
                        'intent': intent,
                        'response_time': round(response_time, 3)
                    }
        
        # ============================================
        # ENHANCED: SCORE ALL QUESTIONS IN THE CATEGORY
        # ============================================
        if intent != 'general' and intent in self.category_index:
            candidates = self.category_index[intent]
            print(f"   🔍 Found {len(candidates)} questions in category '{intent}'")
            
            scored_candidates = []
            for qa in candidates:
                question = qa.get('question', '').lower()
                answer = qa.get('answer', '').lower()
                score = 0
                
                # 1. Exact word match in question (highest priority)
                if query_lower in question:
                    score += 100
                
                # 2. Question starts with the query words
                if question.startswith(query_lower):
                    score += 80
                
                # 3. Keyword matching
                for kw in keywords:
                    if kw in question:
                        score += 20
                    if kw in answer:
                        score += 5
                
                # 4. Specific query type scoring
                if 'girl' in query_lower or 'women' in query_lower or 'female' in query_lower:
                    if 'girl' in question or 'women' in question or 'female' in question:
                        score += 50
                
                if 'security' in query_lower or 'safe' in query_lower or 'safety' in query_lower:
                    if 'security' in question or 'safe' in question or 'safe' in answer:
                        score += 40
                
                if 'hostel' in query_lower:
                    if 'hostel' in question:
                        score += 30
                    if 'compulsory' not in query_lower and 'compulsory' in question:
                        score -= 20
                
                if 'placement' in query_lower:
                    if 'placement' in question or 'package' in question or 'salary' in question:
                        score += 40
                
                if 'fee' in query_lower or 'cost' in query_lower:
                    if 'fee' in question or 'tuition' in question:
                        score += 40
                
                if 'cutoff' in query_lower or 'rank' in query_lower:
                    if 'cutoff' in question or 'rank' in question:
                        score += 40
                
                if 'eligibility' in query_lower or 'eligible' in query_lower:
                    if 'eligibility' in question or 'eligible' in question:
                        score += 50
                
                if 'course' in query_lower or 'branch' in query_lower:
                    if 'course' in question or 'branch' in question:
                        score += 40
                
                if 'attendance' in query_lower:
                    if 'attendance' in question or '75%' in question:
                        score += 40
                
                scored_candidates.append((qa, score, question[:60]))
            
            scored_candidates.sort(key=lambda x: x[1], reverse=True)
            
            print(f"   📊 Top matches in {intent}:")
            for i, (qa, score, q_preview) in enumerate(scored_candidates[:5]):
                print(f"      {i+1}. [{score}] {q_preview}...")
            
            if scored_candidates:
                best_match, best_score, _ = scored_candidates[0]
                
                # Lower threshold for short queries (1-2 words)
                threshold = 25 if len(query_lower.split()) <= 2 else 35
                
                if best_match and best_score >= threshold:
                    self.metrics['intent_matches'] += 1
                    answer = best_match.get('answer', '')
                    print(f"✅ Intent match found: {intent} (score: {best_score})")
                    
                    final_answer = self._add_emoji(answer, query_lower)
                    
                    if self.USE_CACHE:
                        self.cache.set(cache_key, final_answer)
                    
                    response_time = time.time() - start_time
                    self.metrics['response_times'].append(response_time)
                    self.metrics['avg_response_time'] = sum(self.metrics['response_times'][-100:]) / min(len(self.metrics['response_times']), 100)
                    
                    return {
                        'answer': final_answer,
                        'confidence': 0.85,
                        'source': 'intent_match',
                        'intent': intent,
                        'response_time': round(response_time, 3)
                    }
        
        # ============================================
        # STAGE 3: KEYWORD MATCH (ACROSS ALL QUESTIONS)
        # ============================================
        skip_keyword = 'compulsory' in normalized_query
        
        if not skip_keyword and keywords:
            keyword_scores = []
            for qa in self.qa_pairs:
                question = qa.get('question', '').lower()
                answer = qa.get('answer', '').lower()
                score = 0
                
                for keyword in keywords:
                    if keyword in question:
                        score += 15
                    if keyword in answer:
                        score += 5
                
                if score > 0:
                    keyword_scores.append((qa, score, question[:60]))
            
            keyword_scores.sort(key=lambda x: x[1], reverse=True)
            
            if keyword_scores:
                print(f"   📊 Keyword search results (top 5):")
                for i, (qa, score, q_preview) in enumerate(keyword_scores[:5]):
                    print(f"      {i+1}. [{score}] {q_preview}...")
            
            if keyword_scores and keyword_scores[0][1] >= 25:
                self.metrics['keyword_matches'] += 1
                best_match = keyword_scores[0][0]
                answer = best_match.get('answer', '')
                print(f"✅ Keyword match found (score: {keyword_scores[0][1]})")
                
                final_answer = self._add_emoji(answer, query_lower)
                
                if self.USE_CACHE:
                    self.cache.set(cache_key, final_answer)
                
                response_time = time.time() - start_time
                self.metrics['response_times'].append(response_time)
                self.metrics['avg_response_time'] = sum(self.metrics['response_times'][-100:]) / min(len(self.metrics['response_times']), 100)
                
                return {
                    'answer': final_answer,
                    'confidence': 0.75,
                    'source': 'keyword_match',
                    'response_time': round(response_time, 3)
                }
        
        # ============================================
        # STAGE 4: FAISS SEMANTIC SEARCH
        # ============================================
        if self.retriever.is_initialized:
            print("🔎 Trying FAISS semantic search...")
            try:
                faiss_results = self.retriever.retrieve_with_scores(normalized_query, top_k=3)
                if faiss_results and faiss_results[0][1] > self.semantic_threshold:
                    self.metrics['semantic_matches'] += 1
                    best_match = faiss_results[0][0]
                    answer = best_match.get('answer', '')
                    print(f"✅ FAISS match found (score: {faiss_results[0][1]:.2f})")
                    
                    final_answer = self._add_emoji(answer, query_lower)
                    
                    if self.USE_CACHE:
                        self.cache.set(cache_key, final_answer)
                    
                    response_time = time.time() - start_time
                    self.metrics['response_times'].append(response_time)
                    self.metrics['avg_response_time'] = sum(self.metrics['response_times'][-100:]) / min(len(self.metrics['response_times']), 100)
                    
                    return {
                        'answer': final_answer,
                        'confidence': 0.7,
                        'source': 'faiss',
                        'response_time': round(response_time, 3)
                    }
            except Exception as e:
                print(f"   FAISS error: {e}")
        
        # ============================================
        # STAGE 5: OLLAMA AI (LAST RESORT)
        # ============================================
        if self.llm.available:
            print("🤖 Using Ollama AI...")
            self.metrics['ollama_calls'] += 1
            
            try:
                prompt = f"""Answer this question about JIIT:

Question: {query}

Provide a helpful, concise answer. If unsure, suggest contacting JIIT at 0120-2400986.

Answer:"""
                response = self.llm.generate_with_custom_prompt(prompt)
                if response and response.get('answer'):
                    answer = response.get('answer', '')
                    final_answer = self._add_emoji(answer, query_lower)
                    
                    if self.USE_CACHE:
                        self.cache.set(cache_key, final_answer)
                    
                    response_time = time.time() - start_time
                    self.metrics['response_times'].append(response_time)
                    self.metrics['avg_response_time'] = sum(self.metrics['response_times'][-100:]) / min(len(self.metrics['response_times']), 100)
                    
                    return {
                        'answer': final_answer,
                        'confidence': 0.5,
                        'source': 'ollama',
                        'response_time': round(response_time, 3)
                    }
            except Exception as e:
                print(f"   Ollama error: {e}")
        
        # FINAL FALLBACK
        self.metrics['fallbacks'] += 1
        response_time = time.time() - start_time
        fallback_answer = "I couldn't find specific information about that. Please contact JIIT registry at 0120-2400986 or visit www.jiit.ac.in"
        
        return {
            'answer': fallback_answer,
            'confidence': 0.2,
            'source': 'fallback',
            'response_time': round(response_time, 3)
        }
    
    def get_answer_stream(self, query: str, chat_history: List[Dict] = None, user_id: str = "default") -> Generator[str, None, None]:
        result = self.get_answer(query, chat_history, user_id)
        answer = result.get('answer', '')
        
        chunk_size = 20
        for i in range(0, len(answer), chunk_size):
            yield answer[i:i+chunk_size]
    
    def clear_cache(self):
        self.cache.clear()
        self.structured_logger.info("Cache cleared")
        print("🧹 Cache cleared")
    
    def get_metrics(self) -> Dict[str, Any]:
        cache_hit_rate = 0
        if self.metrics['total_queries'] > 0:
            cache_hit_rate = (self.metrics['cache_hits'] / self.metrics['total_queries']) * 100
        
        return {
            'total_queries': self.metrics['total_queries'],
            'exact_matches': self.metrics['exact_matches'],
            'intent_matches': self.metrics['intent_matches'],
            'keyword_matches': self.metrics['keyword_matches'],
            'semantic_matches': self.metrics['semantic_matches'],
            'compulsory_matches': self.metrics['compulsory_matches'],
            'quick_answers': self.metrics['quick_answers'],
            'fallbacks': self.metrics['fallbacks'],
            'cache_hits': self.metrics['cache_hits'],
            'cache_hit_rate': round(cache_hit_rate, 2),
            'avg_response_time': round(self.metrics['avg_response_time'], 3),
            'version': self.VERSION
        }
    
    def chat(self):
        print("\n💬 JIIT Assistant is ready! (Type 'exit' to quit)")
        print("-" * 50)
        print("Commands: 'stats', 'clear'")
        if not self.USE_CACHE:
            print("⚠️ Cache is DISABLED (USE_CACHE=False)")
        print("-" * 50)
        
        conversation_history = []
        
        while True:
            try:
                user_input = input("\n🎓 You: ").strip()
                
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print("\n👋 Goodbye!")
                    break
                
                if user_input.lower() == 'stats':
                    stats = self.get_metrics()
                    print(f"\n📊 Metrics:")
                    for k, v in stats.items():
                        print(f"   {k}: {v}")
                    continue
                
                if user_input.lower() == 'clear':
                    self.clear_cache()
                    continue
                
                if not user_input:
                    continue
                
                print("🤖 Assistant: ", end="", flush=True)
                for chunk in self.get_answer_stream(user_input, conversation_history):
                    print(chunk, end="", flush=True)
                print("\n")
                
                result = self.get_answer(user_input, conversation_history)
                conversation_history.append({"role": "user", "content": user_input})
                conversation_history.append({"role": "assistant", "content": result.get('answer', '')})
                
                if len(conversation_history) > self.max_history * 2:
                    conversation_history = conversation_history[-self.max_history * 2:]
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                continue


def main():
    chatbot = JIITChatbot()
    chatbot.chat()


if __name__ == "__main__":
    main()