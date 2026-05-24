"""
Comprehensive Evaluation Framework for JIIT Chatbot
Fixed version with correct dataclass attributes
"""

import time
import json
import sys
import os
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chatbot import JIITChatbot


@dataclass
class EvalResult:
    """Evaluation result for a single query"""
    query: str
    expected_keywords: List[str]
    expected_source: List[str]
    actual_answer: str
    confidence: float
    response_time: float
    source: str
    passed: bool
    score: float
    errors: List[str] = field(default_factory=list)


class ChatbotEvaluator:
    def __init__(self, chatbot):
        self.chatbot = chatbot
        self.results = []
        
        # Define test queries with expected keywords
        self.test_suite = {
            # Category 1: Basic Information
            'basic_info': [
                {
                    'query': "What is JIIT?",
                    'keywords': ['private', 'deemed', 'university', 'engineering'],
                    'expected_source': ['database', 'quick_answer', 'faiss']
                },
                {
                    'query': "Where is JIIT located?",
                    'keywords': ['Noida', 'Sector-62', 'metro'],
                    'expected_source': ['database', 'quick_answer', 'faiss']
                },
                {
                    'query': "What is the address of JIIT?",
                    'keywords': ['A-10', 'Sector-62', 'Noida', '201309'],
                    'expected_source': ['database', 'quick_answer']
                }
            ],
            
            # Category 2: Fee Structure
            'fee': [
                {
                    'query': "What is the BTech fee for CSE?",
                    'keywords': ['2.5', 'lakh', 'year'],
                    'expected_source': ['database', 'quick_answer']
                },
                {
                    'query': "What is the hostel fee?",
                    'keywords': ['60,000', 'semester', 'mess'],
                    'expected_source': ['database', 'quick_answer']
                }
            ],
            
            # Category 3: Placements
            'placement': [
                {
                    'query': "What is the average placement package?",
                    'keywords': ['8.5', 'LPA', 'CSE'],
                    'expected_source': ['database', 'quick_answer']
                },
                {
                    'query': "Which companies visit JIIT?",
                    'keywords': ['Amazon', 'Microsoft', 'Google'],
                    'expected_source': ['database', 'quick_answer']
                }
            ],
            
            # Category 4: Hostel
            'hostel': [
                {
                    'query': "Is hostel compulsory at JIIT?",
                    'keywords': ['compulsory', 'first-year', 'second year'],
                    'expected_source': ['database', 'quick_answer', 'compulsory_match']
                },
                {
                    'query': "What are hostel timings?",
                    'keywords': ['7 PM', '9 PM', 'curfew'],
                    'expected_source': ['database', 'quick_answer']
                }
            ],
            
            # Category 5: Security
            'security': [
                {
                    'query': "security",
                    'keywords': ['security', 'CCTV', 'guards', 'women'],
                    'expected_source': ['quick_answer', 'intent_match', 'faiss']
                },
                {
                    'query': "Is JIIT safe for girls?",
                    'keywords': ['safe', 'girls', 'female guards', 'curfew'],
                    'expected_source': ['quick_answer', 'intent_match']
                }
            ],
            
            # Category 6: Cutoffs
            'cutoff': [
                {
                    'query': "What is the JEE cutoff for CSE?",
                    'keywords': ['15,000', '18,000', 'General'],
                    'expected_source': ['database', 'quick_answer']
                }
            ],
            
            # Category 7: Eligibility
            'eligibility': [
                {
                    'query': "What is the eligibility for BTech?",
                    'keywords': ['60%', 'PCM', 'JEE Main'],
                    'expected_source': ['database', 'quick_answer']
                }
            ],
            
            # Category 8: Edge Cases
            'edge_cases': [
                {
                    'query': "address of jiit",
                    'keywords': ['A-10', 'Sector-62', 'Noida'],
                    'expected_source': ['database', 'quick_answer', 'faiss']
                },
                {
                    'query': "whats the fee for cse",
                    'keywords': ['2.5', 'lakh', 'year'],
                    'expected_source': ['database', 'quick_answer', 'faiss']
                },
                {
                    'query': "is hostel compulsory",
                    'keywords': ['compulsory', 'first-year'],
                    'expected_source': ['database', 'quick_answer', 'compulsory_match']
                }
            ]
        }
    
    def _check_keywords(self, answer: str, keywords: List[str]) -> Tuple[bool, List[str]]:
        """Check if all keywords are present in answer"""
        if not answer:
            return False, keywords
        
        answer_lower = answer.lower()
        missing = []
        for kw in keywords:
            if kw.lower() not in answer_lower:
                missing.append(kw)
        return len(missing) == 0, missing
    
    def _calculate_score(self, result: EvalResult) -> float:
        """Calculate score for a single result"""
        score = 0.0
        
        # Keyword coverage (60% of score)
        keywords_present, missing = self._check_keywords(
            result.actual_answer, 
            result.expected_keywords
        )
        keyword_score = ((len(result.expected_keywords) - len(missing)) / len(result.expected_keywords)) * 60
        score += keyword_score
        
        # Confidence score (20% of score)
        score += result.confidence * 20
        
        # Response time score (10% of score)
        if result.response_time < 2:
            score += 10
        elif result.response_time < 5:
            score += 5
        else:
            score += 0
        
        # Source score (10% of score)
        if result.source in result.expected_source:
            score += 10
        
        return score
    
    def evaluate_single(self, test_case: Dict, category: str) -> EvalResult:
        """Evaluate a single test case"""
        start_time = time.time()
        
        # Get answer from chatbot
        try:
            result = self.chatbot.get_answer(test_case['query'])
            answer = result.get('answer', '')
            confidence = result.get('confidence', 0)
            source = result.get('source', 'unknown')
        except Exception as e:
            answer = f"Error: {str(e)}"
            confidence = 0
            source = 'error'
        
        response_time = time.time() - start_time
        
        # Calculate metrics
        keywords_present, missing_keywords = self._check_keywords(answer, test_case['keywords'])
        
        eval_result = EvalResult(
            query=test_case['query'],
            expected_keywords=test_case['keywords'],
            expected_source=test_case['expected_source'],
            actual_answer=answer[:200] + "..." if len(answer) > 200 else answer,
            confidence=confidence,
            response_time=response_time,
            source=source,
            passed=keywords_present,
            score=0,
            errors=missing_keywords
        )
        
        eval_result.score = self._calculate_score(eval_result)
        
        return eval_result
    
    def run_evaluation(self) -> Dict[str, Any]:
        """Run complete evaluation suite"""
        print("\n" + "="*60)
        print("📊 CHATBOT EVALUATION SUITE")
        print("="*60)
        
        category_results = {}
        all_results = []
        
        for category, test_cases in self.test_suite.items():
            print(f"\n📂 Testing Category: {category.upper()}")
            print("-" * 40)
            
            category_scores = []
            category_passed = 0
            
            for test_case in test_cases:
                print(f"\n🔍 Query: {test_case['query']}")
                print(f"   Expected keywords: {test_case['keywords']}")
                
                result = self.evaluate_single(test_case, category)
                all_results.append(result)
                category_scores.append(result.score)
                if result.passed:
                    category_passed += 1
                
                print(f"   Answer: {result.actual_answer[:150]}...")
                print(f"   Score: {result.score:.1f}/100")
                print(f"   Source: {result.source}")
                print(f"   Time: {result.response_time:.2f}s")
                if result.errors:
                    print(f"   ⚠️ Missing: {result.errors}")
                else:
                    print(f"   ✅ All keywords present")
            
            category_results[category] = {
                'avg_score': sum(category_scores) / len(category_scores) if category_scores else 0,
                'total_tests': len(test_cases),
                'passed_tests': category_passed,
                'scores': category_scores
            }
        
        # Calculate overall metrics
        overall_score = sum(r.score for r in all_results) / len(all_results) if all_results else 0
        overall_passed = sum(1 for r in all_results if r.passed)
        
        # Calculate average response time
        avg_response_time = sum(r.response_time for r in all_results) / len(all_results) if all_results else 0
        avg_confidence = sum(r.confidence for r in all_results) / len(all_results) if all_results else 0
        
        # Source distribution
        source_counts = defaultdict(int)
        for r in all_results:
            source_counts[r.source] += 1
        
        return {
            'overall_score': overall_score,
            'overall_passed': overall_passed,
            'total_tests': len(all_results),
            'average_response_time': avg_response_time,
            'average_confidence': avg_confidence,
            'category_results': category_results,
            'source_distribution': dict(source_counts),
            'detailed_results': all_results
        }
    
    def print_report(self, evaluation: Dict[str, Any]):
        """Print formatted evaluation report"""
        print("\n" + "="*60)
        print("📊 EVALUATION REPORT")
        print("="*60)
        
        print(f"\n📈 OVERALL METRICS:")
        print(f"   Overall Score: {evaluation['overall_score']:.1f}/100")
        print(f"   Pass Rate: {evaluation['overall_passed']}/{evaluation['total_tests']} ({evaluation['overall_passed']/evaluation['total_tests']*100:.1f}%)")
        print(f"   Average Response Time: {evaluation['average_response_time']:.2f}s")
        print(f"   Average Confidence: {evaluation['average_confidence']*100:.1f}%")
        
        print(f"\n📂 CATEGORY BREAKDOWN:")
        for category, results in evaluation['category_results'].items():
            print(f"   {category.upper()}: {results['avg_score']:.1f}/100 ({results['passed_tests']}/{results['total_tests']} passed)")
        
        print(f"\n🎯 SOURCE DISTRIBUTION:")
        for source, count in evaluation['source_distribution'].items():
            print(f"   {source}: {count} queries ({count/evaluation['total_tests']*100:.1f}%)")
        
        # Quality rating
        print(f"\n🏆 QUALITY RATING:")
        if evaluation['overall_score'] >= 90:
            print("   🌟 EXCELLENT - Production ready")
        elif evaluation['overall_score'] >= 75:
            print("   ✅ GOOD - Minor improvements needed")
        elif evaluation['overall_score'] >= 60:
            print("   ⚠️ ACCEPTABLE - Needs optimization")
        else:
            print("   ❌ POOR - Requires significant improvement")
        
        print("\n" + "="*60)


def run_evaluation():
    """Main evaluation function"""
    print("Initializing Chatbot for Evaluation...")
    chatbot = JIITChatbot()
    
    evaluator = ChatbotEvaluator(chatbot)
    results = evaluator.run_evaluation()
    evaluator.print_report(results)
    
    # Save detailed results to file
    with open('evaluation_results.json', 'w', encoding='utf-8') as f:
        # Convert EvalResult objects to dict
        serializable_results = []
        for r in results['detailed_results']:
            serializable_results.append({
                'query': r.query,
                'expected_keywords': r.expected_keywords,
                'actual_answer': r.actual_answer,
                'confidence': r.confidence,
                'response_time': r.response_time,
                'source': r.source,
                'passed': r.passed,
                'score': r.score,
                'errors': r.errors
            })
        
        results['detailed_results'] = serializable_results
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print("\n✅ Detailed results saved to evaluation_results.json")


if __name__ == "__main__":
    run_evaluation()