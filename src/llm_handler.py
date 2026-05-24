"""
LLM Handler for JIIT Chatbot
Integrates with Ollama for local LLM response generation
Provides fallback mechanisms when Ollama is not available
"""

import requests
import json
import os
from typing import Dict, Any, Optional, List
from datetime import datetime


class OllamaHandler:
    """
    Handler for Ollama LLM integration
    Generates natural language responses from retrieved context
    """
    
    def __init__(self, model: str = "llama3.2:3b", base_url: str = None):
        """
        Initialize the Ollama handler
        
        Args:
            model: Ollama model name (default: llama3.2:3b)
            base_url: Ollama API base URL (default: http://localhost:11434)
        """
        self.model = model
        self.base_url = base_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.api_url = f"{self.base_url}/api/generate"
        self.available = self._check_connection()
        
        # Response generation settings
        self.temperature = float(os.getenv("OLLAMA_TEMPERATURE", "0.3"))
        self.timeout = int(os.getenv("OLLAMA_TIMEOUT", "30"))
        
        # Track usage stats
        self.stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'last_response_time': None
        }
        
        if self.available:
            print(f"✅ Ollama connected: {self.base_url}")
            print(f"   Model: {self.model}")
            print(f"   Temperature: {self.temperature}")
        else:
            print(f"⚠️ Ollama not running at {self.base_url}")
            print("   Starting fallback mode (LLM responses disabled)")
    
    def _check_connection(self) -> bool:
        """
        Check if Ollama server is running and accessible
        
        Returns:
            True if Ollama is available, False otherwise
        """
        try:
            # Check if Ollama is running
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )
            if response.status_code == 200:
                # Check if model is available
                models = response.json().get('models', [])
                model_names = [m.get('name', '') for m in models]
                
                if self.model not in model_names:
                    print(f"⚠️ Model '{self.model}' not found. Available models: {model_names}")
                    print(f"   Run: ollama pull {self.model}")
                    return True  # Ollama is running, just model missing
                return True
            return False
        except requests.exceptions.ConnectionError:
            return False
        except Exception as e:
            print(f"⚠️ Ollama connection error: {e}")
            return False
    
    def generate(self, query: str, context: str) -> Dict[str, Any]:
        """
        Generate a response using Ollama LLM based on retrieved context
        
        Args:
            query: User's original question
            context: Retrieved context from FAISS
            
        Returns:
            Dictionary containing answer, source, confidence, and metadata
        """
        self.stats['total_requests'] += 1
        start_time = datetime.now()
        
        # If Ollama is not available, return fallback response
        if not self.available:
            self.stats['failed_requests'] += 1
            return self._fallback_response(query, context)
        
        # If no context, return limited response
        if not context or len(context.strip()) < 50:
            return self._no_context_response(query)
        
        # Create strict prompt to prevent hallucination
        prompt = self._create_prompt(query, context)
        
        try:
            response = requests.post(
                self.api_url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": self.temperature,
                        "top_p": 0.9,
                        "top_k": 40,
                        "num_predict": 500,
                        "repeat_penalty": 1.1
                    }
                },
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                self.stats['successful_requests'] += 1
                self.stats['last_response_time'] = (datetime.now() - start_time).total_seconds()
                
                result = response.json()
                answer = result.get('response', '').strip()
                
                # Clean up the answer
                answer = self._clean_answer(answer)
                
                return {
                    'answer': answer,
                    'source': 'ollama_llm',
                    'confidence': 0.85,
                    'model': self.model,
                    'response_time': self.stats['last_response_time'],
                    'context_length': len(context)
                }
            else:
                self.stats['failed_requests'] += 1
                return {
                    'answer': f"⚠️ Ollama returned error: {response.status_code}",
                    'source': 'error',
                    'confidence': 0.2
                }
                
        except requests.exceptions.Timeout:
            self.stats['failed_requests'] += 1
            return {
                'answer': "⚠️ Request timed out. Please try again or check if Ollama is responding properly.",
                'source': 'timeout',
                'confidence': 0.2
            }
        except requests.exceptions.ConnectionError:
            self.stats['failed_requests'] += 1
            self.available = False
            return {
                'answer': "⚠️ Cannot connect to Ollama. Please make sure Ollama is running.\n\nRun 'ollama serve' in a terminal to start it.",
                'source': 'connection_error',
                'confidence': 0.1
            }
        except Exception as e:
            self.stats['failed_requests'] += 1
            return {
                'answer': f"⚠️ Error generating response: {str(e)}",
                'source': 'error',
                'confidence': 0.1
            }
    
    def _create_prompt(self, query: str, context: str) -> str:
        """
        Create a strict prompt for the LLM to prevent hallucination
        
        Args:
            query: User's question
            context: Retrieved context
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""You are a helpful JIIT College Assistant for Jaypee Institute of Information Technology.

🔴 STRICT RULES (MUST FOLLOW):
1. Answer ONLY using the provided context below
2. Do NOT add ANY external information or guesses
3. Do NOT make up answers about things not in context
4. If the answer is NOT in the context, say EXACTLY:
   "I don't have that information. Please contact JIIT registry at 0120-2400986 or visit www.jiit.ac.in"
5. Keep answers concise, accurate, and helpful
6. Use bullet points for listing multiple items
7. Be professional but friendly

📚 CONTEXT (USE ONLY THIS):
{context}

❓ USER QUESTION:
{query}

✅ YOUR ANSWER (based ONLY on context above):"""
        
        return prompt
    
    def _clean_answer(self, answer: str) -> str:
        """
        Clean and format the LLM answer
        
        Args:
            answer: Raw LLM response
            
        Returns:
            Cleaned answer string
        """
        # Remove any "Answer:" prefixes
        answer = answer.replace("Answer:", "").replace("ANSWER:", "").strip()
        
        # Remove extra whitespace
        answer = ' '.join(answer.split())
        
        # Ensure proper formatting for bullet points
        lines = answer.split('\n')
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if line.startswith('*') or line.startswith('-'):
                if not line.startswith('•'):
                    line = '• ' + line.lstrip('*- ')
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _fallback_response(self, query: str, context: str) -> Dict[str, Any]:
        """
        Fallback response when Ollama is not available
        
        Args:
            query: User's question
            context: Retrieved context
            
        Returns:
            Fallback answer dictionary
        """
        # Try to extract best match from context
        if context:
            # Find first complete answer in context
            lines = context.split('\n')
            for line in lines:
                if 'Answer:' in line or 'answer:' in line.lower():
                    answer = line.replace('Answer:', '').replace('answer:', '').strip()
                    if len(answer) > 20:
                        return {
                            'answer': answer,
                            'source': 'context_extract',
                            'confidence': 0.6,
                            'note': "Ollama not available. Using fallback answer from database."
                        }
            
            # Return first non-empty line from context
            for line in lines:
                if len(line.strip()) > 30:
                    return {
                        'answer': line.strip(),
                        'source': 'context_extract',
                        'confidence': 0.5,
                        'note': "Ollama not available. Using fallback answer from database."
                    }
        
        return {
            'answer': """🔴 Ollama is not running or not installed.

To enable AI-powered responses:

1. Install Ollama from: https://ollama.com
2. Run: `ollama serve` in a terminal
3. Pull the model: `ollama pull llama3.2:3b`
4. Restart the chatbot

For now, please contact JIIT registry directly:
📍 A-10, Sector-62, Noida, UP - 201309
📞 Phone: 0120-2400986
📧 Email: info@jiit.ac.in
🌐 Website: www.jiit.ac.in""",
            'source': 'ollama_unavailable',
            'confidence': 0.1
        }
    
    def _no_context_response(self, query: str) -> Dict[str, Any]:
        """
        Response when no relevant context was retrieved
        
        Args:
            query: User's question
            
        Returns:
            Answer dictionary
        """
        return {
            'answer': """I couldn't find specific information about that in my database.

Please try rephrasing your question or contact JIIT registry directly:

📍 Address: A-10, Sector-62, Noida, UP - 201309
📞 Phone: 0120-2400986
📧 Email: info@jiit.ac.in
🌐 Website: www.jiit.ac.in

💡 Example questions you can ask:
• What is the fee for BTech CSE?
• What is the JEE cutoff for CSE?
• Is hostel compulsory?
• What is the average placement package?""",
            'source': 'no_context',
            'confidence': 0.2
        }
    
    def generate_batch(self, queries: List[str], contexts: List[str]) -> List[Dict[str, Any]]:
        """
        Generate responses for multiple queries (batch processing)
        
        Args:
            queries: List of user questions
            contexts: List of corresponding contexts
            
        Returns:
            List of answer dictionaries
        """
        responses = []
        for query, context in zip(queries, contexts):
            response = self.generate(query, context)
            responses.append(response)
        return responses
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get usage statistics
        
        Returns:
            Dictionary with statistics
        """
        success_rate = 0
        if self.stats['total_requests'] > 0:
            success_rate = (self.stats['successful_requests'] / self.stats['total_requests']) * 100
        
        return {
            'available': self.available,
            'model': self.model,
            'base_url': self.base_url,
            'temperature': self.temperature,
            'total_requests': self.stats['total_requests'],
            'successful_requests': self.stats['successful_requests'],
            'failed_requests': self.stats['failed_requests'],
            'success_rate': round(success_rate, 2),
            'last_response_time': self.stats['last_response_time']
        }
    
    def pull_model(self) -> bool:
        """
        Pull the specified model from Ollama registry
        
        Returns:
            True if successful, False otherwise
        """
        if not self.available:
            print("❌ Ollama not running. Please start Ollama first.")
            return False
        
        print(f"🔄 Pulling model '{self.model}'... This may take a few minutes.")
        
        try:
            response = requests.post(
                f"{self.base_url}/api/pull",
                json={"name": self.model},
                timeout=300  # 5 minutes timeout for model download
            )
            
            if response.status_code == 200:
                print(f"✅ Model '{self.model}' pulled successfully!")
                self.available = True
                return True
            else:
                print(f"❌ Failed to pull model: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Error pulling model: {e}")
            return False
    
    def list_models(self) -> List[str]:
        """
        List available models in Ollama
        
        Returns:
            List of model names
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get('models', [])
                return [m.get('name', '') for m in models]
            return []
        except:
            return []
    
    def switch_model(self, model_name: str) -> bool:
        """
        Switch to a different Ollama model
        
        Args:
            model_name: Name of the model to switch to
            
        Returns:
            True if successful, False otherwise
        """
        # Check if model exists
        available_models = self.list_models()
        
        if model_name not in available_models:
            print(f"⚠️ Model '{model_name}' not found. Available: {available_models}")
            return False
        
        self.model = model_name
        print(f"✅ Switched to model: {self.model}")
        return True


# ============================================
# For testing the OllamaHandler
# ============================================

if __name__ == "__main__":
    print("Testing Ollama Handler...")
    print("-" * 40)
    
    # Create instance
    llm = OllamaHandler()
    
    # Show status
    stats = llm.get_stats()
    print(f"\n📊 Status:")
    print(f"   Available: {stats['available']}")
    print(f"   Model: {stats['model']}")
    print(f"   Base URL: {stats['base_url']}")
    
    if stats['available']:
        # Test generation
        test_query = "What is the fee for BTech CSE?"
        test_context = """
Q: What is the fee for BTech CSE at JIIT?
A: BTech CSE fee at JIIT Noida is approximately INR 2.5 lakh per year (INR 1.25 lakh per semester). Total 4-year fee: INR 10 lakhs excluding hostel.
"""
        
        print(f"\n🧪 Testing generation with:")
        print(f"   Query: {test_query}")
        print(f"   Context length: {len(test_context)} chars")
        
        response = llm.generate(test_query, test_context)
        
        print(f"\n✅ Response:")
        print("-" * 40)
        print(response.get('answer', 'No response'))
        print("-" * 40)
        print(f"Source: {response.get('source', 'unknown')}")
        print(f"Confidence: {response.get('confidence', 0)*100:.0f}%")
    
    # Show available models
    models = llm.list_models()
    if models:
        print(f"\n📚 Available models: {models}")
    
    print("\n✅ Ollama Handler test complete!")