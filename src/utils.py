"""
Utility functions for JIIT Chatbot
Includes logging, file handling, text processing, and helper functions
"""

import json
import os
import re
from datetime import datetime
from typing import Dict, List, Any, Optional, Union
import hashlib


# ============================================
# LOGGING FUNCTIONS
# ============================================

def logger(message: str, level: str = "INFO", log_file: str = "logs/chatbot.log"):
    """
    Log a message with timestamp and level
    
    Args:
        message: Message to log
        level: Log level (INFO, WARNING, ERROR, DEBUG)
        log_file: Path to log file
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] [{level}] {message}"
    
    # Print to console with colors
    if level == "ERROR":
        print(f"❌ {log_entry}")
    elif level == "WARNING":
        print(f"⚠️ {log_entry}")
    elif level == "SUCCESS":
        print(f"✅ {log_entry}")
    elif level == "DEBUG":
        print(f"🔍 {log_entry}")
    else:
        print(f"📌 {log_entry}")
    
    # Write to log file
    try:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        with open(log_file, "a", encoding='utf-8') as f:
            f.write(log_entry + "\n")
    except Exception as e:
        print(f"⚠️ Could not write to log file: {e}")


def log_error(error: Exception, context: str = ""):
    """
    Log an error with traceback
    
    Args:
        error: Exception object
        context: Additional context about where error occurred
    """
    error_msg = f"{context}: {str(error)}" if context else str(error)
    logger(error_msg, "ERROR")
    
    # Optionally log full traceback in debug mode
    import traceback
    logger(traceback.format_exc(), "DEBUG")


# ============================================
# UNKNOWN QUESTIONS HANDLING
# ============================================

def save_unknown_question(question: str, file_path: str = "unknown_questions.json"):
    """
    Save unknown questions to a JSON file for later review
    
    Args:
        question: The user's question that couldn't be answered
        file_path: Path to save unknown questions
    """
    data = []
    
    # Read existing data if file exists
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            data = []
    
    # Check if question already exists (avoid duplicates)
    question_normalized = question.lower().strip()
    exists = False
    for item in data:
        if item.get('question', '').lower() == question_normalized:
            exists = True
            break
    
    if not exists:
        data.append({
            "question": question,
            "question_normalized": question_normalized,
            "status": "unanswered",
            "timestamp": str(datetime.now()),
            "count": 1
        })
        
        try:
            with open(file_path, "w", encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger(f"Unknown question saved: '{question[:50]}...'", "WARNING")
        except Exception as e:
            logger(f"Failed to save unknown question: {e}", "ERROR")


def load_unknown_questions(file_path: str = "unknown_questions.json") -> List[Dict]:
    """
    Load all unknown questions from file
    
    Args:
        file_path: Path to unknown questions file
        
    Returns:
        List of unknown question dictionaries
    """
    if not os.path.exists(file_path):
        return []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger(f"Failed to load unknown questions: {e}", "ERROR")
        return []


def mark_question_answered(question: str, answer: str, file_path: str = "unknown_questions.json"):
    """
    Mark an unknown question as answered (for future improvement)
    
    Args:
        question: The original question
        answer: The answer provided
        file_path: Path to unknown questions file
    """
    data = load_unknown_questions(file_path)
    
    for item in data:
        if item.get('question', '').lower() == question.lower():
            item['status'] = 'answered'
            item['answered_at'] = str(datetime.now())
            item['provided_answer'] = answer
            break
    
    try:
        with open(file_path, "w", encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger(f"Question marked as answered: '{question[:50]}...'", "SUCCESS")
    except Exception as e:
        logger(f"Failed to update unknown question: {e}", "ERROR")


# ============================================
# TEXT PROCESSING FUNCTIONS
# ============================================

def clean_text(text: str) -> str:
    """
    Clean and normalize text
    
    Args:
        text: Input text string
        
    Returns:
        Cleaned text string
    """
    if not text:
        return ""
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters (keep basic punctuation)
    text = re.sub(r'[^\w\s\.\,\!\?\-\']', '', text)
    
    return text.strip()


def extract_keywords(text: str, stopwords: List[str] = None) -> List[str]:
    """
    Extract important keywords from text
    
    Args:
        text: Input text string
        stopwords: List of words to ignore (optional)
        
    Returns:
        List of keywords
    """
    if not text:
        return []
    
    # Default stopwords
    default_stopwords = {
        'what', 'is', 'are', 'the', 'of', 'to', 'and', 'for', 'in', 'on', 'at', 
        'by', 'with', 'from', 'how', 'can', 'does', 'do', 'i', 'you', 'we', 'they',
        'he', 'she', 'it', 'a', 'an', 'be', 'have', 'this', 'that', 'these', 'those',
        'was', 'were', 'been', 'has', 'had', 'will', 'would', 'could', 'should',
        'may', 'might', 'must', 'about', 'after', 'before', 'up', 'down', 'out'
    }
    
    stopwords_set = set(stopwords) if stopwords else default_stopwords
    
    # Extract words
    words = text.lower().split()
    keywords = [w for w in words if w not in stopwords_set and len(w) > 2]
    
    return keywords


def normalize_query(query: str) -> str:
    """
    Normalize user query for better matching
    
    Args:
        query: Raw user query
        
    Returns:
        Normalized query string
    """
    if not query:
        return ""
    
    # Convert to lowercase
    query = query.lower().strip()
    
    # Remove extra spaces
    query = ' '.join(query.split())
    
    # Remove trailing punctuation
    query = query.rstrip('.!?')
    
    # Common replacements
    replacements = {
        "u": "you",
        "r": "are",
        "pls": "please",
        "thx": "thanks",
        "btech": "b.tech",
        "b tech": "b.tech"
    }
    
    for old, new in replacements.items():
        query = query.replace(old, new)
    
    return query


def calculate_similarity(text1: str, text2: str) -> float:
    """
    Calculate simple text similarity (Jaccard similarity)
    
    Args:
        text1: First text string
        text2: Second text string
        
    Returns:
        Similarity score between 0 and 1
    """
    if not text1 or not text2:
        return 0.0
    
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union) if union else 0.0


# ============================================
# FILE HANDLING FUNCTIONS
# ============================================

def ensure_directory(path: str) -> bool:
    """
    Ensure a directory exists, create if it doesn't
    
    Args:
        path: Directory path
        
    Returns:
        True if directory exists or was created
    """
    try:
        os.makedirs(path, exist_ok=True)
        return True
    except Exception as e:
        logger(f"Failed to create directory {path}: {e}", "ERROR")
        return False


def read_json(file_path: str) -> Optional[Union[Dict, List]]:
    """
    Read JSON data from file
    
    Args:
        file_path: Path to JSON file
        
    Returns:
        Parsed JSON data or None if error
    """
    if not os.path.exists(file_path):
        logger(f"File not found: {file_path}", "WARNING")
        return None
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger(f"Failed to read JSON from {file_path}: {e}", "ERROR")
        return None


def write_json(data: Union[Dict, List], file_path: str, indent: int = 2) -> bool:
    """
    Write JSON data to file
    
    Args:
        data: Data to write
        file_path: Output file path
        indent: JSON indentation level
        
    Returns:
        True if successful, False otherwise
    """
    try:
        ensure_directory(os.path.dirname(file_path))
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
        return True
    except Exception as e:
        logger(f"Failed to write JSON to {file_path}: {e}", "ERROR")
        return False


def read_text_file(file_path: str) -> Optional[str]:
    """
    Read text from file
    
    Args:
        file_path: Path to text file
        
    Returns:
        File content or None if error
    """
    if not os.path.exists(file_path):
        return None
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        logger(f"Failed to read file {file_path}: {e}", "ERROR")
        return None


def write_text_file(content: str, file_path: str) -> bool:
    """
    Write text to file
    
    Args:
        content: Text content
        file_path: Output file path
        
    Returns:
        True if successful, False otherwise
    """
    try:
        ensure_directory(os.path.dirname(file_path))
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return True
    except Exception as e:
        logger(f"Failed to write to {file_path}: {e}", "ERROR")
        return False


# ============================================
# DATA VALIDATION FUNCTIONS
# ============================================

def validate_qa_pair(qa_pair: Dict) -> bool:
    """
    Validate a Q&A pair dictionary
    
    Args:
        qa_pair: Dictionary with 'question' and 'answer' keys
        
    Returns:
        True if valid, False otherwise
    """
    if not isinstance(qa_pair, dict):
        return False
    
    if 'question' not in qa_pair or 'answer' not in qa_pair:
        return False
    
    if not qa_pair['question'] or not qa_pair['answer']:
        return False
    
    return True


def generate_id(text: str) -> str:
    """
    Generate a unique ID from text
    
    Args:
        text: Input text
        
    Returns:
        MD5 hash of the text (first 8 characters)
    """
    return hashlib.md5(text.encode()).hexdigest()[:8]


# ============================================
# FORMATTING FUNCTIONS
# ============================================

def format_confidence(confidence: float) -> str:
    """
    Format confidence score for display
    
    Args:
        confidence: Confidence score (0-1)
        
    Returns:
        Formatted confidence string with emoji
    """
    if confidence >= 0.8:
        return f"✅ Very High ({confidence*100:.0f}%)"
    elif confidence >= 0.6:
        return f"📊 High ({confidence*100:.0f}%)"
    elif confidence >= 0.4:
        return f"⚠️ Medium ({confidence*100:.0f}%)"
    elif confidence >= 0.2:
        return f"❓ Low ({confidence*100:.0f}%)"
    else:
        return f"❌ Very Low ({confidence*100:.0f}%)"


def format_answer_for_display(answer: str, max_length: int = None) -> str:
    """
    Format answer for display in chat
    
    Args:
        answer: Answer text
        max_length: Maximum length (optional)
        
    Returns:
        Formatted answer string
    """
    if not answer:
        return ""
    
    # Remove extra whitespace
    answer = ' '.join(answer.split())
    
    # Truncate if needed
    if max_length and len(answer) > max_length:
        answer = answer[:max_length] + "..."
    
    return answer


def get_timestamp() -> str:
    """
    Get current timestamp as string
    
    Returns:
        Formatted timestamp
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_date() -> str:
    """
    Get current date as string
    
    Returns:
        Formatted date
    """
    return datetime.now().strftime("%Y-%m-%d")


# ============================================
# CHAT HISTORY FUNCTIONS
# ============================================

def save_chat_history(chat_history: List[Dict], file_path: str = "logs/chat_history.json"):
    """
    Save chat history to file
    
    Args:
        chat_history: List of message dictionaries
        file_path: Output file path
    """
    try:
        ensure_directory(os.path.dirname(file_path))
        
        # Don't save empty conversations
        if not chat_history:
            return
        
        # Load existing history
        existing = []
        if os.path.exists(file_path):
            existing = read_json(file_path) or []
        
        # Add new session
        new_session = {
            "session_id": generate_id(str(datetime.now())),
            "timestamp": get_timestamp(),
            "messages": chat_history
        }
        
        existing.append(new_session)
        
        # Keep only last 100 sessions
        if len(existing) > 100:
            existing = existing[-100:]
        
        write_json(existing, file_path)
        
    except Exception as e:
        logger(f"Failed to save chat history: {e}", "ERROR")


def load_chat_history(file_path: str = "logs/chat_history.json") -> List[Dict]:
    """
    Load chat history from file
    
    Args:
        file_path: Path to chat history file
        
    Returns:
        List of chat sessions
    """
    return read_json(file_path) or []


# ============================================
# SYSTEM INFO FUNCTIONS
# ============================================

def get_system_info() -> Dict[str, Any]:
    """
    Get system information for debugging
    
    Returns:
        Dictionary with system information
    """
    info = {
        "timestamp": get_timestamp(),
        "python_version": os.sys.version,
        "working_directory": os.getcwd(),
        "environment": dict(os.environ)
    }
    
    # Add file paths info
    info["files"] = {}
    for file in ["jiit_database.json", "unknown_questions.json"]:
        info["files"][file] = os.path.exists(file)
    
    return info


# ============================================
# EXPORTS
# ============================================

__all__ = [
    # Logging
    'logger', 'log_error',
    
    # Unknown questions
    'save_unknown_question', 'load_unknown_questions', 'mark_question_answered',
    
    # Text processing
    'clean_text', 'extract_keywords', 'normalize_query', 'calculate_similarity',
    
    # File handling
    'ensure_directory', 'read_json', 'write_json', 'read_text_file', 'write_text_file',
    
    # Data validation
    'validate_qa_pair', 'generate_id',
    
    # Formatting
    'format_confidence', 'format_answer_for_display', 'get_timestamp', 'get_date',
    
    # Chat history
    'save_chat_history', 'load_chat_history',
    
    # System info
    'get_system_info'
]


# ============================================
# For testing the utils module
# ============================================

if __name__ == "__main__":
    print("Testing Utils Module...")
    print("-" * 40)
    
    # Test logger
    print("\n1. Testing logger:")
    logger("This is an info message", "INFO")
    logger("This is a warning", "WARNING")
    logger("This is an error", "ERROR")
    logger("This is a success", "SUCCESS")
    
    # Test text processing
    print("\n2. Testing text processing:")
    text = "  What is the fee for BTech CSE at JIIT?  "
    print(f"   Original: '{text}'")
    print(f"   Cleaned: '{clean_text(text)}'")
    print(f"   Normalized: '{normalize_query(text)}'")
    print(f"   Keywords: {extract_keywords(text)}")
    
    # Test similarity
    print("\n3. Testing similarity:")
    sim = calculate_similarity("What is the fee?", "Tell me about fees")
    print(f"   Similarity: {sim:.2f}")
    
    # Test unknown questions
    print("\n4. Testing unknown questions:")
    save_unknown_question("Test unknown question")
    unknown = load_unknown_questions()
    print(f"   Unknown questions count: {len(unknown)}")
    
    # Test formatting
    print("\n5. Testing formatting:")
    print(f"   Confidence 0.95: {format_confidence(0.95)}")
    print(f"   Confidence 0.50: {format_confidence(0.50)}")
    print(f"   Confidence 0.15: {format_confidence(0.15)}")
    
    # Test timestamp
    print(f"\n6. Timestamp: {get_timestamp()}")
    print(f"   Date: {get_date()}")
    
    print("\n✅ Utils module test complete!")