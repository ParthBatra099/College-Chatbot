"""
Data Loader for JIIT Chatbot - UPDATED WITH DETAILED QUICK ANSWERS
Handles both old category-based and new intent-based JSON formats
"""

import json
import os
from typing import List, Dict, Any, Optional
from datetime import datetime


class DataLoader:
    """
    Data Loader class for loading and managing JIIT chatbot data
    Supports both old format (categories) and new format (data array with intents)
    """
    
    def __init__(self, data_path: str = "data/jiit_database.json", config_path: str = "data/config.json"):
        """
        Initialize the DataLoader with file paths
        
        Args:
            data_path: Path to the main JSON database file
            config_path: Path to the configuration file
        """
        self.data_path = data_path
        self.config_path = config_path
        self.qa_pairs_cache = None
        self.quick_answers_cache = None
        self.raw_data = None
        
    def load_qa_pairs(self) -> List[Dict[str, Any]]:
        """
        Load all Q&A pairs from the JSON database file
        Supports both old category-based and new intent-based formats
        
        Returns:
            List of dictionaries containing question, answer, and metadata
        """
        # Return cached data if available
        if self.qa_pairs_cache is not None:
            return self.qa_pairs_cache
        
        # Check if file exists
        if not os.path.exists(self.data_path):
            print(f"⚠️ Warning: {self.data_path} not found!")
            print("   Creating sample data file...")
            self._create_sample_data()
        
        try:
            with open(self.data_path, 'r', encoding='utf-8') as file:
                self.raw_data = json.load(file)
        except json.JSONDecodeError as e:
            print(f"❌ Error parsing JSON file: {e}")
            print("   Using fallback sample data...")
            self.raw_data = self._get_sample_database()
        except Exception as e:
            print(f"❌ Error loading data file: {e}")
            print("   Using fallback sample data...")
            self.raw_data = self._get_sample_database()
        
        qa_pairs = []
        
        # ============================================
        # NEW FORMAT: data array with intent and tags
        # ============================================
        if 'data' in self.raw_data and isinstance(self.raw_data['data'], list):
            print("📚 Detected NEW format (intent-based database)")
            
            # Load meta info if available
            meta = self.raw_data.get('meta', {})
            print(f"   College: {meta.get('college_name', 'JIIT')}")
            print(f"   Version: {meta.get('version', 'unknown')}")
            print(f"   Total questions in file: {meta.get('total_questions', len(self.raw_data['data']))}")
            
            for item in self.raw_data['data']:
                if isinstance(item, dict):
                    # Extract fields
                    item_id = item.get('id', 0)
                    intent = item.get('intent', 'general')
                    tags = item.get('tags', [])
                    answer = item.get('answer', '')
                    
                    # Generate question from tags (use first tag as primary)
                    question = self._generate_question_from_tags(tags, intent)
                    
                    if answer:
                        qa_pairs.append({
                            'id': item_id,
                            'question': question.lower().strip(),
                            'answer': answer.strip(),
                            'intent': intent,
                            'tags': tags,
                            'category': self._get_category_from_intent(intent),
                            'keywords': self._extract_keywords(question)
                        })
        
        # ============================================
        # OLD FORMAT: category-based structure
        # ============================================
        else:
            print("📚 Detected OLD format (category-based database)")
            
            for category, items in self.raw_data.items():
                # Skip meta section
                if category == 'meta':
                    continue
                
                # Handle list of Q&A items
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            question = item.get('question', '')
                            answer = item.get('answer', '')
                            
                            if question and answer:
                                qa_pairs.append({
                                    'question': question.lower().strip(),
                                    'answer': answer.strip(),
                                    'category': category,
                                    'intent': self._get_intent_from_category(category),
                                    'tags': [],
                                    'keywords': self._extract_keywords(question)
                                })
        
        print(f"✅ Loaded {len(qa_pairs)} Q&A pairs")
        
        # Print intent distribution for new format
        if qa_pairs and 'intent' in qa_pairs[0]:
            intents = {}
            for qa in qa_pairs:
                intent = qa.get('intent', 'general')
                intents[intent] = intents.get(intent, 0) + 1
            print(f"📊 Intent distribution: {len(intents)} unique intents")
            for intent, count in sorted(intents.items(), key=lambda x: x[1], reverse=True)[:10]:
                print(f"   - {intent}: {count} questions")
        
        # Cache the results
        self.qa_pairs_cache = qa_pairs
        return qa_pairs
    
    def _generate_question_from_tags(self, tags: List[str], intent: str) -> str:
        """
        Generate a natural question from tags and intent
        
        Args:
            tags: List of keywords/tags
            intent: Intent category
            
        Returns:
            Natural question string
        """
        if tags and len(tags) > 0:
            # Use the first tag as the question (most relevant)
            return tags[0]
        else:
            # Default question based on intent
            default_questions = {
                'intro': "What is JIIT?",
                'college_type': "Is JIIT private or government?",
                'admission': "How to get admission in JIIT?",
                'courses': "What courses are available?",
                'fees': "What is the fee structure?",
                'placement': "What is the placement record?",
                'hostel': "Does JIIT have hostel?",
                'attendance': "What is the attendance policy?",
                'campus': "Where is the campus located?",
                'academics': "How is the academic environment?",
                'student_life': "How is student life?",
                'facilities': "What facilities are available?",
                'transport': "Is transport available?",
                'erp': "What is JIIT ERP?",
                'general': "Tell me about JIIT"
            }
            return default_questions.get(intent, "Tell me about JIIT")
    
    def _get_category_from_intent(self, intent: str) -> str:
        """Map intent to category for organization"""
        category_map = {
            'intro': 'jiit_introduction',
            'college_type': 'jiit_introduction',
            'admission': 'jiit_admissions',
            'courses': 'jiit_courses',
            'fees': 'jiit_fee_structure',
            'placement': 'jiit_placement',
            'hostel': 'jiit_hostel',
            'attendance': 'jiit_attendance',
            'campus': 'jiit_campuses',
            'academics': 'jiit_academics',
            'student_life': 'jiit_student_life',
            'facilities': 'jiit_facilities',
            'transport': 'jiit_transport',
            'erp': 'jiit_erp',
            'general': 'jiit_general'
        }
        return category_map.get(intent, 'jiit_general')
    
    def _get_intent_from_category(self, category: str) -> str:
        """Map old category to intent"""
        intent_map = {
            'jiit_introduction': 'intro',
            'jiit_general_qa': 'general',
            'jiit_admissions': 'admission',
            'jiit_courses': 'courses',
            'jiit_fee_structure': 'fees',
            'jiit_placement': 'placement',
            'jiit_hostel': 'hostel',
            'jiit_attendance': 'attendance',
            'jiit_campuses': 'campus',
            'jiit_student_life': 'student_life',
            'jiit_facilities': 'facilities',
            'jiit_erp': 'erp',
            'jiit_security': 'security',
            'jiit_scholarships': 'scholarship',
            'jiit_internships': 'internship'
        }
        return intent_map.get(category, 'general')
    
    def load_quick_answers(self) -> Dict[str, Any]:
        """
        Load quick answers for common intents with DETAILED responses
        This prevents short queries like "security" from returning wrong answers
        """
        # Return cached data if available
        if self.quick_answers_cache is not None:
            return self.quick_answers_cache
        
        # ============================================
        # DETAILED QUICK ANSWERS FOR ALL COMMON QUERIES
        # ============================================
        
        quick_answers = {
            # ============================================
            # LOCATION / ADDRESS
            # ============================================
            'location': {
                'answer': "📍 **JIIT Noida Campus Location**\n\n**Main Campus (Sector-62):**\nJaypee Institute of Information Technology, A-10, Sector-62, Noida, Uttar Pradesh - 201309\n\n**Nearest Metro Station:** Noida Electronic City (Blue Line) - approximately 500 meters from the college\n\n**How to Reach:**\n• By Metro: Get down at Noida Electronic City metro station, take auto/e-rickshaw (5 minutes, INR 20-30)\n• By Road: Take bus/taxi to Sector-62, Noida\n\n**Sector-128 Campus:**\nLocated near Jaypee Wish Town, Noida. Larger and more modern campus with newer infrastructure.\n\n**Pin Code:** 201309",
                'confidence': 0.95,
                'category': 'campus'
            },
            'address': {
                'answer': "📍 Jaypee Institute of Information Technology, A-10, Sector-62, Noida, Uttar Pradesh - 201309\n\nNearest Metro: Noida Electronic City (Blue Line) - 500 meters",
                'confidence': 0.95,
                'category': 'campus'
            },
            
            # ============================================
            # FEE STRUCTURE
            # ============================================
            'fee': {
                'answer': "💰 **JIIT BTech Fee Structure (Approximate)**\n\n**Tuition Fee:**\n• CSE/IT/ECE: INR 2.5 lakh per year\n• Biotechnology/Civil/Mechanical: INR 2.2 lakh per year\n• Total 4-year tuition: INR 8.8-10 lakhs\n\n**Hostel Fee:** INR 60,000 per semester\n**Mess Fee:** INR 40,000 per semester\n\n**One-time Fees:**\n• Admission fee: INR 15,000\n• Caution deposit: INR 10,000 (refundable)\n\n**Total with Hostel:** INR 4-4.5 lakh per year",
                'confidence': 0.95,
                'category': 'fee'
            },
            'fee_cse': {
                'answer': "💰 **BTech CSE Fee at JIIT Noida:**\n\n• Tuition: INR 2.5 lakh per year\n• Total 4-year tuition: INR 10 lakhs\n• Hostel: INR 60,000 per semester\n• Mess: INR 40,000 per semester\n\n**Scholarships Available:**\n• Merit scholarship: Top 5% get 50% waiver\n• JEE rank scholarship: Rank under 50,000 gets 25% waiver",
                'confidence': 0.95,
                'category': 'fee'
            },
            
            # ============================================
            # HOSTEL
            # ============================================
            'hostel': {
    'answer': "🏠 **JIIT Hostel Details**\n\n**Hostel Fee:** INR 60,000 per semester + INR 40,000 mess fee\n\n**Room Sharing:**\n• 1st year: Triple sharing\n• 2nd year: Double sharing\n• 3rd/4th year: Single room (subject to merit, CGPA > 8.5)\n\n**Hostel Timings:**\n• Girls hostel: Entry before 7 PM (curfew)\n• Boys hostel: Entry before 9 PM (curfew)\n• Late entry requires written permission from warden\n\n**Facilities:**\n• 24/7 Wi-Fi (10GB/day)\n• CCTV cameras and security guards\n• Biometric entry system\n• Common room with TV and indoor games\n• Mess with vegetarian food (Jain option available)\n• Non-veg served twice a week\n\n**Rules:**\n• Hostel compulsory for 1st year students",
    'confidence': 0.95,
    'category': 'hostel'
},
            'hostel_compulsory': {
                'answer': "🏠 **Is Hostel Compulsory at JIIT?**\n\nYes, hostel is **compulsory for all first-year BTech students** at JIIT Noida regardless of distance.\n\n**Hostel Fee:** INR 60,000 per semester + INR 40,000 mess fee\n\n**From Second Year Onwards:**\nStudents can become day scholars with:\n• Parent permission letter\n• Local address proof\n• Approval from hostel warden and HOD\n\n**Hostel Facilities:**\n• 24/7 Wi-Fi, CCTV cameras, biometric entry\n• Common room with TV and indoor games\n• Mess with vegetarian food (Jain option available)\n• Girls' hostel has female security guards\n\nGirls curfew: 7 PM, Boys curfew: 9 PM",
                'confidence': 0.95,
                'category': 'hostel'
            },
            
            # ============================================
            # PLACEMENT
            # ============================================
            'placement': {
                'answer': "💼 **JIIT Placement Statistics (2024)**\n\n**Average Package:**\n• CSE: 12-15 LPA\n• IT: 9-11 LPA\n• ECE: 6-7 LPA\n• Overall: 8.5 LPA\n\n**Highest Package:**\n• On-campus: 28 LPA (Amazon)\n• Off-campus: 42 LPA\n\n**Placement Percentage:**\n• CSE: 94% | IT: 90% | ECE: 78%\n• Overall: 82%\n\n**Top Recruiters:**\nAmazon, Microsoft, Google, Oracle, Deloitte, TCS, Infosys, Accenture\n\n**CGPA Required:** Minimum 7.0 for most companies. Amazon/Microsoft require 8.5+ CGPA",
                'confidence': 0.95,
                'category': 'placement'
            },
            'placement_avg': {
                'answer': "💼 **Average Placement Package at JIIT:**\n\n• CSE: 12-15 LPA (94% placement)\n• IT: 9-11 LPA (90% placement)\n• ECE: 6-7 LPA (78% placement)\n• Overall: 8.5 LPA\n• Highest: 28 LPA (Amazon), 42 LPA (off-campus)\n\n**Top Recruiters:** Amazon, Microsoft, Google, Oracle, Goldman Sachs, Deloitte",
                'confidence': 0.95,
                'category': 'placement'
            },
            
            # ============================================
            # CUTOFF
            # ============================================
            'cutoff': {
                'answer': "📊 **JIIT JEE Main Cutoff Ranks (Indicative)**\n\n**BTech CSE:**\n• General: 15,000 - 18,000\n• OBC: 22,000 - 25,000\n• SC: 50,000 - 55,000\n• ST: 70,000 - 75,000\n\n**BTech IT:**\n• General: 22,000 - 25,000\n• OBC: 30,000 - 35,000\n• SC: 60,000 - 65,000\n• ST: 80,000 - 85,000\n\n**BTech ECE:**\n• General: 28,000 - 32,000\n• OBC: 38,000 - 42,000\n• SC: 70,000 - 75,000\n• ST: 90,000 - 95,000\n\n*Cutoffs change yearly. Contact admission office for exact previous year cutoffs.*",
                'confidence': 0.95,
                'category': 'admission'
            },
            'cutoff_cse': {
                'answer': "📊 **JEE Main Cutoff for CSE at JIIT Noida:**\n\n• General: 15,000 - 18,000\n• OBC: 22,000 - 25,000\n• SC: 50,000 - 55,000\n• ST: 70,000 - 75,000\n\n*Cutoffs are indicative and change every year based on JEE Main difficulty and number of applicants.*\n\n📞 For exact cutoffs: 0120-2400973",
                'confidence': 0.95,
                'category': 'admission'
            },
            
            # ============================================
            # ELIGIBILITY
            # ============================================
            'eligibility': {
                'answer': "📋 **BTech Eligibility Criteria at JIIT:**\n\n**Academic Qualification:**\n• 10+2 with PCM from recognized board\n• Minimum 60% aggregate for General/OBC\n• Minimum 55% aggregate for SC/ST\n\n**Entrance Exam:**\n• Valid JEE Main score is mandatory\n• Admission based on JEE Main rank\n\n**Age Limit:**\n• Born on or after October 1, 2002\n• 5 years relaxation for SC/ST/PwD\n\n**Management Quota (Direct Admission):**\n• Minimum 80% in 10+2 PCM\n• No JEE Main required\n• Higher fee structure",
                'confidence': 0.95,
                'category': 'admission'
            },
            'eligibility_btech': {
                'answer': "📋 **BTech Eligibility Criteria at JIIT:**\n\n• 10+2 PCM with minimum 60% aggregate (55% for SC/ST)\n• Valid JEE Main score mandatory\n• Age: Born on or after October 1, 2002 (5 years relaxation for SC/ST/PwD)\n\n**Management Quota:** 15% seats, 80%+ PCM, no JEE Main required",
                'confidence': 0.95,
                'category': 'admission'
            },
            
            # ============================================
            # COURSES
            # ============================================
            'courses': {
                'answer': "📚 **Courses Offered at JIIT:**\n\n**🎓 UNDERGRADUATE (UG):**\n• BTech: CSE, IT, ECE, Biotechnology, Civil, Mechanical\n• BBA, BCA, BSc (Biotechnology, Computer Science)\n\n**🎓 POSTGRADUATE (PG):**\n• MTech (CSE, ECE, Biotechnology, Civil, Mechanical)\n• MBA (Finance, Marketing, HR, Operations)\n• MCA, MSc\n\n**🔬 DOCTORAL:**\n• PhD in Engineering, Science, and Management\n\n**CSE Specializations:** AI, ML, Data Science, Cyber Security, Cloud Computing, IoT",
                'confidence': 0.95,
                'category': 'courses'
            },
            
            # ============================================
            # SECURITY - FIXED FOR SHORT QUERY "security"
            # ============================================
            'security': {
                'answer': "🔒 **JIIT Security & Safety Measures:**\n\n**Campus Security:**\n• 24/7 Security Guards at all entry/exit points\n• CCTV cameras across campus, corridors, parking areas\n• Biometric entry system in all hostels\n• Identity card mandatory for campus entry\n\n**Girls' Safety:**\n• Separate girls' hostel with female security guards\n• Strict curfew: 7 PM (winter) and 8 PM (summer)\n• Women's Cell: 0120-2400996\n• Anti-harassment committee (POSH)\n\n**Anti-Ragging:**\n• Zero-tolerance policy\n• Anti-ragging helpline: 0120-2400995\n• Ragging leads to immediate expulsion\n\n**Hostel Security:**\n• 24/7 security guards, CCTV cameras\n• Biometric entry, wardens available 24/7\n• Fire extinguishers and alarms\n\n**Is JIIT safe for girls?** Yes, the institute has multiple safety measures and is considered very safe for girls.",
                'confidence': 0.95,
                'category': 'security'
            },
            'security_safety': {
    'answer': "🔒 **Is JIIT Safe for Girls?**\n\nYes, JIIT is very safe for girls with multiple security measures:\n\n**Hostel Security:**\n• Separate girls' hostels with **female security guards**\n• CCTV cameras at all entry/exit points\n• Biometric entry system\n• Strict curfew: 7 PM\n\n**Campus Security:**\n• 24/7 security guards patrolling campus\n• CCTV cameras in all academic buildings\n• Women's Cell for complaints: 0120-2400996\n• POSH committee for harassment prevention\n\n**Anti-Ragging:**\n• Zero tolerance policy\n• Anti-ragging helpline: 0120-2400995\n\n**Parental Monitoring:**\n• Parents can track attendance via ERP parent portal\n\nJIIT is considered one of the safest private engineering colleges in NCR for girls.",
    'confidence': 0.95,
    'category': 'security'
},
            'girls_safety': {
                'answer': "🔒 **Is JIIT Safe for Girls?**\n\nYes, JIIT is very safe for girls with multiple security measures:\n\n• Separate girls' hostels with female security guards\n• CCTV cameras and biometric entry\n• Strict curfew: 7 PM\n• Women's Cell: 0120-2400996\n• Anti-harassment committee (POSH)\n• 24/7 security guards on campus\n• Parents can monitor via ERP portal\n\nGirls are advised to follow curfew timings and use college transport when traveling late.",
                'confidence': 0.95,
                'category': 'security'
            },
            
            # ============================================
            # ATTENDANCE
            # ============================================
            'attendance': {
                'answer': "📊 **JIIT Attendance Policy:**\n\n**Requirement:** Minimum 75% attendance in each subject\n\n**Consequences:**\n• 70-74%: Warning + parent meeting\n• 65-69%: Fine + parent meeting\n• Below 65%: Detained from semester exams\n\n**Condonation:**\n• 70-74%: Medical certificate + INR 2,000 fine\n• Below 65%: No condonation\n\n**How to Check Attendance:**\nLogin to ERP portal (erp.jiit.ac.in) → Academics → Attendance\n\n**JIIT has VERY STRICT attendance rules!** Biometric attendance is mandatory for every class.",
                'confidence': 0.95,
                'category': 'attendance'
            },
            'attendance_policy': {
                'answer': "📊 **JIIT Attendance Policy:**\n\n• Minimum 75% attendance required\n• Biometric attendance mandatory\n• Below 70%: Parent meeting\n• Below 65%: Detained from exams\n• Condonation possible only with medical certificate + fine\n\n**JIIT is known for VERY STRICT attendance rules!**",
                'confidence': 0.95,
                'category': 'attendance'
            },
            
            # ============================================
            # CONTACT
            # ============================================
            'contact': {
                'answer': "📞 **JIIT Contact Information:**\n\n**Admission Office:** 0120-2400973, 0120-2400974\n**Registry Office:** 0120-2400986, 0120-2400987\n**Hostel Office:** 0120-2400988\n**Placement Cell:** 0120-2400991\n**Parent Helpline:** 0120-2400992\n**Women's Cell:** 0120-2400996\n**Anti-Ragging:** 0120-2400995\n\n**Email:** admissions@jiit.ac.in, info@jiit.ac.in\n**Website:** www.jiit.ac.in\n**ERP Portal:** erp.jiit.ac.in\n\n**Office Timings:** 9:30 AM to 5:00 PM (Monday to Saturday)\n**Address:** A-10, Sector-62, Noida, UP - 201309",
                'confidence': 0.95,
                'category': 'contact'
            },
            
            # ============================================
            # ADMISSION
            # ============================================
            'admission': {
                'answer': "📋 **JIIT Admission Process:**\n\n**Eligibility:** 10+2 PCM with minimum 60% (55% for SC/ST)\n\n**Entrance Exam:** JEE Main score mandatory\n\n**Process:**\n1. Register online at admissions.jiit.ac.in\n2. Fill application form\n3. Upload JEE Main score and documents\n4. Pay application fee (INR 1,500 General, INR 1,000 SC/ST)\n5. Merit list released based on JEE rank\n6. Counseling and seat allotment\n7. Fee payment and document verification\n\n**Important Dates:**\n• Applications: April 15 to June 30\n• Counseling: July\n• Classes start: August\n\n**Documents Required:** 10th, 12th marksheets, JEE scorecard, TC, Migration Certificate, Aadhar Card, photos",
                'confidence': 0.95,
                'category': 'admission'
            }
        }
        
        self.quick_answers_cache = quick_answers
        return quick_answers
    
    def load_config(self) -> Dict[str, Any]:
        """
        Load configuration from config file
        
        Returns:
            Dictionary with configuration parameters
        """
        default_config = {
            "app_name": "JIIT Registry Assistant",
            "version": "2.0.0",
            "ollama": {
                "model": "llama3.2:3b",
                "temperature": 0.3,
                "timeout": 30
            },
            "retrieval": {
                "top_k": 3,
                "similarity_threshold": 0.35
            },
            "intent": {
                "confidence_threshold": 0.4
            }
        }
        
        if not os.path.exists(self.config_path):
            print(f"⚠️ Config file not found: {self.config_path}")
            print("   Using default configuration")
            return default_config
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as file:
                config = json.load(file)
                for key, value in default_config.items():
                    if key not in config:
                        config[key] = value
                return config
        except Exception as e:
            print(f"❌ Error loading config: {e}")
            return default_config
    
    def get_categories(self) -> List[str]:
        """
        Get list of all categories in the database
        
        Returns:
            List of category names
        """
        qa_pairs = self.load_qa_pairs()
        categories = set()
        for qa in qa_pairs:
            categories.add(qa.get('category', 'general'))
        return sorted(list(categories))
    
    def get_intents(self) -> List[str]:
        """
        Get list of all intents in the database
        
        Returns:
            List of intent names
        """
        qa_pairs = self.load_qa_pairs()
        intents = set()
        for qa in qa_pairs:
            intents.add(qa.get('intent', 'general'))
        return sorted(list(intents))
    
    def get_questions_by_intent(self, intent: str) -> List[Dict[str, Any]]:
        """
        Get all questions for a specific intent
        
        Args:
            intent: Intent name to filter by
            
        Returns:
            List of Q&A pairs with that intent
        """
        qa_pairs = self.load_qa_pairs()
        return [qa for qa in qa_pairs if qa.get('intent') == intent]
    
    def get_questions_by_category(self, category: str) -> List[Dict[str, Any]]:
        """
        Get all questions from a specific category
        
        Args:
            category: Category name to filter by
            
        Returns:
            List of Q&A pairs in that category
        """
        qa_pairs = self.load_qa_pairs()
        return [qa for qa in qa_pairs if qa.get('category') == category]
    
    def search_questions(self, keyword: str) -> List[Dict[str, Any]]:
        """
        Search questions by keyword (in question, answer, tags, and intent)
        
        Args:
            keyword: Search keyword
            
        Returns:
            List of matching Q&A pairs
        """
        keyword_lower = keyword.lower()
        qa_pairs = self.load_qa_pairs()
        
        results = []
        for qa in qa_pairs:
            if keyword_lower in qa['question']:
                results.append(qa)
                continue
            if keyword_lower in qa['answer'].lower():
                results.append(qa)
                continue
            if 'tags' in qa and qa['tags']:
                if any(keyword_lower in tag.lower() for tag in qa['tags']):
                    results.append(qa)
                    continue
            if 'intent' in qa and keyword_lower in qa['intent'].lower():
                results.append(qa)
        
        return results
    
    def _extract_keywords(self, question: str) -> List[str]:
        """
        Extract keywords from a question for better matching
        
        Args:
            question: Question string
            
        Returns:
            List of keywords
        """
        stopwords = {'what', 'is', 'are', 'the', 'of', 'to', 'and', 'for', 'in', 'on', 'at', 'by', 'with', 'from', 'how', 'can', 'does', 'do', 'i', 'you', 'we', 'they', 'he', 'she', 'it', 'a', 'an', 'be', 'have', 'this', 'that', 'these', 'those'}
        words = question.lower().replace('?', '').replace(',', '').split()
        keywords = [w for w in words if w not in stopwords and len(w) > 2]
        return keywords
    
    def _create_sample_data(self):
        """Create a sample database file if none exists"""
        sample_data = self._get_sample_database()
        os.makedirs(os.path.dirname(self.data_path), exist_ok=True)
        
        with open(self.data_path, 'w', encoding='utf-8') as file:
            json.dump(sample_data, file, indent=2, ensure_ascii=False)
        
        print(f"✅ Created sample database at {self.data_path}")
    
    def _get_sample_database(self) -> Dict[str, Any]:
        """Get sample database structure (new format)"""
        return {
            "meta": {
                "college_name": "Jaypee Institute of Information Technology (JIIT)",
                "version": "1.0",
                "established": "2001",
                "total_questions": 10,
                "last_updated": str(datetime.now().date())
            },
            "data": [
                {
                    "id": 1,
                    "intent": "intro",
                    "tags": ["what is jiit", "about jiit"],
                    "answer": "JIIT is a private deemed university established in 2001, known for engineering programs."
                },
                {
                    "id": 2,
                    "intent": "admission",
                    "tags": ["admission", "jee"],
                    "answer": "Admission is based on JEE Main score followed by counseling."
                },
                {
                    "id": 3,
                    "intent": "courses",
                    "tags": ["branches", "courses"],
                    "answer": "CSE, IT, ECE, Biotechnology, Civil, Mechanical."
                },
                {
                    "id": 4,
                    "intent": "fees",
                    "tags": ["fees", "cost"],
                    "answer": "2–2.5 lakh per year, total ~8–10 lakh."
                },
                {
                    "id": 5,
                    "intent": "placement",
                    "tags": ["placement", "package"],
                    "answer": "Average 6–10 LPA, top companies include Amazon, Microsoft."
                }
            ]
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the database
        
        Returns:
            Dictionary with statistics
        """
        qa_pairs = self.load_qa_pairs()
        
        intents = {}
        categories = {}
        
        for qa in qa_pairs:
            intent = qa.get('intent', 'general')
            intents[intent] = intents.get(intent, 0) + 1
            category = qa.get('category', 'general')
            categories[category] = categories.get(category, 0) + 1
        
        return {
            'total_questions': len(qa_pairs),
            'unique_intents': len(intents),
            'unique_categories': len(categories),
            'intent_distribution': intents,
            'category_distribution': categories
        }
    
    def reload(self):
        """Clear cache and reload data"""
        self.qa_pairs_cache = None
        self.quick_answers_cache = None
        self.raw_data = None
        return self.load_qa_pairs()


# ============================================
# For testing the DataLoader
# ============================================

if __name__ == "__main__":
    print("Testing DataLoader...")
    print("-" * 40)
    
    loader = DataLoader()
    
    qa_pairs = loader.load_qa_pairs()
    print(f"\n✅ Loaded {len(qa_pairs)} Q&A pairs")
    
    if qa_pairs:
        print("\n📖 Sample Questions:")
        for i, qa in enumerate(qa_pairs[:5]):
            print(f"   {i+1}. [{qa.get('intent', 'general')}] {qa['question'][:60]}...")
    
    intents = loader.get_intents()
    print(f"\n🎯 Available Intents: {len(intents)}")
    print(f"   {', '.join(intents[:10])}")
    
    quick_answers = loader.load_quick_answers()
    print(f"\n⚡ Quick Answers: {len(quick_answers)}")
    
    for key in list(quick_answers.keys())[:10]:
        print(f"   - {key}")
    
    results = loader.search_questions("security")
    print(f"\n🔍 Search 'security': {len(results)} results")
    
    stats = loader.get_stats()
    print(f"\n📊 Database Stats:")
    print(f"   Total Questions: {stats['total_questions']}")
    print(f"   Unique Intents: {stats['unique_intents']}")
    print(f"   Unique Categories: {stats['unique_categories']}")
    
    print("\n" + "-" * 40)
    print("✅ DataLoader test complete!")