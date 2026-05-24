"""
Intent Detector for JIIT Chatbot
Detects user intent from questions and maps to appropriate categories
Handles short queries, typos, and provides quick answer matching
"""

import re
from typing import Dict, List, Optional, Any, Tuple


class IntentDetector:
    """
    Intent Detection class for JIIT Registry Assistant
    Identifies what the user is asking about (fee, hostel, placement, etc.)
    """
    
    def __init__(self):
        """Initialize intent detector with comprehensive keyword patterns"""
        
        # ============================================
        # COMPLETE INTENT KEYWORDS FOR ALL 369 QA PAIRS
        # ============================================
        
        self.intent_keywords = {
            # ============================================
            # JIIT INTRODUCTION (25 questions)
            # ============================================
            'college_info': [
                'what is jiit', 'about jiit', 'jiit information', 'jiit details',
                'tell me about jiit', 'jiit full form', 'jiit stands for',
                'jiit establishment', 'when was jiit established', 'jiit founded',
                'who owns jiit', 'jiit owner', 'jaypee group', 'jiit management',
                'jiit government or private', 'jiit private college', 'jiit type',
                'jiit known for', 'jiit famous', 'jiit specialization',
                'vision of jiit', 'mission of jiit', 'college vision', 'college mission'
            ],
            'recognition': [
                'ugc approved', 'aicte approved', 'naac grade', 'naac accreditation',
                'jiit recognized', 'jiit approval', 'is jiit recognized',
                'naac rating', 'aicte recognition', 'ugc recognition', 'accreditation',
                'deemed university', 'autonomous college', 'is jiit autonomous'
            ],
            'ranking': [
                'nirf ranking', 'jiit rank', 'college ranking', 'jiit reputation',
                'is jiit good', 'jiit good college', 'jiit famous', 'jiit popular',
                'jiit tier', 'jiit known for', 'jiit worth it', 'best private college',
                'top engineering college', 'ncr engineering college'
            ],
            'student_faculty': [
                'student strength', 'number of students', 'total students',
                'faculty strength', 'number of teachers', 'faculty members',
                'student count', 'faculty count'
            ],
            'international_recognition': [
                'international recognition', 'global recognition', 'foreign recognition',
                'international collaborations', 'tie ups with foreign universities'
            ],
            
            # ============================================
            # JIIT GENERAL QA (16 questions)
            # ============================================
            'general_info': [
                'where is jiit', 'what city', 'jiit location detail',
                'is jiit in delhi', 'jiit delhi ncr', 'jiit popular city',
                'jiit tier 1 or 2', 'tier classification', 'college reputation'
            ],
            
            # ============================================
            # CAMPUS & FACILITIES (28 questions)
            # ============================================
            'campus_info': [
                'how many campuses', 'jiit campuses', 'campuses of jiit',
                'sector 62 campus', 'sector 128 campus', 'jiit noida campus',
                'juit solan', 'juit guna', 'juet anoopsahr', 'jaypee campuses',
                'main campus', 'sister campus', 'branch campuses'
            ],
            'campus_address': [
                'address', 'jiit address', 'college address', 'location of jiit',
                'where is jiit', 'jiit located', 'noida address', 'pin code',
                'postal code', 'jiit pin code', 'campus location', 'situated',
                'address of jiit noida', 'full address'
            ],
            'campus_connectivity': [
                'nearest metro', 'metro station', 'how to reach', 'transport',
                'bus facility', 'auto rickshaw', 'commute', 'travel to college',
                'metro connectivity', 'noida electronic city', 'botanical garden',
                'okhla bird sanctuary', 'distance from metro'
            ],
            'campus_facilities': [
                'wi-fi', 'wifi', 'internet', 'library', 'central library',
                'auditorium', 'seminar hall', 'sports ground', 'playground',
                'gym', 'fitness', 'medical facility', 'health center',
                'bank', 'atm', 'canteen', 'food court', 'stationery shop',
                'facilities', 'infrastructure', 'parking', 'solar panels',
                'green campus', 'rainwater harvesting', 'girls common room',
                'boys common room', 'placement hall', 'incubation center',
                'research center', 'smart classroom', 'digital library'
            ],
            'campus_comparison': [
                'difference between 62 and 128', 'which campus better',
                '62 vs 128', 'sector 62 vs sector 128', 'older campus', 'newer campus',
                'compare campuses', 'which campus is best'
            ],
            'campus_safety_facilities': [
                'disabled friendly', 'ramps', 'differently abled', 'accessibility'
            ],
            
            # ============================================
            # ADMISSIONS (37 questions)
            # ============================================
            'admission_process': [
                'how to get admission', 'admission process', 'apply for jiit',
                'application process', 'admission steps', 'how to apply',
                'registration process', 'counseling process', 'seat allotment',
                'admission procedure', 'join jiit'
            ],
            'jee_main': [
                'jee main', 'jee score', 'jee rank', 'accept jee', 'jee required',
                'jee advanced', 'jee main cutoff', 'jee main eligibility',
                'jee advanced required', 'is jee mandatory'
            ],
            'cutoff': [
                'cutoff', 'cut off', 'closing rank', 'opening rank',
                'jee cutoff', 'cse cutoff', 'it cutoff', 'ece cutoff',
                'biotechnology cutoff', 'civil cutoff', 'mechanical cutoff',
                'rank required', 'what rank', 'previous year cutoff',
                'branch wise cutoff', 'minimum rank'
            ],
            'eligibility': [
                'eligibility', 'eligible', 'criteria', 'qualification',
                'minimum percentage', 'pcm required', '10+2 marks',
                'academic requirement', 'age limit', 'age relaxation',
                'gap year', 'improvement exam', 'admission requirement',
                'qualifying exam', 'eligibility criteria for btech'
            ],
            'management_quota': [
                'direct admission', 'management quota', 'direct entry',
                'without jee', 'no jee', 'management seat', 'paid seat',
                'management quota fee', 'direct admission fee'
            ],
            'nri_admission': [
                'nri quota', 'foreign students', 'international students',
                'nri admission', 'foreign admission', 'overseas student',
                'nri seat', 'foreign national'
            ],
            'lateral_entry': [
                'lateral entry', 'diploma admission', 'direct second year',
                'diploma holder', 'lateral admission', 'diploma to btech'
            ],
            'documents': [
                'documents', 'documents required', 'certificates needed',
                'what documents', 'list of documents', 'marksheet',
                'transfer certificate', 'migration certificate', 'aadhar card',
                'passport photo', 'original documents', 'document list',
                'required documents for admission'
            ],
            'application_deadline': [
                'last date', 'deadline', 'application end date', 'closing date',
                'admission deadline', 'last day to apply', 'application start',
                'application timeline', 'admission timeline'
            ],
            'application_fee': [
                'application fee', 'registration fee', 'form fee',
                'application cost', 'how much to apply', 'application charges'
            ],
            'transfer_admission': [
                'transfer to jiit', 'change college', 'migration to jiit'
            ],
            'multiple_courses': [
                'apply for multiple courses', 'course preferences', 'multiple branch application'
            ],
            'cuet_admission': [
                'cuet', 'cuet exam', 'jiit accept cuet', 'cuet for btech'
            ],
            'reservation': [
                'reservation policy', 'reserved seats', 'sc st obc quota',
                'reservation for sc st', 'category reservation'
            ],
            
            # ============================================
            # FEE STRUCTURE (34 questions)
            # ============================================
            'tuition_fee': [
                'tuition fee', 'fee structure', 'fees', 'course fee',
                'btech fee', 'cse fee', 'it fee', 'ece fee', 'biotechnology fee',
                'civil fee', 'mechanical fee', 'annual fee', 'semester fee',
                'total fee', 'cost', 'price', 'fees for all branches',
                'btech total fee', 'program fee'
            ],
            'hostel_fee': [
                'hostel fee', 'mess fee', 'accommodation fee', 'room rent',
                'hostel charges', 'mess charges', 'food fee', 'hostel cost',
                'hostel total fee', 'accommodation cost'
            ],
            'one_time_fees': [
                'admission fee', 'caution deposit', 'security deposit',
                'one time fee', 'registration fee', 'library deposit',
                'one time charges', 'refundable deposit'
            ],
            'semester_breakdown': [
                'semester fee breakdown', 'fee components', 'fee split',
                'broken down fee', 'detailed fee structure'
            ],
            'payment_options': [
                'how to pay', 'payment method', 'pay fee', 'installment',
                'online payment', 'offline payment', 'upi', 'credit card',
                'debit card', 'net banking', 'demand draft', 'late fee',
                'payment deadline', 'fee payment procedure'
            ],
            'refund_policy': [
                'refund', 'fee refund', 'cancellation refund', 'withdrawal refund',
                'money back', 'refund policy', 'fee return', 'cancellation policy',
                'admission cancellation'
            ],
            'education_loan': [
                'education loan', 'student loan', 'bank loan', 'loan facility',
                'loan support', 'mou with bank', 'sbi loan', 'loan assistance'
            ],
            'fee_concession': [
                'fee concession', 'sc st concession', 'ews concession',
                'tuition fee waiver', 'scholarship adjustment'
            ],
            'nri_fee': [
                'nri fee structure', 'foreign student fee', 'international fee',
                'fee in usd for nri'
            ],
            'gst_fee': [
                'gst on fees', 'tax on fee', 'gst applicable'
            ],
            'fee_increase': [
                'fee increase every year', 'annual fee hike', 'fee revision'
            ],
            
            # ============================================
            # PLACEMENTS (34 questions)
            # ============================================
            'placement_stats': [
                'placement', 'placements', 'placement record', 'placement statistics',
                'average package', 'highest package', 'median package',
                'placement percentage', 'placement rate', 'salary',
                'overall placement', 'placement 2024', 'placement record 2024'
            ],
            'recruiting_companies': [
                'companies', 'recruiters', 'top recruiters', 'which companies',
                'visiting companies', 'amazon', 'microsoft', 'google', 'deloitte',
                'tcs', 'infosys', 'accenture', 'product companies',
                'mass recruiters', 'top employers', 'recruitment partners'
            ],
            'branch_wise_placement': [
                'cse placement', 'it placement', 'ece placement',
                'biotechnology placement', 'civil placement', 'mechanical placement',
                'core placement', 'branch placement', 'branch wise package',
                'which branch has best placement'
            ],
            'placement_process': [
                'placement process', 'recruitment process', 'campus drive',
                'placement eligibility', 'cgpa required', 'placement training',
                'placement cell', 'tnp cell', 'training and placement',
                'placement preparation', 'how to prepare for placements'
            ],
            'international_placement': [
                'international placement', 'abroad placement', 'foreign job',
                'usa placement', 'uk placement', 'germany placement', 'overseas placement'
            ],
            'off_campus': [
                'off campus', 'off-campus placement', 'external placement'
            ],
            'startup_placement': [
                'startups recruit', 'startup placements', 'product based startups'
            ],
            'ppo_info': [
                'ppo', 'pre placement offer', 'job from internship', 'pre-placement offer',
                'ppo from internship'
            ],
            'placement_brochure': [
                'placement brochure', 'placement report', 'placement document'
            ],
            
            # ============================================
            # HOSTEL (32 questions)
            # ============================================
            'hostel_info': [
                'hostel', 'accommodation', 'stay', 'living', 'hostel facility',
                'hostel life', 'hostel details', 'hostel review'
            ],
            'hostel_compulsory': [
                'hostel compulsory', 'mandatory hostel', 'compulsory accommodation',
                'hostel required', 'is hostel compulsory', 'must stay in hostel',
                'compulsory for first year'
            ],
            'room_sharing': [
                'room sharing', 'triple sharing', 'double sharing', 'single room',
                'room type', 'sharing basis', 'room allotment', 'room capacity'
            ],
            'hostel_timings': [
                'curfew', 'hostel timings', 'entry time', 'girls curfew',
                'boys curfew', 'late entry', 'outing', 'hostel rules',
                'hostel entry time', 'closing time'
            ],
            'hostel_food': [
                'mess food', 'food quality', 'vegetarian', 'non vegetarian',
                'mess menu', 'breakfast', 'lunch', 'dinner', 'food',
                'mess timing', 'meal schedule', 'jain food'
            ],
            'hostel_security': [
                'hostel security', 'safety', 'cctv', 'security guard',
                'biometric entry', 'safe hostel', 'secure', 'hostel safety'
            ],
            'hostel_leave': [
                'leave policy', 'weekend leave', 'hostel leave', 'vacation',
                'holidays', 'hostel closure', 'going home'
            ],
            'hostel_facilities': [
                'ac room', 'wifi', 'laundry', 'gym', 'common room',
                'study room', 'power backup', 'hot water', 'water purifier',
                'facilities in hostel', 'hostel amenities', 'room amenities'
            ],
            'hostel_visitors': [
                'visitors allowed', 'parents visit', 'guest room', 'visitor policy'
            ],
            'hostel_cooking': [
                'cooking in hostel', 'kitchen in hostel', 'cook food'
            ],
            'hostel_ac_timing': [
                'ac timing hostel', 'ac operational hours', 'central ac'
            ],
            'hostel_refund': [
                'hostel fee refund', 'hostel deposit refund'
            ],
            
            # ============================================
            # COURSES (35 questions)
            # ============================================
            'list_courses': [
                'courses available', 'list of courses', 'what courses',
                'programs offered', 'degrees offered', 'course list',
                'available courses', 'branches available', 'offered courses',
                'academic programs', 'course offerings'
            ],
            'btech_branches': [
                'btech branches', 'cse', 'it', 'ece', 'biotechnology',
                'civil', 'mechanical', 'btech specializations', 'engineering branches',
                'computer science', 'information technology', 'electronics'
            ],
            'postgraduate_courses': [
                'mtech', 'mba', 'mca', 'msc', 'pg courses', 'postgraduate',
                'masters degree', 'pg programs', 'mtech specialization',
                'mtech cse', 'mba specialization', 'pg admission'
            ],
            'undergraduate_courses': [
                'bba', 'bca', 'bsc', 'ug courses', 'bachelor degree',
                'bba program', 'bca program', 'bsc biotechnology', 'bsc computer science'
            ],
            'doctoral_courses': [
                'phd', 'doctorate', 'research program', 'doctoral program',
                'phd admission', 'phd eligibility', 'phd in engineering',
                'phd in science', 'phd in management'
            ],
            'course_duration': [
                'duration', 'how many years', 'course length', 'semesters',
                'years of study', 'course time', 'program duration'
            ],
            'cse_specialization': [
                'cse specialization', 'ai specialization', 'ml specialization',
                'data science', 'cyber security', 'cloud computing', 'iot',
                'artificial intelligence', 'machine learning', 'blockchain',
                'cse specializations available'
            ],
            'elective_courses': [
                'electives', 'choice of subjects', 'elective subjects',
                'open electives', 'department electives'
            ],
            'value_added_courses': [
                'certification courses', 'value added courses', 'additional certifications',
                'python certification', 'aws certification'
            ],
            'language_courses': [
                'foreign language', 'german', 'french', 'japanese', 'spanish',
                'language courses', 'learning languages'
            ],
            'credit_system': [
                'credit requirement', 'credits for graduation', 'credit system',
                'total credits', 'credit transfer', 'mooc credits'
            ],
            'internship_course': [
                'internship in course', 'industrial training', 'internship mandatory',
                'summer training', 'internship as part of curriculum'
            ],
            'project_course': [
                'projects in curriculum', 'major project', 'minor project',
                'project work', 'btech project'
            ],
            
            # ============================================
            # ATTENDANCE (15 questions)
            # ============================================
            'attendance_policy': [
                'attendance', 'attendance policy', 'attendance requirement',
                'minimum attendance', '75 percent', 'attendance rule',
                'attendance percentage', 'required attendance'
            ],
            'attendance_penalty': [
                'low attendance', 'attendance shortage', 'detained',
                'attendance consequences', 'attendance warning',
                'what happens if low attendance', 'attendance action'
            ],
            'attendance_condonation': [
                'condone attendance', 'medical certificate', 'attendance fine',
                'attendance relaxation', 'medical leave condonation'
            ],
            'attendance_check': [
                'check attendance', 'attendance view', 'how to check attendance'
            ],
            'biometric_attendance': [
                'biometric', 'fingerprint', 'biometric attendance',
                'biometric marking', 'attendance system'
            ],
            'proxy_attendance': [
                'proxy attendance', 'proxy marking', 'fake attendance'
            ],
            'online_attendance': [
                'online class attendance', 'digital attendance'
            ],
            
            # ============================================
            # SECURITY (19 questions)
            # ============================================
            'security_safety': [
                'security', 'safety', 'safe for girls', 'girl safety',
                'campus security', 'cctv', 'security guard', 'safe campus',
                'college security', 'campus safe'
            ],
            'anti_ragging': [
                'ragging', 'anti ragging', 'ragging policy', 'ragging complaint',
                'ragging helpline', 'ragging free', 'strict against ragging'
            ],
            'women_safety': [
                'women cell', 'harassment', 'posh committee', 'female safety',
                'women safety', 'girl safety', 'women protection'
            ],
            'emergency_protocol': [
                'emergency', 'fire safety', 'fire extinguisher', 'emergency exit',
                'medical emergency', 'ambulance', 'emergency response'
            ],
            'security_control': [
                'security control room', 'security room', 'control room'
            ],
            'identity_card': [
                'id card mandatory', 'identity card', 'college id'
            ],
            'grievance_cell': [
                'complaint box', 'grievance cell', 'student complaint'
            ],
            
            # ============================================
            # EXAMS (9 questions)
            # ============================================
            'exam_pattern': [
                'exam pattern', 'internal exam', 'external exam', 'weightage',
                'marking scheme', 'question pattern', 'exam structure',
                't1 exam', 't2 exam', 't3 exam', 'theory exam'
            ],
            'passing_criteria': [
                'passing marks', 'pass criteria', 'minimum marks', 'grace marks',
                'how to pass', 'passing requirement', 'clear exam'
            ],
            'lab_exams': [
                'lab evaluation', 'practical exam', 'lab exam', 'practical viva',
                'lab viva', 'practical marking'
            ],
            'evaluation_method': [
                'project evaluation', 'viva exam', 'internal assessment',
                'continuous evaluation', 'assessment method'
            ],
            
            # ============================================
            # SCHOLARSHIPS (20 questions)
            # ============================================
            'scholarship_info': [
                'scholarship', 'financial aid', 'fee waiver', 'merit scholarship',
                'need based scholarship', 'tuition waiver', 'scholarship programs'
            ],
            'jee_scholarship': [
                'jee rank scholarship', 'jee merit scholarship', 'rank scholarship',
                'scholarship based on jee rank', 'jee rank based waiver'
            ],
            'sports_scholarship': [
                'sports scholarship', 'sports quota', 'national player',
                'sports quota scholarship', 'sports achievement'
            ],
            'single_girl_scholarship': [
                'single girl child', 'girl child scholarship', 'single girl'
            ],
            'pwd_scholarship': [
                'pwd scholarship', 'disability scholarship', 'differently abled',
                'disability waiver'
            ],
            'scholarship_application': [
                'scholarship apply', 'scholarship process', 'scholarship deadline',
                'how to get scholarship', 'scholarship documents'
            ],
            'sc_st_scholarship': [
                'sc st scholarship', 'sc scholarship', 'st scholarship',
                'government scholarship', 'up government scholarship'
            ],
            'minority_scholarship': [
                'minority scholarship', 'scholarship for minority'
            ],
            'defense_scholarship': [
                'defense personnel scholarship', 'ward of defense'
            ],
            'scholarship_renewal': [
                'scholarship renewal', 'maintain scholarship', 'renew scholarship criteria'
            ],
            
            # ============================================
            # INTERNSHIPS (20 questions)
            # ============================================
            'internship_info': [
                'internship', 'intern', 'summer internship', 'winter internship',
                'internship compulsory', 'internship mandatory', 'internship requirement'
            ],
            'internship_stipend': [
                'stipend', 'paid internship', 'internship stipend', 'monthly stipend',
                'internship salary', 'how much stipend'
            ],
            'ppo': [
                'ppo', 'pre placement offer', 'job from internship', 'pre-placement offer'
            ],
            'internship_process': [
                'internship process', 'how to get internship', 'internship application',
                'internship assistance', 'placement cell internship'
            ],
            'international_internship': [
                'international internship', 'abroad internship', 'foreign internship'
            ],
            'internship_report': [
                'internship report', 'internship documentation', 'report submission'
            ],
            'virtual_internship': [
                'virtual internship', 'online internship', 'remote internship'
            ],
            'internship_in_family_business': [
                'family business internship', 'own family business'
            ],
            'internship_non_completion': [
                'internship not completed', 'failed internship', 'internship consequences'
            ],
            
            # ============================================
            # ERP PORTAL (15 questions)
            # ============================================
            'erp_portal': [
                'erp', 'student portal', 'login', 'erp login', 'jiit erp', 'erp portal'
            ],
            'erp_attendance': [
                'erp attendance', 'check attendance online', 'attendance on erp'
            ],
            'erp_result': [
                'erp result', 'check result online', 'exam result', 'result',
                'results on erp', 'view result'
            ],
            'erp_fee': [
                'erp fee payment', 'pay fee online', 'online fee payment',
                'pay through erp'
            ],
            'erp_timetable': [
                'timetable on erp', 'erp timetable', 'class schedule on erp'
            ],
            'erp_notices': [
                'notices on erp', 'college notices'
            ],
            'erp_mobile_app': [
                'erp app', 'mobile app', 'erp android app', 'erp ios app'
            ],
            'erp_password': [
                'erp password reset', 'forgot erp password', 'change erp password'
            ],
            
            # ============================================
            # CONTACT (15 questions)
            # ============================================
            'contact_info': [
                'contact', 'phone number', 'helpline', 'email', 'call',
                'contact number', 'admission contact', 'registry contact',
                'phone', 'mobile', 'reach college'
            ],
            'parent_helpline': [
                'parent helpline', 'parent contact', 'parents email'
            ],
            'official_website': [
                'website', 'official website', 'college website', 'admission portal'
            ],
            'admission_office': [
                'admission office contact', 'admission department', 'admission helpline'
            ],
            'placement_contact': [
                'placement cell contact', 'training and placement contact',
                'tnp contact'
            ],
            'hostel_contact': [
                'hostel office contact', 'hostel warden contact', 'hostel inquiry'
            ],
            'library_contact': [
                'library contact', 'library helpdesk'
            ],
            'it_helpdesk': [
                'it helpdesk', 'erp help', 'technical support'
            ],
            'women_cell_contact': [
                'women cell contact', 'women helpline'
            ],
            'anti_ragging_contact': [
                'anti ragging contact', 'ragging complaint number'
            ],
            'office_timings': [
                'office timings', 'college working hours', 'office hours'
            ],
            
            # ============================================
            # UNIFORM & DRESS CODE (15 questions)
            # ============================================
            'uniform_info': [
                'uniform', 'dress code', 'college uniform', 'what to wear',
                'uniform color', 'btech uniform', 'engineering uniform',
                'bba uniform', 'shirt color', 'pant color'
            ],
            'uniform_compulsory': [
                'uniform mandatory', 'uniform required daily', 'wear uniform'
            ],
            'footwear_allowed': [
                'slippers allowed', 'crocs allowed', 'sandals allowed',
                'proper shoes', 'footwear policy'
            ],
            'prohibited_items': [
                'smoking allowed', 'drinking allowed', 'vaping allowed',
                'alcohol policy', 'smoking ban'
            ],
            'tie_blazer': [
                'tie compulsory', 'blazer required', 'blazer in uniform'
            ],
            'sweater_uniform': [
                'sweater in uniform', 'winter uniform'
            ],
            
            # ============================================
            # VACATION & HOLIDAY POLICY (11 questions)
            # ============================================
            'vacation_policy': [
                'vacation', 'holidays', 'college vacation', 'academic break',
                'holi vacation', 'diwali vacation', 'winter break', 'summer break'
            ],
            'semester_vacation': [
                'after exam vacation', 'semester break', 'vacation after odd semester',
                'vacation after even semester', 'academic year end'
            ],
            'internship_vacation': [
                'internship during vacation', 'vacation internship'
            ],
            
            # ============================================
            # DAILY SCHEDULE (8 questions)
            # ============================================
            'daily_schedule': [
                'class timings', 'daily schedule', 'college timing',
                'lecture hours', 'class hours', 'what time college starts',
                'college end time'
            ],
            'saturday_schedule': [
                'saturday class', 'saturday timings', 'half day on saturday',
                'saturday working', 'saturday off'
            ],
            'weekly_schedule': [
                'weekly schedule', 'weekly routine', 'week schedule'
            ],
            'first_year_schedule': [
                'first year timings', '1st year schedule', 'freshman schedule'
            ],
            'third_year_schedule': [
                'third year timings', '3rd year schedule', 'senior schedule'
            ],
            
            # ============================================
            # ID CARD REQUIREMENTS (5 questions)
            # ============================================
            'id_card_info': [
                'id card', 'student id', 'college id', 'temporary id',
                'permanent id', 'id card importance'
            ],
            'id_card_requirement': [
                'id card mandatory', 'id card necessary', 'carry id card'
            ],
            'lost_id_card': [
                'lost id card', 'forgot id card', 'id card replacement'
            ],
            
            # ============================================
            # MINOR PROJECTS (14 questions)
            # ============================================
            'minor_project': [
                'minor project', 'minor 1', 'minor 2', 'project in college',
                'project work', 'project submission'
            ],
            'minor_project_group': [
                'minor project group', 'group formation', 'project team',
                'group project rules'
            ],
            'minor_project_evaluation': [
                'project evaluation', 'project viva', 'project presentation',
                'minor project report', 'project submission'
            ],
            'minor_project_credits': [
                'minor project credits', 'project weightage'
            ],
            
            # ============================================
            # SECTOR 128 SPECIFIC (11 questions)
            # ============================================
            'sector_128_info': [
                'sector 128 campus details', 'sector 128 location',
                'sector 128 college', 'jiit 128', '128 campus'
            ],
            'sector_128_facilities': [
                'sector 128 mess', 'sector 128 facilities', '128 campus mess'
            ],
            'sector_128_rules': [
                'sector 128 rules', '128 campus rules', 'rules in 128'
            ],
            'sector_128_teachers': [
                'sector 128 teachers', 'faculty at 128', '128 campus teachers'
            ],
            
            # ============================================
            # GENERAL SHORT QUERIES MAPPING
            # ============================================
            'hostel_room': [
                'ac room', 'non ac room', 'room type hostel'
            ],
            'transport_facility': [
                'college bus', 'bus service', 'college transport'
            ],
            'college_fest': [
                'fest', 'cultural fest', 'annual fest', 'college fest'
            ]
        }
        
        # ============================================
        # SHORT QUERY MAPPING (Single words/phrases)
        # ============================================
        
        self.short_query_map = {
            # Fee related
            "fee": "fee structure",
            "fees": "fee structure",
            "fees structure": "fee structure",
            "tuition": "tuition fee",
            "cost": "tuition fee",
            "price": "tuition fee",
            "amount": "tuition fee",
            
            # Hostel related
            "hostel": "hostel information",
            "room": "room sharing",
            "mess": "hostel food",
            "food": "hostel food",
            "curfew": "hostel timings",
            "ac": "hostel ac",
            "ac room": "hostel ac",
            
            # Placement related
            "placement": "placement statistics",
            "package": "placement stats",
            "salary": "placement stats",
            "job": "placement stats",
            "recruiter": "recruiting companies",
            "company": "recruiting companies",
            
            # Admission related
            "cutoff": "cutoff rank",
            "rank": "cutoff rank",
            "admission": "admission process",
            "apply": "admission process",
            "eligibility": "eligibility criteria",
            "form": "application form",
            "last date": "application deadline",
            
            # Campus related
            "location": "campus address",
            "address": "campus address",
            "campus": "campus info",
            "library": "campus facilities",
            "sports": "campus facilities",
            "gym": "campus facilities",
            "canteen": "canteen facilities",
            "wifi": "campus wifi",
            "metro": "nearest metro",
            "transport": "campus connectivity",
            
            # Security
            "security": "campus security",
            "safety": "campus security",
            "ragging": "anti ragging",
            
            # Courses
            "courses": "courses available",
            "branches": "btech branches",
            "cse": "btech branches",
            "it": "btech branches",
            "ece": "btech branches",
            "mechanical": "btech branches",
            "civil": "btech branches",
            "biotech": "btech branches",
            "mtech": "postgraduate courses",
            "mba": "postgraduate courses",
            "phd": "doctoral courses",
            
            # Attendance
            "attendance": "attendance policy",
            
            # Scholarship
            "scholarship": "scholarship programs",
            
            # Internship
            "internship": "internship details",
            "stipend": "internship stipend",
            
            # ERP
            "erp": "jiit erp",
            "result": "erp result",
            "login": "erp login",
            
            # Contact
            "contact": "contact number",
            "phone": "contact number",
            "email": "contact info",
            "website": "official website",
            
            # Documents
            "documents": "documents required",
            
            # Exams
            "exam": "exam pattern",
            "passing marks": "passing criteria",
            
            # Other
            "uniform": "uniform info",
            "holiday": "vacation policy",
            "vacation": "vacation policy",
            "timetable": "daily schedule",
            "schedule": "daily schedule",
            "id card": "id card info",
            "project": "minor project"
        }
        
        # ============================================
        # TYPO CORRECTIONS        # ============================================
        
        self.typo_corrections = {
            "cutoof": "cutoff",
            "cutt off": "cutoff",
            "adress": "address",
            "locaton": "location",
            "feestructure": "fee structure",
            "feestructure": "fee structure",
            "eligiblity": "eligibility",
            "criterias": "criteria",
            "qualifation": "qualification",
            "percent": "percentage",
            "hostle": "hostel",
            "hostal": "hostel",
            "scholorship": "scholarship",
            "plaement": "placement",
            "atendance": "attendance",
            "documnts": "documents",
            "colg": "college",
            "univ": "university",
            "internship": "internship details",
            "intership": "internship",
            "intenship": "internship",
            "accomodation": "accommodation",
            "merory": "nearby metro",
            "phot": "phone",
            "carb": "career",
            "scollarship": "scholarship",
            "joinee": "jee",
            "mains": "jee main",
            "fees structure": "fee structure",
            "pakage": "package",
            "pacakge": "package"
        }
    
    def normalize_query(self, query: str) -> str:
        """
        Normalize query by fixing typos and expanding short queries
        
        Args:
            query: Raw user query
            
        Returns:
            Normalized query string
        """
        query_lower = query.lower().strip()
        
        # Fix typos
        for wrong, correct in self.typo_corrections.items():
            if wrong in query_lower:
                query_lower = query_lower.replace(wrong, correct)
        
        # Handle short queries (single word or short phrase)
        if query_lower in self.short_query_map:
            expanded = self.short_query_map[query_lower]
            print(f"   📝 Short query expanded: '{query}' → '{expanded}'")
            return expanded
        
        return query_lower
    
    def detect_intent(self, query: str, threshold: float = 0.3) -> Dict[str, Any]:
        """
        Detect intent from user query
        
        Args:
            query: User's question
            threshold: Minimum confidence threshold (0-1)
            
        Returns:
            Dictionary with intent, confidence, and matched category
        """
        query_lower = query.lower().strip()
        
        # Check short query map first
        if query_lower in self.short_query_map:
            expanded = self.short_query_map[query_lower]
            intent_name = self._get_intent_from_expanded(expanded)
            if intent_name:
                return {
                    'intent': intent_name,
                    'confidence': 0.85,
                    'original_query': query,
                    'normalized': expanded
                }
        
        # Find best matching intent
        best_intent = None
        best_score = 0
        matched_keyword = None
        
        for intent, keywords in self.intent_keywords.items():
            for keyword in keywords:
                if keyword in query_lower:
                    # Score based on keyword length (longer keywords = more specific)
                    score = len(keyword) / len(query_lower) if len(query_lower) > 0 else 0
                    score = min(score + 1.5, 3)  # Base score 1.5, bonus for longer keywords
                    
                    if score > best_score:
                        best_score = score
                        best_intent = intent
                        matched_keyword = keyword
        
        # Calculate confidence (0-1 scale)
        confidence = min(best_score / 5, 0.95) if best_score > 0 else 0
        
        # Use threshold
        if confidence < threshold:
            return {
                'intent': 'general',
                'confidence': confidence,
                'original_query': query,
                'matched_keyword': matched_keyword,
                'suggestion': 'Please be more specific about your question'
            }
        
        return {
            'intent': best_intent,
            'confidence': round(confidence, 2),
            'original_query': query,
            'matched_keyword': matched_keyword
        }
    
    def _get_intent_from_expanded(self, expanded_query: str) -> Optional[str]:
        """Get intent name from expanded query"""
        for intent, keywords in self.intent_keywords.items():
            for keyword in keywords:
                if keyword in expanded_query:
                    return intent
        return None
    
    def get_quick_answer(self, query: str, quick_answers: Dict) -> Optional[Dict]:
        """
        Check if query matches a quick answer intent
        
        Args:
            query: User's question
            quick_answers: Dictionary of quick answers
            
        Returns:
            Answer dictionary if found, None otherwise
        """
        # Normalize the query
        normalized = self.normalize_query(query)
        
        # Check direct key match
        for key, answer in quick_answers.items():
            if key in normalized:
                if isinstance(answer, dict):
                    return answer
                else:
                    return {'answer': answer, 'confidence': 0.85}
        
        # Check intent-based matching
        intent_result = self.detect_intent(query, threshold=0.3)
        
        if intent_result['intent'] in quick_answers:
            quick_answer = quick_answers[intent_result['intent']]
            if isinstance(quick_answer, dict):
                return quick_answer
            else:
                return {'answer': quick_answer, 'confidence': 0.85}
        
        return None
    
    def get_intent_category(self, intent: str) -> str:
        """
        Get the JSON database category for an intent
        
        Args:
            intent: Intent name
            
        Returns:
            Category name for the database
        """
        category_map = {
            # Introduction
            'college_info': 'jiit_introduction',
            'recognition': 'jiit_introduction',
            'ranking': 'jiit_introduction',
            'student_faculty': 'jiit_introduction',
            'international_recognition': 'jiit_introduction',
            'general_info': 'jiit_general_qa',
            
            # Campuses
            'campus_info': 'jiit_campuses',
            'campus_address': 'jiit_campuses',
            'campus_connectivity': 'jiit_campuses',
            'campus_facilities': 'jiit_campuses',
            'campus_comparison': 'jiit_campuses',
            'campus_safety_facilities': 'jiit_campuses',
            
            # Admissions
            'admission_process': 'jiit_admissions',
            'jee_main': 'jiit_admissions',
            'cutoff': 'jiit_admissions',
            'eligibility': 'jiit_admissions',
            'management_quota': 'jiit_admissions',
            'nri_admission': 'jiit_admissions',
            'lateral_entry': 'jiit_admissions',
            'documents': 'jiit_admissions',
            'application_deadline': 'jiit_admissions',
            'application_fee': 'jiit_admissions',
            'transfer_admission': 'jiit_admissions',
            'multiple_courses': 'jiit_admissions',
            'cuet_admission': 'jiit_admissions',
            'reservation': 'jiit_admissions',
            
            # Fee Structure
            'tuition_fee': 'jiit_fee_structure',
            'hostel_fee': 'jiit_fee_structure',
            'one_time_fees': 'jiit_fee_structure',
            'semester_breakdown': 'jiit_fee_structure',
            'payment_options': 'jiit_fee_structure',
            'refund_policy': 'jiit_fee_structure',
            'education_loan': 'jiit_fee_structure',
            'fee_concession': 'jiit_fee_structure',
            'nri_fee': 'jiit_fee_structure',
            'gst_fee': 'jiit_fee_structure',
            'fee_increase': 'jiit_fee_structure',
            
            # Placements
            'placement_stats': 'jiit_placement',
            'recruiting_companies': 'jiit_placement',
            'branch_wise_placement': 'jiit_placement',
            'placement_process': 'jiit_placement',
            'international_placement': 'jiit_placement',
            'off_campus': 'jiit_placement',
            'startup_placement': 'jiit_placement',
            'ppo_info': 'jiit_placement',
            'placement_brochure': 'jiit_placement',
            
            # Hostel
            'hostel_info': 'jiit_hostel',
            'hostel_compulsory': 'jiit_hostel',
            'room_sharing': 'jiit_hostel',
            'hostel_timings': 'jiit_hostel',
            'hostel_food': 'jiit_hostel',
            'hostel_security': 'jiit_hostel',
            'hostel_leave': 'jiit_hostel',
            'hostel_facilities': 'jiit_hostel',
            'hostel_visitors': 'jiit_hostel',
            'hostel_cooking': 'jiit_hostel',
            'hostel_ac_timing': 'jiit_hostel',
            'hostel_refund': 'jiit_hostel',
            'hostel_room': 'jiit_hostel',
            
            # Courses
            'list_courses': 'jiit_courses',
            'btech_branches': 'jiit_courses',
            'postgraduate_courses': 'jiit_courses',
            'undergraduate_courses': 'jiit_courses',
            'doctoral_courses': 'jiit_courses',
            'course_duration': 'jiit_courses',
            'cse_specialization': 'jiit_courses',
            'elective_courses': 'jiit_courses',
            'value_added_courses': 'jiit_courses',
            'language_courses': 'jiit_courses',
            'credit_system': 'jiit_courses',
            'internship_course': 'jiit_courses',
            'project_course': 'jiit_courses',
            
            # Attendance
            'attendance_policy': 'jiit_attendance',
            'attendance_penalty': 'jiit_attendance',
            'attendance_condonation': 'jiit_attendance',
            'attendance_check': 'jiit_attendance',
            'biometric_attendance': 'jiit_attendance',
            'proxy_attendance': 'jiit_attendance',
            'online_attendance': 'jiit_attendance',
            
            # Security
            'security_safety': 'jiit_security',
            'anti_ragging': 'jiit_security',
            'women_safety': 'jiit_security',
            'emergency_protocol': 'jiit_security',
            'security_control': 'jiit_security',
            'identity_card': 'jiit_security',
            'grievance_cell': 'jiit_security',
            
            # Exams
            'exam_pattern': 'jiit_exams',
            'passing_criteria': 'jiit_exams',
            'lab_exams': 'jiit_exams',
            'evaluation_method': 'jiit_exams',
            
            # Scholarships
            'scholarship_info': 'jiit_scholarships',
            'jee_scholarship': 'jiit_scholarships',
            'sports_scholarship': 'jiit_scholarships',
            'single_girl_scholarship': 'jiit_scholarships',
            'pwd_scholarship': 'jiit_scholarships',
            'scholarship_application': 'jiit_scholarships',
            'sc_st_scholarship': 'jiit_scholarships',
            'minority_scholarship': 'jiit_scholarships',
            'defense_scholarship': 'jiit_scholarships',
            'scholarship_renewal': 'jiit_scholarships',
            
            # Internships
            'internship_info': 'jiit_internships',
            'internship_stipend': 'jiit_internships',
            'ppo': 'jiit_internships',
            'internship_process': 'jiit_internships',
            'international_internship': 'jiit_internships',
            'internship_report': 'jiit_internships',
            'virtual_internship': 'jiit_internships',
            'internship_in_family_business': 'jiit_internships',
            'internship_non_completion': 'jiit_internships',
            
            # ERP
            'erp_portal': 'jiit_erp',
            'erp_attendance': 'jiit_erp',
            'erp_result': 'jiit_erp',
            'erp_fee': 'jiit_erp',
            'erp_timetable': 'jiit_erp',
            'erp_notices': 'jiit_erp',
            'erp_mobile_app': 'jiit_erp',
            'erp_password': 'jiit_erp',
            
            # Contact
            'contact_info': 'jiit_contact',
            'parent_helpline': 'jiit_contact',
            'official_website': 'jiit_contact',
            'admission_office': 'jiit_contact',
            'placement_contact': 'jiit_contact',
            'hostel_contact': 'jiit_contact',
            'library_contact': 'jiit_contact',
            'it_helpdesk': 'jiit_contact',
            'women_cell_contact': 'jiit_contact',
            'anti_ragging_contact': 'jiit_contact',
            'office_timings': 'jiit_contact',
            
            # Uniform
            'uniform_info': 'jiit_uniform',
            'uniform_compulsory': 'jiit_uniform',
            'footwear_allowed': 'jiit_uniform',
            'prohibited_items': 'jiit_uniform',
            'tie_blazer': 'jiit_uniform',
            'sweater_uniform': 'jiit_uniform',
            
            # Vacation
            'vacation_policy': 'jiit_vacation_policy',
            'semester_vacation': 'jiit_vacation_policy',
            'internship_vacation': 'jiit_vacation_policy',
            
            # Daily Schedule
            'daily_schedule': 'jiit_workday',
            'saturday_schedule': 'jiit_workday',
            'weekly_schedule': 'jiit_workday',
            'first_year_schedule': 'jiit_workday',
            'third_year_schedule': 'jiit_workday',
            
            # ID Card
            'id_card_info': 'jiit_requirements',
            'id_card_requirement': 'jiit_requirements',
            'lost_id_card': 'jiit_requirements',
            
            # Minor Project
            'minor_project': 'jiit_minor',
            'minor_project_group': 'jiit_minor',
            'minor_project_evaluation': 'jiit_minor',
            'minor_project_credits': 'jiit_minor',
            
            # Sector 128
            'sector_128_info': 'jiit_sector_128',
            'sector_128_facilities': 'jiit_sector_128',
            'sector_128_rules': 'jiit_sector_128',
            'sector_128_teachers': 'jiit_sector_128',
            
            # Transport
            'transport_facility': 'jiit_campuses',
            'college_fest': 'jiit_general_qa'
        }
        
        return category_map.get(intent, 'jiit_introduction')
    
    def get_all_intents(self) -> List[str]:
        """Get list of all available intents"""
        return list(self.intent_keywords.keys())
    
    def get_intent_description(self, intent: str) -> str:
        """Get a human-readable description of an intent"""
        descriptions = {
            'college_info': "General information about JIIT (establishment, ownership, type, vision, mission)",
            'recognition': "UGC, AICTE approvals and NAAC accreditation status",
            'ranking': "NIRF ranking, reputation, and tier classification",
            'student_faculty': "Student and faculty strength numbers",
            'campus_address': "Location, address, pin code of JIIT campuses",
            'campus_connectivity': "Nearest metro, transport options to reach college",
            'campus_facilities': "Library, WiFi, sports, gym, canteen, medical facilities",
            'cutoff': "JEE Main cutoff ranks for various branches",
            'eligibility': "Eligibility criteria for admission (percentage, age, gap year)",
            'admission_process': "Step-by-step admission process and counseling",
            'tuition_fee': "Fee structure for BTech, MTech, MBA, MCA programs",
            'hostel_fee': "Hostel and mess fee structure",
            'placement_stats': "Placement statistics, average/highest packages",
            'recruiting_companies': "Companies that visit for placements",
            'branch_wise_placement': "Branch-specific placement data",
            'hostel_info': "Hostel facilities, rules, and regulations",
            'hostel_compulsory': "Mandatory hostel policy for first year students",
            'room_sharing': "Room sharing types (triple, double, single)",
            'hostel_timings': "Curfew timings for boys and girls",
            'hostel_food': "Mess food quality, menu, vegetarian/non-veg options",
            'attendance_policy': "Minimum attendance requirement (75%)",
            'security_safety': "Campus security, CCTV, guards, safety measures",
            'anti_ragging': "Anti-ragging policy and helpline",
            'exam_pattern': "T1, T2, T3 exam pattern and marking scheme",
            'scholarship_info': "Scholarship opportunities and eligibility",
            'internship_info': "Summer/winter internship details and process",
            'erp_portal': "ERP portal login and features",
            'contact_info': "Contact numbers, email addresses, helplines",
            'uniform_info': "College uniform dress code",
            'vacation_policy': "Holi, Diwali, semester break vacations",
            'daily_schedule': "Daily class timings and schedule",
            'minor_project': "Minor project requirements and evaluation",
            'sector_128_info': "JIIT Sector 128 campus specific information"
        }
        return descriptions.get(intent, "Information about " + intent.replace('_', ' '))
    
    def print_intent_summary(self):
        """Print summary of all intents for debugging"""
        print("\n" + "="*60)
        print("📊 INTENT DETECTOR SUMMARY")
        print("="*60)
        print(f"Total Intents: {len(self.intent_keywords)}")
        print(f"Total Keywords: {sum(len(kw) for kw in self.intent_keywords.values())}")
        print(f"Short Query Mappings: {len(self.short_query_map)}")
        print(f"Typo Corrections: {len(self.typo_corrections)}")
        print(f"Database Categories: {len(set(self.get_intent_category(i) for i in self.get_all_intents()))}")
        print("="*60)
        
        # Group by category
        print("\n📁 Intent Distribution by Category:")
        category_count = {}
        for intent in self.get_all_intents():
            category = self.get_intent_category(intent)
            category_count[category] = category_count.get(category, 0) + 1
        
        for category, count in sorted(category_count.items()):
            print(f"   • {category}: {count} intents")


# ============================================
# For testing the IntentDetector
# ============================================

if __name__ == "__main__":
    print("Testing Intent Detector...")
    print("-" * 40)
    
    # Create instance
    detector = IntentDetector()
    
    # Print summary
    detector.print_intent_summary()
    
    # Comprehensive test queries covering all categories
    test_queries = [
        # Introduction
        "What is JIIT?",
        "Is JIIT UGC approved?",
        "What is the NIRF ranking?",
        "How many students are there?",
        
        # Campus
        "Where is JIIT located?",
        "Nearest metro to JIIT 62",
        "Does JIIT have Wi-Fi?",
        "Difference between 62 and 128",
        
        # Admissions
        "How to get admission in JIIT?",
        "What is JEE cutoff for CSE?",
        "Is direct admission possible?",
        "Age limit for BTech?",
        
        # Fee
        "What is the fee of BTech?",
        "Hostel fee per semester?",
        "Is fee refundable?",
        "Education loan available?",
        
        # Placements
        "Average package for CSE?",
        "Which companies visit?",
        "What is placement percentage?",
        
        # Hostel
        "Is hostel compulsory?",
        "Girls curfew timing?",
        "Mess food quality?",
        "Single room available?",
        
        # Courses
        "What BTech branches?",
        "Does JIIT offer MTech?",
        "CSE specializations?",
        "Does JIIT have PhD?",
        
        # Attendance
        "Attendance requirement?",
        "Low attendance consequences?",
        
        # Security
        "Is JIIT safe for girls?",
        "Anti-ragging helpline?",
        
        # Exams
        "T1 T2 T3 exam pattern?",
        "Passing marks required?",
        
        # Scholarships
        "Scholarship for JEE rank?",
        "Sports scholarship available?",
        
        # Internships
        "Is internship compulsory?",
        "Average stipend?",
        
        # ERP
        "How to login to ERP?",
        "How to check result?",
        
        # Contact
        "Admission office number?",
        "JIIT email address?",
        
        # Uniform
        "What is the uniform?",
        "Are slippers allowed?",
        
        # Vacation
        "Holi vacation duration?",
        "Summer break length?",
        
        # Daily Schedule
        "Class timings?",
        "Saturday classes?",
        
        # ID Card
        "Is ID card mandatory?",
        
        # Minor Project
        "What is minor project?",
        "Group formation rules?",
        
        # Sector 128
        "What is Sector 128 campus?",
        "Sector 128 mess cost?"
    ]
    
    print("\n🧪 Comprehensive Test Results:")
    print("-" * 40)
    
    for query in test_queries[:10]:  # Show first 10 for brevity
        result = detector.detect_intent(query)
        category = detector.get_intent_category(result['intent'])
        print(f"Q: {query}")
        print(f"Intent: {result['intent']} (Confidence: {result['confidence']:.2%})")
        print(f"Category: {category}")
        if result.get('matched_keyword'):
            print(f"Matched: '{result['matched_keyword']}'")
        print("-" * 40)
    
    print("\n✅ Intent Detector update complete!")
    print(f"Coverage: {len(detector.get_all_intents())} intents mapped to {len(set(detector.get_intent_category(i) for i in detector.get_all_intents()))} database categories")