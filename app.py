"""
Author: Ankur Shukla
Description: Automated Excel skill assessment
"""

import streamlit as st
import json
from datetime import datetime
from typing import TypedDict, List, Dict, Literal
from langgraph.graph import StateGraph, END
from openai import OpenAI
import os


# STATE DEFINITION
class InterviewState(TypedDict):
    """State for the interview workflow"""
    # Candidate info
    candidate_name: str
    candidate_role: str
    start_time: str
    
    # Interview progress
    intro_done: bool
    questions_asked: List[Dict]
    answers: List[str]
    evaluations: List[Dict]
    current_score: float
    difficulty_level: str
    stop_requested: bool
    
    # Current interaction
    current_question: str
    current_question_type: str
    question_count: int
    
    # Final output
    feedback_report: Dict
    
    # Workflow control
    next_action: str
    conversation_history: List[Dict]


# ============================================================================
# ROLE-SPECIFIC CONFIGURATIONS
# ============================================================================

ROLE_WEIGHTS = {
    "Data Analyst": {
        "formulas": 0.25,
        "data_analysis": 0.35,
        "data_cleaning": 0.25,
        "automation": 0.15
    },
    "Financial Analyst": {
        "formulas": 0.35,
        "data_analysis": 0.30,
        "data_cleaning": 0.20,
        "automation": 0.15
    },
    "Business Analyst": {
        "formulas": 0.20,
        "data_analysis": 0.35,
        "data_cleaning": 0.25,
        "automation": 0.20
    },
    "Operations Analyst": {
        "formulas": 0.25,
        "data_analysis": 0.30,
        "data_cleaning": 0.30,
        "automation": 0.15
    }
}

COMPETENCY_AREAS = ["formulas", "data_analysis", "data_cleaning", "automation"]


# OPENAI LLM INTEGRATION
class OpenAIInterviewer:
    """OpenAI-powered interviewer for question generation and evaluation"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key)
        self.model = "gpt-4o-mini"  
    
    def generate_intro_question(self, question_number: int, candidate_role: str) -> str:
        """Generate warm-up introduction questions"""
        prompt = f"""You are conducting a technical Excel interview for a {candidate_role} position.

Generate an introductory warm-up question (question #{question_number} of 3) to assess:
- The candidate's overall Excel experience
- Their confidence level with Excel
- Types of Excel tasks they've performed
- Their familiarity with advanced features

Make the question conversational, friendly, and encouraging. Keep it concise (1-2 sentences).
Return ONLY the question text, nothing else."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=150
        )
        
        return response.choices[0].message.content.strip()
    
    def generate_technical_question(
        self, 
        competency: str, 
        difficulty: str, 
        candidate_role: str,
        previous_qa: List[Dict] = None
    ) -> str:
        """Generate technical Excel questions using OpenAI"""
        
        competency_descriptions = {
            "formulas": "Excel formulas and functions (VLOOKUP, INDEX-MATCH, SUMIF, IF statements, array formulas, etc.)",
            "data_analysis": "Data analysis techniques (pivot tables, charts, conditional formatting, what-if analysis, Goal Seek, etc.)",
            "data_cleaning": "Data cleaning and preparation (removing duplicates, text functions, data validation, splitting columns, etc.)",
            "automation": "Automation and VBA (macros, VBA scripting, event-driven programming, user forms, etc.)"
        }
        
        difficulty_descriptions = {
            "easy": "Basic level - fundamental concepts and common use cases",
            "medium": "Intermediate level - practical scenarios requiring multiple steps or combined techniques",
            "hard": "Advanced level - complex scenarios, optimization, or advanced features"
        }
        
        context = ""
        if previous_qa:
            recent_qa = previous_qa[-2:]  # Last 2 Q&A pairs
            context = "\n\nPrevious questions asked:\n"
            for qa in recent_qa:
                context += f"- {qa['question']}\n"
            context += "\nEnsure the new question is different and doesn't repeat concepts."
        
        prompt = f"""You are conducting a technical Excel interview for a {candidate_role} position.

Generate a {difficulty} difficulty question about: {competency_descriptions[competency]}

Requirements:
- Difficulty level: {difficulty_descriptions[difficulty]}
- Make it practical and scenario-based (e.g., "How would you...", "Explain how to...")
- Ensure it tests real-world Excel skills relevant to a {candidate_role}
- Keep the question clear and concise (2-3 sentences maximum)
- Focus on testing understanding and practical application, not just definitions
{context}

Return ONLY the question text, nothing else."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=200
        )
        
        return response.choices[0].message.content.strip()
    
    def evaluate_answer(
        self, 
        question: str, 
        answer: str, 
        question_type: str,
        difficulty: str,
        candidate_role: str
    ) -> Dict:
        """Evaluate candidate's answer using OpenAI"""
        
        evaluation_prompt = f"""You are an expert Excel interviewer evaluating a candidate's answer for a {candidate_role} position.

QUESTION TYPE: {question_type}
DIFFICULTY: {difficulty}
QUESTION: {question}

CANDIDATE'S ANSWER:
{answer}

Evaluate this answer on the following criteria:
1. **Correctness**: Is the answer technically accurate?
2. **Completeness**: Does it cover all relevant aspects?
3. **Clarity**: Is the explanation clear and well-structured?
4. **Practical Knowledge**: Does it show real-world understanding?

Provide your evaluation in the following JSON format:
{{
    "score": <float between 0.0 and 5.0>,
    "correctness": <float 0-5>,
    "completeness": <float 0-5>,
    "clarity": <float 0-5>,
    "practical_knowledge": <float 0-5>,
    "strengths": ["strength 1", "strength 2"],
    "weaknesses": ["weakness 1", "weakness 2"],
    "feedback": "<2-3 sentences of constructive feedback>",
    "improvement_tips": "<1-2 specific suggestions for improvement>"
}}

Be fair but rigorous. A score of 3.0 means adequate, 4.0 means good, 5.0 means excellent.
Return ONLY valid JSON, no additional text."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": evaluation_prompt}],
            temperature=0.3,
            max_tokens=500
        )
        
        try:
            evaluation = json.loads(response.choices[0].message.content.strip())
            return evaluation
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            return {
                "score": 2.5,
                "correctness": 2.5,
                "completeness": 2.5,
                "clarity": 2.5,
                "practical_knowledge": 2.5,
                "strengths": ["Response provided"],
                "weaknesses": ["Needs more detail"],
                "feedback": "Please provide more detailed explanations in your answers.",
                "improvement_tips": "Focus on explaining both the 'how' and 'why' of Excel features."
            }
    
    def generate_final_report(self, state: InterviewState) -> Dict:
        """Generate comprehensive final report using OpenAI"""
        
        # Prepare evaluation summary
        eval_summary = []
        for i, eval_data in enumerate(state["evaluations"], 1):
            eval_summary.append(f"""
Question {i} ({eval_data['question_type']} - {eval_data.get('difficulty', 'N/A')}):
Q: {eval_data['question']}
A: {eval_data['answer'][:200]}...
Score: {eval_data['score']}/5.0
Feedback: {eval_data['feedback']}
""")
        
        eval_text = "\n".join(eval_summary)
        
        report_prompt = f"""You are an expert HR analyst preparing a final interview report.

CANDIDATE: {state['candidate_name']}
ROLE: {state['candidate_role']}
QUESTIONS ANSWERED: {len(state['evaluations'])}
AVERAGE SCORE: {state['current_score']:.2f}/5.0

EVALUATION SUMMARY:
{eval_text}

Generate a comprehensive final report in JSON format:
{{
    "overall_assessment": "<3-4 sentences summarizing overall performance>",
    "key_strengths": ["strength 1", "strength 2", "strength 3"],
    "areas_for_improvement": ["area 1", "area 2", "area 3"],
    "recommendation": "<Recommended/Borderline/Not Recommended>",
    "hiring_confidence": "<High/Medium/Low>",
    "next_steps": ["suggestion 1", "suggestion 2"],
    "summary_score_interpretation": "<2-3 sentences explaining what the score means>"
}}

Base the recommendation on:
- 4.0+ average score = Recommended (High confidence)
- 3.0-3.9 average score = Borderline (Medium confidence)
- Below 3.0 = Not Recommended (Low confidence)

Be professional, constructive, and specific. Return ONLY valid JSON."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": report_prompt}],
            temperature=0.5,
            max_tokens=800
        )
        
        try:
            report = json.loads(response.choices[0].message.content.strip())
            return report
        except json.JSONDecodeError:
            return {
                "overall_assessment": "The candidate demonstrated variable Excel skills during the interview.",
                "key_strengths": ["Engagement with questions", "Willingness to explain approaches"],
                "areas_for_improvement": ["Technical depth", "Practical examples", "Advanced features"],
                "recommendation": "Borderline" if state['current_score'] >= 3.0 else "Not Recommended",
                "hiring_confidence": "Medium" if state['current_score'] >= 3.0 else "Low",
                "next_steps": ["Additional technical assessment recommended", "Consider training program"],
                "summary_score_interpretation": f"Average score of {state['current_score']:.2f}/5.0 indicates room for improvement."
            }



# LANGGRAPH AGENT NODES


def intro_agent(state: InterviewState) -> InterviewState:
    """Introduction agent - asks warm-up questions"""
    interviewer = st.session_state.get("interviewer")
    
    if not state["intro_done"]:
        intro_count = sum(1 for q in state["questions_asked"] if q.get("type") == "intro")
        
        # Generate intro question using OpenAI
        question = interviewer.generate_intro_question(
            question_number=intro_count + 1,
            candidate_role=state["candidate_role"]
        )
        
        state["current_question"] = question
        state["current_question_type"] = "intro"
        state["next_action"] = "collect_answer"
    else:
        state["next_action"] = "generate_technical"
    
    return state


def question_generator(state: InterviewState) -> InterviewState:
    """Generate technical questions using OpenAI"""
    interviewer = st.session_state.get("interviewer")
    
    # Determine which competency to test
    technical_count = sum(1 for q in state["questions_asked"] if q.get("type") != "intro")
    competency = COMPETENCY_AREAS[technical_count % len(COMPETENCY_AREAS)]
    
    # Get previous Q&A for context
    previous_qa = [
        {"question": q["question"], "answer": a} 
        for q, a in zip(state["questions_asked"][-3:], state["answers"][-3:])
    ]
    
    # Generate question using OpenAI
    question = interviewer.generate_technical_question(
        competency=competency,
        difficulty=state["difficulty_level"],
        candidate_role=state["candidate_role"],
        previous_qa=previous_qa if previous_qa else None
    )
    
    state["current_question"] = question
    state["current_question_type"] = competency
    state["next_action"] = "collect_answer"
    
    return state


def evaluation_agent(state: InterviewState) -> InterviewState:
    """Evaluate answers using OpenAI"""
    if not state["answers"]:
        return state
    
    interviewer = st.session_state.get("interviewer")
    
    last_answer = state["answers"][-1]
    last_question = state["questions_asked"][-1]
    
    # Evaluate using OpenAI
    evaluation = interviewer.evaluate_answer(
        question=last_question["question"],
        answer=last_answer,
        question_type=last_question["type"],
        difficulty=last_question.get("difficulty", state["difficulty_level"]),
        candidate_role=state["candidate_role"]
    )
    
    # Add metadata
    evaluation.update({
        "question": last_question["question"],
        "question_type": last_question["type"],
        "difficulty": last_question.get("difficulty", state["difficulty_level"]),
        "answer": last_answer,
        "timestamp": datetime.now().isoformat()
    })
    
    state["evaluations"].append(evaluation)
    
    # Update running score
    all_scores = [e["score"] for e in state["evaluations"] if e.get("score")]
    state["current_score"] = sum(all_scores) / len(all_scores) if all_scores else 0.0
    
    # Adaptive difficulty adjustment
    recent_scores = [e["score"] for e in state["evaluations"][-3:] if e.get("score")]
    if recent_scores:
        avg_recent = sum(recent_scores) / len(recent_scores)
        
        if avg_recent >= 4.0 and state["difficulty_level"] == "easy":
            state["difficulty_level"] = "medium"
        elif avg_recent >= 4.2 and state["difficulty_level"] == "medium":
            state["difficulty_level"] = "hard"
        elif avg_recent < 2.5 and state["difficulty_level"] == "hard":
            state["difficulty_level"] = "medium"
        elif avg_recent < 2.0 and state["difficulty_level"] == "medium":
            state["difficulty_level"] = "easy"
    
    state["question_count"] += 1
    
    return state


def feedback_agent(state: InterviewState) -> InterviewState:
    """Generate comprehensive feedback report using OpenAI"""
    interviewer = st.session_state.get("interviewer")
    
    # Calculate competency scores
    competency_scores = {comp: [] for comp in COMPETENCY_AREAS + ["intro"]}
    
    for eval_data in state["evaluations"]:
        q_type = eval_data["question_type"]
        if eval_data.get("score"):
            competency_scores[q_type].append(eval_data["score"])
    
    # Average scores per competency
    avg_competency_scores = {
        comp: (sum(scores) / len(scores) if scores else 0.0)
        for comp, scores in competency_scores.items()
    }
    
    # Calculate weighted overall score
    weights = ROLE_WEIGHTS.get(state["candidate_role"], {
        "formulas": 0.25, "data_analysis": 0.25, 
        "data_cleaning": 0.25, "automation": 0.25
    })
    
    weighted_score = sum(
        avg_competency_scores.get(comp, 0) * weight 
        for comp, weight in weights.items()
    )
    
    # Generate AI report
    ai_report = interviewer.generate_final_report(state)
    
    # Compile final report
    report = {
        "candidate_name": state["candidate_name"],
        "candidate_role": state["candidate_role"],
        "interview_date": state["start_time"],
        "interview_duration": "N/A",
        "questions_answered": len(state["evaluations"]),
        "completed_full_interview": not state["stop_requested"],
        
        "overall_score": round(weighted_score, 2),
        "average_score": round(state["current_score"], 2),
        
        "competency_scores": {
            k.replace("_", " ").title(): round(v, 2) 
            for k, v in avg_competency_scores.items() 
            if k != "intro" and v > 0
        },
        
        "ai_assessment": ai_report,
        
        "detailed_evaluations": state["evaluations"]
    }
    
    state["feedback_report"] = report
    state["next_action"] = "end"
    
    return state


def should_continue(state: InterviewState) -> str:
    """Decision function for workflow routing"""
    # Check stop request
    if state["stop_requested"]:
        return "generate_feedback"
    
    # Check intro completion
    if not state["intro_done"]:
        intro_count = sum(1 for q in state["questions_asked"] if q.get("type") == "intro")
        if intro_count >= 3:
            state["intro_done"] = True
            return "generate_technical"
        return "ask_intro"
    
    # Check max questions
    technical_count = sum(1 for q in state["questions_asked"] if q.get("type") != "intro")
    
    # Adaptive question count based on performance
    max_technical = 8
    if state["current_score"] >= 4.0:
        max_technical = 10  # Ask more questions to strong candidates
    elif state["current_score"] < 2.5:
        max_technical = 6   # Fewer questions for struggling candidates
    
    if technical_count >= max_technical or state["question_count"] >= 13:
        return "generate_feedback"
    
    return "generate_technical"



# LANGGRAPH WORKFLOW


def create_interview_graph():
    """Create the LangGraph workflow"""
    workflow = StateGraph(InterviewState)
    
    # Add nodes
    workflow.add_node("intro", intro_agent)
    workflow.add_node("generate_question", question_generator)
    workflow.add_node("evaluate", evaluation_agent)
    workflow.add_node("generate_feedback", feedback_agent)
    
    # Add edges
    workflow.add_edge("intro", "evaluate")
    workflow.add_edge("generate_question", "evaluate")
    
    # Conditional routing after evaluation
    workflow.add_conditional_edges(
        "evaluate",
        should_continue,
        {
            "ask_intro": "intro",
            "generate_technical": "generate_question",
            "generate_feedback": "generate_feedback"
        }
    )
    
    workflow.add_edge("generate_feedback", END)
    workflow.set_entry_point("intro")
    
    return workflow.compile()



# STREAMLIT UI


def main():
    st.set_page_config(
        page_title="AI Excel Interview System",
        page_icon="📊",
        layout="wide"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .big-font {font-size:20px !important; font-weight: bold;}
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("📊 AI-Powered Excel Interviewer")
    st.markdown("### Intelligent Assessment System Coding Ninja - (Ankur Shukla)")
    
    # Initialize session state
    if "interview_state" not in st.session_state:
        st.session_state.interview_state = None
        st.session_state.interview_started = False
        st.session_state.interview_complete = False
        st.session_state.graph = None
        st.session_state.interviewer = None
    
    # Sidebar - Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key input
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.getenv("OPENAI_API_KEY", ""),
            help="Enter your OpenAI API key. Get one at https://platform.openai.com"
        )
        
        if api_key and not st.session_state.interviewer:
            try:
                st.session_state.interviewer = OpenAIInterviewer(api_key=api_key)
                st.session_state.graph = create_interview_graph()
                st.success("✅ API Connected")
            except Exception as e:
                st.error(f"❌ API Error: {str(e)}")
        
        st.markdown("---")
        
        if not st.session_state.interview_started:
            st.header("👤 Candidate Info")
            
            candidate_name = st.text_input("Full Name", placeholder="Ram")
            candidate_role = st.selectbox(
                "Target Role",
                ["Data Analyst", "Financial Analyst", "Business Analyst", "Operations Analyst"]
            )
            
            if st.button("🚀 Start Interview", type="primary", use_container_width=True, disabled=not api_key):
                if not api_key:
                    st.error("Please enter OpenAI API key first")
                elif candidate_name:
                    # Initialize interview state
                    st.session_state.interview_state = {
                        "candidate_name": candidate_name,
                        "candidate_role": candidate_role,
                        "start_time": datetime.now().isoformat(),
                        "intro_done": False,
                        "questions_asked": [],
                        "answers": [],
                        "evaluations": [],
                        "current_score": 0.0,
                        "difficulty_level": "easy",
                        "stop_requested": False,
                        "feedback_report": {},
                        "current_question": "",
                        "current_question_type": "",
                        "question_count": 0,
                        "next_action": "ask_intro",
                        "conversation_history": []
                    }
                    st.session_state.interview_started = True
                    st.rerun()
                else:
                    st.error("Please enter candidate name")
        else:
            st.header("📊 Interview Progress")
            state = st.session_state.interview_state
            
            st.success(f"**{state['candidate_name']}**")
            st.info(f"Role: {state['candidate_role']}")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Questions", state['question_count'])
                st.metric("Difficulty", state['difficulty_level'].title())
            with col2:
                st.metric("Avg Score", f"{state['current_score']:.2f}/5.0")
                progress = min(state['question_count'] / 11, 1.0)
                st.progress(progress)
            
            st.markdown("---")
            
            if st.button("⚠️ Stop Interview", use_container_width=True):
                st.session_state.interview_state["stop_requested"] = True
                st.rerun()
    
    # Main content
    if not st.session_state.interview_started:
        show_welcome_screen()
    elif st.session_state.interview_complete:
        show_final_report()
    else:
        show_interview_interface()


def show_welcome_screen():
    """Display welcome and instructions"""
    st.info("👈 **Please configure your API key and enter candidate information in the sidebar to begin**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 How It Works")
        st.markdown("""
        **1. Introduction Phase**
        - 3 warm-up questions about Excel experience
        - Helps the AI understand your skill level
        
        **2. Technical Assessment**
        - 6-10 adaptive technical questions
        - Covers 4 key competency areas:
          - 📐 Formulas & Functions
          - 📊 Data Analysis
          - 🧹 Data Cleaning
          - ⚡ Automation & VBA
        
        **3. Adaptive Difficulty**
        - Questions adjust to your performance
        - Easy → Medium → Hard progression
        
        **4. Real-time Feedback**
        - Instant evaluation after each answer
        - Detailed scoring and suggestions
        
        **5. Comprehensive Report**
        - Final assessment with recommendations
        - Competency breakdown
        - Improvement suggestions
        """)
    
    with col2:
        st.markdown("### 📋 Scoring System")
        st.markdown("""
        **Each answer is scored 0-5:**
        - ⭐⭐⭐⭐⭐ 5.0: Excellent
        - ⭐⭐⭐⭐ 4.0: Good
        - ⭐⭐⭐ 3.0: Adequate
        - ⭐⭐ 2.0: Needs improvement
        - ⭐ 1.0: Insufficient
        
        **Evaluation Criteria:**
        - ✅ Correctness (technical accuracy)
        - ✅ Completeness (covers all aspects)
        - ✅ Clarity (explanation quality)
        - ✅ Practical Knowledge (real-world understanding)
        
        **Final Recommendation:**
        - 🟢 **Recommended**: 4.0+ average
        - 🟡 **Borderline**: 3.0-3.9 average
        - 🔴 **Not Recommended**: < 3.0 average
        """)
    
    st.markdown("---")
    
    with st.expander("🔐 Privacy & Data Policy"):
        st.markdown("""
        - All interview data is processed securely
        - Conversations are used only for evaluation
        - No personal data is stored without consent
        - API calls are made directly to OpenAI
        - You can stop the interview at any time
        """)


def show_interview_interface():
    """Display interview questions and collect answers"""
    state = st.session_state.interview_state
    
    # Generate question if needed
    if not state["current_question"] or state["next_action"] in ["ask_intro", "generate_technical"]:
        with st.spinner("🤔 Generating next question..."):
            if state["intro_done"]:
                state = question_generator(state)
            else:
                state = intro_agent(state)
            st.session_state.interview_state = state
    
    # Display current question
    st.markdown("---")
    
    question_type = state["current_question_type"]
    if question_type == "intro":
        st.markdown("### 👋 Introduction Question")
        st.caption("Help us understand your Excel background")
    else:
        icon_map = {
            "formulas": "📐",
            "data_analysis": "📊",
            "data_cleaning": "🧹",
            "automation": "⚡"
        }
        st.markdown(f"### {icon_map.get(question_type, '💡')} Technical Question - {question_type.replace('_', ' ').title()}")
        st.caption(f"Difficulty: {state['difficulty_level'].title()} | Question {state['question_count'] + 1}")
    
    st.markdown(f"**{state['current_question']}**")
    
    # Answer input
    answer = st.text_area(
        "Your Answer:",
        height=180,
        key=f"answer_{state['question_count']}",
        placeholder="Type your detailed answer here. Be specific and provide examples where applicable..."
    )
    
    col1, col2, col3 = st.columns([2, 3, 1])
    
    with col1:
        submit = st.button("✅ Submit Answer", type="primary", use_container_width=True)
    
    with col2:
        if len(answer.strip()) > 0:
            word_count = len(answer.split())
            st.caption(f"📝 Word count: {word_count} | Character count: {len(answer)}")
    
    if submit:
        if not answer or len(answer.strip()) < 20:
            st.error("⚠️ Please provide a more detailed answer (at least 20 characters)")
        else:
            # Record question and answer
            state["questions_asked"].append({
                "question": state["current_question"],
                "type": state["current_question_type"],
                "difficulty": state["difficulty_level"]
            })
            state["answers"].append(answer)
            
            # Evaluate with loading spinner
            with st.spinner("🤖 AI is evaluating your answer..."):
                state = evaluation_agent(state)
            
            # Show immediate feedback
            last_eval = state["evaluations"][-1]
            score = last_eval["score"]
            
            # Styled feedback display
            if score >= 4.0:
                st.success(f"✅ **Score: {score}/5.0** - Excellent!")
            elif score >= 3.0:
                st.info(f"ℹ️ **Score: {score}/5.0** - Good")
            elif score >= 2.0:
                st.warning(f"⚠️ **Score: {score}/5.0** - Needs Improvement")
            else:
                st.error(f"❌ **Score: {score}/5.0** - Insufficient")
            
            # Detailed feedback
            with st.expander("📋 Detailed Evaluation", expanded=True):
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Correctness", f"{last_eval.get('correctness', 0):.1f}/5")
                with col2:
                    st.metric("Completeness", f"{last_eval.get('completeness', 0):.1f}/5")
                with col3:
                    st.metric("Clarity", f"{last_eval.get('clarity', 0):.1f}/5")
                with col4:
                    st.metric("Practical", f"{last_eval.get('practical_knowledge', 0):.1f}/5")
                
                st.markdown("**💡 Feedback:**")
                st.info(last_eval.get('feedback', 'No feedback available'))
                
                if last_eval.get('strengths'):
                    st.markdown("**✅ Strengths:**")
                    for strength in last_eval['strengths']:
                        st.markdown(f"- {strength}")
                
                if last_eval.get('weaknesses'):
                    st.markdown("**⚠️ Areas to Improve:**")
                    for weakness in last_eval['weaknesses']:
                        st.markdown(f"- {weakness}")
                
                if last_eval.get('improvement_tips'):
                    st.markdown("**📚 Improvement Tips:**")
                    st.markdown(last_eval['improvement_tips'])
            
            # Check if should continue
            next_step = should_continue(state)
            
            if next_step == "generate_feedback":
                # Generate final report
                with st.spinner("📊 Generating comprehensive feedback report..."):
                    state = feedback_agent(state)
                st.session_state.interview_state = state
                st.session_state.interview_complete = True
                st.balloons()
                st.rerun()
            else:
                # Clear for next question
                state["current_question"] = ""
                state["next_action"] = next_step
                st.session_state.interview_state = state
                
                # Show continue button
                st.success("✅ Answer recorded! Click below to continue.")
                if st.button("➡️ Next Question", use_container_width=True):
                    st.rerun()
    
    # Show previous evaluations
    if state["evaluations"]:
        st.markdown("---")
        with st.expander(f"📚 Review Previous Answers ({len(state['evaluations'])} completed)", expanded=False):
            for i, eval_data in enumerate(reversed(state["evaluations"])):
                q_num = len(state["evaluations"]) - i
                with st.container():
                    st.markdown(f"**Question {q_num}** ({eval_data['question_type'].replace('_', ' ').title()} - {eval_data.get('difficulty', 'N/A').title()})")
                    st.markdown(f"*Q: {eval_data['question']}*")
                    st.markdown(f"*A: {eval_data['answer'][:150]}{'...' if len(eval_data['answer']) > 150 else ''}*")
                    
                    col1, col2 = st.columns([1, 3])
                    with col1:
                        score = eval_data['score']
                        if score >= 4.0:
                            st.success(f"Score: {score}/5.0")
                        elif score >= 3.0:
                            st.info(f"Score: {score}/5.0")
                        else:
                            st.warning(f"Score: {score}/5.0")
                    with col2:
                        st.caption(eval_data.get('feedback', ''))
                    
                    st.markdown("---")


def show_final_report():
    """Display comprehensive final report"""
    report = st.session_state.interview_state["feedback_report"]
    
    st.balloons()
    st.success("✅ **Interview Complete!**")
    
    # Header section
    st.markdown(f"# 📋 Final Interview Report")
    st.markdown(f"**Candidate:** {report['candidate_name']} | **Role:** {report['candidate_role']}")
    st.markdown(f"**Date:** {report['interview_date'][:10]} | **Questions Answered:** {report['questions_answered']}")
    
    st.markdown("---")
    
    # Overall metrics
    st.markdown("## 📊 Overall Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        score = report['overall_score']
        st.metric("Weighted Score", f"{score}/5.0", 
                 delta="Excellent" if score >= 4.0 else "Good" if score >= 3.0 else "Needs Work")
    
    with col2:
        avg_score = report['average_score']
        st.metric("Average Score", f"{avg_score}/5.0")
    
    with col3:
        ai_assessment = report.get('ai_assessment', {})
        recommendation = ai_assessment.get('recommendation', 'N/A')
        rec_color = "🟢" if recommendation == "Recommended" else "🟡" if recommendation == "Borderline" else "🔴"
        st.metric("Recommendation", f"{rec_color} {recommendation}")
    
    with col4:
        confidence = ai_assessment.get('hiring_confidence', 'N/A')
        st.metric("Confidence", confidence)
    
    st.markdown("---")
    
    # AI Assessment Summary
    st.markdown("## 🤖 AI Assessment Summary")
    
    if ai_assessment:
        st.markdown("### Overall Assessment")
        st.info(ai_assessment.get('overall_assessment', 'No assessment available'))
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### ✅ Key Strengths")
            for strength in ai_assessment.get('key_strengths', []):
                st.markdown(f"- {strength}")
        
        with col2:
            st.markdown("### 📈 Areas for Improvement")
            for area in ai_assessment.get('areas_for_improvement', []):
                st.markdown(f"- {area}")
        
        st.markdown("### 💡 Score Interpretation")
        st.markdown(ai_assessment.get('summary_score_interpretation', ''))
        
        st.markdown("### 🎯 Next Steps")
        for step in ai_assessment.get('next_steps', []):
            st.markdown(f"- {step}")
    
    st.markdown("---")
    
    # Competency breakdown
    st.markdown("## 🎯 Competency Breakdown")
    
    competency_scores = report.get('competency_scores', {})
    
    if competency_scores:
        cols = st.columns(len(competency_scores))
        
        for i, (comp, score) in enumerate(competency_scores.items()):
            with cols[i]:
                # Color-code based on score
                if score >= 4.0:
                    st.success(f"**{comp}**\n\n{score}/5.0")
                elif score >= 3.0:
                    st.info(f"**{comp}**\n\n{score}/5.0")
                elif score >= 2.0:
                    st.warning(f"**{comp}**\n\n{score}/5.0")
                else:
                    st.error(f"**{comp}**\n\n{score}/5.0")
        
        # Visual chart
        st.markdown("### 📊 Visual Competency Chart")
        
        import pandas as pd
        
        df = pd.DataFrame({
            'Competency': list(competency_scores.keys()),
            'Score': list(competency_scores.values())
        })
        
        st.bar_chart(df.set_index('Competency'))
    
    st.markdown("---")
    
    # Detailed question-by-question breakdown
    st.markdown("## 📝 Detailed Question-by-Question Analysis")
    
    detailed_evals = report.get('detailed_evaluations', [])
    
    for i, eval_data in enumerate(detailed_evals, 1):
        with st.expander(f"Question {i}: {eval_data['question_type'].replace('_', ' ').title()} ({eval_data.get('difficulty', 'N/A').title()})", expanded=False):
            st.markdown(f"**Question:** {eval_data['question']}")
            st.markdown(f"**Answer:** {eval_data['answer']}")
            
            st.markdown("---")
            
            # Score breakdown
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Overall", f"{eval_data.get('score', 0):.1f}/5")
            with col2:
                st.metric("Correctness", f"{eval_data.get('correctness', 0):.1f}/5")
            with col3:
                st.metric("Complete", f"{eval_data.get('completeness', 0):.1f}/5")
            with col4:
                st.metric("Clarity", f"{eval_data.get('clarity', 0):.1f}/5")
            with col5:
                st.metric("Practical", f"{eval_data.get('practical_knowledge', 0):.1f}/5")
            
            st.markdown("**Feedback:**")
            st.info(eval_data.get('feedback', 'No feedback available'))
            
            if eval_data.get('strengths'):
                st.markdown("**Strengths:**")
                for strength in eval_data['strengths']:
                    st.markdown(f"✅ {strength}")
            
            if eval_data.get('weaknesses'):
                st.markdown("**Weaknesses:**")
                for weakness in eval_data['weaknesses']:
                    st.markdown(f"⚠️ {weakness}")
            
            if eval_data.get('improvement_tips'):
                st.markdown("**Improvement Tips:**")
                st.markdown(f"💡 {eval_data['improvement_tips']}")
    
    st.markdown("---")
    
    # Export options
    st.markdown("## 📥 Export Options")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # JSON export
        report_json = json.dumps(report, indent=2, ensure_ascii=False)
        st.download_button(
            label="📄 Download JSON Report",
            data=report_json,
            file_name=f"interview_report_{report['candidate_name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.json",
            mime="application/json",
            use_container_width=True
        )
    
    with col2:
        # Text summary export
        text_report = generate_text_report(report)
        st.download_button(
            label="📝 Download Text Summary",
            data=text_report,
            file_name=f"interview_summary_{report['candidate_name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    with col3:
        # CSV export (evaluations)
        csv_data = generate_csv_report(report)
        st.download_button(
            label="📊 Download CSV Data",
            data=csv_data,
            file_name=f"interview_data_{report['candidate_name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    st.markdown("---")
    
    # Action buttons
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔄 Conduct New Interview", type="primary", use_container_width=True):
            st.session_state.interview_state = None
            st.session_state.interview_started = False
            st.session_state.interview_complete = False
            st.rerun()
    
    with col2:
        if st.button("📧 Email Report to HR", use_container_width=True):
            st.info("Email functionality would be implemented here (SMTP integration required)")


def generate_text_report(report: Dict) -> str:
    """Generate text format report"""
    ai_assessment = report.get('ai_assessment', {})
    
    text = f"""
================================================================================
                    EXCEL INTERVIEW ASSESSMENT REPORT
================================================================================

CANDIDATE INFORMATION
---------------------
Name:                   {report['candidate_name']}
Target Role:            {report['candidate_role']}
Interview Date:         {report['interview_date'][:10]}
Questions Answered:     {report['questions_answered']}
Interview Completed:    {'Yes' if report['completed_full_interview'] else 'No (Stopped Early)'}

PERFORMANCE SUMMARY
-------------------
Overall Weighted Score: {report['overall_score']}/5.0
Average Score:          {report['average_score']}/5.0
Recommendation:         {ai_assessment.get('recommendation', 'N/A')}
Hiring Confidence:      {ai_assessment.get('hiring_confidence', 'N/A')}

COMPETENCY SCORES
-----------------
"""
    
    for comp, score in report.get('competency_scores', {}).items():
        text += f"{comp:<25} {score}/5.0\n"
    
    text += f"""
AI ASSESSMENT
-------------
{ai_assessment.get('overall_assessment', 'No assessment available')}

KEY STRENGTHS
-------------
"""
    
    for strength in ai_assessment.get('key_strengths', []):
        text += f"- {strength}\n"
    
    text += """
AREAS FOR IMPROVEMENT
---------------------
"""
    
    for area in ai_assessment.get('areas_for_improvement', []):
        text += f"- {area}\n"
    
    text += """
NEXT STEPS
----------
"""
    
    for step in ai_assessment.get('next_steps', []):
        text += f"- {step}\n"
    
    text += """
================================================================================
                        END OF REPORT
================================================================================
"""
    
    return text


def generate_csv_report(report: Dict) -> str:
    """Generate CSV format of evaluations"""
    import csv
    from io import StringIO
    
    output = StringIO()
    writer = csv.writer(output)
    
    # Header
    writer.writerow([
        'Question_Number', 'Question_Type', 'Difficulty', 'Question', 
        'Answer', 'Score', 'Correctness', 'Completeness', 'Clarity', 
        'Practical_Knowledge', 'Feedback'
    ])
    
    # Data rows
    for i, eval_data in enumerate(report.get('detailed_evaluations', []), 1):
        writer.writerow([
            i,
            eval_data.get('question_type', ''),
            eval_data.get('difficulty', ''),
            eval_data.get('question', ''),
            eval_data.get('answer', ''),
            eval_data.get('score', ''),
            eval_data.get('correctness', ''),
            eval_data.get('completeness', ''),
            eval_data.get('clarity', ''),
            eval_data.get('practical_knowledge', ''),
            eval_data.get('feedback', '')
        ])
    
    return output.getvalue()


if __name__ == "__main__":
    main()