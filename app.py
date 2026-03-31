import os
import json
from dotenv import load_dotenv
import streamlit as st
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

from crewai import Agent, Task, Crew, LLM

# -----------------------------
# LOAD ENV
# -----------------------------
load_dotenv()

# -----------------------------
# LLM
# -----------------------------
llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY")
)

# -----------------------------
# STORAGE FILE
# -----------------------------
DATA_FILE = "progress.json"

def load_progress():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {}

def save_progress(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f)

progress_data = load_progress()

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="AI Study Planner PRO", layout="wide")
st.title("🚀 AI Study Planner PRO")
st.caption("Smart planning + tracking + AI optimization")

# -----------------------------
# INPUT
# -----------------------------
st.sidebar.header("📥 Input")

goal = st.sidebar.text_input("Goal")
subjects = st.sidebar.text_area("Subjects (comma separated)")
hours = st.sidebar.slider("Hours/day", 1, 12, 4)
days = st.sidebar.slider("Days", 1, 30, 7)
level = st.sidebar.selectbox("Level", ["Beginner", "Intermediate", "Advanced"])

# -----------------------------
# GENERATE PLAN
# -----------------------------
if st.sidebar.button("Generate Plan"):

    planner = Agent(
        role="Study Planner",
        goal="Create structured study plan",
        backstory="Academic expert",
        llm=llm
    )

    task = Task(
        description=f"""
        Create a {days}-day study plan for:
        Goal: {goal}
        Subjects: {subjects}
        Hours/day: {hours}
        Level: {level}

        Include:
        - Daily topics
        - Revision
        - Practice
        """,
        expected_output="Detailed day-wise plan",
        agent=planner
    )

    crew = Crew(agents=[planner], tasks=[task])
    result = crew.kickoff()

    st.session_state["plan"] = result.raw
    st.session_state["completed"] = [0] * days

# -----------------------------
# DISPLAY PLAN
# -----------------------------
if "plan" in st.session_state:

    st.subheader("📖 Study Plan")
    st.write(st.session_state["plan"])

    # -----------------------------
    # TRACK PROGRESS
    # -----------------------------
    st.subheader("✅ Track Your Progress")

    completed = st.session_state.get("completed", [0] * days)

    for i in range(days):
        completed[i] = st.checkbox(f"Day {i+1} Completed", value=completed[i])

    st.session_state["completed"] = completed

    progress_percent = int(sum(completed) / days * 100)

    st.progress(progress_percent / 100)
    st.write(f"### {progress_percent}% Completed")

    # Save progress
    progress_data[goal] = completed
    save_progress(progress_data)

    # -----------------------------
    # ANALYTICS
    # -----------------------------
    st.subheader("📊 Progress Analytics")

    fig, ax = plt.subplots()
    ax.plot(range(1, days + 1), completed, marker='o')
    ax.set_xlabel("Days")
    ax.set_ylabel("Completion (0/1)")
    ax.set_title("Study Consistency")

    st.pyplot(fig)

    # -----------------------------
    # AI ADAPTIVE PLAN
    # -----------------------------
    if st.button("🧠 Optimize Plan Based on Progress"):

        optimizer = Agent(
            role="Adaptive Planner",
            goal="Improve study plan based on missed days",
            backstory="AI productivity expert",
            llm=llm
        )

        missed = [i+1 for i, v in enumerate(completed) if v == 0]

        adapt_task = Task(
            description=f"""
            User missed these days: {missed}

            Improve study plan:
            - Redistribute topics
            - Add revision
            - Reduce overload
            """,
            expected_output="Improved study plan",
            agent=optimizer
        )

        crew = Crew(agents=[optimizer], tasks=[adapt_task])
        result = crew.kickoff()

        st.subheader("🔄 Optimized Plan")
        st.write(result.raw)

    # -----------------------------
    # MOTIVATION
    # -----------------------------
    st.subheader("🔥 Motivation")

    st.info("""
    ✔ Progress > Perfection  
    ✔ Consistency wins  
    ✔ Small daily wins matter  
    ✔ Focus deeply, not longer  
    """)

    # -----------------------------
    # DOWNLOAD
    # -----------------------------
    st.download_button(
        "⬇️ Download Plan",
        data=st.session_state["plan"],
        file_name="study_plan.txt"
    )