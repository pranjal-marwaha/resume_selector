import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# Load Resume Data with Flexible Mapping
# -----------------------------
@st.cache_data
def load_data(file):
    resume = pd.read_excel(file)
    resume.columns = resume.columns.str.strip()

    column_mapping = {
        "NAME": ["name"],
        "YOE": ["years_experience"],
        "TECH KN.": ["skills_list"],
        "label_good_fit": ["good_fit", "fit_label", "recommended"],
        "EDU": [],
        "HANDS ON PROJECT": [],
        "CERTIFICATIONS": []
    }

    for target, options in column_mapping.items():
        found = None
        for col in resume.columns:
            if col.strip().lower() in [o.lower() for o in options]:
                found = col
                break
        if found:
            resume.rename(columns={found: target}, inplace=True)
        else:
            if target in ["EDU", "TECH KN.", "HANDS ON PROJECT", "CERTIFICATIONS"]:
                resume[target] = ""

    for col in ["EDU", "TECH KN.", "HANDS ON PROJECT", "CERTIFICATIONS"]:
        if col in resume.columns:
            resume[col] = resume[col].astype(str).str.lower().str.strip()

    text_cols = ["EDU", "TECH KN.", "HANDS ON PROJECT", "CERTIFICATIONS", "resume_text"]
    existing_cols = [col for col in text_cols if col in resume.columns]
    resume["combined_text"] = resume[existing_cols].fillna("").agg(" ".join, axis=1).str.lower().str.strip()

    if "label_good_fit" not in resume.columns or resume["label_good_fit"].isnull().all():
        if "YOE" in resume.columns:
            resume["label_good_fit"] = resume["YOE"].apply(lambda x: 1 if pd.to_numeric(x, errors='coerce') >= 5 else 0)
        else:
            resume["label_good_fit"] = 0

    return resume

# -----------------------------
# Streamlit App
# -----------------------------
st.set_page_config(page_title="Resume Ranking Dashboard", layout="wide")
st.image("https://i.imgur.com/2r7y5pK.png", width=150)  # example logo
st.title("📊 Resume Ranking & Shortlisting Dashboard")

uploaded_file = st.file_uploader("📂 Upload Resume Excel File", type=["xlsx"])

if uploaded_file:
    try:
        resume = load_data(uploaded_file)
        st.success("✅ Resume data loaded successfully!")

        st.subheader("📋 Dataset Preview")
        st.dataframe(resume.head())

        # -----------------------------
        # Filters and Job Description
        # -----------------------------
        st.subheader("🔍 Job Description & Filters")
        job_desc = st.text_area("Paste Job Description Here")
        min_exp = st.number_input("Minimum Years of Experience", value=0, min_value=0)

        if st.button("Match Resumes") and job_desc.strip() != "":
            # Cosine Similarity
            vectorizer = TfidfVectorizer(stop_words="english")
            tfidf_matrix = vectorizer.fit_transform(resume["combined_text"])
            job_vec = vectorizer.transform([job_desc])
            cosine_sim = cosine_similarity(job_vec, tfidf_matrix).flatten()
            resume["match_score"] = cosine_sim * 100

            # Filter by experience
            if "YOE" in resume.columns:
                resume["YOE"] = pd.to_numeric(resume["YOE"], errors="coerce").fillna(0)
                filtered = resume[resume["YOE"] >= min_exp].copy()
            else:
                filtered = resume.copy()

            # Skill Matching Boost
            required_skills = [skill.strip().lower() for skill in job_desc.replace(",", " ").split()]
            
            def skill_match_bonus(skills):
                if not skills:
                    return 0
                candidate_skills = [s.strip().lower() for s in skills.split(",")]
                match_count = sum(1 for s in required_skills if s in candidate_skills)
                return (match_count / len(required_skills)) * 30  # max 30 points
            
            def missing_skills(skills):
                if not skills:
                    return ", ".join(required_skills)
                candidate_skills = [s.strip().lower() for s in skills.split(",")]
                missing = [s for s in required_skills if s not in candidate_skills]
                return ", ".join(missing) if missing else "None"

            if "TECH KN." in filtered.columns:
                filtered["skill_bonus"] = filtered["TECH KN."].apply(skill_match_bonus)
                filtered["missing_skills"] = filtered["TECH KN."].apply(missing_skills)
            else:
                filtered["skill_bonus"] = 0
                filtered["missing_skills"] = ", ".join(required_skills)

            # Final Score
            if "YOE" in filtered.columns:
                max_yoe = filtered["YOE"].max() if filtered["YOE"].max() > 0 else 1
                filtered["final_score"] = filtered["match_score"] + (filtered["YOE"] / max_yoe * 20) + filtered["skill_bonus"]
            else:
                filtered["final_score"] = filtered["match_score"] + filtered["skill_bonus"]

            ranked = filtered.sort_values(by="final_score", ascending=False)
            top_n = ranked.head(10)

            # -----------------------------
            # Metrics Cards
            # -----------------------------
            st.subheader("📊 Key Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("Top Match Score", f"{top_n['final_score'].max():.2f}")
            col2.metric("Max Skill Bonus", f"{top_n['skill_bonus'].max():.2f}")
            col3.metric("Max Experience (YOE)", f"{top_n['YOE'].max()}")

            # -----------------------------
            # Styled Table
            # -----------------------------
            st.subheader("🏆 Top Matching Candidates")
            display_cols = ["NAME", "YOE", "TECH KN.", "match_score", "skill_bonus", "final_score", "missing_skills"]
            if "label_good_fit" in top_n.columns:
                display_cols.append("label_good_fit")

            def highlight_skills(val):
                if val == "None":
                    color = 'lightgreen'
                else:
                    color = 'lightcoral'
                return f'background-color: {color}'

            st.dataframe(top_n[display_cols].style.applymap(highlight_skills, subset=['missing_skills']))

            # -----------------------------
            # Interactive Plotly Charts
            # -----------------------------
            st.subheader("📊 Interactive Visualizations")
            top_n['full_match'] = top_n['missing_skills'].apply(lambda x: True if x=='None' else False)
            fig = px.bar(
                top_n, x='NAME', y='final_score', text='final_score', 
                color='full_match', hover_data=['YOE', 'skill_bonus', 'missing_skills'],
                color_discrete_map={True: "green", False: "orange"}
            )
            fig.update_layout(
                title="Top Candidates: Final Score with Skill Match Highlight",
                xaxis_title="Candidate Name",
                yaxis_title="Final Score",
                hovermode="x"
            )
            st.plotly_chart(fig, use_container_width=True)

            # Histogram of Years of Experience
            if "YOE" in top_n.columns:
                fig2 = px.histogram(top_n, x='YOE', nbins=5, color_discrete_sequence=['skyblue'])
                fig2.update_layout(
                    title="Years of Experience Distribution (Top Candidates)",
                    xaxis_title="Years of Experience",
                    yaxis_title="Count"
                )
                st.plotly_chart(fig2, use_container_width=True)

            # -----------------------------
            # Download Button
            # -----------------------------
            st.download_button(
                "💾 Download Top Candidates",
                data=top_n.to_csv(index=False),
                file_name="top_candidates.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"❌ Could not load resume dataset. Error: {e}")
