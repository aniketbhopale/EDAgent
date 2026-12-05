import hashlib
import pandas as pd
import streamlit as st
from agent import ask_data, run_analysis, suggest_analyses

st.set_page_config(page_title="Auto Data Analyst Agent", layout="wide")

st.title("Auto Data Analyst Agent")
st.subheader("Drop a spreadsheet. Get answers.")
st.write(
    "Upload a CSV file and the agent profiles your data, flags quality issues,"
    " builds charts and explains what matters."
)

file = st.file_uploader("Upload your CSV file", type=["csv"])
if file:
  # Unique fingerprint based on the actual bytes inside the uploaded CSV
  file_id = hashlib.md5(file.getvalue()).hexdigest()

  # Reset UI state and assign a fresh thread_id whenever a new CSV is uploaded
  if st.session_state.get("current_file_id") != file_id:
    st.session_state.current_file_id = file_id
    st.session_state.thread_id = f"thread_{file_id}"
    st.session_state.pop("ask_result", None)
    st.session_state.pop("plan", None)

  file.seek(0)
  df = pd.read_csv(file)
  st.success("File uploaded")

  with st.expander("Data preview"):
    st.dataframe(df.head(10))

  tab1, tab2 = st.tabs(["Suggested Analyses", "Ask Your Data"])

  with tab1:
    if st.button("Suggest analyses"):
      st.session_state.plan = suggest_analyses(df)

    if "plan" in st.session_state:
      plan = st.session_state.plan
      st.subheader("Suggested analyses")
      st.write(plan.dataset_summary)

      selected = []
      for i, item in enumerate(plan.suggestions, start=1):
        is_checked = st.checkbox(
            f"{i}. {item.title} - {item.question}", value=(i == 5)
        )
        st.write(
            f"Chart: {item.chart_type} | Columns: {', '.join(item.columns)} |"
            f" {item.rationale}"
        )
        if is_checked:
          selected.append(item)

      if st.button(f"Run {len(selected)} analyses"):
        st.subheader("Results")
        for item in selected:
          st.markdown(f"### {item.title}")
          st.write(item.question)

          explanation, code, result_df, fig = run_analysis(df, item)

          st.pyplot(fig)
          st.write(explanation)

          with st.expander(f"Data ({len(result_df)} rows)"):
            st.dataframe(result_df)

          with st.expander("Code"):
            st.code(code, language="python")

  with tab2:
    st.subheader("Ask your data")
    st.write(
        "Ask questions in plain English and get answers backed by your data."
    )
    question = st.text_input("Your question:")

    if st.button("Ask"):
      if question:
        answer, code, answer_df = ask_data(
            df, question, thread_id=st.session_state.thread_id
        )
        st.success("Answer ready")
        st.write(answer)
        st.dataframe(answer_df)
        with st.expander("Code"):
          st.code(code, language="python")
      else:
        st.error("Please enter a question first")