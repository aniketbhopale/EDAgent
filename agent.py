import os
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
import matplotlib.pyplot as plt
import pandas as pd
from pydantic import BaseModel, Field
import seaborn as sns

try:
  from dotenv import load_dotenv

  load_dotenv()
except ImportError:
  pass

if os.getenv("GROQ_API_KEY"):
  os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
if os.getenv("GOOGLE_API_KEY"):
  os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

model = init_chat_model(model="groq:openai/gpt-oss-120b")

# Shared state for the active uploaded DataFrame and last generated result
_state = {"df": None, "result_df": None, "last_code": ""}


class AnalysisItem(BaseModel):
  title: str = Field(description="Title of the analysis")
  question: str = Field(description="Business question to answer")
  chart_type: str = Field(
      description="Bar chart, Line chart, Histogram, or Table"
  )
  columns: list[str] = Field(description="Columns used in this analysis")
  rationale: str = Field(description="One sentence explaining why this matters")


class AnalysisPlan(BaseModel):
  dataset_summary: str = Field(
      description="Short summary of what the dataset is about"
  )
  suggestions: list[AnalysisItem]


class CodeResponse(BaseModel):
  explanation: str = Field(
      description="Short plain English explanation of the result"
  )
  python_code: str = Field(
      description=(
          "Pandas and Seaborn code that creates result_df and plots on ax"
      )
  )


def profile_data(df: pd.DataFrame) -> dict:
  return {
      "rows": len(df),
      "columns": list(df.columns),
      "dtypes": df.dtypes.astype(str).to_dict(),
      "missing_values": df.isna().sum().to_dict(),
      "duplicate_rows": int(df.duplicated().sum()),
      "sample_rows": df.head(3).to_dict(orient="records"),
  }


def suggest_analyses(df: pd.DataFrame) -> AnalysisPlan:
  info = profile_data(df)
  planner = model.with_structured_output(AnalysisPlan)
  prompt = (
      "You are a Data Analyst. Suggest 10 useful EDA analyses for this dataset"
      f" profile: {info}"
  )
  return planner.invoke(prompt)


def run_analysis(df: pd.DataFrame, item: AnalysisItem):
  coder = model.with_structured_output(CodeResponse)
  prompt = f"""Write simple Pandas and Seaborn code for this analysis:
Title: {item.title}
Question: {item.question}
Chart Type: {item.chart_type}
Columns: {item.columns}
Available columns: {list(df.columns)}

Rules:
1. Store the final summary table in a variable named `result_df`
2. Use seaborn (`sns`) to plot the chart on the existing matplotlib axis `ax`
3. Never call int() or float() on a Pandas Series; use pd.to_numeric(..., errors="coerce") or .astype(...) instead
"""
  response = coder.invoke(prompt)

  fig, ax = plt.subplots(figsize=(8, 4))
  exec_env = {"df": df, "pd": pd, "sns": sns, "plt": plt, "ax": ax}
  exec(response.python_code, exec_env)

  return (
      response.explanation,
      response.python_code,
      exec_env.get("result_df", df.head(10)),
      fig,
  )


# --- TOOLS FOR THE CONVERSATIONAL AGENT ---


def inspect_dataset() -> str:
  """Returns column names, data types, missing values, and sample rows of the uploaded CSV."""
  if _state["df"] is None:
    return "No dataset uploaded."
  return str(profile_data(_state["df"]))


def run_pandas_code(python_code: str) -> str:
  """Executes Pandas code on `df` and stores the final table in `result_df`."""
  if _state["df"] is None:
    return "No dataset uploaded."

  exec_env = {"df": _state["df"], "pd": pd}
  try:
    exec(python_code, exec_env)
    _state["last_code"] = python_code
    res = exec_env.get("result_df")
    if isinstance(res, pd.DataFrame):
      _state["result_df"] = res
      return res.head(15).to_string()
    return (
        "Code executed, but `result_df` was not set as a DataFrame. Always"
        " assign the final output to `result_df`."
    )
  except Exception as e:
    return f"Execution error: {e}. Fix the code and try again."


# --- CREATE AGENT WITH MEMORY ---

data_agent = create_agent(
    model=model,
    tools=[inspect_dataset, run_pandas_code],
    checkpointer=InMemorySaver(),
    system_prompt=(
        "You are an expert Data Analyst Agent. Always inspect the dataset"
        " schema first if unsure of column names, then run Pandas code via"
        " `run_pandas_code` (storing the final DataFrame in `result_df`) to"
        " answer questions accurately. Explain results clearly in plain"
        " English."
    ),
)


def ask_data(df: pd.DataFrame, question: str, thread_id: str = "default_chat"):
  _state["df"] = df
  _state["result_df"] = None
  _state["last_code"] = ""

  config = {"configurable": {"thread_id": thread_id}}
  response = data_agent.invoke(
      {"messages": [{"role": "user", "content": question}]},
      config=config,
  )

  raw_content = response["messages"][-1].content
  if isinstance(raw_content, list):
    answer = "".join(
        b.get("text", "") for b in raw_content if isinstance(b, dict)
    )
  else:
    answer = raw_content

  code = _state["last_code"]
  result_df = (
      _state["result_df"] if _state["result_df"] is not None else df.head(5)
  )
  return answer, code, result_df