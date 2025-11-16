import numpy as np
import pandas as pd

from dataclasses import dataclass
from typing import Dict, Any, List

from google.adk.agents import Agent, SequentialAgent, LoopAgent
from google.adk.tools import FunctionTool, ToolContext
from google.genai import types

# Default model used for all agents
DEFAULT_MODEL = "gemini-2.5-flash"


# ─────────────────────────────────────────────────────────
# Tools
# ─────────────────────────────────────────────────────────

def load_secom_data(
    csv_path: str,
    tool_context: ToolContext,
) -> Dict[str, Any]:
    """
    Load the SECOM dataset from a CSV file and store it in session state.

    Args:
        csv_path: Path to the SECOM CSV file.
        tool_context: ADK ToolContext (gives access to session state).

    Returns:
        Basic dataset profile (n_rows, n_cols, fail_rate, feature_summary)
    """
    df = pd.read_csv(csv_path)

    # Basic cleaning: drop all-NaN columns
    df = df.dropna(axis=1, how="all")
    tool_context.state["secom_df"] = df

    # Assume last column is the failure label (0/1)
    label_col = df.columns[-1]
    y = df[label_col]
    fail_rate = float(y.mean())

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_summary = []

    for col in numeric_cols[:20]:  # limit to top 20 for brevity
        series = df[col].dropna()
        feature_summary.append(
            {
                "feature": col,
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "missing_pct": float(1.0 - len(series) / len(df)),
            }
        )

    profile = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "label_column": label_col,
        "fail_rate": fail_rate,
        "n_numeric_features": len(numeric_cols),
        "feature_summary": feature_summary,
    }

    tool_context.state["secom_profile"] = profile
    return profile


def compute_spc_for_top_features(
    top_k: int,
    tool_context: ToolContext,
) -> Dict[str, Any]:
    """
    Compute simple SPC-like statistics for top_k numeric features.

    Args:
        top_k: Number of features to analyze.
        tool_context: ADK ToolContext (access to df + state).

    Returns:
        Dict with control-limits, violations, and simple anomalies per feature.
    """
    df = tool_context.state.get("secom_df")
    if df is None:
        raise ValueError("SECOM data not loaded. Please call load_secom_data first.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Prioritize features with higher variance as "critical"
    variances = df[numeric_cols].var().sort_values(ascending=False)
    selected_features = variances.head(min(top_k, len(variances))).index.tolist()

    spc_results = {}
    for feature in selected_features:
        series = df[feature].dropna()
        mu = series.mean()
        sigma = series.std()

        if sigma == 0 or np.isnan(sigma):
            continue

        # Basic 3-sigma control limits
        ucl = mu + 3 * sigma
        lcl = mu - 3 * sigma

        out_of_control_mask = (series > ucl) | (series < lcl)
        n_violations = int(out_of_control_mask.sum())
        violation_indices = series.index[out_of_control_mask].tolist()

        spc_results[feature] = {
            "mean": float(mu),
            "std": float(sigma),
            "ucl_3sigma": float(ucl),
            "lcl_3sigma": float(lcl),
            "n_violations": n_violations,
            "violation_indices": violation_indices[:20],  # truncate for brevity
        }

    tool_context.state["spc_results"] = spc_results
    tool_context.state["spc_selected_features"] = selected_features

    return {
        "selected_features": selected_features,
        "spc_results": spc_results,
    }


def correlate_failures_with_features(
    tool_context: ToolContext,
) -> Dict[str, Any]:
    """
    Compute simple correlation between each numeric feature and the failure label.

    Returns:
        Dict with top positively and negatively correlated features.
    """
    df = tool_context.state.get("secom_df")
    if df is None:
        raise ValueError("SECOM data not loaded. Please call load_secom_data first.")

    label_col = df.columns[-1]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    correlations = {}
    for col in numeric_cols:
        if col == label_col:
            continue
        try:
            corr = df[col].corr(df[label_col])
            if not np.isnan(corr):
                correlations[col] = float(corr)
        except Exception:
            continue

    # Sort by absolute correlation
    sorted_items = sorted(
        correlations.items(), key=lambda kv: abs(kv[1]), reverse=True
    )
    top_pos = [(f, c) for f, c in sorted_items if c > 0][:10]
    top_neg = [(f, c) for f, c in sorted_items if c < 0][:10]

    result = {
        "label_column": label_col,
        "top_positive_correlations": [
            {"feature": f, "corr": c} for f, c in top_pos
        ],
        "top_negative_correlations": [
            {"feature": f, "corr": c} for f, c in top_neg
        ],
    }

    tool_context.state["failure_correlations"] = result
    return result


# Wrap tools as FunctionTool so they can be used by agents
load_secom_tool = FunctionTool(func=load_secom_data)
spc_tool = FunctionTool(func=compute_spc_for_top_features)
correlation_tool = FunctionTool(func=correlate_failures_with_features)


# ─────────────────────────────────────────────────────────
# Agents
# ─────────────────────────────────────────────────────────

# A. Ingestion / Profiling Agent
ingestion_agent = Agent(
    name="secom_ingestion_agent",
    model=DEFAULT_MODEL,
    description="Loads and profiles the SECOM semiconductor dataset.",
    instruction=(
        "You are a data ingestion and profiling agent for semiconductor "
        "manufacturing quality data (SECOM dataset). "
        "When the user asks to analyze data, first call the load_secom_data "
        "tool with the provided CSV path. Then summarize the dataset profile "
        "for the user using the tool output and the session state "
        "('secom_profile'). Focus on number of rows, columns, failure rate, "
        "and feature ranges."
    ),
    tools=[load_secom_tool],
    output_key="data_profile",
)

# B. Analytics Agent (SPC-style)
analytics_agent = Agent(
    name="secom_analytics_agent",
    model=DEFAULT_MODEL,
    description="Performs SPC-style analysis on selected SECOM features.",
    instruction=(
        "You are a quality analytics agent. Use the compute_spc_for_top_features "
        "tool to analyze the most variable numeric features in the SECOM dataset. "
        "Explain which features show the strongest out-of-control behaviour using "
        "the tool output 'spc_results' from state, and describe how many points "
        "violate 3-sigma limits and roughly when."
    ),
    tools=[spc_tool],
    output_key="analytics_summary",
)

# C. Root Cause Hypothesis Agent
root_cause_agent = Agent(
    name="secom_root_cause_agent",
    model=DEFAULT_MODEL,
    description="Suggests possible root causes based on SPC & correlations.",
    instruction=(
        "You are a root cause analysis agent for semiconductor manufacturing. "
        "Use the correlate_failures_with_features tool to understand which "
        "process variables are correlated with the failure label. Combine this "
        "with the SPC results (state['spc_results']) and the selected features "
        "(state['spc_selected_features']) to propose hypotheses about potential "
        "root causes. Be explicit about which features and time periods you "
        "suspect, and what an engineer should investigate next. Keep the "
        "explanation concise, structured, and actionable."
    ),
    tools=[correlation_tool],
    output_key="root_cause_summary",
)

# D. Narrative Reporting Agent
narrative_agent = Agent(
    name="secom_narrative_agent",
    model=DEFAULT_MODEL,
    description="Writes an executive quality report from analytics and root-cause info.",
    instruction=(
        "You are a reporting agent tasked with creating a short, "
        "executive-ready quality report. You have access to prior state keys: "
        "'data_profile', 'analytics_summary', and 'root_cause_summary'. Produce "
        "a concise report with the following sections:\n"
        "1) Overview of the dataset and failure rate\n"
        "2) Key SPC findings\n"
        "3) Likely drivers of failures\n"
        "4) Recommended follow-up actions for engineers and managers\n"
        "Avoid raw tables; summarise in clear bullet points and short paragraphs."
    ),
    output_key="quality_report",
)


# ─────────────────────────────────────────────────────────
# Workflow: Sequential pipeline + optional monitoring loop
# ─────────────────────────────────────────────────────────

quality_pipeline = SequentialAgent(
    name="secom_quality_pipeline",
    sub_agents=[
        ingestion_agent,
        analytics_agent,
        root_cause_agent,
        narrative_agent,
    ],
)

# Optional monitoring loop
monitoring_loop = LoopAgent(
    name="secom_monitoring_loop",
    sub_agents=[quality_pipeline],
    max_iterations=1,
)

# Export a root agent (entry point)
root_agent = quality_pipeline


@dataclass
class SecomRunConfig:
    csv_path: str
    top_k_features: int = 10


def build_user_prompt(config: SecomRunConfig) -> types.Content:
    """
    Build a user prompt that kicks off the pipeline.
    """
    text = (
        "You are the coordinator of a SECOM quality analysis run.\n\n"
        f"Dataset path: {config.csv_path}\n"
        f"Please load the dataset, perform SPC analysis for the top "
        f"{config.top_k_features} most variable features, identify likely "
        "root causes for failures, and produce an executive-quality report."
    )
    return types.Content(
        role="user",
        parts=[types.Part.from_text(text=text)],
    )