
# SECOM Quality Agent  
## A Multi-Agent Quality Engineering System using the Google ADK

## Track: 
Enterprise Agent

---

## 1. Problem

Manufacturing quality engineers must analyze large, noisy, multivariate datasets to detect process drifts, anomalies, and potential root causes of failures. This requires manual data inspection, repeated SPC calculations, and ad-hoc reporting. It is slow, difficult to scale, and prone to overlooking important signals in high-dimensional data such as the SECOM semiconductor dataset.

---

## 2. Solution

This project implements a multi-agent Quality Engineering Co-Pilot using the Google ADK.  
The system automatically:

1. Loads and profiles the SECOM semiconductor dataset.  
2. Performs SPC-style analytics on the most variable features.  
3. Detects deviations and out-of-control patterns.  
4. Computes correlations with the failure label.  
5. Generates likely root-cause hypotheses.  
6. Produces an executive-ready quality report.

Agents are orchestrated sequentially and communicate via structured state using ADK’s `SequentialAgent` and `InMemoryRunner`.

---

## 3. Architecture

### 3.1 High-Level Overview

```
User
 │
 ▼
Coordinator / SequentialAgent
 │
 ├── Ingestion Agent
 │      - Loads SECOM dataset
 │      - Profiles numeric features
 │
 ├── Analytics Agent
 │      - Computes SPC metrics (mean, std, 3σ limits)
 │      - Detects out-of-control points
 │
 ├── Root Cause Agent
 │      - Correlates features with failure label
 │      - Synthesizes SPC + correlation insights
 │
 └── Narrative Agent
        - Produces the executive-quality report
        - Summarizes findings and recommendations
```

### 3.2 Agents and Tools Used

- **LLM Agents**  
  IngestionAgent, AnalyticsAgent, RootCauseAgent, NarrativeAgent

- **SequentialAgent**  
  Orchestrates workflow: ingestion → analytics → root cause → reporting

- **LoopAgent**  
  Optional monitoring loop for repeated batch runs

- **Custom Tools (FunctionTool)**  
  - `load_secom_data`  
  - `compute_spc_for_top_features`  
  - `correlate_failures_with_features`  

- **Built-in Code Execution**  
  Pandas and NumPy used inside tool functions

### 3.3 A2A Communication

Agent outputs are stored in session state via `output_key`:

- `data_profile`
- `analytics_summary`
- `root_cause_summary`

These keys form a simple A2A protocol, enabling downstream agents to directly consume structured results.

---

## 4. Setup Instructions

### 4.1 Requirements

- Python 3.9+  
- Google API Key  
- SECOM dataset (user-provided)

Download SECOM dataset:

[UCI SECOM semiconductor dataset on Kaggle](https://www.kaggle.com/datasets/paresh2047/uci-semcom)

Save as:

```
data/secom.csv
```

### 4.2 Installation

```
git clone https://github.com/JLseeTHIS/secom-quality-agent.git
cd secom_quality_agent_project

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 4.3 Environment Variables

```
export GOOGLE_API_KEY="your-key"
export SECOM_CSV_PATH="data/secom.csv"
```

### 4.4 Running the Pipeline

```
python -m secom_quality_agent.main
```

This will output the final executive-quality report to the console.

---

## 5. Implemented Key Concepts

### Multi-Agent System  
- LLM-powered agents  
- SequentialAgent orchestration  
- LoopAgent for optional monitoring

### Tools  
- Custom FunctionTools  
- Built-in code execution (Python analytics)

### Sessions & Memory  
- InMemoryRunner state management  
- Structured context compaction (summaries, top features, truncated anomaly lists)

### Long-Running Operations  
- Multi-stage feature analysis  
- LoopAgent for repeated runs

### Observability  
- Event streaming via `run_async`  
- Analytics metrics stored in session state

### Agent Evaluation  
- Quantitative checks (SPC anomalies vs failure correlations)  
- Qualitative evaluation through narrative synthesis

### A2A Protocol  
- `output_key` products used as structured inputs for downstream agents

### Deployment  
- Local execution  
- Compatible with Kaggle and Google Colab notebooks

---

# Dataset  
**SECOM Semiconductor Manufacturing Dataset**  
UCI Machine Learning from [kaggle repository](https://www.kaggle.com/datasets/paresh2047/uci-semcom).  
Contains 590 sensor features and a binary failure label. Suitable for drift analysis, SPC, anomaly detection, and multivariate quality analytics.

## Deployment

This project is structured for deployment on the Google Agent Engine or any cloud-based runtime such as Google Cloud Run. The agent system uses a standalone root agent (`root_agent`) executed through a dedicated application entrypoint (`main()` in `main.py`) using the `InMemoryRunner`. This mirrors the execution model of the Agent Engine runtime.

### Deployment Architecture
```
Container / Service Runtime
│
└── main() → asyncio.run(run_once())
│
└── InMemoryRunner
│
└── root_agent (SequentialAgent)
```

The following design choices enable deployment:

- A single executable entrypoint (`main()`)
- Explicit environment configuration (`GOOGLE_API_KEY`, `SECOM_CSV_PATH`)
- Stateless execution aside from session state managed by the ADK
- No UI or notebook dependencies
- Clean separation between agent logic (`agents.py`) and execution (`main.py`)

### Cloud Run Compatibility

This repository can be containerized and deployed to Cloud Run with the following properties:

- No server-bound filesystem dependencies except the SECOM dataset path  
- Stateless request handling via the `run_once()` execution  
- Standard Python environment compatible with Cloud Run’s container runtime  
- Logging and output occur through standard output and HTML report generation

A minimal Cloud Run-compatible entrypoint is already provided through:

```python
def main():
    asyncio.run(run_once())
```
This entrypoint can be invoked by a web server framework (FastAPI/Flask) or directly by Cloud Run.

### Agent Engine Compatibility
The project follows the structure required by the Google Agent Development Kit:
- A defined root_agent representing the deployable agent
- A consistent application name (secom_quality_agent_app)
- Tool definitions compatible with the ADK tool runtime
- Session and state handling via the ADK InMemoryRunner
This makes the application compatible with the Agent Engine’s service-oriented execution model.

### Example Deployment Workflow (Cloud Run)
The following high-level workflow can be used to deploy:
- Build a container image
- Push the container to Google Artifact Registry
- Deploy the container to Cloud Run
- Set environment variables (GOOGLE_API_KEY, SECOM_CSV_PATH)
- Invoke the service endpoint to run the agent and generate the report

## Sample Output
A sample output report generated by the deployed pipeline is available as:
[secom_quality_report.html](./secom_quality_report.html)

# Summary

This project demonstrates a full multi-agent analytical workflow using the Google ADK on a real manufacturing dataset. It includes sequential LLM agents, custom computational tools, session-based state, structured A2A communication, and executive-level narrative reporting, satisfying the evaluation criteria of the Google 5-Day Agent Intensive.

## Notes

- This example assumes you have access to the Google GenAI / ADK stack (`google-adk`,
  `google-genai`).
- The code is intentionally minimal and readable so you can modify prompts, tools,
  or add evaluation logic for your Capstone. 
- Some components were developed with assistance from AI tooling.
- Do not use as-is for production. Verification and validation is your responsibility! This code comes with ABSOLUTELY NO WARRANTY.