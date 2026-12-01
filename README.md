# AI Support Assistant

A minimal, reproducible demonstration of a local LLM application for customer-support ticket triage.

## What it demonstrates

- A simple user interface built with Streamlit.
- Integration with a locally hosted language model through the Ollama HTTP API.
- A concrete use case: ticket categorisation, priority estimation, summarisation and response drafting.
- Basic performance and quality evaluation: category accuracy, priority accuracy, valid structured-output rate and end-to-end latency.
- Reproducible setup instructions and a small labelled benchmark.

## Architecture

`Browser -> Streamlit UI -> Python application -> Ollama REST API -> Qwen 2.5 3B Instruct`

The model runs locally. Ticket text is not sent to a cloud AI provider by this application.

## Requirements

- Python 3.10 or newer.
- Ollama installed and running: https://ollama.com/
- Enough RAM for the selected model. The 3B model is a lightweight starting point, but actual memory needs depend on quantisation and runtime configuration.
- Internet access for the initial model download and Python package installation.

## Setup

### 1. Download the model

Install and launch Ollama, then run:

```bash
ollama pull qwen2.5:3b
```

Check that the model is available:

```bash
ollama list
```

Ollama normally exposes its local API at `http://localhost:11434`.

### 2. Create a Python environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Run the benchmark

In the application, select **Run benchmark**. The app evaluates six small labelled examples and reports:

- **Category accuracy**: proportion of correctly classified categories.
- **Priority accuracy**: proportion of correctly classified priorities.
- **Valid JSON rate**: proportion of successful responses matching the expected schema.
- **Mean latency**: mean end-to-end response time for the test cases.

The benchmark is intentionally small and illustrative. It is not a statistically robust evaluation and its labels are subjective. For a meaningful product evaluation, expand the dataset, define annotation rules, use multiple annotators where possible, and report confidence intervals.

## Measuring hardware impact

To compare machines or hardware configurations:

1. Use the same model tag and Ollama version.
2. Use the same benchmark cases and prompt.
3. Restart Ollama before each cold-start measurement.
4. Run at least two rounds: one cold run and several warm runs.
5. Record the machine, OS, CPU, GPU/NPU, RAM, model quantisation and power mode.
6. Compare latency and quality together; faster output is not necessarily better output.

The interface also displays Ollama's generated-token count and generation duration when the runtime returns those fields. This is a generation-throughput indicator, not a complete hardware benchmark.

## Configuration

Environment variables:

```bash
export OLLAMA_URL=http://localhost:11434
export OLLAMA_MODEL=qwen2.5:3b
```

PowerShell:

```powershell
$env:OLLAMA_URL="http://localhost:11434"
$env:OLLAMA_MODEL="qwen2.5:3b"
```

The model can also be changed in the application's sidebar, provided it has already been pulled with Ollama.

## Limitations and responsible use

- Model classifications and priority estimates can be wrong. A human should review outputs before acting on them.
- The model may produce plausible but incorrect troubleshooting advice.
- The benchmark is tiny and does not measure factual correctness or usefulness of the drafted response.
- Latency depends on model loading, hardware, quantisation, runtime settings and background load.
- This prototype does not implement authentication, access control, persistence, monitoring or production-grade logging.
- Do not use real personal or confidential customer data in this demonstration.

## Suggested extensions

- Add a larger, reviewed evaluation dataset and a confusion matrix.
- Compare two model sizes or quantisation levels.
- Add a response-quality rubric with human evaluation.
- Export benchmark results to CSV.
- Add a second inference backend (for example, a hosted API) and compare privacy, cost and latency.
