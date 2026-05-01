# Plot Generation with Reflection

A self-improving data visualization pipeline that uses multimodal LLM feedback to iteratively refine charts. The agent generates a chart, visually critiques it, then produces an improved version — all autonomously.

---

## Workflow

```mermaid
flowchart TD
    CSV["📄 coffee_sales.csv"]:::data

    subgraph PREP ["Data Preparation"]
        direction TB
        CSV -->|read_csv| DF["DataFrame\ndate · time · price\ncoffee_name · cash_type\nyear · month · quarter"]:::data
    end

    subgraph PHASE1 ["Phase 1 — Generate"]
        direction TB
        P1["Prompt v1\n+ instruction\n+ DataFrame schema\n+ out_path_v1"]:::prompt
        LLM1["🤖 LLM Call 1\ngpt-4o-mini (generation_model)\nGenerate chart code"]:::llm
        CODE1["Python Code v1\n&lt;execute_python&gt; block"]:::code
        EXEC1["exec(code, df)\nRun matplotlib code"]:::exec
        CHART1["🖼️ chart_v1.png\nFirst visualization"]:::chart

        P1 --> LLM1 --> CODE1 --> EXEC1 --> CHART1
    end

    subgraph PHASE2 ["Phase 2 — Reflect &amp; Refine"]
        direction TB
        ENC["encode_image_b64\nchart_v1.png → base64"]:::util
        P2["Prompt v2\n+ original instruction\n+ code_v1\n+ base64 image\n+ out_path_v2"]:::prompt
        LLM2["🤖 LLM Call 2\no4-mini (reflection_model) + vision\nCritique &amp; improve code"]:::llm
        CODE2["Python Code v2\nRefined matplotlib code"]:::code
        EXEC2["exec(code, df)\nRun refined code"]:::exec
        CHART2["🖼️ chart_v2.png\nRefined visualization"]:::chart

        ENC --> P2 --> LLM2 --> CODE2 --> EXEC2 --> CHART2
    end

    PREP --> PHASE1
    CHART1 --> ENC
    DF -.->|"passed to exec"| EXEC1
    DF -.->|"passed to exec"| EXEC2

    classDef data    fill:#d4edda,stroke:#28a745,color:#155724
    classDef prompt  fill:#fff3cd,stroke:#ffc107,color:#856404
    classDef llm     fill:#e2d9f3,stroke:#6f42c1,color:#3d1a78
    classDef code    fill:#cce5ff,stroke:#004085,color:#004085
    classDef exec    fill:#fde8d8,stroke:#e8630a,color:#7d3009
    classDef chart   fill:#f8d7da,stroke:#dc3545,color:#721c24
    classDef util    fill:#d1ecf1,stroke:#0c5460,color:#0c5460
```

---

## Project Structure

```text
plot_generation_with_reflection/
├── main.py              # Orchestration — runs Phase 1 and Phase 2
├── config.py            # Model selection, prompt templates, output paths
├── utils.py             # Data loading, code extraction, code execution
├── w_utils.py           # Model API wrapper (OpenAI + Anthropic), image encoding
├── coffee_sales.csv     # Input dataset (coffee transactions)
├── chart_v1.png         # Output — first generated chart
└── chart_v2.png         # Output — refined chart after visual critique
```

---

## How It Works

### Phase 1 — Generate

1. `utils.load_coffee_sales()` reads `coffee_sales.csv` and enriches it with `year`, `month`, and `quarter` columns.
2. A structured prompt describing the DataFrame schema and the user's instruction is sent to `gpt-4o-mini` (`generation_model`).
3. The LLM returns Python code wrapped in `<execute_python>` tags.
4. `utils.run_code()` executes the code with `exec()`, passing the live DataFrame — matplotlib saves `chart_v1.png`.

### Phase 2 — Reflect & Refine

1. `w_utils.encode_image_b64()` converts `chart_v1.png` to a base64 string.
2. A critique prompt is assembled containing the original instruction, the v1 code, and the v1 image.
3. A multimodal call to `o4-mini` (`reflection_model`) with vision returns JSON feedback and an improved code block. A stronger reasoning model is used here because critique requires deeper analysis than initial generation.
4. The refined code is executed identically, saving `chart_v2.png`.

---

## Setup

### Requirements

```bash
pip install openai anthropic pandas matplotlib python-dotenv
```

### Environment Variables

Create a `.env` file:

```env
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...   # Optional — used if switching to a Claude model
```

### Run

```bash
python main.py
```

Output charts are written to `chart_v1.png` (initial) and `chart_v2.png` (refined).

---

## Configuration

Edit `config.py` to change behaviour:

| Setting | Default | Description |
| --- | --- | --- |
| `generation_model` | `gpt-4o-mini` | Model for Phase 1 — fast, good at code generation |
| `reflection_model` | `o4-mini` | Model for Phase 2 — stronger reasoning for visual critique |
| `instruction` | Q1 coffee sales comparison | The natural-language chart request |
| `out_path_v1` | `chart_v1.png` | Path for the first chart |
| `out_path_v2` | `chart_v2.png` | Path for the refined chart |

Using different models per phase is intentional: a fast model handles the straightforward code generation task, while a stronger reasoning model handles the more demanding critique and improvement task. Either model can be swapped for a Claude model — `w_utils.call_model()` detects `"claude"` in the model name and routes to the Anthropic client automatically.

---

## Example Output

The pipeline was run on the included `coffee_sales.csv` with the instruction:
> *"Create a plot comparing Q1 coffee sales in 2024 and 2025 using the data in coffee_sales.csv."*

### Chart V1 — Initial generation (`gpt-4o-mini`)

![Chart V1](chart_v1.png)

### Reflection feedback (`o4-mini`)

> *"The original chart relies on pandas' default styling, leading to undifferentiated bar colors, no value labels, and crowded x-labels. The improved version uses explicit Matplotlib grouped bars with distinct colors, fixed ordering, gridlines, value annotations, and an adjusted layout for better readability."*

### Chart V2 — After reflection (`o4-mini`)

![Chart V2](chart_v2.png)

The refined chart adds distinct colors per year, value annotations on each bar, a y-axis grid, and a sorted consistent coffee ordering — all improvements identified autonomously by the reflection step.

---

## Key Design Choices

- **Reflection loop**: The second LLM call receives the *image* of its own output, enabling genuine visual critique rather than just code review.
- **Provider abstraction**: A single `call_model()` function handles both OpenAI and Anthropic, making model swaps a one-line config change.
- **Sandboxed execution**: Generated code runs in an isolated `exec` namespace — only the DataFrame and standard libraries are injected.
- **Structured output**: The LLM is instructed to wrap code in `<execute_python>` tags, making extraction reliable with a simple regex.
