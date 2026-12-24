# 🤖 GAIA Level 1 AI Agent — LangGraph + Gemini + Groq Auto-Fallback

An intelligent, multi-tool AI agent built for the **Hugging Face AI Agents Course — Unit 4 Final Assignment**.

The project uses **LangGraph** to orchestrate an LLM-powered agent capable of solving GAIA Level 1 benchmark questions through web search, knowledge retrieval, Python execution, document processing, and multimodal understanding.

It features a smart LLM routing system that uses Google Gemini as the primary provider and automatically switches to Groq when the primary provider fails or returns an empty response.

## 🚀 Key Features

- **Agent Orchestration:** LangGraph with `StateGraph`, `ToolNode`, and `tools_condition`.
- **Multi-LLM Routing:** Google Gemini with automatic model rotation.
- **Automatic Fallback:** Groq models when Gemini encounters failures or produces blank answers.
- **Web Search:** DuckDuckGo-powered information retrieval.
- **Knowledge Retrieval:** Wikipedia search with keyword-based section extraction.
- **Webpage Extraction:** BeautifulSoup-based webpage parsing.
- **Python Execution:** Executes Python code for calculations and data processing.
- **YouTube Integration:** Retrieves video transcripts using `youtube-transcript-api`.
- **RAG Pipeline:** LlamaIndex with Hugging Face embeddings for long documents.
- **Multimodal Processing:** PDF, Excel, Python, text, image, and audio inputs.
- **Image Understanding:** Gemini Vision for image-based questions.
- **Audio Transcription:** Local speech-to-text using Faster-Whisper.
- **Benchmark Automation:** Downloads questions, processes attachments, saves answers, resumes interrupted runs, and submits results.

## 🏗️ Architecture

```mermaid
flowchart TD
    A[GAIA Question / Attachment] --> B[Input Detection & Processing]
    B --> C[LangGraph Agent]
    C --> D[LLM Router]
    D --> E[Google Gemini]
    E -->|Failure / Blank Answer| F[Groq Fallback]
    D --> G[Tool Selection]
    F --> G
    G --> H[DuckDuckGo Search]
    G --> I[Wikipedia Search]
    G --> J[Webpage Fetcher]
    G --> K[Python Executor]
    G --> L[YouTube Transcript]
    G --> M[LlamaIndex RAG]
    H --> N[Tool Results]
    I --> N
    J --> N
    K --> N
    L --> N
    M --> N
    N --> C
    C --> O[Answer Cleaning]
    O --> P[Final Answer]
    P --> Q[GAIA Submission]
```

## 🧰 Technology Stack

| Component | Technology |
|---|---|
| Agent Framework | LangGraph |
| LLM Integration | LangChain |
| Primary LLM | Google Gemini |
| Fallback LLM | Groq |
| Web Search | DuckDuckGo |
| Knowledge Retrieval | Wikipedia API |
| Web Scraping | BeautifulSoup |
| RAG Framework | LlamaIndex |
| Embeddings | all-MiniLM-L6-v2 |
| Image Understanding | Gemini Vision |
| Audio Transcription | Faster-Whisper |
| PDF Processing | PyMuPDF |
| Excel Processing | Pandas, OpenPyXL |
| Programming Language | Python |

## 🔧 Agent Tools

The agent has six main tools:

### 1. Web Search — DuckDuckGo
Searches the internet and retrieves relevant titles, descriptions, and URLs.

### 2. Wikipedia Search
Searches Wikipedia articles and supports keyword-based extraction of relevant sections.

### 3. Webpage Fetcher
Uses BeautifulSoup to extract readable text from webpages while removing unnecessary HTML elements.

### 4. Python Code Executor
Executes Python code in a separate subprocess.

Useful for:
- Mathematical calculations.
- Excel data analysis.
- Counting and data manipulation.
- String operations.
- Exact computational tasks.

### 5. YouTube Transcript
Extracts video captions and transcripts using `youtube-transcript-api`, allowing the agent to answer questions about YouTube videos.

### 6. RAG — LlamaIndex
Processes long attached documents using:
- Sentence splitting.
- Hugging Face embeddings.
- Vector indexing.
- Similarity-based retrieval.

Embedding model: `sentence-transformers/all-MiniLM-L6-v2`

The RAG tool is dynamically created when a long document is provided.

## 🧠 Smart LLM Router

One of the main features is the automatic model-routing mechanism.

**Primary provider: Google Gemini**

The router attempts multiple Gemini models:

- `gemini-3.6-flash`
- `gemini-3.1-flash-lite`
- `gemini-3.5-flash-lite`
- `gemini-3.8-flash`

**Fallback provider: Groq**

If Gemini fails or returns a blank answer, the system switches to Groq:

- `openai/gpt-oss-120b`
- `qwen/qwen3.8-27b`
- `openai/gpt-oss-20b`

The router handles:
- API rate limits (429).
- Daily quota exhaustion.
- Unavailable models (404).
- Service overload (503).
- Empty model responses.

The system also includes provider-specific delays and model caching.

## 📂 Multimodal Input Processing

The agent supports different input types:

| Input | Processing |
|---|---|
| PDF | PyMuPDF text extraction |
| Excel | Pandas and OpenPyXL |
| Python | Source reading and execution |
| Text | Direct text extraction |
| Images | Gemini Vision |
| Audio | Faster-Whisper transcription |
| YouTube URLs | Transcript extraction |

For long documents, the system creates a RAG index instead of passing the entire document directly to the LLM.

## 🔄 LangGraph Workflow

The agent uses a message-based LangGraph workflow.

1. The user submits a question.
2. The input processor identifies the question and any attachment.
3. The LLM receives the question and available tool descriptions.
4. The LLM decides whether a tool is required.
5. `tools_condition` determines whether to execute a tool or return a response.
6. `ToolNode` executes the selected tool.
7. Tool results are passed back to the LLM.
8. The process continues until the agent produces a final answer.
9. The answer cleaner extracts the exact final response.
10. If the primary provider fails or returns an empty answer, the fallback provider is attempted.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://huggingface.co/spaces/suyashmath/gaia-agent
cd gaia-agent
```

Alternatively, download the notebook and run it in Google Colab.

### 2. Install Dependencies

```bash
pip install -q -U \
    langchain \
    langchain-core \
    langgraph \
    langchain-google-genai \
    langchain-openai \
    langchain-community \
    llama-index-core \
    llama-index-embeddings-huggingface \
    sentence-transformers \
    pymupdf \
    openpyxl \
    beautifulsoup4 \
    ddgs \
    requests \
    faster-whisper \
    youtube-transcript-api
```

### 3. Configure API Keys

You need API keys from:

- Google AI Studio: https://aistudio.google.com/
- Groq Console: https://console.groq.com/keys

Set the environment variables:

```python
import os

os.environ["GOOGLE_API_KEY"] = "YOUR_GEMINI_API_KEY"
os.environ["GROQ_API_KEY"] = "YOUR_GROQ_API_KEY"
```

For Google Colab, you can also configure these keys through Colab Secrets.

**Important:** Never commit API keys to GitHub.

### 4. Run the Notebook

Open `GAIA_Agent.ipynb` in Google Colab and execute the cells sequentially.

The notebook initializes:
- API configuration.
- Agent tools.
- Document processing.
- LLM routing.
- LangGraph workflow.
- GAIA benchmark evaluation.

## 🏆 GAIA Benchmark Evaluation

The project integrates with the official Hugging Face GAIA Unit 4 scoring API.

The notebook automatically:

1. Retrieves the available benchmark questions.
2. Downloads associated attachments.
3. Processes each question using the agent.
4. Stores generated answers in `submission_answers.json`.
5. Resumes previously saved answers after interruption.
6. Submits the answers to the scoring endpoint.

**Benchmark API:**

https://agents-course-unit4-scoring.hf.space

The notebook is configured for the GAIA Level 1 assignment.

## 📁 Project Structure

```text
GAIA-Agent/
│
├── GAIA_Agent.ipynb
│
├── task_files/
│   └── Downloaded benchmark attachments
│
├── submission_answers.json
│   └── Cached benchmark answers
│
└── README.md
```

## 🎯 Project Objectives

This project explores how multiple AI components can work together to create an autonomous, tool-using agent.

Key learning objectives:

- Building agent workflows with LangGraph.
- Implementing LLM function calling and tool execution.
- Integrating multiple LLM providers.
- Designing automatic model fallback mechanisms.
- Implementing RAG for long-context document retrieval.
- Building multimodal input pipelines.
- Evaluating AI agents using the GAIA benchmark.

## 🔮 Future Improvements

- Improve reasoning and multi-step planning.
- Add more specialized tools for complex GAIA questions.
- Improve retrieval accuracy and document chunking.
- Implement better tool-selection strategies.
- Add agent observability and tracing using Langfuse.
- Improve benchmark accuracy through systematic error analysis.
- Explore local LLM deployment using Ollama.

## 👨‍💻 Author

**Suyash Mathur**

AI Agents | LangGraph | LLMs | RAG | Multimodal AI

GitHub: https://github.com/suyashmathur

Hugging Face: https://huggingface.co/suyashmath

---

*Built as part of the Hugging Face AI Agents Course — Unit 4 Final Assignment.*
