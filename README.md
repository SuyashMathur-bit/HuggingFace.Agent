---
title: GAIA Level 1 Agent
emoji: 🤖
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
---

# My GAIA Level 1 Agent (LangGraph + Local Qwen + DuckDuckGo + RAG)

A simple, clean agent built for the **Hugging Face Agents Course Unit 4 Final Assignment**:
- **Model:** Local `qwen2.5:7b` via Ollama (`ChatOllama`) running on Google Colab T4 GPU — no API keys needed.
- **Tools:** `web_search` (DuckDuckGo) and `rag_search` (LlamaIndex + `sentence-transformers/all-MiniLM-L6-v2`).
- **Orchestration:** LangGraph (`StateGraph`, `ToolNode`, `tools_condition`).
- **Code files:** See `agent.py` and `GAIA_Agent_Completed.ipynb` in the **Files** tab.
