"""
Simple LangGraph GAIA Level 1 Agent
Model: Local Qwen via Ollama (qwen2.5:7b) — NO API keys required.
Tools: DuckDuckGo web_search + LlamaIndex rag_search.
"""

import os
import re
import pymupdf
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

# ---------------------------------------------------------------------------
# 1. Input Identification & File Processing
# ---------------------------------------------------------------------------


def identify_input(example, data_dir=""):
    question = example.get("Question") or example.get("question") or ""
    file_path = example.get("file_path") or example.get("file_name")

    if not file_path:
        return {"question": question, "input_type": "text", "file_path": None}

    full_path = file_path if os.path.isabs(file_path) else os.path.join(data_dir, file_path)

    if not os.path.exists(full_path):
        return {"question": question, "input_type": "missing", "file_path": full_path}

    extension = os.path.splitext(full_path)[1].lower()

    if extension == ".pdf":
        file_type = "pdf"
    elif extension in [".txt", ".md", ".csv", ".tsv", ".json", ".py", ".xml", ".yaml", ".yml", ".html"]:
        file_type = "text_file"
    elif extension in [".xlsx", ".xls"]:
        file_type = "excel"
    elif extension in [".jpg", ".jpeg", ".png", ".webp"]:
        file_type = "image"
    elif extension in [".mp3", ".wav", ".ogg", ".flac"]:
        file_type = "audio"
    elif extension in [".mp4", ".avi", ".mov"]:
        file_type = "video"
    else:
        file_type = "other"

    return {"question": question, "input_type": file_type, "file_path": full_path}


def process_input(result):
    question = result["question"]
    input_type = result["input_type"]
    file_path = result["file_path"]
    content = None

    if input_type == "pdf":
        doc = pymupdf.open(file_path)
        content = "".join(page.get_text() for page in doc)
        doc.close()
    elif input_type == "excel" and file_path:
        try:
            import pandas as pd
            sheets = pd.read_excel(file_path, sheet_name=None)
            content = "\n\n".join(
                f"Sheet: {name}\n{df.to_csv(index=False)}" for name, df in sheets.items()
            )
        except Exception:
            content = None
    elif input_type in ["text_file", "other"] and file_path:
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except Exception:
            content = None

    return {
        "question": question,
        "input_type": input_type,
        "file_path": file_path,
        "content": content,
    }


# ---------------------------------------------------------------------------
# 2. Tool 1: DuckDuckGo Web Search
# ---------------------------------------------------------------------------

search = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """Search the web for information related to the query."""
    try:
        return search.run(query)
    except Exception as e:
        return f"Web search error: {e}"


# ---------------------------------------------------------------------------
# 3. Tool 2: RAG with LlamaIndex
# ---------------------------------------------------------------------------

_embedding_model = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _embedding_model


def create_rag_index(content):
    document = Document(text=content)
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    return VectorStoreIndex.from_documents(
        [document],
        transformations=[splitter],
        embed_model=get_embedding_model(),
    )


def retrieve_information(index, question):
    retriever = index.as_retriever(similarity_top_k=3)
    results = retriever.retrieve(question)
    return "\n\n".join(node.text for node in results)


def make_rag_tool(index):
    @tool
    def rag_search(question: str) -> str:
        """Search the attached document for information relevant to the question."""
        return retrieve_information(index, question)

    return rag_search


# ---------------------------------------------------------------------------
# 4. System Prompt, Answer Cleaner & LangGraph Agent
# ---------------------------------------------------------------------------

system_prompt = """You are an intelligent AI agent designed to solve GAIA benchmark questions.

Your responsibilities:
1. Understand the question carefully.
2. Use `web_search` for external or current information.
3. Use `rag_search` when a document is attached to retrieve relevant passages.
4. Perform calculations carefully step by step.
5. Do not guess when you can search or check the document.
6. End your response with EXACTLY this format on the last line:
FINAL ANSWER: [YOUR FINAL ANSWER]

Formatting rules for [YOUR FINAL ANSWER]:
- Output ONLY the short answer — no extra words, no markdown, no trailing period.
- Numbers: plain digits without commas or units unless requested (e.g., 42).
- Lists: comma-separated with one space after each comma (e.g., apple, banana).
"""


def clean_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()

    match = list(re.finditer(r"FINAL\s*ANSWER\s*:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL))
    if match:
        answer = match[-1].group(1).strip().splitlines()[0].strip()
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        answer = lines[-1] if lines else text

    answer = re.sub(r"^\[(.*)\]$", r"\1", answer).strip()
    answer = answer.strip("`").strip('"').strip("'").strip()
    if answer.endswith(".") and not re.search(r"\b[A-Za-z]\.$", answer):
        answer = answer[:-1].strip()
    return answer


class GAIAAgent:
    def __init__(self, model_name: str = MODEL_NAME):
        self.llm = ChatOllama(model=model_name, temperature=0, num_ctx=8192)

    def _build_graph(self, rag_tool=None):
        tools = [web_search]
        if rag_tool is not None:
            tools.append(rag_tool)

        llm_with_tools = self.llm.bind_tools(tools)

        def assistant(state: MessagesState):
            messages = [SystemMessage(content=system_prompt), *state["messages"]]
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}

        builder = StateGraph(MessagesState)
        builder.add_node("assistant", assistant)
        builder.add_node("tools", ToolNode(tools))
        builder.add_edge(START, "assistant")
        builder.add_conditional_edges("assistant", tools_condition)
        builder.add_edge("tools", "assistant")
        return builder.compile()

    def __call__(self, question: str, file_path: str = None) -> str:
        gaia_input = identify_input({"Question": question, "file_path": file_path})
        processed_data = process_input(gaia_input)
        content = processed_data["content"]

        rag_tool = None
        prompt = gaia_input["question"]

        if content:
            if len(content) <= 3500:
                prompt += "\n\nAttached document content:\n" + content
            else:
                index = create_rag_index(content)
                rag_tool = make_rag_tool(index)
                prompt += "\n\nA long document is attached. Use `rag_search` to find relevant information."

        agent = self._build_graph(rag_tool=rag_tool)
        response = agent.invoke(
            {"messages": [HumanMessage(content=prompt)]},
            config={"recursion_limit": 15},
        )
        return clean_answer(response["messages"][-1].content)
