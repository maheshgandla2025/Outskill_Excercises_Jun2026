from __future__ import annotations

import hashlib
import html
import json
import os
import re
import tempfile
import traceback
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Iterable

import streamlit as st
from dotenv import load_dotenv
try:
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
except ImportError:  # pragma: no cover - compatibility fallback
    from langchain.agents import AgentExecutor  # type: ignore
    try:
        from langchain.agents import create_tool_calling_agent
    except ImportError:  # pragma: no cover - compatibility fallback
        from langchain.agents import create_openai_tools_agent as create_tool_calling_agent  # type: ignore
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


APP_TITLE = "Agentic PDF-first RAG"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CHAT_MODEL = os.getenv("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini")
DEFAULT_EMBEDDING_MODEL = os.getenv("OPENROUTER_EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_TAVILY_API_URL = "https://api.tavily.com/search"


load_dotenv()


@dataclass
class RetrievedChunk:
    text: str
    page: str
    score: float
    source: str


def init_state() -> None:
    """Initialize Streamlit session state."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pdf_name", None)
    st.session_state.setdefault("pdf_fingerprint", None)
    st.session_state.setdefault("vectorstore", None)
    st.session_state.setdefault("pdf_chunks", [])
    st.session_state.setdefault("retrieval_debug", [])
    st.session_state.setdefault("last_source_label", "")
    st.session_state.setdefault("last_tool_trace", [])
    st.session_state.setdefault("last_answer", "")


def set_page_layout() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="PDF", layout="wide")
    st.markdown(
        """
        <style>
            .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
            .source-pill {
                display: inline-block;
                padding: 0.25rem 0.6rem;
                border-radius: 999px;
                border: 1px solid rgba(128,128,128,0.28);
                background: rgba(128,128,128,0.08);
                font-size: 0.88rem;
                margin-bottom: 0.5rem;
            }
            .chunk-box {
                border: 1px solid rgba(128,128,128,0.22);
                border-radius: 0.5rem;
                padding: 0.75rem 0.85rem;
                margin-bottom: 0.65rem;
                background: rgba(128,128,128,0.04);
            }
            .chunk-meta {
                color: rgba(127,127,127,0.95);
                font-size: 0.85rem;
                margin-bottom: 0.35rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_settings() -> dict[str, str]:
    st.sidebar.title("Settings")
    st.sidebar.caption("OpenRouter powers the chat model and embeddings.")

    openrouter_key = st.sidebar.text_input(
        "OpenRouter API key",
        type="password",
        value=os.getenv("OPENROUTER_API_KEY", ""),
        help="Used for the chat model and embeddings.",
    )
    tavily_key = st.sidebar.text_input(
        "Tavily API key",
        type="password",
        value=os.getenv("TAVILY_API_KEY", ""),
        help="Used only when the agent chooses web search.",
    )
    chat_model = st.sidebar.text_input(
        "Chat model",
        value=DEFAULT_CHAT_MODEL,
        help="Any OpenRouter chat model that supports tool calling.",
    )
    embedding_model = st.sidebar.text_input(
        "Embedding model",
        value=DEFAULT_EMBEDDING_MODEL,
        help="OpenRouter-compatible embedding model string.",
    )

    st.sidebar.divider()
    st.sidebar.markdown("### Routing")
    st.sidebar.write("1. Search the PDF first.")
    st.sidebar.write("2. Answer from PDF if the context is strong enough.")
    st.sidebar.write("3. Otherwise use the agent with Tavily, Wikipedia, or arXiv.")

    return {
        "openrouter_key": openrouter_key.strip(),
        "tavily_key": tavily_key.strip(),
        "chat_model": chat_model.strip(),
        "embedding_model": embedding_model.strip(),
    }


def _try_build_chat_model(api_key: str, model: str, temperature: float = 0.0) -> ChatOpenAI:
    variants = [
        {
            "api_key": api_key,
            "base_url": OPENROUTER_BASE_URL,
            "model": model,
            "temperature": temperature,
        },
        {
            "openai_api_key": api_key,
            "openai_api_base": OPENROUTER_BASE_URL,
            "model": model,
            "temperature": temperature,
        },
        {
            "api_key": api_key,
            "base_url": OPENROUTER_BASE_URL,
            "model_name": model,
            "temperature": temperature,
        },
    ]
    last_error: Exception | None = None
    for kwargs in variants:
        try:
            return ChatOpenAI(**kwargs)
        except Exception as exc:  # pragma: no cover - constructor compatibility fallback
            last_error = exc
    raise RuntimeError(f"Unable to initialize chat model: {last_error}")


def _try_build_embeddings(api_key: str, model: str) -> OpenAIEmbeddings:
    variants = [
        {
            "api_key": api_key,
            "base_url": OPENROUTER_BASE_URL,
            "model": model,
        },
        {
            "openai_api_key": api_key,
            "openai_api_base": OPENROUTER_BASE_URL,
            "model": model,
        },
        {
            "api_key": api_key,
            "base_url": OPENROUTER_BASE_URL,
            "model_name": model,
        },
    ]
    last_error: Exception | None = None
    for kwargs in variants:
        try:
            return OpenAIEmbeddings(**kwargs)
        except Exception as exc:  # pragma: no cover - constructor compatibility fallback
            last_error = exc
    raise RuntimeError(f"Unable to initialize embeddings: {last_error}")


def build_models(openrouter_key: str, chat_model: str, embedding_model: str) -> tuple[ChatOpenAI, OpenAIEmbeddings]:
    if not openrouter_key:
        raise ValueError("OpenRouter API key is missing.")
    llm = _try_build_chat_model(openrouter_key, chat_model, temperature=0.0)
    embeddings = _try_build_embeddings(openrouter_key, embedding_model)
    return llm, embeddings


def fingerprint_upload(uploaded_file) -> str:
    data = uploaded_file.getvalue()
    return hashlib.sha256(data).hexdigest()


def save_uploaded_pdf(uploaded_file) -> str:
    suffix = ".pdf"
    temp_dir = tempfile.gettempdir()
    path = os.path.join(temp_dir, f"rag_upload_{fingerprint_upload(uploaded_file)}{suffix}")
    with open(path, "wb") as f:
        f.write(uploaded_file.getvalue())
    return path


def load_pdf_documents(pdf_path: str) -> list[Document]:
    loader = PyPDFLoader(pdf_path)
    return loader.load()


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1100,
        chunk_overlap=180,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_vectorstore(chunks: list[Document], embeddings: OpenAIEmbeddings) -> FAISS:
    if not chunks:
        raise ValueError("The PDF did not yield any text chunks.")
    return FAISS.from_documents(chunks, embeddings)


def format_page_label(metadata: dict[str, Any]) -> str:
    page = metadata.get("page")
    if page is None:
        return "page ?"
    try:
        return f"page {int(page) + 1}"
    except Exception:
        return f"page {page}"


def preview_text(text: str, max_len: int = 900) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3] + "..."


def recent_chat_history(limit: int = 6) -> str:
    items = st.session_state.messages[-limit:]
    lines = []
    for item in items:
        role = item.get("role", "user").title()
        content = " ".join(str(item.get("content", "")).split())
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines).strip()


def retrieve_pdf_chunks(vectorstore: FAISS, question: str, k: int = 4) -> list[RetrievedChunk]:
    scored_docs = vectorstore.similarity_search_with_score(question, k=k)
    chunks: list[RetrievedChunk] = []
    for doc, score in scored_docs:
        page_label = format_page_label(doc.metadata)
        source = doc.metadata.get("source") or "uploaded PDF"
        chunks.append(
            RetrievedChunk(
                text=doc.page_content.strip(),
                page=page_label,
                score=float(score),
                source=str(source),
            )
        )
    return chunks


def build_retrieval_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    history = recent_chat_history()
    lines = [
        "You are judging whether the retrieved PDF excerpts are enough to answer the user's question.",
        "Return strict JSON only with keys: enough_information (boolean), reason (string), confidence (number 0 to 1).",
        "Use the excerpts only. Do not use outside knowledge.",
        f"Conversation history:\n{history or 'None'}",
        f"Question: {question}",
        "Retrieved excerpts:",
    ]
    for idx, chunk in enumerate(chunks, start=1):
        lines.append(f"[{idx}] {chunk.page} | score={chunk.score:.4f}")
        lines.append(preview_text(chunk.text, 800))
    return "\n".join(lines)


def parse_json_loose(text: str) -> dict[str, Any] | None:
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


def judge_pdf_sufficiency(llm: ChatOpenAI, question: str, chunks: list[RetrievedChunk]) -> tuple[bool, str, float]:
    if not chunks:
        return False, "No PDF chunks were retrieved.", 0.0

    prompt = build_retrieval_prompt(question, chunks)
    try:
        result = llm.invoke(prompt)
        raw = result.content if hasattr(result, "content") else str(result)
        parsed = parse_json_loose(raw) or {}
        enough = bool(parsed.get("enough_information", False))
        reason = str(parsed.get("reason", "The model could not assess the PDF context."))
        confidence = float(parsed.get("confidence", 0.0))
        return enough, reason, confidence
    except Exception as exc:
        # Fall back to a simple heuristic if the judge call fails.
        top_score = chunks[0].score
        heuristic_enough = top_score <= 1.2
        reason = f"PDF sufficiency judge failed, using fallback heuristic: {exc}"
        return heuristic_enough, reason, 0.35


def build_pdf_answer_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    history = recent_chat_history()
    context_parts = []
    for idx, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"Excerpt {idx} ({chunk.page}, score={chunk.score:.4f}):\n{chunk.text}"
        )
    context = "\n\n".join(context_parts)
    return f"""
You answer questions using only the uploaded PDF excerpts.
If the excerpts do not contain the answer, say you cannot find it in the PDF.
Do not use outside knowledge.
Cite page references inline, like (page 2).
Keep the answer concise but complete.
If the conversation history is useful, respect it.

Question:
{question}

Conversation history:
{history or 'None'}

PDF excerpts:
{context}
""".strip()


def answer_from_pdf(llm: ChatOpenAI, question: str, chunks: list[RetrievedChunk]) -> str:
    prompt = build_pdf_answer_prompt(question, chunks)
    result = llm.invoke(prompt)
    return result.content if hasattr(result, "content") else str(result)


def _http_json(url: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None, method: str = "GET") -> dict[str, Any]:
    headers = headers or {}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def _http_text(url: str, headers: dict[str, str] | None = None) -> str:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def build_tools(tavily_api_key: str):
    @tool("tavily_web_search")
    def tavily_web_search(query: str) -> str:
        """Search the web for current information, news, pricing, products, and other time-sensitive questions."""
        if not tavily_api_key:
            return "Tavily API key is missing."
        payload = {
            "api_key": tavily_api_key,
            "query": query,
            "search_depth": "advanced",
            "max_results": 5,
            "include_answer": False,
            "include_raw_content": False,
        }
        try:
            data = _http_json(DEFAULT_TAVILY_API_URL, payload=payload, method="POST")
            results = data.get("results", [])
            if not results:
                return "No Tavily results were returned."
            lines = []
            for i, item in enumerate(results, start=1):
                title = item.get("title", "Untitled")
                url = item.get("url", "")
                snippet = item.get("content") or item.get("snippet") or ""
                lines.append(f"{i}. {title}\nURL: {url}\nSnippet: {snippet}")
            return "\n\n".join(lines)
        except Exception as exc:
            return f"Tavily search failed: {exc}"

    @tool("wikipedia_search")
    def wikipedia_search(query: str) -> str:
        """Use for background knowledge, definitions, history, people, organizations, and broad explanations."""
        try:
            search_url = (
                "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch="
                + urllib.parse.quote(query)
                + "&utf8=1&format=json&srlimit=3"
            )
            search_data = _http_json(search_url)
            matches = search_data.get("query", {}).get("search", [])
            if not matches:
                return "No Wikipedia results were returned."

            lines = []
            for item in matches:
                pageid = item.get("pageid")
                title = item.get("title", "Untitled")
                snippet = html.unescape(re.sub(r"<.*?>", "", item.get("snippet", "")))
                page_url = f"https://en.wikipedia.org/?curid={pageid}"
                lines.append(f"- {title}\n  URL: {page_url}\n  Snippet: {snippet}")
            return "\n".join(lines)
        except Exception as exc:
            return f"Wikipedia search failed: {exc}"

    @tool("arxiv_search")
    def arxiv_search(query: str) -> str:
        """Use for academic papers, research topics, AI/ML papers, scientific concepts, and technical citations."""
        try:
            api_url = (
                "http://export.arxiv.org/api/query?search_query="
                + urllib.parse.quote(f"all:{query}")
                + "&start=0&max_results=5"
            )
            xml_text = _http_text(api_url)
            root = ET.fromstring(xml_text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            entries = root.findall("atom:entry", ns)
            if not entries:
                return "No arXiv results were returned."
            lines = []
            for entry in entries:
                title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
                summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
                published = entry.findtext("atom:published", default="", namespaces=ns) or ""
                authors = ", ".join(
                    [
                        " ".join((a.findtext("atom:name", default="", namespaces=ns) or "").split())
                        for a in entry.findall("atom:author", ns)
                    ]
                )
                link = ""
                for link_node in entry.findall("atom:link", ns):
                    if link_node.attrib.get("rel") == "alternate":
                        link = link_node.attrib.get("href", "")
                        break
                lines.append(
                    f"- {title}\n  Authors: {authors}\n  Published: {published}\n  URL: {link}\n  Summary: {summary}"
                )
            return "\n".join(lines)
        except Exception as exc:
            return f"arXiv search failed: {exc}"

    return [tavily_web_search, wikipedia_search, arxiv_search]


def build_agent(llm: ChatOpenAI, tools: list[Any]) -> AgentExecutor:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert research assistant.
Use only the tools that are useful for the user's request.
Tool selection rules:
- tavily_web_search: current, recent, company, pricing, product updates, news, anything time-sensitive.
- wikipedia_search: general background, definitions, history, broad explanations.
- arxiv_search: academic papers, research topics, scientific concepts, technical citations.

Be honest. If the answer cannot be established, say so.
If PDF excerpts are provided, use them when helpful, but do not rely on them if they do not answer the question.
Always state which sources you used in the final answer.
""",
            ),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        return_intermediate_steps=True,
        handle_parsing_errors=True,
        max_iterations=4,
    )


def normalize_tool_name(name: str) -> str:
    name = name.replace("_", " ").strip()
    if name == "tavily web search":
        return "Tavily"
    if name == "wikipedia search":
        return "Wikipedia"
    if name == "arxiv search":
        return "arXiv"
    return name.title()


def render_intermediate_steps(steps: Iterable[Any]) -> list[str]:
    tools_used: list[str] = []
    for action, _observation in steps:
        tool_name = getattr(action, "tool", "")
        if tool_name:
            tools_used.append(normalize_tool_name(tool_name))
    deduped: list[str] = []
    for name in tools_used:
        if name not in deduped:
            deduped.append(name)
    return deduped


def build_agent_input(question: str, pdf_chunks: list[RetrievedChunk]) -> str:
    history = recent_chat_history()
    pdf_block = []
    for idx, chunk in enumerate(pdf_chunks, start=1):
        pdf_block.append(f"[{idx}] {chunk.page} | score={chunk.score:.4f}\n{chunk.text}")
    pdf_text = "\n\n".join(pdf_block) if pdf_block else "No useful PDF context was retrieved."
    return f"""
Conversation history:
{history or 'None'}

User question:
{question}

Relevant PDF excerpts from the uploaded document:
{pdf_text}

Use the PDF first if it answers the question. If not, choose the right external tool.
Return a final answer with a clear source line at the top.
""".strip()


def source_label_for_answer(pdf_used: bool, tools_used: list[str]) -> str:
    labels = []
    if pdf_used:
        labels.append("PDF")
    labels.extend(tools_used)
    if not labels:
        return "Unknown"
    seen: list[str] = []
    for item in labels:
        if item not in seen:
            seen.append(item)
    return " + ".join(seen)


def explicit_current_request(question: str) -> bool:
    q = question.lower()
    markers = [
        "latest",
        "current",
        "today",
        "recent",
        "news",
        "pricing",
        "price",
        "update",
        "release",
        "new",
        "now",
        "this week",
        "this month",
        "research paper",
        "arxiv",
        "cite",
        "citation",
        "paper",
        "study",
        "benchmark",
    ]
    return any(marker in q for marker in markers)


def run_pdf_first_rag(
    question: str,
    vectorstore: FAISS,
    llm: ChatOpenAI,
    agent_executor: AgentExecutor,
) -> dict[str, Any]:
    retrieved = retrieve_pdf_chunks(vectorstore, question, k=4)
    if not retrieved:
        return {
            "answer": "I could not retrieve any relevant text from the uploaded PDF.",
            "source_label": "PDF",
            "chunks": [],
            "tool_trace": [],
        }

    enough, reason, confidence = judge_pdf_sufficiency(llm, question, retrieved)
    pdf_hint = f"PDF sufficiency decision: {'enough' if enough else 'weak'} (confidence {confidence:.2f}). Reason: {reason}"

    if enough and not explicit_current_request(question):
        answer = answer_from_pdf(llm, question, retrieved)
        return {
            "answer": answer,
            "source_label": "PDF",
            "chunks": retrieved,
            "tool_trace": [],
            "judge_reason": pdf_hint,
        }

    agent_input = build_agent_input(question + "\n\n" + pdf_hint, retrieved)
    try:
        result = agent_executor.invoke({"input": agent_input})
        answer = result.get("output", "I could not produce an answer.")
        steps = result.get("intermediate_steps", [])
        tools_used = render_intermediate_steps(steps)
        source_label = source_label_for_answer(bool(retrieved), tools_used)
        return {
            "answer": answer,
            "source_label": source_label,
            "chunks": retrieved,
            "tool_trace": tools_used,
            "judge_reason": pdf_hint,
        }
    except Exception as exc:
        fallback = (
            "I could not complete the fallback agent step.\n\n"
            f"Error: {exc}"
        )
        return {
            "answer": fallback,
            "source_label": "PDF",
            "chunks": retrieved,
            "tool_trace": [],
            "judge_reason": pdf_hint,
        }


def store_uploaded_pdf(uploaded_file, embeddings: OpenAIEmbeddings) -> FAISS:
    pdf_path = save_uploaded_pdf(uploaded_file)
    docs = load_pdf_documents(pdf_path)
    if not docs:
        raise ValueError("The uploaded PDF appears to be empty.")
    chunks = split_documents(docs)
    if not chunks:
        raise ValueError("The uploaded PDF did not produce any searchable chunks.")
    vectorstore = build_vectorstore(chunks, embeddings)
    st.session_state.pdf_name = uploaded_file.name
    st.session_state.pdf_fingerprint = fingerprint_upload(uploaded_file)
    st.session_state.vectorstore = vectorstore
    st.session_state.pdf_chunks = chunks
    return vectorstore


def maybe_load_pdf(uploaded_file, embeddings: OpenAIEmbeddings) -> FAISS | None:
    if uploaded_file is None:
        return None
    fingerprint = fingerprint_upload(uploaded_file)
    if (
        st.session_state.vectorstore is not None
        and st.session_state.pdf_fingerprint == fingerprint
        and st.session_state.pdf_name == uploaded_file.name
    ):
        return st.session_state.vectorstore
    try:
        return store_uploaded_pdf(uploaded_file, embeddings)
    except Exception as exc:
        st.error(f"Failed to process the uploaded PDF: {exc}")
        st.code(traceback.format_exc())
        return None


def render_chat(messages: list[dict[str, Any]]) -> None:
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("meta"):
                st.caption(message["meta"])


def main() -> None:
    set_page_layout()
    init_state()

    st.title("Agentic PDF-first RAG")
    st.caption(
        "Upload a PDF, ask a question, and the app will search the PDF first before using tools when needed."
    )

    settings = sidebar_settings()

    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_pdf is None:
        st.info("Upload a PDF to start asking questions.")

    if settings["openrouter_key"]:
        try:
            llm, embeddings = build_models(
                settings["openrouter_key"],
                settings["chat_model"],
                settings["embedding_model"],
            )
        except Exception as exc:
            st.error(f"Unable to initialize OpenRouter models: {exc}")
            st.stop()
    else:
        st.warning("Add your OpenRouter API key in the sidebar to enable chat and embeddings.")
        llm = None
        embeddings = None

    vectorstore = None
    if uploaded_pdf is not None and embeddings is not None:
        status_box = st.status("Preparing PDF content...", expanded=True)
        try:
            status_box.write("Parsing PDF pages...")
            status_box.write("Chunking the extracted text...")
            status_box.write("Building embeddings and vector index...")
            vectorstore = maybe_load_pdf(uploaded_pdf, embeddings)
            if vectorstore is not None:
                status_box.update(label="PDF content ready", state="complete", expanded=False)
        except Exception as exc:
            status_box.update(label=f"PDF processing failed: {exc}", state="error", expanded=True)
            st.stop()

    if vectorstore is None and uploaded_pdf is not None:
        st.stop()

    tools = build_tools(settings["tavily_key"]) if settings["tavily_key"] else build_tools("")
    agent_executor = None
    if llm is not None:
        try:
            agent_executor = build_agent(llm, tools)
        except Exception as exc:
            st.error(f"Unable to initialize the agent: {exc}")
            st.stop()

    render_chat(st.session_state.messages)

    question = st.chat_input("Ask a question about the uploaded PDF or about a topic that needs fallback tools")
    if not question:
        return

    if vectorstore is None:
        st.error("Please upload a PDF before asking a question.")
        return
    if llm is None or agent_executor is None:
        st.error("OpenRouter API key is required before answering questions.")
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the PDF first..."):
            result = run_pdf_first_rag(question, vectorstore, llm, agent_executor)

        answer = result["answer"]
        source_label = result["source_label"]
        chunks = result.get("chunks", [])
        tool_trace = result.get("tool_trace", [])
        judge_reason = result.get("judge_reason", "")

        st.markdown(f'<span class="source-pill">Source used: {html.escape(source_label)}</span>', unsafe_allow_html=True)
        st.markdown(answer)
        if tool_trace:
            st.caption("Tools used: " + ", ".join(tool_trace))
        if judge_reason:
            st.caption(judge_reason)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "meta": f"Source used: {source_label}" + (f" | Tools: {', '.join(tool_trace)}" if tool_trace else ""),
        }
    )
    st.session_state.retrieval_debug = chunks
    st.session_state.last_source_label = source_label
    st.session_state.last_tool_trace = tool_trace
    st.session_state.last_answer = answer


if __name__ == "__main__":
    main()
