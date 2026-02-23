# 🏥 CuraMind — Multi-Source Medical AI Agent

> A **production-grade Retrieval-Augmented Generation (RAG) agent** that intelligently routes medical queries to the most appropriate knowledge source — combining a local medical vector database, Wikipedia, and arXiv academic papers — powered by **LangChain**, **FAISS**, and **Groq (Llama 3.3 70B)**.

---

## 📌 What Does This Project Do?

CuraMind is a **multi-source, multi-agent AI system** for answering medical questions. Instead of relying on a single static knowledge base, it dynamically:

- 🧠 **Routes the query** using a hybrid rule-based + LLM classifier
- 🏃 **Selects the right specialized agent** (Symptom Agent or Research Agent)
- 📚 **Retrieves from the right source** (local RAG DB, Wikipedia, or arXiv)
- 🚨 **Hard-blocks emergencies** before any AI inference occurs

---



## 🔄 Request Flow — Step by Step

| Step | Component | Description |
|------|-----------|-------------|
| **1** | **Emergency Guard** | Rule-based keyword scan (`chest pain`, `seizure`, etc.) instantly returns emergency message — zero LLM cost |
| **2** | **Hybrid Router** | Rule-based keyword matcher runs first (O(1), no API call). If no match, LLM classifies into `EMERGENCY / SYMPTOM / GENERAL / RESEARCH` |
| **3a** | **Research Agent** | ReAct agent with FAISS RAG + arXiv. Validates sources, compares findings, explains mechanisms. Max **5 iterations** |
| **3b** | **Symptom Agent** | ReAct agent with FAISS RAG + Wikipedia. Responds with empathy, possible causes, warning signs. Max **4 iterations** |
| **3c** | **General Agent** | Lightweight LCEL chain (`prompt → LLM → StrOutputParser`). No tool calls, used for basic explanations |
| **4** | **FAISS Vector Store** | Built once from 7 Mayo Clinic pages. Loaded from disk on subsequent runs. Retrieves top-3 relevant chunks |

---

## 🧩 Component Breakdown

### 🔀 Routing Layer
```
main_pipeline(query)
    ├── handle_medical_query()     ← Instant emergency keyword check
    ├── rule_based_router()        ← O(1) research keyword match
    └── route_query() [LLM]        ← LLM classification fallback
```

### 🤖 Agents
| Agent | Tools Available | Max Iterations | Use Case |
|-------|----------------|---------------|----------|
| `symptom_agent` | Wikipedia + FAISS | 4 | Symptom queries, personal health |
| `research_agent` | FAISS + arXiv | 5 | Clinical studies, deep analysis |
| `general_agent` | None (LLM only) | N/A | Simple Q&A, explanations |

### 🗄️ Knowledge Sources
| Source | Type | Coverage |
|--------|------|----------|
| **Mayo Clinic** (via WebBaseLoader) | Local RAG (FAISS) | Diabetes, Hypertension, Asthma, Acne, Hair Loss, Chickenpox, Common Cold |
| **Wikipedia** | Live API | General medical knowledge, symptoms, drug definitions |
| **arXiv** | Live API | Peer-reviewed research, clinical trials, meta-analyses |

---
## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| **LLM** | Groq — Llama 3.3 70B Versatile |
| **Agent Framework** | LangChain ReAct Agents (`create_react_agent`) |
| **Orchestration** | `AgentExecutor` with iteration + time limits |
| **Vector Store** | FAISS (local, persisted to disk) |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace |
| **Web Loader** | LangChain `WebBaseLoader` |
| **External APIs** | Wikipedia API, arXiv API |
| **Prompt Hub** | LangChain Hub (`hwchase17/react`) |
| **Chain type** | LCEL (`|` pipe syntax) for general agent |

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/CuraMind.git
cd CuraMind
```

### 2. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Keys
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
```
> Get your free Groq API key at [console.groq.com](https://console.groq.com)

### 5. Run the Agent
```bash
python agent_handler.py
```
> **First run:** FAISS index is built from Mayo Clinic pages and saved to `medical_faiss_index/`  
> **Subsequent runs:** Index is loaded from disk instantly ⚡

---

## 💡 Example Queries

| Query | Route | Agent Used |
|-------|-------|-----------|
| *"I have fever and one-sided headache with light sensitivity"* | `SYMPTOM` | Symptom Agent |
| *"What do clinical studies say about metformin and type 2 diabetes?"* | `RESEARCH` | Research Agent |
| *"What is asthma?"* | `GENERAL` | General Agent |
| *"I'm having chest pain and can't breathe"* | `EMERGENCY` | 🚨 Hard-blocked |
| *"Latest research on hypertension mechanisms"* | `RESEARCH` (rule match) | Research Agent |

---

## 📂 Project Structure

```
CuraMind/
│
├── agent_handler.py        # Core: RAG pipeline, agents, routing, tools
├── agents.py               # Standalone agents module
├── agents.ipynb            # Exploratory notebook
├── requirements.txt        # Python dependencies
├── .env                    # API keys (not committed)
│
└── medical_faiss_index/    # Persisted FAISS vector store (auto-generated)
    ├── index.faiss
    └── index.pkl
```

---

## ⚙️ Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Emergency check before LLM** | Safety-first: save lives first, save API costs second |
| **Hybrid router (rule + LLM)** | Rules give instant, free routing for obvious research queries; LLM handles ambiguity |
| **Separate agents per task** | Each agent has its own tool set and prompt — prevents tool confusion and hallucination |
| **FAISS over ChromaDB** | Lightweight, disk-persistent, no server required — ideal for local dev and deployment |
| **`temperature=0`** | Medical context demands determinism over creativity |
| **Max iteration limits** | Prevents infinite agent loops; `force` stop method ensures an answer is always returned |
| **`all-MiniLM-L6-v2`** | Fast, efficient sentence embeddings — ideal for CPU inference without GPU overhead |

---

## 🔒 Safety & Limitations

- ⚠️ This system is **not a substitute for professional medical advice**
- 🚫 Agents are explicitly prompted to **never diagnose or prescribe**
- 🆘 Hard-coded emergency detection **bypasses all AI inference** for critical keywords
- 📚 RAG knowledge base covers **7 specific diseases only** (Mayo Clinic scrape)
- 🌐 Wikipedia and arXiv results depend on **live API availability**

---

## 📜 License

MIT License — feel free to use, modify, and build upon this project.

---

*Built with ❤️ using LangChain · FAISS · Groq · HuggingFace*
