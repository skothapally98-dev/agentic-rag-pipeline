🤖 Local Agentic RAG Pipeline with LangGraph & Flask

An enterprise-grade, autonomous **Agentic Retrieval-Augmented Generation (RAG)** pipeline that runs **100% locally and privately** on a consumer machine (optimized for Apple Silicon/MacBook Air). Built using LangGraph, LangChain, Ollama, and Flask.

Unlike standard RAG setups that blindly guess or hallucinate when data is missing, this architecture utilizes an autonomous state-machine loop. It grades retrieved documents for relevance, self-corrects by rewriting poor queries up to 3 times, and strictly grounds its answers in the provided context.

🏗️ System Architecture

The pipeline operates as a state graph where data flows dynamically through automated nodes and conditional edges:

1. **Document Ingestion:** Reads raw data from `knowledge_base.txt`, chunks it, and generates vector embeddings using a local HuggingFace model `all-MiniLM-L6-v2`) stored inside a local ChromaDB instance.

2. **Retrieval Node:** Gathers semantic matches based on the user's query.

3. **Critic Edge (Self-Correction):** A local LLM evaluates the relevance of the documents. If irrelevant, it routes to the query re-writer; if relevant, it routes straight to generation.

4. **Query Re-writer Node:** Dynamically optimizes and rephrases the prompt to improve search results on the next loop.

5. **Generation Node:** Synthesizes a factually grounded final response with markdown formatting.

🚀 Tech Stack

- **Orchestration:** LangGraph & LangChain

- **Local LLM Execution:** Ollama `qwen2.5:1.5b` for fast, lightweight performance)

- **Vector Database:** ChromaDB

- **Embeddings Model:** HuggingFace `all-MiniLM-L6-v2`

- **Web Interface:** Flask (Backend) + HTML5/Bootstrap & Marked.js (Frontend)

 📦 Installation & Setup

 1. Clone the Repository & Navigate Inside

```bash

cd agentic_rag_project