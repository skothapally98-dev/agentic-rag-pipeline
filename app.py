import os
from typing import List, Dict, Literal
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
# from langchain_openai import OpenAIEmbeddings, 
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from flask import Flask, render_template, request, jsonify
from langgraph.graph import StateGraph, END

# 1. Environment Setup
load_dotenv()
if not os.environ.get("OPENAI_API_KEY"):
    raise ValueError("Please set OPENAI_API_KEY in your .env file")

# 2. Graph State Definition
class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[Document]
    search_count: int

# 3. Seed the Vector Database & Setup Retriever
def get_retriever():
    persist_directory = "./db"
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if os.path.exists(persist_directory) and os.listdir(persist_directory):
        vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    else:
        doc_path = "./data/knowledge_base.txt"
        if os.path.exists(doc_path) and os.path.getsize(doc_path) > 0:
            with open(doc_path, "r") as f:
                text = f.read()
        else:
            text = "Project Alpha code name is 'Phoenix'. The launch date is Q3 2026. The budget cap is $2.4M."
            
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        chunks = text_splitter.split_text(text)
        docs = [Document(page_content=ch) for ch in chunks]
        
        vectorstore = Chroma.from_documents(
            documents=docs, 
            embedding=embeddings, 
            persist_directory=persist_directory
        )
    return vectorstore.as_retriever(search_kwargs={"k": 2})

retriever = get_retriever()
llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)

# --- 4. AGENT NODES ---
def retrieve_node(state: GraphState) -> Dict:
    print("--- [NODE] RETRIEVING DOCUMENTS ---")
    question = state["question"]
    documents = retriever.invoke(question)
    count = state.get("search_count", 0) + 1
    return {"documents": documents, "search_count": count}

def generate_node(state: GraphState) -> Dict:
    print("--- [NODE] GENERATING RESPONSE ---")
    question = state["question"]
    documents = state["documents"]
    
    context = "\n\n".join([doc.page_content for doc in documents])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert assistant. Answer the question using ONLY the provided context below.\n\nContext:\n{context}"),
        ("human", "{question}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})
    return {"generation": response.content}

def transform_query_node(state: GraphState) -> Dict:
    print("--- [NODE] REWRITING USER QUERY ---")
    question = state["question"]
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert query optimizer. Analyze the input question and rewrite it to improve vector semantic search retrieval. Return ONLY the raw optimized string."),
        ("human", "Optimize this query: {question}")
    ])
    
    chain = prompt | llm
    optimized_question = chain.invoke({"question": question})
    print(f"    Optimized Query: '{optimized_question.content}'")
    return {"question": optimized_question.content}

# --- 5. CONDITIONAL EDGES ---
def grade_documents_edge(state: GraphState) -> Literal["generate", "transform_query"]:
    print("--- [EDGE] CRITIC: GRADING RETRIEVED DOCUMENTS ---")
    question = state["question"]
    documents = state["documents"]
    search_count = state["search_count"]
    
    if search_count >= 3:
        print("    Max retries reached. Forcing generation step.")
        return "generate"

    grader_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an objective grader. Respond with exactly one word: 'YES' if the document contains relevant facts to answer the user question, or 'NO' if it does not."),
        ("human", "Document: {doc}\n\nQuestion: {question}")
    ])
    chain = grader_prompt | llm
    
    for doc in documents:
        res = chain.invoke({"doc": doc.page_content, "question": question})
        if "YES" in res.content.upper():
            print("    Verdict: Relevant context found.")
            return "generate"
            
    print("    Verdict: No relevant documents found.")
    return "transform_query"

# --- 6. COMPOSE THE STATE MACHINE GRAPH ---
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.add_node("transform_query", transform_query_node)

workflow.set_entry_point("retrieve")
workflow.add_conditional_edges(
    "retrieve",
    grade_documents_edge,
    {
        "generate": "generate",
        "transform_query": "transform_query"
    }
)
workflow.add_edge("transform_query", "retrieve")
workflow.add_edge("generate", END)

app = workflow.compile()

# --- 7. EXECUTION ---
if __name__ == "__main__":
    inputs = {"question": "Tell me details about the timeline and pricing constraints for Phoenix"}
    print(f"Starting Agentic Pipeline for prompt: '{inputs['question']}'\n" + "="*50)
    
    result = app.invoke(inputs)
    
    print("\n" + "="*50)
    print("FINAL AGENT RESPONSE:")
    print(result["generation"])



# Initialize Flask App
flask_app = Flask(__name__)

@flask_app.route('/')
def home():
    return render_template('index.html')

@flask_app.route('/ask', methods=['POST'])
def ask_agent():
    data = request.json
    user_question = data.get('question', '')
    
    # Initialize the LangGraph state input
    inputs = {"question": user_question, "search_count": 0}
    
    # Run the compiled LangGraph workflow app
    # (Assuming your compiled graph variable name is still 'app')
    result = app.invoke(inputs)
    
    # Return the generated response back to the front-end
    return jsonify({"response": result.get("generation", "No response generated.")})

if __name__ == '__main__':
    # Run Flask server locally on port 5001 to keep it clean
    print("\n🚀 Web App Interface running on http://127.0.0.1:5001\n")
    flask_app.run(host='127.0.0.1', port=5001, debug=True, use_reloader=False)