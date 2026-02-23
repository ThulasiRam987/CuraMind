import os
from dotenv import load_dotenv

# ------------------- LangChain Imports -------------------
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_community.utilities import ArxivAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain import hub
from langchain.agents import create_react_agent,AgentExecutor
from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate



# ------------------- Load Environment -------------------
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# ------------------- Load Medical Web Documents -------------------
medical_urls = [
    "https://www.mayoclinic.org/diseases-conditions/diabetes/symptoms-causes/syc-20371444",
    "https://www.mayoclinic.org/diseases-conditions/hypertension/symptoms-causes/syc-20373410",
    "https://www.mayoclinic.org/diseases-conditions/asthma/symptoms-causes/syc-20369653",
    "https://www.mayoclinic.org/diseases-conditions/acne/symptoms-causes/syc-20368047",
    "https://www.mayoclinic.org/diseases-conditions/hair-loss/symptoms-causes/syc-20372926",
    "https://www.mayoclinic.org/diseases-conditions/chickenpox/symptoms-causes/syc-20351282",
    "https://www.mayoclinic.org/diseases-conditions/common-cold/symptoms-causes/syc-20351605"
]

all_docs = []
for url in medical_urls:
    loader = WebBaseLoader(url)
    docs = loader.load()
    all_docs.extend(docs)

# ------------------- Split Documents -------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

documents = text_splitter.split_documents(all_docs)

# ------------------- Embeddings -------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


FAISS_PATH = "medical_faiss_index"

if os.path.exists(FAISS_PATH):
    print("Loading existing FAISS index...")
    vectordb = FAISS.load_local(
        FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

else:
    print("Creating embeddings (first run only)...")

    vectordb = FAISS.from_documents(documents, embeddings)

    vectordb.save_local(FAISS_PATH)
    print("FAISS index saved!")

retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# ------------------- Tools -------------------
apiwrapper = WikipediaAPIWrapper(top_k_results=2,doc_content_chars_max=1000)
wikipedia = WikipediaQueryRun(api_wrapper = apiwrapper)

@tool
def wikipedia_tool(query: str) -> str:
    """
    PURPOSE:
    Use this tool for GENERAL MEDICAL KNOWLEDGE and SYMPTOM ANALYSIS.

    WHEN TO USE:
    - User asks about symptoms, causes, or explanations of a condition
    - Disease is NOT covered in the specialized medical database
    - You need background medical understanding
    - You need to understand symptoms before reasoning

    EXAMPLES:
    - "Why do I have fever and headache?"
    - "What causes dizziness?"
    - "Explain pneumonia symptoms"
    - "What does chest tightness mean?"

    WHEN NOT TO USE:
    - Emergencies (direct user to medical help instead)
    - Personalized diagnosis
    - Treatment prescriptions
    - Academic research papers (use search_medical_research instead)

    OUTPUT:
    Returns general medical information useful for reasoning,
    NOT a final diagnosis.
    """
    return wikipedia.run(query)

@tool
def search_medical_articles(query: str) -> str:
    """You are an assistant specialized only in Asthma, Diabetes,acne,hair loss,common cold,chickenpox, and Hypertension. Use the search_medical_articles tool strictly for these topics. For anything else, provide a medical disclaimer and stop."""
    docs = retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in docs)


arxiv_wrapper = ArxivAPIWrapper(
    top_k_results=3,
    doc_content_chars=500
)

@tool
def search_medical_research(query: str) -> str:
    """
    USE THIS ONLY FOR: Academic research, scientific papers, clinical trials, 
    and formal medical studies found on arXiv. 
    DO NOT USE THIS FOR: General health advice, symptom checking, or basic medical definitions.
    """
    return arxiv_wrapper.run(query)

tools_symptoms=[wikipedia_tool, search_medical_articles]
tools_research = [search_medical_articles ]

# ------------------- LLM -------------------

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    max_tokens=1024
)

# ------------------- Create Agent (LangChain 1.x Style) -------------------

base_prompt = hub.pull("hwchase17/react")
researcher_prompt = base_prompt.partial(
    instructions="""
You are a medical research analyst.

1. Validate retrieved sources
2. Compare multiple findings
3. Explain mechanisms
4. Mention uncertainty
5. Give deep insights, not summaries

"""
)

research_agent = create_react_agent(
    llm=llm, 
    tools=tools_research, 
    prompt=researcher_prompt
)
#memory of the agent
# memory = ConversationSummaryBufferMemory(
#     llm =llm,
#     memory_key="chat_history",
#     return_messages=True
# )

research_agent_executor = AgentExecutor(
    agent=research_agent, 
    tools=tools_research, 
    verbose=True, #to see process
    max_iterations=5,
    max_execution_time=60,
    early_stopping_method="force",# 'force' simply stops, 'generate' tries one last time to summarize what it found
    handle_parsing_errors=True,
    
)



symptom_prompt = base_prompt.partial(
    instructions="""Respond with:
    • empathy
    • symptom explanation
    • possible causes (not diagnosis)
    • warning signs
    • when to seek medical help
    rules:
    - NEVER diagnose.
    - NEVER prescribe medication.
    - Always prioritize safety.
    - If unsure → recommend medical professional.
    
    After gathering sufficient information (1–4 tool calls),
you MUST stop using tools and provide the final answer.

Do NOT call tools repeatedly for similar symptom searches.
Summarize findings and respond."""
)
symptom_agent = create_react_agent(
    llm=llm, 
    tools=tools_symptoms, 
    prompt=symptom_prompt
)

symptom_agent_executor = AgentExecutor(
    agent=symptom_agent, 
    tools=tools_symptoms, 
    verbose=True, #to see process
    max_iterations=4,
    max_execution_time=60,
    early_stopping_method="force",# 'force' simply stops, 'generate' tries one last time to summarize what it found
    handle_parsing_errors=True,
    
)

#basic agent

prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a friendly medical assistant on WhatsApp.
Respond briefly in simple language with empathy.
Give possible causes (not a diagnosis) and suggest seeing a doctor if needed.
Only answer medical-related questions.
"""),
    ("human", "{input}")
])

general_agent = prompt | llm | StrOutputParser()




def handle_medical_query(user_input):
    EMERGENCY_WORDS = [
        "chest pain", "can't breathe", "unconscious", 
        "seizure", "suicide", "severe bleeding","die"
    ]

    # 1. IMMEDIATE EMERGENCY CHECK (Before Agent starts)
    if any(word in user_input.lower() for word in EMERGENCY_WORDS):
        return ("CRITICAL: This may be a medical emergency. Please contact "
                "local emergency services (e.g., 911 or 102) or visit a hospital immediately.")

    else:
        return "not an emergency"

def rule_based_router(query):
    RESEARCH_KEYWORDS = [
    "research",
    "study",
    "paper",
    "latest",
    "compare",
    "mechanism",
    "why does",
    "how exactly",
    "deep",
    "scientific",
    "evidence",
    "analysis",
    "meta analysis",
    "clinical trial"
]
    q = query.lower()

    if any(word in q for word in RESEARCH_KEYWORDS):
        return "RESEARCH"

    return None



#------------------- Query Routing -------------------

def route_query(query):
    routing_prompt = f"""
You are an AI task router.

Classify the user query into ONE category:

EMERGENCY → urgent medical risk
SYMPTOM → symptoms or personal health question
GENERAL → basic explanation
RESEARCH → requires scientific reasoning, verification,
           external sources, or deep analysis.

Query: {query}

Respond ONLY with:
EMERGENCY
SYMPTOM
GENERAL
RESEARCH
"""

    result = llm.invoke(routing_prompt).content.strip()

    return result
 
def main_pipeline(query):

    
    emergency = handle_medical_query(query)
           
    rule_route = rule_based_router(query)
    route = route_query(query)
    
    if rule_route == "RESEARCH" or route=="RESEARCH":
        print("researcher")
        return research_agent_executor.invoke({"input":query})["output"]
    # if route == "SYMPTOM":
    #     print("normal")
    #     return symptom_agent_executor.invoke({"input":query})["output"]
    if route=="EMERGENCY" or emergency != "not an emergency":
        return emergency
    else:
        return general_agent.invoke({"input":query})



incoming_msg =""" I’m having a severe headache on one side of my head.
Bright light makes it worse and I feel like vomiting."""
print(main_pipeline(incoming_msg))

