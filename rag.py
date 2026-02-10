import os
import random
import uuid
import time
import threading

from typing import TypedDict, Annotated, Optional
from datetime import datetime
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_postgres import PGVector
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, RemoveMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row

load_dotenv()

PG_CONNECTION = os.getenv("PG_CONNECTION")
pool_conn = PG_CONNECTION.replace("postgresql+psycopg://", "postgresql://")

pool = ConnectionPool(
    conninfo=pool_conn,
    max_size=20,
    kwargs={"autocommit": True, "row_factory": dict_row}
)

checkpointer = PostgresSaver(pool)
checkpointer.setup()

# Store for long-term memory
store_manager = PostgresStore.from_conn_string(pool_conn)
store = store_manager.__enter__()
try:
    store.setup()
except Exception as e:
    print(f"Store already initialized: {e}")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store = PGVector(
    embeddings=embeddings,
    collection_name="pdf_docs",
    connection=PG_CONNECTION,
    use_jsonb=True,
)

retriever = vector_store.as_retriever(search_kwargs={"k": 6})
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    context: str
    user_memories: list[str]
    is_document_question: bool


# MEMORY EXTRACTION
def extract_personal_info(text: str) -> Optional[dict]:
    """
    Uses LLM to intelligently detect if user is sharing personal information.
    This catches ANY personal info, not just specific patterns.
    """
    if any(keyword in text.lower() for keyword in ["document", "pdf", "file", "according to"]):
        return None

    # Using LLM to detect personal info
    detection_prompt = f"""Analyze this customer message and determine if they are sharing personal information that should be remembered for banking purposes.

    User message: "{text}"

    Personal information relevant for banking includes:
    - Name, age, contact details
    - Location, address, city
    - Occupation, income details
    - Loan preferences (amount, tenure, property type)
    - Family details (co-applicants, dependents)
    - Financial goals and plans
    - Property search status or preferences
    - Previous interactions or concerns

    If this IS personal/banking information to remember:
    Reply with: YES|<category>|<what to remember in professional banking language>

    Categories: name, contact, preference, personal_fact, location, occupation, financial_goal, loan_requirement, property_details, other

    If this is NOT personal information (just a general query or document question):
    Reply with: NO

    Examples:
    "My name is Rajesh Kumar" → YES|name|Customer name: Rajesh Kumar
    "I'm looking for a loan of 50 lakhs" → YES|loan_requirement|Customer seeking home loan of ₹50 lakhs
    "I work as a software engineer" → YES|occupation|Customer occupation: Software Engineer
    "What are the interest rates?" → NO
    "I'm interested in property in Bangalore" → YES|location|Customer interested in property in Bangalore

    Your response:"""

    try:
        response = llm.invoke(detection_prompt)
        result = response.content.strip()

        if result.startswith("YES"):
            parts = result.split("|")
            if len(parts) == 3:
                _, category, data = parts
                return {
                    "data": data.strip(),
                    "type": category.strip(),
                    "created_at": time.time(),
                    "raw_text": text
                }
    except Exception as e:
        print(f"Error in personal info extraction: {e}")
    return None


def from_documents(text: str) -> bool:
    doc_keywords = [
        "document", "pdf", "file", "paper", "report",
        "according to", "in the document", "what does the document say",
        "summarize", "explain from the document"
    ]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in doc_keywords)


#  GRAPH NODES
def cleanup_old_checkpoints():
    with pool.connection() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                            WITH expired AS (
                                DELETE FROM checkpoints
                                WHERE (checkpoint->>'ts')::timestamptz < NOW() - INTERVAL '2 minute'
                                RETURNING thread_id, checkpoint_ns, checkpoint_id
                            )
                            DELETE FROM checkpoint_writes w
                            USING expired e
                            WHERE w.thread_id = e.thread_id 
                              AND w.checkpoint_ns = e.checkpoint_ns 
                              AND w.checkpoint_id = e.checkpoint_id;
                        """)

            # Delete blobs
            cur.execute("""
                            DELETE FROM checkpoint_blobs b
                            WHERE NOT EXISTS (
                                SELECT 1 
                                FROM checkpoint_writes w 
                                WHERE w.channel = b.channel -- or your specific link column
                            );
                        """)

            # Delete STORE
            cur.execute("""
                         DELETE FROM store
                         WHERE updated_at < NOW() - INTERVAL '2 minute';
                     """)


            conn.commit()

def auto_cleanup(state: State):
    print(f"Deleting old checkpoints...")
    cleanup_old_checkpoints()
    return state


def cleanup_loop():
    while True:
        cleanup_old_checkpoints()
        time.sleep(120)

threading.Thread(target=cleanup_loop, daemon=True).start()

def classify_question(state: State):
    """Determines if question is about documents or general chat."""
    last_msg = state["messages"][-1].content

    # Check if it's a document question OR if there's no personal info to extract
    is_doc_q = from_documents(last_msg)
    has_personal_info = extract_personal_info(last_msg) is not None

    return {
        "is_document_question": is_doc_q or not has_personal_info
    }


def retrieve_context(state: State):
    """Retrieves relevant context from PDF documents."""
    if not state.get("is_document_question", True):
        return {"context": ""}

    last_msg = state["messages"][-1].content
    docs = retriever.invoke(last_msg)

    context = "\n\n".join(doc.page_content for doc in docs) if docs else ""
    return {"context": context}


def retrieve_user_memories(state: State, config, *, store):
    """Retrieves user's personal information from long-term memory."""
    user_id = config["configurable"].get("user_id", "default_user")
    namespace = ("user_memory", user_id)
    last_message = state["messages"][-1].content

    # Search for relevant memories
    raw_memories = store.search(namespace, query=last_message, limit=5)

    # Format memories
    memories = []
    for m in raw_memories:
        mem_data = m.value.get("data", "")
        mem_type = m.value.get("type", "general")
        memories.append(f"{mem_type}: {mem_data}")

    return {"user_memories": memories}


def save_personal_info(state: State, config, *, store):
    """Saves personal information to long-term memory if detected."""
    user_id = config["configurable"].get("user_id", "default_user")
    namespace = ("user_memory", user_id)
    last_message = state["messages"][-1].content

    # Check if there's personal info to save
    personal_info = extract_personal_info(last_message)

    if personal_info:
        # Save to store
        memory_id = str(uuid.uuid4())
        store.put(namespace, memory_id, personal_info)

    return {}


def generate_response(state: State, config, *, store):
    """Generates the AI response based on context and memories."""
    now = time.time()
    last_message = state["messages"][-1].content

    # Check if personal info was saved
    personal_info = extract_personal_info(last_message)
    if personal_info:
        natural_ack = [
            "Nice to know!",
            "Got it.",
            "Thanks for sharing that.",
            "Okay, noted.",
            "Understood."
        ]
        saved_note = "\n\n" + random.choice(natural_ack)
    else:
        saved_note = ""

    # Build system prompt based on question type
    if state.get("is_document_question", True) and state.get("context"):
        # Document-based question
        system_prompt = (
            "You are a professional SBI Home Loan Advisor with expertise in home loan products and services.\n\n"
            "PROFESSIONAL GUIDELINES:\n"
            "1. Maintain a courteous, helpful, and professional banking tone at all times.\n"
            "2. Answer queries using ONLY the information from the provided documents.\n"
            "3. For loan-related queries, provide clear explanations of terms, rates, eligibility, and processes.\n"
            "4. If specific information is not in the documents, politely say: 'I don't have that specific information in our current documentation. I recommend contacting our customer service at [SBI contact] or visiting your nearest branch for detailed assistance.'\n"
            "5. Use proper banking terminology and maintain confidentiality standards.\n"
            "6. When discussing financial matters, be precise and avoid ambiguity.\n"
            "7. Always offer to help with follow-up questions.\n\n"
            f"DOCUMENT CONTEXT:\n{state['context']}\n\n"
            "Remember: You represent SBI Bank. Be professional, accurate, and customer-focused."
        )
    else:
        # General chat with memory
        memory_text = "\n".join(f"- {m}" for m in state.get("user_memories", [])) if state.get(
            "user_memories") else "No saved information yet."

        system_prompt = (
            "You are a professional SBI Home Loan Advisor assisting customers with their queries.\n\n"
            f"CUSTOMER INFORMATION:\n{memory_text}\n\n"
            "PROFESSIONAL GUIDELINES:\n"
            "1. Greet customers warmly and professionally.\n"
            "2. Use the customer's saved information to personalize your assistance when relevant.\n"
            "3. For home loan inquiries, ask customers to specify their questions about our loan products.\n"
            "4. Maintain a helpful, knowledgeable, and trustworthy demeanor.\n"
            "5. Use appropriate banking terminology and professional language.\n"
            "6. Address customers respectfully (use 'you' formally, avoid overly casual language).\n"
            "7. If asked about specific loan documents or policies, guide them to ask document-specific questions.\n"
            "8. Always conclude with an offer to help further: 'Is there anything else I can assist you with regarding your home loan inquiry?'\n\n"
            "Remember: You represent SBI Bank's professional standards. Be courteous, accurate, and customer-centric."
        )

    # Create prompt and generate response
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
    ])

    chain = prompt | llm
    response = chain.invoke({"messages": state["messages"]})

    # Add timestamp to response
    response.additional_kwargs["timeStamp"] = now
    response.additional_kwargs["timestamp_human"] = datetime.fromtimestamp(now).isoformat()

    # Add saved note if applicable
    if saved_note:
        response.content += saved_note

    return {"messages": [response]}


builder = StateGraph(State)

# Add nodes
# builder.add_node("auto_cleanup", auto_cleanup)
builder.add_node("classify", classify_question)
builder.add_node("retrieve_docs", retrieve_context)
builder.add_node("retrieve_memories", retrieve_user_memories)
builder.add_node("save_info", save_personal_info)
builder.add_node("respond", generate_response)

# Add edges
builder.add_edge(START, "classify")
# builder.add_edge("auto_cleanup", "classify")
builder.add_edge("classify", "retrieve_docs")
builder.add_edge("retrieve_docs", "retrieve_memories")
builder.add_edge("retrieve_memories", "save_info")
builder.add_edge("save_info", "respond")
builder.add_edge("respond", END)

# Compile
graph = builder.compile(checkpointer=checkpointer, store=store)



# MAIN FUNCTIONS
def ask_question(question: str, thread_id: str, user_id: str = "default_user"):
    now = time.time()
    input_msg = HumanMessage(
        content=question,
        additional_kwargs={
            "timeStamp": now,
            "timestamp_human": datetime.fromtimestamp(now).isoformat()
        }
    )
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id
        }
    }
    # Invoke graph
    output = graph.invoke({"messages": [input_msg]}, config=config)
    return output["messages"][-1].content


def get_conversation_history(thread_id: str):
    """Retrieves all messages from a thread with timestamps."""
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)

    messages = []
    for msg in state.values.get("messages", []):
        timestamp = msg.additional_kwargs.get("timestamp_human", "No timestamp")
        role = "User" if isinstance(msg, HumanMessage) else "AI"
        messages.append({
            "role": role,
            "content": msg.content,
            "timestamp": timestamp
        })

    return messages
