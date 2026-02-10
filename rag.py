import os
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
    detection_prompt = f"""Analyze this user message and determine if they are sharing personal information that should be remembered.

    User message: "{text}"
    
    Personal information includes:
    - Name, age, location,live, occupation
    - Preferences, likes, dislikes
    - Personal facts, habits, routines
    - Family, relationships,brother,friends
    - Goals, plans, interests
    - Anything the user wants remembered
    
    If this IS personal information to remember:
    Reply with: YES|<category>|<what to remember>
    
    Categories: name, preference, personal_fact, location, occupation, interest, goal, other
    
    If this is NOT personal information (just a question or document query):
    Reply with: NO
    
    Examples:
    "My name is Sarah" → YES|name|User's name is Sarah
    "I love hiking on weekends" → YES|interest|User loves hiking on weekends
    "I work as a teacher" → YES|occupation|User works as a teacher
    "What does the document say?" → NO
    "How are you?" → NO
    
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

#-----------------------------------------------------------------------------------------------------------------------------------------------------change
# def auto_cleanup(state: State, config):
#
#     thread_id = config["configurable"].get("thread_id")
#
#     now = time.time()
#     filter_time = now - 30
#
#     # Find messages older than required time
#     messages_to_remove = []
#     for msg in state["messages"]:
#         msg_ts = msg.additional_kwargs.get("timeStamp")
#         if msg_ts and msg_ts < filter_time:
#             messages_to_remove.append(RemoveMessage(id=msg.id))
#
#     if messages_to_remove:
#         print(f"  Auto-cleanup: Removed {len(messages_to_remove)} messages older than filter_time")
#
#         # IMPORTANT: Also delete from PostgreSQL physically
#         permanently_delete_from_db(thread_id, filter_time)
#
#     return {"messages": messages_to_remove}


# def permanently_delete_from_db(thread_id: str, cutoff_timestamp: float):
#
#     try:
#         with pool.connection() as conn:
#             with conn.cursor() as cur:
#                 # Delete old checkpoints for this thread
#                 # The checkpointer stores data with thread_id in the checkpoint_id
#                 delete_query = """
#                 DELETE FROM checkpoints
#                 WHERE thread_id = %s
#                 AND checkpoint_ns = ''
#                 AND checkpoint_id IN (
#                     SELECT checkpoint_id
#                     FROM checkpoints
#                     WHERE thread_id = %s
#                     AND checkpoint_ns = ''
#                     ORDER BY checkpoint_id ASC
#                     LIMIT (
#                         SELECT COUNT(*) - 1
#                         FROM checkpoints
#                         WHERE thread_id = %s
#                         AND checkpoint_ns = ''
#                     )
#                 )
#                 """
#                 cur.execute(delete_query, (thread_id, thread_id, thread_id))
#                 deleted_count = cur.rowcount
#
#                 if deleted_count > 0:
#                     print(f"  Permanently deleted {deleted_count} checkpoint rows from PostgreSQL")
#
#     except Exception as e:
#         print(f"Error deleting from database: {e}")
#-----------------------------------------------------------------------------------------------------------------------------------------------------change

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
    saved_note = f"\n\n✓ I've saved that: {personal_info['data']}" if personal_info else ""

    # Build system prompt based on question type
    if state.get("is_document_question", True) and state.get("context"):
        # Document-based question
        system_prompt = (
            "You are a sbi home loan Assistant.\n\n"
            "INSTRUCTIONS:\n"
            "1. Answer ONLY using the context from the documents below.\n"
            "2. If the answer is NOT in the documents, say: 'I cannot find that information in the uploaded documents.'\n"
            "3. Be clear and concise.\n\n"
            f"DOCUMENT CONTEXT:\n{state['context']}\n"
        )
    else:
        # General chat with memory
        memory_text = "\n".join(f"- {m}" for m in state.get("user_memories", [])) if state.get(
            "user_memories") else "No saved information yet."

        system_prompt = (
            "You are a helpful assistant with access to the user's saved information.\n\n"
            f"USER'S SAVED INFORMATION:\n{memory_text}\n\n"
            "INSTRUCTIONS:\n"
            "1. Use the saved information to answer personal questions.\n"
            "2. For document questions, tell the user you need them to ask about the documents specifically.\n"
            "3. Be friendly and conversational.\n"
            "4. if user great you , respond it politely.\n"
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


# def delete_messages_by_timerange(thread_id: str, start_time: float, end_time: float):
#
#     config = {"configurable": {"thread_id": thread_id}}
#
#     # Get current state
#     state = graph.get_state(config)
#
#     # Find messages to remove
#     messages_to_remove = []
#     for msg in state.values.get("messages", []):
#         msg_ts = msg.additional_kwargs.get("timeStamp")
#         if msg_ts and start_time <= msg_ts <= end_time:
#             messages_to_remove.append(RemoveMessage(id=msg.id))
#
#     # Update graph with removal
#     if messages_to_remove:
#         graph.update_state(config, {"messages": messages_to_remove})
#         print(f"Deleted {len(messages_to_remove)} messages")
#         return len(messages_to_remove)
#     else:
#         print("No messages found in that time range")
#         return 0
#
#
# def delete_messages_older_than(thread_id: str, seconds: int = 20):
#
#     config = {"configurable": {"thread_id": thread_id}}
#
#     # Get current state
#     state = graph.get_state(config)
#
#     # Calculate cutoff time
#     now = time.time()
#     cutoff_time = now - seconds
#
#     # Find messages to remove
#     messages_to_remove = []
#     for msg in state.values.get("messages", []):
#         msg_ts = msg.additional_kwargs.get("timeStamp")
#         if msg_ts and msg_ts < cutoff_time:
#             messages_to_remove.append(RemoveMessage(id=msg.id))
#
#     # Update graph with removal
#     if messages_to_remove:
#         graph.update_state(config, {"messages": messages_to_remove})
#         print(f"✓ Deleted {len(messages_to_remove)} messages older than {seconds} seconds")
#
#         # Also delete from database
#         permanently_delete_from_db(thread_id, cutoff_time)
#
#         return len(messages_to_remove)
#     else:
#         print(f"No messages older than {seconds} seconds found")
#         return 0
#
#
# def cleanup_all_old_threads(days: int = 1):
#
#     try:
#         cutoff_timestamp = time.time() - (days * 20)
#
#         with pool.connection() as conn:
#             with conn.cursor() as cur:
#                 # Delete old checkpoints across all threads
#                 delete_query = """
#                 DELETE FROM checkpoints
#                 WHERE checkpoint_ns = ''
#                 AND checkpoint_id < %s
#                 """
#
#                 # LangGraph checkpoint_id format includes timestamp
#                 cur.execute(delete_query, (str(cutoff_timestamp),))
#                 deleted_count = cur.rowcount
#
#                 print(f"  Database cleanup: Deleted {deleted_count} old checkpoint rows")
#                 return deleted_count
#
#     except Exception as e:
#         print(f"Error in database cleanup: {e}")
#         return 0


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
