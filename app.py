import os
import io
import operator
import logging
import time
from typing import TypedDict, Annotated, List, Union
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient
from bson.objectid import ObjectId
from flask import Flask, request, jsonify, send_file, make_response, render_template
from flask_cors import CORS
from groq import Groq
from gtts import gTTS
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END

logging.basicConfig(level=logging.INFO)
load_dotenv()
conversation_history = {}
GROQ_MODEL = "llama-3.3-70b-versatile"


MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = "customer_db"

mongo_client = None
mongo_db = None

if MONGO_URI:
    try:
        mongo_client = MongoClient(MONGO_URI)
        mongo_db = mongo_client[MONGO_DB_NAME]
        mongo_client.admin.command('ping')
        print(f"Successfully connected to the MongoDB server (Database: '{MONGO_DB_NAME}').")
    except Exception as e:
        logging.error(f"Error initializing MongoDB client: {e}. Check your MONGO_URI.")
        mongo_client = None
        mongo_db = None
else:
    logging.warning("MONGO_URI not found. Database features will be unavailable.")

# --- Groq Client Setup (Reads key from environment variables) ---
try:
    groq_client = Groq()
except Exception as e:
    logging.error(f"Error initializing Groq client: {e}. Check your GROQ_API_KEY.")
    groq_client = None

# Initialize Flask App
app = Flask(__name__, template_folder='templates') # Point Flask to the 'templates' folder
CORS(app)


# --- Tool Definitions (MongoDB Functions) ---

@tool
def register_customer_issue(name: str, issue: str) -> str:
    """
    Registers a new customer issue in the MongoDB database.
    """
    if mongo_db is None:
        return "Error: Database connection is not available."

    try:
        issue_document = {
            "name": name,
            "issue": issue,
            "timestamp": int(time.time()),
            "status": "Open"
        }
        result = mongo_db.issues.insert_one(issue_document)
        return f"Issue registered successfully for {name}. Ticket ID: {result.inserted_id}. You can now confirm to the user that their ticket has been created."
    except Exception as e:
        return f"Error registering issue in MongoDB: {e}"


@tool
def get_customer_issues(name: str = None) -> str:
    """
    Fetches the list of customer issues from the database.
    """
    if mongo_db is None:
        return "Error: Database connection is not available."

    query = {}
    limit = 3

    if name:
        query = {"name": {"$regex": name, "$options": "i"}}
        limit = 0

    try:
        results = (
            mongo_db.issues.find(query)
            .sort("timestamp", -1)
        )
        if limit > 0:
            results = results.limit(limit)

        results_list = list(results)

        if not results_list:
            return f"No issues found for customer: {name}." if name else "No recent issues found in the database."

        formatted_issues = ["--- Fetched Issues ---"]
        for i, doc in enumerate(results_list, 1):
            ticket_id_short = str(doc.get('_id', 'N/A'))[-6:]
            formatted_issues.append(f"Ticket {i}. ID ending: {ticket_id_short}, Customer: {doc.get('name', 'N/A')}, Issue: {doc.get('issue', 'N/A')}, Status: {doc.get('status', 'Unknown')}")

        return "\n".join(formatted_issues)

    except Exception as e:
        return f"Error fetching issues from MongoDB: {e}"


# --- LLM and Agent Setup (Code preserved) ---

CUSTOMER_SUPPORT_PROMPT = """
You are a professional and helpful Customer Support Agent. Your goal is to assist users with their issues efficiently.
You have access to two database tools: 'register_customer_issue' and 'get_customer_issues'.
... (prompt text truncated for brevity)
"""

llm = ChatGroq(model=GROQ_MODEL, temperature=0)
tools = [register_customer_issue, get_customer_issues]
llm_with_tools = llm.bind_tools(tools)


# --- LangGraph State and Nodes (Code preserved) ---

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]

def agent_node(state: AgentState):
    messages = state['messages']
    prompt_messages = [SystemMessage(content=CUSTOMER_SUPPORT_PROMPT)] + messages
    response = llm_with_tools.invoke(prompt_messages)
    return {"messages": [response]}

def tool_node(state: AgentState):
    tool_calls = state['messages'][-1].tool_calls
    tool_results = []
    tool_map = {"register_customer_issue": register_customer_issue, "get_customer_issues": get_customer_issues}

    for tool_call in tool_calls:
        output = tool_map[tool_call["name"]].invoke(tool_call["args"])
        tool_results.append(ToolMessage(content=output, tool_call_id=tool_call["id"]))

    return {"messages": tool_results}

def should_continue(state: AgentState):
    return "call_tool" if state["messages"][-1].tool_calls else "end"

def create_customer_support_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("call_tool", tool_node)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue, {"call_tool": "call_tool", "end": END})
    workflow.add_edge('call_tool', 'agent')
    return workflow.compile()

customer_support_app = create_customer_support_graph()


# --- Flask Server Routes (UPDATED root route) ---

@app.route('/')
def home():
    """Serves the index.html file from the 'templates' folder."""
    return render_template('index.html')


@app.route('/api/chat', methods=['POST'])
def chat():
    """Handles the voice assistant chat interaction: STT -> LangGraph -> TTS."""
    try:
        if groq_client is None:
            return jsonify({"error": "Groq client not initialized. Check API Key."}), 500

        if 'audio' not in request.files:
            return jsonify({"error": "No audio file provided"}), 400

        audio_file = request.files['audio']
        session_id = request.form.get('session_id')
        if not session_id:
            session_id = os.urandom(16).hex()

        response_headers = {"X-Session-ID": session_id}

        temp_audio_path = Path(f"temp_user_input_{session_id}.wav")
        audio_file.save(temp_audio_path)

        with open(temp_audio_path, "rb") as audio:
            transcription = groq_client.audio.transcriptions.create(
                file=audio,
                model="whisper-large-v3",
                response_format="text"
            )
        user_text = transcription.strip()
        os.remove(temp_audio_path)

        logging.info(f"User said (Transcription): {user_text}")
        response_headers["X-Transcription"] = user_text

        if not user_text:
            response_text = "I didn't hear a command. Could you please speak up?"
        else:
            if session_id not in conversation_history:
                conversation_history[session_id] = {"messages": [], "intermediate_steps": []}

            user_message = HumanMessage(content=user_text)
            current_state = conversation_history[session_id]
            new_state = current_state.copy()
            new_state['messages'] = current_state['messages'] + [user_message]

            result = customer_support_app.invoke(new_state)
            ai_response_message = result["messages"][-1]
            response_text = ai_response_message.content
            conversation_history[session_id] = result

        tts = gTTS(text=response_text, lang='en')
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)

        response = make_response(send_file(
            audio_buffer, mimetype="audio/mpeg", as_attachment=True, download_name="response.mp3"
        ))
        for key, value in response_headers.items():
            response.headers[key] = value

        return response

    except Exception as e:
        logging.error(f"An error occurred: {e}")
        # Error handling response via TTS
        error_response_text = "I am sorry, an unexpected error occurred. Please check the server logs."
        tts = gTTS(text=error_response_text, lang='en')
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)

        error_response = make_response(send_file(
            audio_buffer, mimetype="audio/mpeg", as_attachment=True, download_name="error.mp3"
        ))
        error_response.status_code = 500
        return error_response


# --- Main Execution ---

if __name__ == '__main__':
    print("\n--- Customer Support Voice Assistant Server Initialized ---")
    print("Running server on http://127.0.0.1:5000")
    app.run(debug=True, port=5000, host='0.0.0.0')