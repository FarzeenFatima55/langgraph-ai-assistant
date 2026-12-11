"""AI assistant built with LangGraph and Google Gemini.

Workflow:  START -> process_question -> generate_response -> END
"""
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

# 1. Load the API key from the .env file
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise SystemExit("GOOGLE_API_KEY not found. Add it to a .env file.")

# 2. Initialize the Gemini LLM
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    google_api_key=api_key,
)


# 3. Shared state passed between nodes
class State(TypedDict):
    question: str   # raw user input
    prompt: str     # cleaned and formatted by the processing node
    response: str   # answer from the LLM


# 4. Processing node: clean the question and build the prompt
def process_question(state: State) -> dict:
    question = " ".join(state["question"].split())
    print(f"[Node 1: process_question] Received: {question}")
    prompt = ("You are a helpful assistant. Answer clearly and concisely.\n\n"
              f"Question: {question}")
    return {"question": question, "prompt": prompt}


# 5. AI response node: call Gemini
def generate_response(state: State) -> dict:
    print("[Node 2: generate_response] Asking Gemini...")
    message = llm.invoke(state["prompt"])
    return {"response": str(message.text)}


# 6 & 7. Connect the nodes from START to END
builder = StateGraph(State)
builder.add_node("process_question", process_question)
builder.add_node("generate_response", generate_response)
builder.add_edge(START, "process_question")
builder.add_edge("process_question", "generate_response")
builder.add_edge("generate_response", END)

# 8. Compile the graph
graph = builder.compile()


def main() -> None:
    print("AI Assistant ready. Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            print("Please type a question.")
            continue
        try:
            result = graph.invoke({"question": question})
            print(f"\nAssistant: {result['response']}")
        except Exception as error:
            print(f"Error: {error}")


if __name__ == "__main__":
    main()
