from typing import TypedDict, Sequence, Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

document_content = ""

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def update(content: str) -> str:
    """This function updates the document content."""
    global document_content
    document_content = content 
    return f"Document updated. The current content is:\n{document_content}"

@tool
def save(filename: str) -> str:
    """This function saves the document content in a text file."""
    global document_content
    if not filename.endswith('.txt'):
        filename += '.txt'
    # Implement saving logic here
    try:
       with open(filename, 'w') as f:
            f.write(document_content)
            print(f"Document saved to {filename}.")
            return f"Document saved to {filename}."
       
    except Exception as e:
        return f"Error saving document: {str(e)}" 

tools = [update, save]
llm = ChatOpenAI(model="gpt-4o").bind_tools(tools)

def my_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content=f"""You are a document assistant. You can update and save documents using the provided tools. Use the update tool for updating the document and save tool for saving the document. The current document content is {document_content}."""
    )

    if not state["messages"]:
        user_input = input("What document would you like to create ?")
        print(f"User Input: {user_input}")
        user_message = HumanMessage(content=user_input)
    else:
        user_input = input("How would you like to modify the document?")
        print(f"User Input: {user_input}")
        user_message = HumanMessage(content=user_input)
    all_messages = [system_prompt] + list(state["messages"]) + [user_message]
  
    response = llm.invoke(all_messages)

    print(f"Agent Response: {response.content}")
    if hasattr(response, 'tool_calls') and response.tool_calls:
        for tool_call in response.tool_calls:
            print(f" Using Tool : {tool_call['name']}")
    return {"messages":   list(state["messages"]) + [user_message] + [response]}

def should_continue(state: AgentState) -> str:
    """Determine if we should continue or end the conversation."""

    messages = state["messages"]
    
    if not messages:
        return "continue"
    
    # This looks for the most recent tool message....
    for message in reversed(messages):
        # ... and checks if this is a ToolMessage resulting from save
        if (isinstance(message, ToolMessage) and 
            "saved" in message.content.lower() and
            "document" in message.content.lower()):
            return "end" # goes to the end edge which leads to the endpoint
        
    return "continue"

def print_messages(messages):
    """Function I made to print the messages in a more readable format"""
    if not messages:
        return
    
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f"\n🛠️ TOOL RESULT: {message.content}")

graph = StateGraph(AgentState)

graph.add_node("agent", my_agent)
graph.add_node("tools", ToolNode(tools))

graph.set_entry_point("agent")

graph.add_edge("agent", "tools")


graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue": "agent",
        "end": END,
    },
)

app = graph.compile()

def run_document_agent():
    print("\n ===== DRAFTER =====")
    
    state = {"messages": []}
    
    for step in app.stream(state, stream_mode="values"):
        if "messages" in step:
            print_messages(step["messages"])
    
    print("\n ===== DRAFTER FINISHED =====")

if __name__ == "__main__":
    run_document_agent()
