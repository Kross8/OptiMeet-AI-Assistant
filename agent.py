import os
from typing import TypedDict
from dotenv import load_dotenv
from google import genai
from langgraph.graph import StateGraph, END

# Load your Gemini key
load_dotenv()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# 1. Define the "State" (What the AI remembers during the workflow)
class EmailState(TypedDict):
    subject: str
    body: str
    category: str
    draft_reply: str

# 2. Node A: The Classifier
# This node only figures out what kind of email this is.
def categorize_email(state: EmailState):
    print("--- NODE: Categorizing Email ---")
    prompt = f"""
    Read this email and categorize it into exactly ONE of these labels:
    - MEETING_REQUEST (If they want to schedule time)
    - SPAM (If it's a newsletter or junk)
    - GENERAL (Anything else)
    
    Email: {state['subject']} - {state['body']}
    Reply with ONLY the label name.
    """
    response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
    category = response.text.strip()
    print(f"Result: {category}")
    return {"category": category}

# 3. Node B: The Drafter
# This node only runs if the email is a Meeting Request.
def draft_meeting_reply(state: EmailState):
    print("--- NODE: Drafting Meeting Reply ---")
    prompt = f"""
    This is a meeting request. Draft a polite reply asking them to 
    provide 2 or 3 specific times they are free next week.
    
    Email: {state['subject']} - {state['body']}
    """
    response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
    return {"draft_reply": response.text}

# 4. The Router (The conditional edge)
def route_email(state: EmailState):
    if "MEETING_REQUEST" in state["category"]:
        return "draft_meeting_reply"
    else:
        return END # Skip drafting if it's spam or general

# --- BUILD THE GRAPH ---
workflow = StateGraph(EmailState)

# Add the nodes
workflow.add_node("categorize_email", categorize_email)
workflow.add_node("draft_meeting_reply", draft_meeting_reply)

# Define the flow
workflow.set_entry_point("categorize_email")
workflow.add_conditional_edges("categorize_email", route_email)
workflow.add_edge("draft_meeting_reply", END)

# Compile it into a working application
app = workflow.compile()

# --- TEST IT OUT ---
if __name__ == "__main__":
    test_email = {
        "subject": "Catch up next week?",
        "body": "Hey, it's been a while! We should get coffee and talk about the new project. Let me know if you have time.",
        "category": "",
        "draft_reply": ""
    }
    
    print("\nStarting Agent Workflow...\n")
    # Run the graph!
    final_state = app.invoke(test_email)
    
    print("\n✅ Workflow Complete!")
    if final_state.get("draft_reply"):
        print("\n🤖 Final Draft Generated:\n", final_state["draft_reply"])