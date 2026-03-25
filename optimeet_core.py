import os
import base64
from typing import TypedDict
from dotenv import load_dotenv
from google import genai
from langgraph.graph import StateGraph, END
from email.message import EmailMessage
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# --- 1. SETUP & AUTHENTICATION ---
load_dotenv()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
SCOPES = ['https://www.googleapis.com/auth/gmail.modify']

def authenticate_gmail():
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    return build('gmail', 'v1', credentials=creds)

def get_unread_emails(service):
    results = service.users().messages().list(userId='me', q='is:unread').execute()
    messages = results.get('messages', [])
    email_data = []
    
    for message in messages[:3]: 
        msg = service.users().messages().get(userId='me', id=message['id'], format='full').execute()
        payload = msg['payload']
        headers = payload['headers']
        
        subject = next((h['value'] for h in headers if h['name'] == 'Subject'), "No Subject")
        sender = next((h['value'] for h in headers if h['name'] == 'From'), "Unknown")
        
        full_body = ""
        if 'parts' in payload:
            for part in payload['parts']:
                if part['mimeType'] == 'text/plain':
                    data = part['body'].get('data', '')
                    full_body = base64.urlsafe_b64decode(data).decode('utf-8')
                    break 
        elif 'body' in payload and 'data' in payload['body']:
            data = payload['body']['data']
            full_body = base64.urlsafe_b64decode(data).decode('utf-8')
            
        if not full_body:
            full_body = msg.get('snippet', '')

        email_data.append({"id": message['id'], "subject": subject, "sender": sender, "body": full_body})
    return email_data

def create_gmail_draft(service, original_sender, original_subject, draft_body):
    message = EmailMessage()
    message.set_content(draft_body)
    message['To'] = original_sender
    message['From'] = 'me'
    message['Subject'] = original_subject if original_subject.startswith("Re:") else f"Re: {original_subject}"

    encoded_message = base64.urlsafe_b64encode(message.as_bytes()).decode()
    create_message = {'message': {'raw': encoded_message}}
    service.users().drafts().create(userId="me", body=create_message).execute()

# --- 2. LANGGRAPH BRAIN ---
class EmailState(TypedDict):
    subject: str
    body: str
    category: str
    draft_reply: str

def categorize_email(state: EmailState):
    print("   ↳ 🧠 Thinking: Categorizing Email...")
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
    print(f"   ↳ 🏷️ Category detected: {category}")
    return {"category": category}

def draft_meeting_reply(state: EmailState):
    print("   ↳ ✍️ Action: Drafting Meeting Reply...")
    prompt = f"""
    This is a meeting request. Draft a polite reply asking them to 
    provide 2 or 3 specific times they are free next week.
    
    Email: {state['subject']} - {state['body']}
    """
    response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
    return {"draft_reply": response.text}

def route_email(state: EmailState):
    if "MEETING_REQUEST" in state["category"]:
        return "draft_meeting_reply"
    else:
        return END 

workflow = StateGraph(EmailState)
workflow.add_node("categorize_email", categorize_email)
workflow.add_node("draft_meeting_reply", draft_meeting_reply)
workflow.set_entry_point("categorize_email")
workflow.add_conditional_edges("categorize_email", route_email)
workflow.add_edge("draft_meeting_reply", END)
app = workflow.compile()

# --- 3. MAIN EXECUTION LOOP ---
if __name__ == '__main__':
    print("🚀 Booting up OptiMeet Core...")
    service = authenticate_gmail()
    print("✅ Connected to Gmail!\n")
    
    print("📥 Checking inbox for unread messages...")
    emails = get_unread_emails(service)
    
    if not emails:
        print("📭 No new emails to process.")
    else:
        for email in emails:
            print(f"\n--- Processing: {email['subject']} ---")
            
            # 1. Prepare the state for LangGraph
            initial_state = {
                "subject": email['subject'],
                "body": email['body'],
                "category": "",
                "draft_reply": ""
            }
            
            # 2. Let LangGraph do the thinking
            final_state = app.invoke(initial_state)
            
            # 3. If a draft was generated, save it to Gmail
            if final_state.get("draft_reply"):
                print("   ↳ 📤 Pushing drafted reply to Gmail Drafts folder...")
                create_gmail_draft(service, email['sender'], email['subject'], final_state["draft_reply"])
            else:
                print("   ↳ ⏭️ Skipped drafting (Not a meeting request).")
            
            # 4. Mark email as read
            service.users().messages().modify(userId='me', id=email['id'], body={'removeLabelIds': ['UNREAD']}).execute()
            print("   ↳ ✅ Done.")