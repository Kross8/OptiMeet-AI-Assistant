import base64
import os.path
import os
from google import genai
from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# Load the secrets from the .env file
load_dotenv()

# Configure the NEW Gemini Client
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Gmail API Scopes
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
    # Fetch unread emails
    results = service.users().messages().list(userId='me', q='is:unread').execute()
    messages = results.get('messages', [])

    email_data = []
    for message in messages[:3]: # Grabbing 3 emails
        # Note: format='full' tells Google to send the entire email, not just headers
        msg = service.users().messages().get(userId='me', id=message['id'], format='full').execute()
        
        payload = msg['payload']
        headers = payload['headers']
        subject = next((h['value'] for h in headers if h['name'] == 'Subject'), "No Subject")
        
        # --- NEW LOGIC: Extract the full body ---
        full_body = ""
        
        # Gmail sends emails in "parts" (e.g., text vs HTML). We want the plain text.
        if 'parts' in payload:
            for part in payload['parts']:
                if part['mimeType'] == 'text/plain':
                    data = part['body'].get('data', '')
                    # Decode the Base64 email text
                    full_body = base64.urlsafe_b64decode(data).decode('utf-8')
                    break 
        # Sometimes there are no parts, just a single body
        elif 'body' in payload and 'data' in payload['body']:
            data = payload['body']['data']
            full_body = base64.urlsafe_b64decode(data).decode('utf-8')
            
        # Fallback to the short snippet if it's a weirdly formatted HTML-only email
        if not full_body:
            full_body = msg.get('snippet', '')

        email_data.append({"id": message['id'], "subject": subject, "body": full_body})
        
    return email_data

def generate_reply(email_subject, email_body):
    prompt = f"""
    You are my helpful email assistant. Read the following email and draft a polite, 
    concise, and professional reply. Leave placeholders like [Your Name] for me to fill in.
    
    Subject: {email_subject}
    Body: {email_body}
    """
    
    # The new way to generate content
    response = client.models.generate_content(
        model='gemini-2.5-flash', 
        contents=prompt
    )
    return response.text

if __name__ == '__main__':
    print("Authenticating with Gmail...")
    service = authenticate_gmail()
    print("Successfully connected to Gmail!\n")
    
    print("Checking for new emails...")
    emails = get_unread_emails(service)
    
    if not emails:
        print("No new emails found. Go send yourself a test email and run this again!")
    else:
        for email in emails:
            print(f"\n--- Processing Email: {email['subject']} ---")
            draft = generate_reply(email['subject'], email['body'])
            print("\n🤖 Gemini's Suggested Draft:\n")
            print(draft)
            print("-" * 40)