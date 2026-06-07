import os.path
import datetime
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

# Google API Imports
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# If modifying these scopes, delete the file token.json.
SCOPES = ['https://googleapis.com']

def get_calendar_service():
    """Authenticates the user and returns the Google Calendar API service client."""
    creds = None
    # token.json stores the user's access and refresh tokens
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    
    # If there are no valid credentials available, let the user log in.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        # Save the credentials for the next run
        with open('token.json', 'w') as token:
            token.write(creds.to_json())

    return build('calendar', 'v3', credentials=creds)

# -------------------------------------------------------------
# Define Live Google Calendar Tools for the Agent
# -------------------------------------------------------------

@tool
def check_availability(date: str) -> str:
    """Check what events are scheduled on a specific date (YYYY-MM-DD)."""
    try:
        service = get_calendar_service()
        
        # Define start and end of the requested day in ISO format
        time_min = f"{date}T00:00:00Z"
        time_max = f"{date}T23:59:59Z"
        
        events_result = service.events().list(
            calendarId='primary', 
            timeMin=time_min,
            timeMax=time_max, 
            singleEvents=True,
            orderBy='startTime'
        ).execute()
        
        events = events_result.get('items', [])
        
        if not events:
            return f"The entire day of {date} is completely open on your Google Calendar."
        
        summary_list = []
        for event in events:
            start = event['start'].get('dateTime', event['start'].get('date'))
            # Format time clean for the LLM (e.g., extracting just HH:MM)
            time_str = start.split('T')[1][:5] if 'T' in start else "All Day"
            summary_list.append(f"'{event['summary']}' at {time_str}")
            
        return f"On {date}, you have the following existing events: {', '.join(summary_list)}."
    except Exception as e:
        return f"Error connecting to Google Calendar: {str(e)}"

@tool
def book_meeting(date: str, time: str, meeting_title: str) -> str:
    """Book a new meeting slot for a given date, time (HH:MM), and title."""
    try:
        service = get_calendar_service()
        
        # Combine date and time into valid ISO string
        start_time = f"{date}T{time}:00"
        
        # Calculate end time (default to 1 hour later)
        hour, minute = map(int, time.split(':'))
        end_time_obj = datetime.datetime.strptime(start_time, "%Y-%m-%dT%H:%M:%S") + datetime.timedelta(hours=1)
        end_time = end_time_obj.isoformat()
        
        event = {
            'summary': meeting_title,
            'description': 'Scheduled automatically by your local AI Agent.',
            'start': {
                'dateTime': start_time,
                'timeZone': 'UTC', 
            },
            'end': {
                'dateTime': end_time,
                'timeZone': 'UTC',
            },
        }
        
        created_event = service.events().insert(calendarId='primary', body=event).execute()
        return f"Success! '{meeting_title}' scheduled on Google Calendar. Link: {created_event.get('htmlLink')}"
    except Exception as e:
        return f"Error creating event: {str(e)}"

# -------------------------------------------------------------
# Initialize Agent Logic
# -------------------------------------------------------------

llm = ChatOllama(model="llama3.1", temperature=0)
tools = [check_availability, book_meeting]
llm_with_tools = llm.bind_tools(tools)

def run_calendar_agent(user_prompt: str):
    print(f"\nUser: {user_prompt}")
    
    today = datetime.date.today().strftime("%A, %B %d, %Y")
    
    # Updated system prompt: Mandates tool usage for actions
    system_prompt = SystemMessage(
        content=f"You are an executive calendar assistant. Today's date is {today}. "
                "If the user asks to schedule, book, or block time, you MUST call the 'book_meeting' tool. "
                "Do not just say you will do it—execute the tool immediately."
    )
    
    messages = [system_prompt, HumanMessage(content=user_prompt)]
    
    # 1. First invocation: AI decides to call the tool
    response = llm_with_tools.invoke(messages)
    
    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            print(f"🤖 Agent executing tool: {tool_name}({tool_args})")
            
            if tool_name == "check_availability":
                result = check_availability.invoke(tool_args)
            elif tool_name == "book_meeting":
                result = book_meeting.invoke(tool_args)
                
            print(f"📊 Live Calendar Output: {result}")
            
            # 2. Crucial Step: Add the tool's execution result back to the conversation history
            from langchain_core.messages import ToolMessage
            messages.append(response)
            messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
            
            # 3. Second invocation: AI reads the success confirmation and drafts the final reply
            final_response = llm_with_tools.invoke(messages)
            print(f"🤖 Agent Final Answer: {final_response.content}")
    else:
        # If the model refuses to use tools, we print its plain text response
        print(f"🤖 Agent Direct Answer: {response.content}")

# --- Test the Fixed Agent ---
run_calendar_agent("Block out 4:00 PM tomorrow for AI Tool Trial")


# --- Test the Live Agent ---
# Run this test first to complete authentication
run_calendar_agent("What does my schedule look like for tomorrow?")
