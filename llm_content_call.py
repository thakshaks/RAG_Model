from google import genai
import os
import time
from dotenv import load_dotenv
import json

load_dotenv()

client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY" ))


def contents(data):
    l1=[]
    for attempt in range(4):
        try:
            stream = client.interactions.create(
                model="gemini-3.5-flash-lite",
                input = f"""
                        Find the Table of Contents in the text below.
                        Return ONLY a valid JSON list of objects in this format (topic_name:start_page). Do not add topic_name or start_page keys, and do not include any other text or explanation.
                        Do not include markdown formatting or extra text.

                        Text:
                        {data}
                        """ ,
                stream=True,
            )
            for event in stream:
                
                if event.event_type == "error":
                    raise RuntimeError(event.error)
                if event.event_type == "step.delta" and event.delta.type == "text":
                    l1.append(event.delta.text)
            
            raw_text = "".join(l1).strip()

            # 2. Strip any accidental markdown code fences
            raw_text = raw_text.replace("```json", "").replace("```", "").strip()

            # 3. Convert the JSON string into a Python dictionary
            return json.loads(raw_text)
        
        except Exception as e:
            print(f"\nAttempt {attempt+1} failed: {e}")
            time.sleep(2 ** attempt) 