from google import genai
import os
import time


client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

for attempt in range(4):
    try:
        stream = client.interactions.create(
            model="gemini-3.8-flash",
            input="Explain how AI works",
            stream=True,
        )
        for event in stream:
            if event.event_type == "error":
                raise RuntimeError(event.error)
            if event.event_type == "step.delta" and event.delta.type == "text":
                print(event.delta.text, end="", flush=True)
        break
    except Exception as e:
        print(f"\nAttempt {attempt+1} failed: {e}")
        time.sleep(2 ** attempt) 