
import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env
load_dotenv()

# Read API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY was not found in your .env file.")

# Initialize Groq client
client = Groq(api_key=api_key)

# Send a test request
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "system",
            "content": "You are a helpful AI tutor."
        },
        {
            "role": "user",
            "content": "Explain machine learning in simple language."
        }
    ],
    temperature=0.3,
    max_completion_tokens=300
)

# Display the response
answer = response.choices[0].message.content

print("\nGroq Response:\n")
print(answer)
