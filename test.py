import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load API key securely
load_dotenv()
load_dotenv("apikey.env")
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    print("❌ GEMINI_API_KEY not found in env. Please add it to apikey.env")
else:
    genai.configure(api_key=API_KEY)
    print("Available Models:")
    print("==================")
    try:
        for m in genai.list_models():
            if "generateContent" in m.supported_generation_methods:
                print(m.name)
    except Exception as e:
        print(f"Error fetching models: {e}")