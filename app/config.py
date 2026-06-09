"""
Configuration module — loads environment variables and defines constants.
All settings are centralized here for easy modification.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- Groq API Configuration ---
# Using Groq's free tier with mixtral model (32k context window)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.1-8b-instant"

# --- Database Configuration ---
# SQLite database file path (relative to project root)
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ecommerce.db")

# --- Application Settings ---
APP_TITLE = "Multi-Agent Customer Care Chatbot"
APP_VERSION = "1.0.0"

# --- Return Policy ---
# Number of days within which a return is eligible
RETURN_WINDOW_DAYS = 30
