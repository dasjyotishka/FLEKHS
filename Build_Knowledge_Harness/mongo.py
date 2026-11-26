"""The one MongoDB client of the app (MONGO_URI from the project's .env file)."""
import os
from pathlib import Path

from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
client = MongoClient(os.environ.get("MONGO_URI"))
