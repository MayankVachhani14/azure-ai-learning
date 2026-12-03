import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)

CHAT_DEPLOYMENT = os.environ["DEPLOYMENT_NAME"]
EMBED_DEPLOYMENT = os.getenv("EMDED_DEPLOYMENT", "text-embedding-3-small")

