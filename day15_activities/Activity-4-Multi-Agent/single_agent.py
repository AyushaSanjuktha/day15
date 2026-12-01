
import os
import time
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("AI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"

def run_single_agent(task):
    start = time.time()

    prompt = f"""
    You are a research assistant.
    Write a short report on the following topic:

    {task}

    Include:
    1. Introduction
    2. Real-world uses
    3. Benefits
    4. Conclusion
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    end = time.time()

    print("\n========== SINGLE AGENT REPORT ==========")
    print(response.text)
    print("\nExecution time:", round(end - start, 2), "seconds")


if __name__ == "__main__":
    task = "How companies use MCP (Model Context Protocol)"
    run_single_agent(task)