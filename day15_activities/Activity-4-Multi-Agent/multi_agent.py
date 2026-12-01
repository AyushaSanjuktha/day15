import os
import time
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("AI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"


def ask_agent(role, task):
    prompt = f"""
    You are a {role}.

    Complete this task:
    {task}
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text


def run_multi_agent():

    start = time.time()

    print("\n========== MULTI-AGENT SYSTEM ==========")

    # Agent 1: Researcher
    print("\nAgent 1: Researching MCP use cases...")

    web_result = ask_agent(
        "MCP Researcher",
        "Explain how companies use MCP, including real-world use cases and benefits."
    )

    # Agent 2: Internal Documents Researcher
    print("\nAgent 2: Reading internal company documents...")

    with open("company_notes.txt", "r", encoding="utf-8") as file:
        notes = file.read()

    internal_result = ask_agent(
        "Internal Documents Researcher",
        f"Summarize the following company notes about MCP:\n{notes}"
    )

    # Supervisor: Combines both results
    print("\nSupervisor: Combining research results...")

    final_report = ask_agent(
        "Supervisor",
        f"""
        Prepare a short research report about how companies use MCP.

        Use these two research results:

        Research 1:
        {web_result}

        Research 2:
        {internal_result}

        Include introduction, use cases, benefits and conclusion.
        """
    )

    end = time.time()

    print("\n========== FINAL RESEARCH REPORT ==========")
    print(final_report)

    print("\nExecution time:", round(end - start, 2), "seconds")
    print("Total Gemini API calls: 3")


if __name__ == "__main__":
    run_multi_agent()