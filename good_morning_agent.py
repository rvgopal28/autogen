# good_morning_agent.py
import asyncio
import os
from datetime import datetime
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console, UserInputManager
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_API_KEY")
if not API_KEY:
    raise SystemExit("Set OPENAI_API_KEY or OPEN_API_KEY in .env first.")

model_client = OpenAIChatCompletionClient(model="gpt-4o-mini", api_key=API_KEY)

# Define the multi-agent team
director = AssistantAgent(
    name="Director",
    model_client=model_client,
    system_message="You are the Director orchestrating the creation of a 'Good morning' motivational quote set."
)
curator = AssistantAgent(
    name="Curator",
    model_client=model_client,
    system_message="Role: Theme Curator. Pick a short theme with rationale in JSON."
)
writer = AssistantAgent(
    name="Writer",
    model_client=model_client,
    system_message="Write 5 motivational quotes aligned with theme."
)
editor = AssistantAgent(
    name="Editor",
    model_client=model_client,
    system_message="Polish and dedupe quotes."
)
translator = AssistantAgent(
    name="Translator",
    model_client=model_client,
    system_message="Translate quotes into Tamil side-by-side with English."
)
publisher = AssistantAgent(
    name="Publisher",
    model_client=model_client,
    system_message="Assemble final Markdown with title, theme, quotes, translations, and footer."
)

uim = UserInputManager(lambda prompt: input(f"\n[User input requested]\n{prompt}\n> "))
user = UserProxyAgent("User", input_func=uim.get_wrapped_callback())

team = RoundRobinGroupChat(
    participants=[user, director, curator, writer, editor, translator, publisher],
    termination_condition=MaxMessageTermination(10)
)

async def main():
    kickoff = f"It's {datetime.now():%Y-%m-%d}. Please coordinate the process to generate today's motivational quotes."
    result = await Console(team.run_stream(task=kickoff), user_input_manager=uim)
    print("\n--- Final Output ---")
    print(result.messages[-1].content)

if __name__ == "__main__":
    asyncio.run(main())
