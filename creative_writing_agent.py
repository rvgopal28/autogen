# story_team.py
import asyncio
import os
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console, UserInputManager
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv()
API_KEY = os.getenv("OPEN_API_KEY") or os.getenv("OPENAI_API_KEY")

async def main() -> None:
    model_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=API_KEY)

    narrator = AssistantAgent(
        "Narrator",
        model_client=model_client,
        system_message="You are a creative narrator who sets scenes vividly."
    )
    character = AssistantAgent(
        "Character",
        model_client=model_client,
        system_message="You embody the main character and provide dialogue."
    )

    uim = UserInputManager(lambda prompt: input(f"\n[User input]\n{prompt}\n> "))
    user = UserProxyAgent("User", input_func=uim.get_wrapped_callback())

    team = RoundRobinGroupChat(
        [user, narrator, character],
        termination_condition=MaxMessageTermination(8)
    )

    result = await Console(
        team.run_stream(task="Write a short fantasy story about a dragon and a lost city."),
        user_input_manager=uim
    )

    print("\n--- Final Story ---")
    print(result.messages[-1].to_text())

if __name__ == "__main__":
    asyncio.run(main())
