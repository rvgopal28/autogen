# debate_agents.py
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

    pro_agent = AssistantAgent(
        "ProAgent",
        model_client=model_client,
        system_message="You are debating in favor of AI regulation."
    )
    con_agent = AssistantAgent(
        "ConAgent",
        model_client=model_client,
        system_message="You are debating against AI regulation."
    )

    uim = UserInputManager(lambda prompt: input(f"\n[User input requested]\n{prompt}\n> "))
    observer = UserProxyAgent("User", input_func=uim.get_wrapped_callback())

    team = RoundRobinGroupChat(
        [pro_agent, con_agent, observer],
        termination_condition=MaxMessageTermination(6)
    )

    result = await Console(
        team.run_stream(task="Debate whether strict AI regulations are necessary."),
        user_input_manager=uim
    )

    print("\n--- Final Debate Summary ---")
    print(result.messages[-1].to_text())

if __name__ == "__main__":
    asyncio.run(main())
