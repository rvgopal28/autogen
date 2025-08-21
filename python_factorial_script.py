import asyncio
import os
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")  # make sure it's OPENAI_API_KEY not OPEN_API_KEY

async def main() -> None:
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o",
        api_key=api_key
    )

    # Define agents
    coder = AssistantAgent(
        "CoderAgent",
        model_client=model_client,
        system_message="You are a helpful coding assistant. Write Python code when asked."
    )

    debugger = AssistantAgent(
        "DebuggerAgent",
        model_client=model_client,
        system_message="You are a code reviewer. Your job is to find bugs and suggest fixes."
    )

    # Group chat (round robin style)
    termination = MaxMessageTermination(3)
    team = RoundRobinGroupChat([coder, debugger], termination_condition=termination)

    # Start conversation
    result = await team.run(task="Write a Python function that calculates factorial of a number.")
    print(result.messages[-1].content)

    # Continue conversation
    result = await team.run()
    print(result.messages[-1].content)

asyncio.run(main())
