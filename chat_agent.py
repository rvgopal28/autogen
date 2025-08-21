# chat_agent.py  (AgentChat 0.7.x)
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
    # 1) Model client
    model_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=API_KEY)

    # 2) Agents
    assistant = AssistantAgent(
        "Assistant",
        model_client=model_client,
        system_message="You are a concise assistant."
    )

    # Interactive user (reads from stdin when the team asks for input)
    uim = UserInputManager(lambda prompt: input(f"\n[User input requested]\n{prompt}\n> "))
    user = UserProxyAgent("User", input_func=uim.get_wrapped_callback())

    # 3) Team (round-robin between user and assistant)
    team = RoundRobinGroupChat(
        [user, assistant],
        termination_condition=MaxMessageTermination(10)  # stop after 4 messages
    )

    # 4) Run the team (stream to console so you can see the turn-by-turn)
    result = await Console(
        team.run_stream(task="Ask me a quick question about the FIFA World Cup 2022."),
        user_input_manager=uim
    )

    # 5) Final message (TaskResult, last message is the assistant's final reply)
    print("\n--- Final answer ---")
    print(result.messages[-1].to_text())

if __name__ == "__main__":
    asyncio.run(main())
