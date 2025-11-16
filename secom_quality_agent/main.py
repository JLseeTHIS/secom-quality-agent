import asyncio
import os

from google.adk.runners import InMemoryRunner
from google.genai import types

from .agents import root_agent, SecomRunConfig, build_user_prompt


APP_NAME = "secom_quality_agent_app"
USER_ID = "demo_user"


async def run_once() -> None:
    """Run the SECOM quality pipeline once and print the report."""
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)

    # Create a new session (state + memory)
    session = await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id=USER_ID,
    )

    secom_csv_path = os.getenv("SECOM_CSV_PATH", "data/secom.csv")
    config = SecomRunConfig(csv_path=secom_csv_path, top_k_features=10)
    user_message: types.Content = build_user_prompt(config)

    print(f"Running SECOM quality pipeline on: {secom_csv_path}\n")

    final_text = ""

    async for event in runner.run_async(
        user_id=session.user_id,
        session_id=session.id,
        new_message=user_message,
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                # Skip model 'thoughts' if ADK emits them
                if getattr(part, "thought", False):
                    continue
                if part.text:
                    final_text += part.text

    print("\n================ FINAL QUALITY REPORT ================\n")
    print(final_text.strip())
    print("\n======================================================\n")


def main() -> None:
    asyncio.run(run_once())


if __name__ == "__main__":
    main()