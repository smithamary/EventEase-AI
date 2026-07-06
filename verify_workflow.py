# ruff: noqa: E402
import sys
import asyncio
import os

sys.stdout.reconfigure(encoding="utf-8")

# Use local Gemini API Key if set
if "GEMINI_API_KEY" in os.environ and "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# Force integration test mock logic
os.environ["INTEGRATION_TEST"] = "TRUE"

from app.agent import app
from google.adk.runners import InMemoryRunner
from google.genai import types


async def run_interactive_workflow(
    initial_query: str, replan_action: str = "replan", approve_action: bool = True
):
    print("\n======================================================================")
    print(f"INTERACTIVE WORKFLOW: {initial_query}")
    print(f"Replan Action: {replan_action} | Approve Action: {approve_action}")
    print("======================================================================")

    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="test_user"
    )
    session_id = session.id
    print(f"Session Created: {session_id}")

    new_message = types.Content(
        role="user", parts=[types.Part.from_text(text=initial_query)]
    )

    while True:
        print("\n--- Executing Workflow Step ---")
        events = []
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session_id,
            new_message=new_message,
        ):
            events.append(event)
            if event.content:
                text = "".join(p.text for p in event.content.parts if p.text)
                if text:
                    print(f"[UI Event] {text.strip()}")
            if event.output:
                print(f"[Final Output] {event.output}")

        # Find if there was any interrupt
        interrupt_id = None
        interrupt_msg = None
        for ev in events:
            fcs = ev.get_function_calls()
            if fcs:
                for fc in fcs:
                    if fc.name == "adk_request_input":
                        interrupt_id = fc.id
                        interrupt_msg = fc.args.get("message")

        if not interrupt_id:
            print("\nWorkflow finished (No further interrupts).")
            break

        print(f"\n[HITL] Paused for Input:\n{interrupt_msg}")

        # Determine the user response based on the interrupt ID prefix
        if interrupt_id.startswith("replan_event"):
            if interrupt_id == "replan_event_0":
                if replan_action == "replan":
                    user_input = "replan to only book the venue for Rs 5500, no catering and no decor"
                else:
                    user_input = "cancel"
            else:
                user_input = "cancel"

            print(f"\n>>> Simulating User Action: {user_input}")
            new_message = types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=interrupt_id,
                            response={interrupt_id: user_input},
                            id=interrupt_id,
                        )
                    )
                ],
            )
        elif interrupt_id.startswith("approve_bookings"):
            print(f"\n>>> Simulating User Action: Approve={approve_action}")
            new_message = types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=interrupt_id,
                            response={interrupt_id: approve_action},
                            id=interrupt_id,
                        )
                    )
                ],
            )
        else:
            print(f"Unknown interrupt ID: {interrupt_id}. Aborting.")
            break


async def main():
    # Test case 1: Start with Rs 6,000 budget, user replans to Rs 5500 (venue only) and approves
    await run_interactive_workflow(
        initial_query="birthday party of 50 people on 1st January. Total budget 6000",
        replan_action="replan",
        approve_action=True,
    )

    # Test case 2: Start with Rs 6,000 budget, user aborts/rejects replan
    await run_interactive_workflow(
        initial_query="birthday party of 50 people on 1st January. Total budget 6000",
        replan_action="cancel",
    )

    # Test case 3: Start with Rs 6,000 budget, user replans to Rs 5500 (venue only) but rejects booking plan
    await run_interactive_workflow(
        initial_query="birthday party of 50 people on 1st January. Total budget 6000",
        replan_action="replan",
        approve_action=False,
    )


if __name__ == "__main__":
    asyncio.run(main())
