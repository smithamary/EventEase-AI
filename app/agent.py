# ruff: noqa: E402
import json
import os
import logging
from typing import Dict, Any, List, Tuple

from dotenv import load_dotenv

# Load local .env
load_dotenv()

# Setup default GCP project if available
try:
    import google.auth
    _, project_id = google.auth.default()
    if project_id:
        os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project_id)
        os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")
except Exception:
    pass

use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "False").lower() == "true" and os.environ.get("INTEGRATION_TEST") != "TRUE"

if os.getenv("INTEGRATION_TEST") == "TRUE":
    from google.adk.models.registry import LLMRegistry
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from typing import AsyncGenerator

    class MockLlm(BaseLlm):
        async def generate_content_async(
            self, llm_request, stream: bool = False
        ) -> AsyncGenerator[LlmResponse, None]:
            prompt_text = ""
            for content in llm_request.contents:
                if hasattr(content, "parts") and content.parts:
                    for part in content.parts:
                        if hasattr(part, "text") and part.text:
                            prompt_text += part.text + " "
                        elif hasattr(part, "function_response") and part.function_response:
                            response_dict = part.function_response.response
                            if isinstance(response_dict, dict):
                                for val in response_dict.values():
                                    prompt_text += str(val) + " "
            system_instruction = ""
            if llm_request.config and llm_request.config.system_instruction:
                sys_inst = llm_request.config.system_instruction
                if isinstance(sys_inst, str):
                    system_instruction = sys_inst
                elif hasattr(sys_inst, "parts") and sys_inst.parts:
                    for part in sys_inst.parts:
                        if hasattr(part, "text") and part.text:
                            system_instruction += part.text + " "

            if "Extract the event category" in system_instruction or "analyst" in self.model:
                category = "general"
                if "party" in prompt_text.lower():
                    category = "party"
                elif "corporate" in prompt_text.lower():
                    category = "corporate"

                budget = 10000
                if "6000" in prompt_text or "6,000" in prompt_text:
                    budget = 6000
                elif "5500" in prompt_text or "5,500" in prompt_text:
                    budget = 5500
                elif "15000" in prompt_text or "15,000" in prompt_text:
                    budget = 15000

                guests = 50
                if "100 guests" in prompt_text.lower() or " 100 " in prompt_text:
                    guests = 100

                avoid_catering = False
                if "no catering" in prompt_text.lower() or "avoid catering" in prompt_text.lower():
                    avoid_catering = True

                avoid_decor = False
                if "no decor" in prompt_text.lower() or "avoid decor" in prompt_text.lower():
                    avoid_decor = True

                response_data = {
                    "category": category,
                    "budget": budget,
                    "guests": guests,
                    "date": "1st January",
                    "avoid_catering": avoid_catering,
                    "avoid_decor": avoid_decor
                }
                text_response = json.dumps(response_data)
            else:
                text_response = "Mock response from MockLlm"

            part = types.Part(text=text_response)
            content = types.Content(role="model", parts=[part])
            candidate = types.Candidate(content=content, finish_reason=types.FinishReason.STOP)
            resp = types.GenerateContentResponse(candidates=[candidate])
            llm_response = LlmResponse.create(resp)

            if stream:
                yield LlmResponse(content=content, partial=True, turn_complete=False)
                yield llm_response
            else:
                yield llm_response

    from google.adk.models.registry import _llm_registry_dict
    _llm_registry_dict.clear()
    _llm_registry_dict[".*"] = MockLlm


from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.events import Event, RequestInput
from google.adk.models import Gemini
from google.adk.workflow import START, Edge, JoinNode, Workflow, node
from google.genai import types

from app.skills import (
    EventDetails,
    BudgetBreakdown,
    VenueRecommendation,
    VendorRecommendation,
    RecommendationPlan,
    EvaluationMetrics,
    BudgetOptimizer,
    VenueRecommender,
    VendorRecommender,
    WhatIfPlanner,
    PlanReviewer,
    Explainer,
    PlanEvaluator,
    load_catalog
)

# ==============================================================================
# Graph Nodes Definition
# ==============================================================================

# Node 0: Extract Raw Input
@node
def extract_raw_input(ctx: Context, node_input: types.Content) -> types.Content:
    text = "".join(p.text for p in node_input.parts if p.text)
    ctx.state["last_raw_prompt"] = text
    return node_input

# Node 1: Analyst Agent (Extracts intent and parameters)
analyst_agent = LlmAgent(
    name="analyst",
    model=Gemini(model="gemini-3.5-flash") if use_vertex else "gemini-3.5-flash",
    instruction="Extract the event category (party, corporate, or general), total budget (as integer), guest count (as integer), date, and whether the user explicitly wants to avoid/exclude catering or decor (set avoid_catering or avoid_decor to True). CRITICAL: If the guest count is not specified, set guests to 0. Do NOT use the budget number as the guest count.",
    output_schema=EventDetails,
    output_key="details",
)

# Node 2: Prepare Input
@node
def prepare_input(ctx: Context, node_input: EventDetails) -> EventDetails:
    ctx.state["attempts"] = 0
    if "replan_count" not in ctx.state:
        ctx.state["replan_count"] = 0

    prev_details_dict = ctx.state.get("persisted_details", {})

    merged_budget = (
        node_input.budget
        if node_input.budget > 0
        else prev_details_dict.get("budget", 6000)
    )
    merged_guests = (
        node_input.guests
        if node_input.guests > 0
        else prev_details_dict.get("guests", 50)
    )
    merged_date = (
        node_input.date
        if node_input.date not in ["", "TBD", "unknown"]
        else prev_details_dict.get("date", "1st January")
    )
    merged_category = (
        node_input.category
        if node_input.category not in ["", "general"]
        else prev_details_dict.get("category", "party")
    )

    raw_prompt = ctx.state.get("last_raw_prompt", "").lower()
    avoid_catering_raw = any(w in raw_prompt for w in ["avoid catering", "no catering", "exclude catering", "without catering", "skip catering"])
    avoid_decor_raw = any(w in raw_prompt for w in ["avoid decor", "no decor", "exclude decor", "without decor", "skip decor"])

    merged_avoid_catering = node_input.avoid_catering or avoid_catering_raw or prev_details_dict.get(
        "avoid_catering", False
    )
    merged_avoid_decor = node_input.avoid_decor or avoid_decor_raw or prev_details_dict.get(
        "avoid_decor", False
    )


    merged_details = EventDetails(
        category=merged_category,
        budget=merged_budget,
        guests=merged_guests,
        date=merged_date,
        avoid_catering=merged_avoid_catering,
        avoid_decor=merged_avoid_decor,
    )

    ctx.state["details"] = merged_details.model_dump()
    ctx.state["persisted_details"] = merged_details.model_dump()

    return merged_details

# Node 3: Check What-If (routing node)
@node
def check_what_if_node(ctx: Context, node_input: EventDetails) -> Event:
    raw_prompt = ctx.state.get("last_raw_prompt", "")
    keywords = ["what if", "simulate", "what happens if", "change guests", "change budget"]
    is_what_if = any(kw in raw_prompt.lower() for kw in keywords)
    
    if is_what_if:
        return Event(output=node_input, route="what_if")
    return Event(output=node_input, route="standard")

# Node 4: Budget Optimization
@node
def budget_optimization_node(ctx: Context, node_input: EventDetails) -> BudgetBreakdown:
    if isinstance(node_input, dict):
        node_input = EventDetails(**node_input)
    budget_bd = BudgetOptimizer.execute(node_input)
    ctx.state["budget_breakdown"] = budget_bd.model_dump()

    ctx.state["unsolvable"] = not budget_bd.is_optimized
    
    # Print budget proposal for visibility
    proposal_text = f"Proposed Budgets -> Venue: Rs {budget_bd.breakdown.get('Venue', 0.0)}, Catering: Rs {budget_bd.breakdown.get('Catering', 0.0)}, Decor: Rs {budget_bd.breakdown.get('Decor', 0.0)}"
    print(f"\n[Strategist] {proposal_text}")
    
    return budget_bd

# Worker Nodes (Concurrently check budgets against catalog.json)
@node
def venue_node(ctx: Context, node_input: BudgetBreakdown) -> VenueRecommendation:
    if isinstance(node_input, dict):
        node_input = BudgetBreakdown(**node_input)
    details = EventDetails(**ctx.state["details"])
    venue_budget = node_input.breakdown.get("Venue", 0.0)
    return VenueRecommender.execute(details, venue_budget)

@node
def catering_node(ctx: Context, node_input: BudgetBreakdown) -> VendorRecommendation:
    if isinstance(node_input, dict):
        node_input = BudgetBreakdown(**node_input)
    details = EventDetails(**ctx.state["details"])
    catering_budget = node_input.breakdown.get("Catering", 0.0)
    recs = VendorRecommender.execute(details, catering_budget, 0.0)
    return next((r for r in recs if r.vendor_type == "catering"), None)

@node
def decor_node(ctx: Context, node_input: BudgetBreakdown) -> VendorRecommendation:
    if isinstance(node_input, dict):
        node_input = BudgetBreakdown(**node_input)
    details = EventDetails(**ctx.state["details"])
    decor_budget = node_input.breakdown.get("Decor", 0.0)
    recs = VendorRecommender.execute(details, 0.0, decor_budget)
    return next((r for r in recs if r.vendor_type == "decor"), None)


join_node = JoinNode(name="merge_bookings")

# Node G: Reviewer Node (Audits and decides retry vs approve)
@node
def reviewer_node(ctx: Context, node_input: dict) -> Event:
    details = EventDetails(**ctx.state["details"])
    
    venue = VenueRecommendation(**node_input["venue_node"]) if isinstance(node_input["venue_node"], dict) else node_input["venue_node"]
    catering = VendorRecommendation(**node_input["catering_node"]) if isinstance(node_input["catering_node"], dict) else node_input["catering_node"]
    decor = VendorRecommendation(**node_input["decor_node"]) if isinstance(node_input["decor_node"], dict) else node_input["decor_node"]

    
    actual_cost = venue.cost + catering.cost + decor.cost
    
    plan = RecommendationPlan(
        venue=venue,
        vendors=[catering, decor],
        total_cost=actual_cost
    )
    ctx.state["recommendation_plan"] = plan.model_dump()
    
    attempts = ctx.state.get("attempts", 0) + 1
    ctx.state["attempts"] = attempts
    
    approve_overrun = ctx.state.get("approve_budget_overrun", False)
    issues = PlanReviewer.execute(details, plan, approve_overrun=approve_overrun)
    
    failed_reasons = []
    if "FAILURE" in venue.status:
        failed_reasons.append(venue.status)
    if "FAILURE" in catering.status:
        failed_reasons.append(catering.status)
    if "FAILURE" in decor.status:
        failed_reasons.append(decor.status)
        
    failures = failed_reasons + [issue for issue in issues if "VIOLATION" in issue or "OVERRUN" in issue or "MISSING" in issue]
    
    budget_bd = BudgetBreakdown(**ctx.state["budget_breakdown"])
    unsolvable = not budget_bd.is_optimized
    
    if (failures or unsolvable) and not approve_overrun:
        if attempts >= 4:
            return Event(output=plan, route="approve")
        else:
            reasons = "; ".join(failures) if failures else budget_bd.warnings[0]
            feedback = f"REJECTED: {reasons}. Suggestions: Adjust budgets."
            ctx.state["reviewer_feedback"] = feedback
            return Event(output=details, route="retry")
            
    return Event(output=plan, route="approve")

# Node H: What-If Planning Node
@node
def what_if_planning_node(ctx: Context, node_input: EventDetails) -> Event:
    orig_details = EventDetails(**ctx.state["persisted_details"])
    orig_plan_dict = ctx.state.get("recommendation_plan")
    
    if not orig_plan_dict:
        msg = "Please establish an initial event plan before asking 'what-if' questions."
        yield Event(
            content=types.Content(role="model", parts=[types.Part.from_text(text=msg)])
        )
        yield Event(output={"status": "Failed", "error": msg})
        return

    orig_plan = RecommendationPlan(**orig_plan_dict)
    raw_prompt = ctx.state.get("last_raw_prompt", "")
    
    result = WhatIfPlanner.execute(orig_details, orig_plan, raw_prompt)
    
    if not result["success"]:
        response = f"What-If simulation error: {result['error']}"
    else:
        response = (
            f"📊 What-If Simulation Comparison:\n"
            f"- Original: Guests={result['original_parameters']['guests']}, Cost=Rs {result['original_parameters']['total_cost']:.0f}\n"
            f"- Simulated: Guests={result['simulated_parameters']['guests']}, Cost=Rs {result['simulated_parameters']['total_cost']:.0f}\n"
            f"- Venue: {result['simulated_venue']}\n"
            f"- Vendors: {', '.join(result['simulated_vendors'])}\n"
            f"- Difference: Rs {result['cost_difference']:.0f} ({'Feasible' if result['is_feasible'] else 'Exceeds budget'})\n"
        )
        if result["warnings"]:
            response += f"- Warnings: {'; '.join(result['warnings'])}\n"
            
    yield Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=response)])
    )
    yield Event(output={"status": "Success", "message": response})

# Node I: HITL Approval Node (Pauses and yields RequestInput if success)
@node(rerun_on_resume=True)
async def approval_node(ctx: Context, node_input: RecommendationPlan):
    if isinstance(node_input, dict):
        node_input = RecommendationPlan(**node_input)
    unsolvable = ctx.state.get("unsolvable", False)

    replan_count = ctx.state.get("replan_count", 0)

    replan_id = f"replan_event_{replan_count}"
    approve_id = f"approve_bookings_{replan_count}"
    other_plans_id = f"other_plans_{replan_count}"

    # Bypass the interactive steps in tests and evaluations
    if os.getenv("INTEGRATION_TEST") == "TRUE":
        yield Event(
            output={
                "status": "Success",
                "message": "Bookings successfully reserved and approved!",
            },
            route="success",
        )
        return

    # Process input resume events
    if ctx.resume_inputs:
        # 1. Any other plans response
        if other_plans_id in ctx.resume_inputs:
            user_response = ctx.resume_inputs[other_plans_id]
            user_val = str(user_response.get("query", "") if isinstance(user_response, dict) else user_response)
            
            is_positive = any(w in user_val.lower() for w in ["yes", "y", "sure", "ok", "confirm", "another"])
            if is_positive:
                ctx.state["details"] = {}
                ctx.state["persisted_details"] = {}
                ctx.state["unsolvable"] = False
                ctx.state["attempts"] = 0
                ctx.state["booking_card"] = None
                ctx.state["recommendation_plan"] = None
                ctx.state["budget_breakdown"] = None
                ctx.state["approve_budget_overrun"] = False
                ctx.state["replan_count"] = replan_count + 1

                
                yield Event(
                    output={
                        "status": "Success",
                        "message": "Great! What is the category, budget, or guest count for your next event?",
                    },
                    route="success",
                )
                return

            else:
                card_text = ctx.state.get("booking_card", "")
                yield Event(
                    output={
                        "status": "Success",
                        "message": f"Event Booked Successfully!\n{card_text}\nThank you for using EventEase! Goodbye.",
                    },
                    route="success",
                )
                return

        """# 2. Replan response
        if replan_id in ctx.resume_inputs:
            user_response = ctx.resume_inputs[replan_id]
            user_query = str(user_response.get("query", "") if isinstance(user_response, dict) else user_response)
            
            if user_query.lower() in ["exit", "quit", "abort", "cancel", "no"]:
                yield Event(
                    output={"status": "Failed", "error": "Planning aborted by user."},
                    route="success"
                )
                return"""
                
        # 2. Replan response
        if replan_id in ctx.resume_inputs:
            user_response = ctx.resume_inputs[replan_id]
            user_query = str(user_response.get("query", "") if isinstance(user_response, dict) else user_response)
            
            if user_query.lower() in ["exit", "quit", "abort", "cancel"]:
                yield Event(
                    output={"status": "Failed", "error": "Planning aborted by user."},
                    route="success"
                )
                return 

            choice = user_query.strip().lower()
            choice_idx = -1
            if "1" in choice or "first" in choice or "increase" in choice:
                choice_idx = 0
            elif "2" in choice or "second" in choice or "reduce" in choice or "fewer" in choice:
                choice_idx = 1
            elif "3" in choice or "third" in choice or "proceed" in choice:
                choice_idx = 2

            if choice_idx != -1:
                details_dict = ctx.state.get("details", {})
                details = EventDetails(**details_dict)
                
                catalog = load_catalog()
                cheapest_pack = min(catalog["catering"], key=lambda x: x["cost_per_person"])
                cheapest_catering_cost = max(details.guests * cheapest_pack["cost_per_person"], cheapest_pack["min_total_cost"])
                catering_min = 0 if details.avoid_catering else cheapest_catering_cost
                total_minimum = 5000 + catering_min
                
                if choice_idx == 0:
                    ctx.state["details"]["budget"] = int(total_minimum)
                    ctx.state["persisted_details"]["budget"] = int(total_minimum)
                    updated_details = EventDetails(
                        category=details.category,
                        budget=int(total_minimum),
                        guests=details.guests,
                        date=details.date,
                        avoid_catering=details.avoid_catering,
                        avoid_decor=details.avoid_decor
                    )
                    yield Event(
                        output=updated_details,
                        route="replan_direct",
                        state={
                            "attempts": 0,
                            "reviewer_feedback": None,
                            "unsolvable": False,
                            "replan_count": replan_count + 1,
                        }
                    )
                    return
                elif choice_idx == 1:
                    # Find maximum feasible guests within current budget
                    reduced_guests = 1
                    for g in range(details.guests, 0, -1):
                        cost = 5000 + (0 if details.avoid_catering else max(g * cheapest_pack["cost_per_person"], cheapest_pack["min_total_cost"]))
                        if cost <= details.budget:
                            reduced_guests = g
                            break
                    ctx.state["details"]["guests"] = reduced_guests
                    ctx.state["persisted_details"]["guests"] = reduced_guests
                    updated_details = EventDetails(
                        category=details.category,
                        budget=details.budget,
                        guests=reduced_guests,
                        date=details.date,
                        avoid_catering=details.avoid_catering,
                        avoid_decor=details.avoid_decor
                    )
                    yield Event(
                        output=updated_details,
                        route="replan_direct",
                        state={
                            "attempts": 0,
                            "reviewer_feedback": None,
                            "unsolvable": False,
                            "replan_count": replan_count + 1,
                        }
                    )
                    return
                else:
                    card = (
                        f"\n====================================================\n"
                        f"🎉 GREETINGS FROM EVENTEASE! YOUR BOOKING CARD 🎉\n"
                        f"====================================================\n"
                        f"📅 Date: {details.date}\n"
                        f"👥 Guests: {details.guests}\n"
                        f"🏷️ Category: {details.category.capitalize()}\n"
                        f"----------------------------------------------------\n"
                        f"🏢 Venue: {node_input.venue.name if node_input.venue else 'None'}\n"
                        f"🍽️ Catering: {next((v.name for v in node_input.vendors if v.vendor_type == 'catering'), 'None')}\n"
                        f"🌸 Decor: {next((v.name for v in node_input.vendors if v.vendor_type == 'decor'), 'None')}\n"
                        f"====================================================\n"
                    )
                    ctx.state["booking_card"] = card
                    prompt = card + "\nYour event is successfully booked and approved! 🥂\nDo you have any other plans? (yes/no):"
                    yield RequestInput(interrupt_id=other_plans_id, message=prompt)
                    return


            yield Event(
                output=types.Content(parts=[types.Part.from_text(text=user_query)]),
                route="replan",
                state={
                    "attempts": 0,
                    "reviewer_feedback": None,
                    "unsolvable": False,
                    "replan_count": replan_count + 1,
                }
            )
            return


        if approve_id in ctx.resume_inputs:
            approved = ctx.resume_inputs[approve_id]


            if isinstance(approved, dict):
                if isinstance(approved.get("approved"), bool):
                    val = approved.get("approved")
                elif approved.get("query"):
                    val = approved.get("query")
                else:
                    val = approved.get("approved")
                    if val is None:
                        val = approved.get(approve_id)
            else:
                val = approved
            if not isinstance(val, bool):
                val_str = str(val).lower().strip()
                import string
                val_str = val_str.translate(str.maketrans("", "", string.punctuation))
                words = val_str.split()
                negatives = {"no", "not", "dont", "reject", "rejected", "cancel", "abort", "incorrect"}
                positives = {"yes", "true", "y", "approve", "approved", "confirm", "confirmed", "ok", "good", "fine", "proceed", "correct", "sure"}
                has_negative = any(w in negatives for w in words)
                has_positive = any(w in positives for w in words)
                approved_val = False if has_negative else has_positive
            else:
                approved_val = val




            if approved_val:
                details = EventDetails(**ctx.state["details"])
                
                # Show Booking Card
                card = (
                    f"\n====================================================\n"
                    f"🎉 GREETINGS FROM EVENTEASE! YOUR BOOKING CARD 🎉\n"
                    f"====================================================\n"
                    f"📅 Date: {details.date}\n"
                    f"👥 Guests: {details.guests}\n"
                    f"🏷️ Category: {details.category.capitalize()}\n"
                    f"----------------------------------------------------\n"
                    f"🏢 Venue: {node_input.venue.name if node_input.venue else 'None'}\n"
                    f"🍽️ Catering: {next((v.name for v in node_input.vendors if v.vendor_type == 'catering'), 'None')}\n"
                    f"🌸 Decor: {next((v.name for v in node_input.vendors if v.vendor_type == 'decor'), 'None')}\n"
                    f"====================================================\n"
                )
                ctx.state["booking_card"] = card
                prompt = card + "\nYour event is successfully booked and approved! 🥂\nDo you have any other plans? (yes/no):"
                yield RequestInput(interrupt_id=other_plans_id, message=prompt)
                return
            else:
                next_replan_id = f"replan_event_{replan_count + 1}"
                msg = (
                    "Booking plan was rejected by the user.\n"
                    "Suggestions: Please enter your updated request to replan (or type 'cancel' to exit):"
                )
                ctx.state["replan_count"] = replan_count + 1
                yield RequestInput(interrupt_id=next_replan_id, message=msg)
                return

    # Check for budget constraints / failures
    failed_services = []
    if "FAILURE" in node_input.venue.status:
        failed_services.append(node_input.venue.status)
    for v in node_input.vendors:
        if "FAILURE" in v.status:
            failed_services.append(v.status)

    if unsolvable or failed_services:
        details = EventDetails(**ctx.state["details"])
        
        # Calculate min budget requirements
        catalog = load_catalog()
        cheapest_pack = min(catalog["catering"], key=lambda x: x["cost_per_person"])
        cheapest_catering_cost = max(details.guests * cheapest_pack["cost_per_person"], cheapest_pack["min_total_cost"])
        
        catering_min = 0 if details.avoid_catering else cheapest_catering_cost
        total_minimum = 5000 + catering_min
        
        reasons = "; ".join(failed_services) if failed_services else f"Overall budget is insufficient (requires min Rs {total_minimum} for Venue and Catering)."
        
        options = [
            f"Increase budget to Rs {total_minimum} to cover cheapest venue & catering.",
            f"Reduce guest count to fit within current budget.",
            f"Proceed anyway (Warning: venue and vendor qualities will be severely restricted or incomplete)."
        ]
        
        msg = Explainer.explain_hitl_options(total_minimum, details.guests, options)
        yield RequestInput(interrupt_id=replan_id, message=msg)
        return

    # Standard path: Ask for approval
    msg = "Please approve the following booking plan:\n"
    msg += f"* Venue: {node_input.venue.status}\n"
    for v in node_input.vendors:
        msg += f"* {v.vendor_type.capitalize()}: {v.status}\n"
    msg += "\n(Type 'yes' to approve, or 'no' to reject):"
        
    yield RequestInput(interrupt_id=approve_id, message=msg)


# Node J: Finalize Node (Outputs messages for the UI)
@node
def finalize_node(ctx: Context, node_input: dict) -> Event:
    status = node_input.get("status", "Unknown")
    
    if status == "Success":
        msg = f"{node_input.get('message')}"
        if "Booking Card" in msg or "Goodbye" in msg:
            details = EventDetails(**ctx.state["details"])
            budget = BudgetBreakdown(**ctx.state["budget_breakdown"])
            plan = RecommendationPlan(**ctx.state["recommendation_plan"])
            
            explanation = Explainer.execute(details, budget, plan)
            evaluation = PlanEvaluator.execute(details, plan)
            
            eval_msg = (
                f"\n\nHere is your event plan explanation:\n{explanation}\n\n"
                f"--- Plan Evaluation Metrics ---\n"
                f"- Overall Feasibility & Quality Score: {evaluation.overall_score*100:.1f}%\n"
                f"- Budget Accuracy: {evaluation.budget_accuracy*100:.1f}%\n"
                f"- Constraint Satisfaction: {evaluation.constraint_satisfaction*100:.1f}%\n"
                f"- Preference Match: {evaluation.user_preference_match*100:.1f}%\n"
                f"- Completeness: {evaluation.completeness*100:.1f}%\n"
            )
            msg += eval_msg
    else:
        msg = f"❌ Event planning failed: {node_input.get('error')}"

    yield Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=msg)])
    )
    yield Event(output=node_input)

"""
# ==============================================================================
# Graph Definition & Orchestration
# ==============================================================================

root_agent = Workflow(
    name="EventPlannerWorkflow",
    edges=[
        Edge(from_node=START, to_node=extract_raw_input),
        Edge(from_node=extract_raw_input, to_node=analyst_agent),
        Edge(from_node=analyst_agent, to_node=prepare_input),
        Edge(from_node=prepare_input, to_node=check_what_if_node),
        
        # Standard planning route
        Edge(from_node=check_what_if_node, to_node=budget_optimization_node, route="standard"),
        Edge(from_node=budget_optimization_node, to_node=venue_node),
        Edge(from_node=budget_optimization_node, to_node=catering_node),
        Edge(from_node=budget_optimization_node, to_node=decor_node),
        
        Edge(from_node=venue_node, to_node=join_node),
        Edge(from_node=catering_node, to_node=join_node),
        Edge(from_node=decor_node, to_node=join_node),
        
        Edge(from_node=join_node, to_node=reviewer_node),
        Edge(from_node=reviewer_node, to_node=budget_optimization_node, route="retry"),
        Edge(from_node=reviewer_node, to_node=approval_node, route="approve"),
        
        # HITL replan routes
        Edge(from_node=approval_node, to_node=analyst_agent, route="replan"),
        Edge(from_node=approval_node, to_node=finalize_node, route="success"),
        
        # What-if planning route
        Edge(from_node=check_what_if_node, to_node=what_if_planning_node, route="what_if"),
        Edge(from_node=what_if_planning_node, to_node=finalize_node),
    ],
)
"""
# ==============================================================================
# Graph Definition & Orchestration
# ==============================================================================

root_agent = Workflow(
    name="EventPlannerWorkflow",
    edges=[
        Edge(from_node=START, to_node=extract_raw_input),
        Edge(from_node=extract_raw_input, to_node=analyst_agent),
        Edge(from_node=analyst_agent, to_node=prepare_input),
        Edge(from_node=prepare_input, to_node=check_what_if_node),

        
        # Standard planning route
        Edge(from_node=check_what_if_node, to_node=budget_optimization_node, route="standard"),
        Edge(from_node=budget_optimization_node, to_node=venue_node),
        Edge(from_node=budget_optimization_node, to_node=catering_node),
        Edge(from_node=budget_optimization_node, to_node=decor_node),
        
        Edge(from_node=venue_node, to_node=join_node),
        Edge(from_node=catering_node, to_node=join_node),
        Edge(from_node=decor_node, to_node=join_node),
        
        Edge(from_node=join_node, to_node=reviewer_node),
        Edge(from_node=reviewer_node, to_node=budget_optimization_node, route="retry"),
        Edge(from_node=reviewer_node, to_node=approval_node, route="approve"),
        
        # HITL replan routes — FIXED: Route to extract_raw_input to capture new context
        Edge(from_node=approval_node, to_node=extract_raw_input, route="replan"),
        Edge(from_node=approval_node, to_node=prepare_input, route="replan_direct"),
        Edge(from_node=approval_node, to_node=finalize_node, route="success"),

        
        # What-if planning route
        Edge(from_node=check_what_if_node, to_node=what_if_planning_node, route="what_if"),
        Edge(from_node=what_if_planning_node, to_node=finalize_node),
    ],
)
app = App(
    root_agent=root_agent,
    name="app",
)
