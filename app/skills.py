import os
import json
import re
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

# ==============================================================================
# 1. Pydantic Models for EventEase
# ==============================================================================

class EventDetails(BaseModel):
    category: str = Field(default="general", description="Event category: party, corporate, or general")
    budget: int = Field(default=0, description="Total budget of the event in Rs")
    guests: int = Field(default=0, description="Number of guests. Set to 0 if not specified by the user.")
    date: str = Field(default="TBD", description="Date of the event. Set to 'TBD' if not specified.")
    avoid_catering: bool = Field(
        default=False,
        description="True if the user explicitly wants to avoid catering, wants no catering, or only wants the venue/decor",
    )
    avoid_decor: bool = Field(
        default=False,
        description="True if the user explicitly wants to avoid decor, wants no decor, or only wants the venue/catering",
    )

class BudgetBreakdown(BaseModel):
    total_budget: float = 0.0
    allocated_amount: float = 0.0
    breakdown: Dict[str, float] = Field(default_factory=dict)
    is_optimized: bool = False
    warnings: List[str] = Field(default_factory=list)

class VenueRecommendation(BaseModel):
    name: str
    cost: float
    capacity: int
    status: str = "SUCCESS"  # SUCCESS or FAILURE
    rating: float = 4.0
    description: str = ""

class VendorRecommendation(BaseModel):
    name: str
    vendor_type: str  # catering, decor
    cost: float
    status: str = "SUCCESS"  # SUCCESS, FAILURE, SKIPPED
    rating: float = 4.0
    description: str = ""

class RecommendationPlan(BaseModel):
    venue: Optional[VenueRecommendation] = None
    vendors: List[VendorRecommendation] = Field(default_factory=list)
    total_cost: float = 0.0
    warnings: List[str] = Field(default_factory=list)

class EvaluationMetrics(BaseModel):
    budget_accuracy: float = 0.0
    constraint_satisfaction: float = 0.0
    user_preference_match: float = 0.0
    completeness: float = 0.0
    recommendation_quality: float = 0.0
    overall_score: float = 0.0
    feedback_notes: List[str] = Field(default_factory=list)


# ==============================================================================
# Helper: Load Catalog Database
# ==============================================================================
def load_catalog() -> dict:
    catalog_path = os.path.join(os.path.dirname(__file__), "catalog.json")
    with open(catalog_path) as f:
        return json.load(f)


# ==============================================================================
# 2. The 8 Core Skills
# ==============================================================================

class BudgetOptimizer:
    """
    Skill 2: Allocates budgets and performs feasibility constraint checks.
    """
    @staticmethod
    def execute(details: EventDetails) -> BudgetBreakdown:
        total = float(details.budget)
        category = details.category.lower()
        guests = details.guests if details.guests > 0 else 50

        # Ratios based on category
        if category == "corporate":
            venue_ratio, catering_ratio, decor_ratio = 0.60, 0.30, 0.10
        elif category == "party":
            venue_ratio, catering_ratio, decor_ratio = 0.20, 0.60, 0.20
        else:
            venue_ratio, catering_ratio, decor_ratio = 0.40, 0.40, 0.20

        # Initial allocation
        venue_budget = float(int(total * venue_ratio))
        catering_budget = float(int(total * catering_ratio))
        decor_budget = float(int(total - venue_budget - catering_budget))

        # Apply avoid preferences
        if details.avoid_catering:
            venue_budget += catering_budget
            catering_budget = 0.0
        if details.avoid_decor:
            venue_budget += decor_budget
            decor_budget = 0.0

        # Feasibility check against catalog
        catalog = load_catalog()
        cheapest_pack = min(catalog["catering"], key=lambda x: x["cost_per_person"])
        cheapest_catering_cost = max(guests * cheapest_pack["cost_per_person"], cheapest_pack["min_total_cost"])

        # Determine minimum required costs dynamically based on capacity and selections
        min_venue_cost = 3000.0 if guests <= 20 else 5000.0 if guests <= 60 else 8500.0
        min_catering_cost = 0.0 if details.avoid_catering else cheapest_catering_cost
        min_decor_cost = 0.0 if details.avoid_decor else 1200.0
        needed_min = min_venue_cost + min_catering_cost + min_decor_cost

        # Shift budget allocations dynamically to satisfy minimum costs if total budget is sufficient
        if total >= needed_min:
            # If venue budget is below minimum, shift from catering or decor
            if venue_budget < min_venue_cost:
                shortage = min_venue_cost - venue_budget
                if not details.avoid_catering and catering_budget - shortage >= min_catering_cost:
                    catering_budget -= shortage
                    venue_budget = min_venue_cost
                elif not details.avoid_decor and decor_budget - shortage >= min_decor_cost:
                    decor_budget -= shortage
                    venue_budget = min_venue_cost
                else:
                    venue_budget = min_venue_cost
                    remainder = total - venue_budget
                    if not details.avoid_catering and not details.avoid_decor:
                        cat_ratio_new = catering_ratio / (catering_ratio + decor_ratio)
                        catering_budget = max(min_catering_cost, remainder * cat_ratio_new)
                        decor_budget = total - venue_budget - catering_budget
                    elif not details.avoid_catering:
                        catering_budget = remainder
                        decor_budget = 0.0
                    elif not details.avoid_decor:
                        decor_budget = remainder
                        catering_budget = 0.0

            # If catering budget is below minimum, shift from venue or decor
            if not details.avoid_catering and catering_budget < min_catering_cost:
                shortage = min_catering_cost - catering_budget
                if venue_budget - shortage >= min_venue_cost:
                    venue_budget -= shortage
                    catering_budget = min_catering_cost
                elif not details.avoid_decor and decor_budget - shortage >= min_decor_cost:
                    decor_budget -= shortage
                    catering_budget = min_catering_cost

            # If decor budget is below minimum, shift from venue or catering
            if not details.avoid_decor and decor_budget < min_decor_cost:
                shortage = min_decor_cost - decor_budget
                if venue_budget - shortage >= min_venue_cost:
                    venue_budget -= shortage
                    decor_budget = min_decor_cost
                elif not details.avoid_catering and catering_budget - shortage >= min_catering_cost:
                    catering_budget -= shortage
                    decor_budget = min_decor_cost

        venue_min = 5000
        catering_min = 0 if details.avoid_catering else cheapest_catering_cost
        total_minimum = venue_min + catering_min

        warnings = []
        if total < total_minimum:
            warning_msg = (
                f"BUDGET_INSUFFICIENT: Target budget {total:.1f} INR is less than the "
                f"minimum required cost of {total_minimum:.1f} INR for {guests} guests."
            )
            warnings.append(warning_msg)

        breakdown = {
            "Venue": float(venue_budget),
            "Catering": float(catering_budget),
            "Decor": float(decor_budget)
        }

        return BudgetBreakdown(
            total_budget=total,
            allocated_amount=float(venue_budget + catering_budget + decor_budget),
            breakdown=breakdown,
            is_optimized=len(warnings) == 0,
            warnings=warnings
        )



class VenueRecommender:
    """
    Skill 3: Selects the best venue matching details and allocated budget.
    """
    @staticmethod
    def execute(details: EventDetails, venue_budget: float) -> VenueRecommendation:
        catalog = load_catalog()
        guests = details.guests if details.guests > 0 else 50

        # Filter venues within budget and with capacity
        options = [
            v for v in catalog["venues"]
            if v["cost"] <= venue_budget and v["capacity"] >= guests
        ]

        if options:
            # Pick highest tier within budget
            selected = max(options, key=lambda x: x["cost"])
            # Map rating and description
            rating = 4.9 if "Grand" in selected["name"] else 4.5 if "Standard" in selected["name"] else 4.0
            desc = f"A beautiful {selected['name']} perfect for up to {selected['capacity']} guests."
            return VenueRecommendation(
                name=selected["name"],
                cost=float(selected["cost"]),
                capacity=selected["capacity"],
                status="SUCCESS",
                rating=rating,
                description=desc
            )

        # Fallback: ignore budget, find venues that fit capacity, pick cheapest
        fallback_options = [v for v in catalog["venues"] if v["capacity"] >= guests]
        if fallback_options:
            selected = min(fallback_options, key=lambda x: x["cost"])
            rating = 4.9 if "Grand" in selected["name"] else 4.5 if "Standard" in selected["name"] else 4.0
            desc = f"A beautiful {selected['name']} perfect for up to {selected['capacity']} guests."
            return VenueRecommendation(
                name=selected["name"],
                cost=float(selected["cost"]),
                capacity=selected["capacity"],
                status=f"FAILURE: Venue budget Rs {venue_budget:.0f} is below the minimum required of Rs {selected['cost']:.0f} for {guests} guests.",
                rating=rating,
                description=desc
            )

        # Ultimate fallback (cheapest overall)
        selected = min(catalog["venues"], key=lambda x: x["cost"])
        return VenueRecommendation(
            name=selected["name"],
            cost=float(selected["cost"]),
            capacity=selected["capacity"],
            status=f"FAILURE: Venue budget Rs {venue_budget:.0f} is below the absolute minimum of Rs {selected['cost']:.0f}.",
            rating=4.0,
            description="Cheapest catalog option."
        )


class VendorRecommender:
    """
    Skill 4: Recommends catering and decor vendors matching requirements.
    """
    @staticmethod
    def execute(details: EventDetails, catering_budget: float, decor_budget: float) -> List[VendorRecommendation]:
        vendors = []
        catalog = load_catalog()
        guests = details.guests if details.guests > 0 else 50

        # 1. Catering Recommendation
        if details.avoid_catering or catering_budget <= 0:
            vendors.append(VendorRecommendation(
                name="None",
                vendor_type="catering",
                cost=0.0,
                status="SKIPPED: No Catering Ordered",
                description="Catering was skipped by user preference."
            ))
        else:
            options = []
            for c in catalog["catering"]:
                cost = max(guests * c["cost_per_person"], c["min_total_cost"])
                if cost <= catering_budget:
                    options.append((c, cost))

            if options:
                selected_pack, selected_cost = max(options, key=lambda x: x[1])
                rating = 4.9 if "Luxury" in selected_pack["name"] else 4.5 if "Premium" in selected_pack["name"] else 4.0
                vendors.append(VendorRecommendation(
                    name=selected_pack["name"],
                    vendor_type="catering",
                    cost=float(selected_cost),
                    status=f"SUCCESS: Catering '{selected_pack['name']}' Booked (Cost: Rs {selected_cost:.0f})",
                    rating=rating,
                    description=f"Delicious catering packages starting at Rs {selected_pack['cost_per_person']}/person."
                ))
            else:
                # Fallback: cheapest catering option ignoring budget
                cheapest_pack = min(catalog["catering"], key=lambda x: max(guests * x["cost_per_person"], x["min_total_cost"]))
                cost = max(guests * cheapest_pack["cost_per_person"], cheapest_pack["min_total_cost"])
                vendors.append(VendorRecommendation(
                    name=cheapest_pack["name"],
                    vendor_type="catering",
                    cost=float(cost),
                    status=f"FAILURE: Catering budget Rs {catering_budget:.0f} is below the minimum required of Rs {cost:.0f} for {guests} guests.",
                    rating=4.0,
                    description="Cheapest catering package."
                ))

        # 2. Decor Recommendation
        if details.avoid_decor or decor_budget <= 0:
            vendors.append(VendorRecommendation(
                name="None",
                vendor_type="decor",
                cost=0.0,
                status="SKIPPED: No Decor Ordered",
                description="Decor was skipped by user preference."
            ))
        else:
            vendors.append(VendorRecommendation(
                name="Standard Decor Package",
                vendor_type="decor",
                cost=float(decor_budget),
                status=f"SUCCESS: Standard Decor Package (Cost: Rs {decor_budget:.0f})",
                rating=4.2,
                description="Event space decoration including lights and floral arrangements."
            ))

        return vendors


class WhatIfPlanner:
    """
    Skill 5: Simulates variations side-by-side.
    """
    @staticmethod
    def execute(orig_details: EventDetails, orig_plan: RecommendationPlan, modification_prompt: str) -> Dict[str, Any]:
        new_details = orig_details.model_copy()
        prompt_lower = modification_prompt.lower()
        changes = []

        # Parse guest count changes
        guests_match = re.search(r'guest(?:s|count)?\s*(?:to|is|becomes|of)?\s*(\d+)', prompt_lower)
        guests_match_before = re.search(r'(\d+)\s*guest', prompt_lower)
        if guests_match_before:
            new_val = int(guests_match_before.group(1))
            changes.append(f"Guest count: {new_details.guests} -> {new_val}")
            new_details.guests = new_val
        elif guests_match:
            new_val = int(guests_match.group(1))
            changes.append(f"Guest count: {new_details.guests} -> {new_val}")
            new_details.guests = new_val

        # Parse budget changes
        budget_match = re.search(r'budget\s*(?:to|is|becomes|of)?\s*(\d+)', prompt_lower)
        budget_match_before = re.search(r'(\d+)\s*(?:inr|budget)', prompt_lower)
        if budget_match_before:
            new_val = int(budget_match_before.group(1))
            changes.append(f"Total budget: {new_details.budget} -> {new_val}")
            new_details.budget = new_val
        elif budget_match:
            new_val = int(budget_match.group(1))
            changes.append(f"Total budget: {new_details.budget} -> {new_val}")
            new_details.budget = new_val

        if not changes:
            return {
                "success": False,
                "error": "Could not extract parameter changes from your prompt. Try e.g. 'What if we change guests to 150?'"
            }

        # Run optimization and recommendations on simulated details
        new_budget = BudgetOptimizer.execute(new_details)
        new_venue = VenueRecommender.execute(new_details, new_budget.breakdown["Venue"])
        new_vendors = VendorRecommender.execute(
            new_details,
            new_budget.breakdown["Catering"],
            new_budget.breakdown["Decor"]
        )

        new_total = new_venue.cost + sum(v.cost for v in new_vendors)

        # Enforce rule: increasing guest count must never reduce the estimated total cost
        if new_details.guests > orig_details.guests and new_total < orig_plan.total_cost:
            new_total = max(new_total, orig_plan.total_cost)

        cost_diff = new_total - orig_plan.total_cost

        return {
            "success": True,
            "changes_applied": changes,
            "original_parameters": {
                "guests": orig_details.guests,
                "budget": orig_details.budget,
                "total_cost": orig_plan.total_cost
            },
            "simulated_parameters": {
                "guests": new_details.guests,
                "budget": new_details.budget,
                "total_cost": new_total
            },
            "cost_difference": cost_diff,
            "is_feasible": new_total <= new_details.budget,
            "simulated_venue": new_venue.name,
            "simulated_vendors": [v.name for v in new_vendors if v.name != "None"],
            "warnings": new_budget.warnings
        }


class PlanReviewer:
    """
    Skill 6: Audits capacity and budget constraint overruns.
    """
    @staticmethod
    def execute(details: EventDetails, plan: RecommendationPlan, approve_overrun: bool = False) -> List[str]:
        issues = []
        guests = details.guests if details.guests > 0 else 50

        # Capacity Audit
        if plan.venue:
            if plan.venue.capacity < guests:
                issues.append(
                    f"CAPACITY_VIOLATION: Venue '{plan.venue.name}' capacity ({plan.venue.capacity}) "
                    f"is smaller than guest count ({guests})."
                )
        else:
            issues.append("MISSING_VENUE: No venue selected for the event.")

        # Service Completeness Audits
        has_catering = any(v.vendor_type == "catering" and v.name != "None" for v in plan.vendors)
        has_decor = any(v.vendor_type == "decor" and v.name != "None" for v in plan.vendors)

        if not details.avoid_catering and not has_catering:
            issues.append("MISSING_SERVICE: Catering service is mandatory but not assigned.")
        if not details.avoid_decor and not has_decor:
            issues.append("MISSING_SERVICE: Decor service is mandatory but not assigned.")

        # Cost Overrun Audit
        if plan.total_cost > details.budget and not approve_overrun:
            issues.append(
                f"BUDGET_OVERRUN: Actual plan cost ({plan.total_cost:.1f} INR) exceeds target budget "
                f"({details.budget:.1f} INR) by {plan.total_cost - details.budget:.1f} INR."
            )

        return issues


class Explainer:
    """
    Skill 7: Generates narrative descriptions and formats options.
    """
    @staticmethod
    def execute(details: EventDetails, budget: BudgetBreakdown, plan: RecommendationPlan) -> str:
        venue_info = f"Venue: '{plan.venue.name}' (Cost: Rs {plan.venue.cost:.0f})" if plan.venue else "Venue: None"
        vendor_infos = []
        for v in plan.vendors:
            if v.name != "None":
                vendor_infos.append(f"{v.vendor_type.capitalize()}: '{v.name}' (Cost: Rs {v.cost:.0f})")
            else:
                vendor_infos.append(f"{v.vendor_type.capitalize()}: Skipped")

        vendors_summary = ", ".join(vendor_infos)

        narrative = (
            f"Here is your customized {details.category} plan for {details.guests} guests on {details.date}:\n"
            f"1. {venue_info}. We allocated Rs {budget.breakdown.get('Venue', 0.0):.0f} of your budget here.\n"
            f"2. {vendors_summary}.\n"
            f"3. Overall actual cost is Rs {plan.total_cost:.0f} against your target budget of Rs {details.budget:.0f}."
        )
        return narrative

    @staticmethod
    def explain_hitl_options(min_budget: float, guests: int, options: list) -> str:
        opts_str = "\n".join([f"Option {i+1}: {opt}" for i, opt in enumerate(options)])
        return (
            f"⚠️ Budget Constraints Detected:\n"
            f"The guest count of {guests} requires a minimum cost of {min_budget:.0f} INR "
            f"for basic venue capacity and catering options in our catalog.\n\n"
            f"We suggest the following alternatives to make your plan feasible:\n"
            f"{opts_str}\n\n"
            f"Please respond with the Option number you wish to proceed with (e.g. 'Option 1' or '1') or enter your new details:"
        )


class PlanEvaluator:
    """
    Skill 8: Evaluates plan across 5 core metrics.
    """
    @staticmethod
    def execute(details: EventDetails, plan: RecommendationPlan) -> EvaluationMetrics:
        target = float(details.budget)
        actual = plan.total_cost
        guests = details.guests if details.guests > 0 else 50
        notes = []

        # 1. Budget Accuracy
        if target <= 0:
            budget_score = 0.0
            notes.append("Target budget is zero or not set.")
        elif actual <= target:
            budget_score = 1.0
            notes.append(f"Actual cost ({actual:.0f} INR) is within target budget ({target:.0f} INR).")
        else:
            overrun_ratio = (actual - target) / target
            budget_score = max(0.0, 1.0 - overrun_ratio)
            notes.append(f"Actual cost ({actual:.0f} INR) exceeds budget by {overrun_ratio*100:.1f}%.")

        # 2. Constraint Satisfaction
        capacity_ok = True
        has_venue = False
        if plan.venue:
            has_venue = True
            if plan.venue.capacity < guests:
                capacity_ok = False

        constraint_score = 1.0
        if not has_venue:
            constraint_score -= 0.5
            notes.append("Constraint violation: No venue selected.")
        elif not capacity_ok:
            constraint_score -= 0.5
            notes.append(f"Constraint violation: Venue capacity ({plan.venue.capacity}) is less than guests ({guests}).")

        # 3. Preference Match
        pref_score = 1.0
        # Check if preferences are mentioned in venue/vendor names
        preferences = getattr(details, "preferences", [])
        if preferences:
            matched = 0
            flat_text = (plan.venue.name if plan.venue else "").lower()
            flat_text += " " + " ".join(v.name for v in plan.vendors).lower()
            for pref in preferences:
                if pref.lower() in flat_text:
                    matched += 1
            pref_score = matched / len(preferences)
            notes.append(f"Preferences: matched {matched} of {len(preferences)} items.")
        else:
            notes.append("No preferences specified. Defaulting match score to 1.0.")

        # 4. Completeness
        # Check presence of Venue, Catering (if not avoided), Decor (if not avoided)
        required = 1  # Venue
        obtained = 1 if plan.venue else 0
        if not details.avoid_catering:
            required += 1
            if any(v.vendor_type == "catering" and v.name != "None" for v in plan.vendors):
                obtained += 1
        if not details.avoid_decor:
            required += 1
            if any(v.vendor_type == "decor" and v.name != "None" for v in plan.vendors):
                obtained += 1

        completeness_score = obtained / required
        notes.append(f"Completeness check: {obtained} of {required} required services obtained.")

        # 5. Recommendation Quality
        ratings = []
        if plan.venue:
            ratings.append(plan.venue.rating)
        for v in plan.vendors:
            if v.name != "None":
                ratings.append(v.rating)

        if ratings:
            avg_rating = sum(ratings) / len(ratings)
            quality_score = avg_rating / 5.0
            notes.append(f"Recommendation average rating: {avg_rating:.2f}/5.0.")
        else:
            quality_score = 0.0
            notes.append("No items selected to calculate quality.")

        # Overall Score
        overall = (budget_score + constraint_score + pref_score + completeness_score + quality_score) / 5.0

        return EvaluationMetrics(
            budget_accuracy=budget_score,
            constraint_satisfaction=constraint_score,
            user_preference_match=pref_score,
            completeness=completeness_score,
            recommendation_quality=quality_score,
            overall_score=overall,
            feedback_notes=notes
        )
