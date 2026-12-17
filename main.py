
import os
from pathlib import Path
from typing import Dict, Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph


# --------------------------------------------------
# 1. ENVIRONMENT CONFIGURATION
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError(
        "GROQ_API_KEY is not set in your environment or .env file."
    )


# --------------------------------------------------
# 2. GROQ MODEL CONFIGURATION
# --------------------------------------------------

# Smaller output limit for individual agents
agent_llm = ChatGroq(
    groq_api_key=api_key,
    model_name="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=350,
)

# Slightly larger output limit for final itinerary
final_llm = ChatGroq(
    groq_api_key=api_key,
    model_name="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=700,
)


# --------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------

def get_profile(state: Dict[str, Any]) -> Dict[str, Any]:
    return state.get("profile", {})


def shorten_text(value: Any, limit: int = 650) -> str:
    """
    Restrict the amount of previous agent output
    passed into the next agent.
    """
    if value is None:
        return "Not available."

    if not isinstance(value, str):
        value = str(value)

    value = value.strip()

    if len(value) > limit:
        value = value[:limit] + "..."

    return value or "Not available."


# --------------------------------------------------
# 4. TRAVEL PLANNER AGENT
# --------------------------------------------------

def travel_planner_agent(state: Dict[str, Any]):

    profile = get_profile(state)

    prompt = f"""
You are an expert travel planning assistant.

Traveler: {profile.get('name', 'Traveler')}
Destination: {profile.get('destination')}
Duration: {profile.get('days')} days
Budget: INR {profile.get('budget')}
Travel type: {profile.get('travel_type')}
Preferences: {profile.get('preference')}

Create a practical travel plan.

Include:
1. Destination overview.
2. Suggested daily schedule.
3. Important travel considerations.

Use concise bullet points.
Keep your response under 120 words.
Do not claim live information is verified.
"""

    response = agent_llm.invoke(prompt)

    return {
        **state,
        "travel_plan": response.content
    }


# --------------------------------------------------
# 5. HOTEL RECOMMENDATION AGENT
# --------------------------------------------------

def hotel_agent(state: Dict[str, Any]):

    profile = get_profile(state)

    prompt = f"""
You are a hotel recommendation assistant.

Destination: {profile.get('destination')}
Budget: INR {profile.get('budget')}
Duration: {profile.get('days')} days
Travel type: {profile.get('travel_type')}

Suggest suitable hotel categories or example stays.

Include:
1. Budget hotel options.
2. Mid-range hotel options.
3. Approximate nightly costs.
4. Important facilities.

Keep your response under 120 words.

Prices and availability are estimates, not verified.
Do not claim bookings are confirmed.
"""

    response = agent_llm.invoke(prompt)

    return {
        **state,
        "hotel_details": response.content
    }


# --------------------------------------------------
# 6. TRANSPORT AGENT
# --------------------------------------------------

def transport_agent(state: Dict[str, Any]):

    profile = get_profile(state)

    prompt = f"""
You are a transport planning assistant.

Destination: {profile.get('destination')}
Budget: INR {profile.get('budget')}
Duration: {profile.get('days')} days
Travel type: {profile.get('travel_type')}

Suggest:
1. Flights, trains and buses where relevant.
2. Local transport options.
3. Approximate travel costs.
4. A cost-effective recommendation.

Keep your response under 120 words.

Do not invent live schedules, fares or ticket availability.
"""

    response = agent_llm.invoke(prompt)

    return {
        **state,
        "transport_details": response.content
    }


# --------------------------------------------------
# 7. TOURIST PLACES AGENT
# --------------------------------------------------

def tourist_place_agent(state: Dict[str, Any]):

    profile = get_profile(state)

    prompt = f"""
You are a tourist attraction recommendation assistant.

Destination: {profile.get('destination')}
Duration: {profile.get('days')} days
Preferences: {profile.get('preference')}

Suggest a day-wise sightseeing plan.

Include:
1. Popular tourist attractions.
2. Nature, beaches or historical places as relevant.
3. Local food suggestions.
4. A practical daily schedule.

Keep your response under 140 words.
"""

    response = agent_llm.invoke(prompt)

    return {
        **state,
        "place_details": response.content
    }


# --------------------------------------------------
# 8. BUDGET PLANNING AGENT
# --------------------------------------------------

def budget_agent(state: Dict[str, Any]):

    profile = get_profile(state)

    hotel = shorten_text(state.get("hotel_details"), 650)
    transport = shorten_text(state.get("transport_details"), 650)
    places = shorten_text(state.get("place_details"), 650)

    prompt = f"""
You are a travel budget planning assistant.

Destination: {profile.get('destination')}
Duration: {profile.get('days')} days
Total budget: INR {profile.get('budget')}

Hotel information:
{hotel}

Transport information:
{transport}

Tourist places:
{places}

Prepare an estimated budget breakdown for:
1. Hotels.
2. Transport.
3. Food.
4. Sightseeing.
5. Total expenses.

Compare the estimated total with the user's budget.
Give two cost-saving suggestions.

Use INR and clearly state assumptions.
Keep your response under 150 words.
Do not present estimates as verified prices.
"""

    response = agent_llm.invoke(prompt)

    return {
        **state,
        "budget_details": response.content
    }


# --------------------------------------------------
# 9. FINAL TRAVEL ITINERARY AGENT
# --------------------------------------------------

def final_travel_agent(state: Dict[str, Any]):

    profile = get_profile(state)

    # Only pass a limited amount of previous agent output
    travel_plan = shorten_text(state.get("travel_plan"), 650)
    hotel = shorten_text(state.get("hotel_details"), 650)
    transport = shorten_text(state.get("transport_details"), 650)
    places = shorten_text(state.get("place_details"), 650)
    budget = shorten_text(state.get("budget_details"), 650)

    prompt = f"""
You are a professional travel itinerary assistant.

Create a complete but concise travel itinerary using
the information provided by the previous agents.

TRAVELER DETAILS:
Name: {profile.get('name', 'Traveler')}
Destination: {profile.get('destination')}
Duration: {profile.get('days')} days
Budget: INR {profile.get('budget')}
Travel type: {profile.get('travel_type')}
Preferences: {profile.get('preference')}

TRAVEL PLAN:
{travel_plan}

HOTEL RECOMMENDATIONS:
{hotel}

TRANSPORT RECOMMENDATIONS:
{transport}

TOURIST PLACES:
{places}

BUDGET ANALYSIS:
{budget}

Prepare the final itinerary with these sections:

1. Destination Overview
2. Day-wise Travel Schedule
3. Hotel Recommendations
4. Transport Recommendations
5. Tourist Attractions
6. Budget Breakdown
7. Final Travel Tips

Use clear Markdown headings and bullet points.
Avoid repeating information.
Keep the final itinerary concise and useful.

Do not claim that prices, availability or bookings are verified.
"""

    response = final_llm.invoke(prompt)

    return {
        **state,
        "final_details": response.content
    }


# --------------------------------------------------
# 10. BUILD LANGGRAPH WORKFLOW
# --------------------------------------------------

graph = StateGraph(dict)

graph.add_node("planner", travel_planner_agent)
graph.add_node("hotel", hotel_agent)
graph.add_node("transport", transport_agent)
graph.add_node("places", tourist_place_agent)
graph.add_node("budget", budget_agent)
graph.add_node("final", final_travel_agent)

# Define execution sequence
graph.set_entry_point("planner")

graph.add_edge("planner", "hotel")
graph.add_edge("hotel", "transport")
graph.add_edge("transport", "places")
graph.add_edge("places", "budget")
graph.add_edge("budget", "final")

graph.set_finish_point("final")

# Compile graph
travel_graph = graph.compile()


# --------------------------------------------------
# 11. FASTAPI APPLICATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="AI Travel Planner",
    description="Multi-agent travel planner using LangGraph and Groq",
    version="1.0.0"
)

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

templates = Jinja2Templates(
    directory=BASE_DIR / "templates"
)


# --------------------------------------------------
# 12. REQUEST MODEL
# --------------------------------------------------

class TravelRequest(BaseModel):

    name: str = Field(
        default="Sushree"
    )

    destination: str = Field(
        ...,
        min_length=1
    )

    days: int = Field(
        ...,
        ge=1,
        le=30
    )

    budget: int = Field(
        ...,
        ge=1000
    )

    travel_type: str = Field(
        default="Family"
    )

    preference: str = Field(
        default="Beaches and sightseeing"
    )


# --------------------------------------------------
# 13. HOME PAGE ROUTE
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def serve_ui(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )


# --------------------------------------------------
# 14. TRAVEL PLAN API
# --------------------------------------------------

@app.post("/api/plan")
def generate_plan(req: TravelRequest):

    try:

        # Convert request into LangGraph input
        initial_state = {
            "profile": req.model_dump()
        }

        # Execute all six agents
        result = travel_graph.invoke(initial_state)

        return result

    except Exception as e:

        print("Travel Planner Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# 15. HEALTH CHECK API
# --------------------------------------------------

@app.get("/api/health")
def health_check():

    return {
        "status": "healthy",
        "application": "AI Travel Planner",
        "model": "openai/gpt-oss-120b"
    }
