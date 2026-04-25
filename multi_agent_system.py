"""
Multi-Agent Travel Planner using LangChain + LangGraph

Assignment focus:
- Clear role separation using 4 agents
- Shared state with TypedDict
- Workflow orchestration using LangGraph StateGraph
"""

import os
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph


class TravelPlannerState(TypedDict, total=False):
    """Shared state passed between all graph nodes."""

    destination: str
    days: int
    budget: float
    travel_style: str
    research_summary: str
    budget_breakdown: str
    itinerary: str
    final_plan: str
    error: str


def build_llm() -> ChatOpenAI:
    """
    Build OpenAI-compatible LLM client (works with local Ollama).
    Uses environment variables:
    - OPENAI_BASE_URL (optional, defaults to Ollama local endpoint)
    - OPENAI_API_KEY (optional for Ollama, default is "ollama")
    - OPENAI_MODEL (optional, defaults to llama3.2)
    - OPENAI_TIMEOUT (optional, defaults to 120 seconds)
    """
    base_url = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    api_key = os.getenv("OPENAI_API_KEY", "ollama")
    model_name = os.getenv("OPENAI_MODEL", "llama3.2")
    timeout_seconds = float(os.getenv("OPENAI_TIMEOUT", "120"))

    return ChatOpenAI(
        model=model_name,
        temperature=0.3,
        base_url=base_url,
        api_key=api_key,
        timeout=timeout_seconds,
        max_retries=1,
    )


def research_agent(state: TravelPlannerState) -> TravelPlannerState:
    """Research Agent: destination highlights and major attractions."""
    try:
        print("\n[Research Agent] Gathering destination highlights...", flush=True)
        llm = build_llm()
        prompt = ChatPromptTemplate.from_template(
            """
You are a Travel Research Agent.
Destination: {destination}
Days: {days}
Travel style: {travel_style}

Give a concise destination summary with:
1) 6-10 major attractions
2) Top local experiences/activities
3) Best area(s) to stay
4) Practical travel notes (weather, local transport, etiquette)

Keep response clean and demo-friendly.
"""
        )
        chain = prompt | llm
        response = chain.invoke(
            {
                "destination": state["destination"],
                "days": state["days"],
                "travel_style": state["travel_style"],
            }
        )
        state["research_summary"] = response.content.strip()
        print("[Research Agent] Done.", flush=True)
    except Exception as exc:
        state["error"] = f"Research Agent failed: {exc}"
    return state


def budget_agent(state: TravelPlannerState) -> TravelPlannerState:
    """Budget Agent: estimate category-wise spending under budget."""
    if state.get("error"):
        return state

    try:
        print("\n[Budget Agent] Calculating budget breakdown...", flush=True)
        llm = build_llm()
        prompt = ChatPromptTemplate.from_template(
            """
You are a Budget Planning Agent.
Destination: {destination}
Days: {days}
Total budget: {budget}
Travel style: {travel_style}
Research insights:
{research_summary}

Create an estimated budget breakdown in this format:
- Stay: ...
- Food: ...
- Local transport: ...
- Activities: ...
- Misc/Emergency: ...
- Estimated total: ...
- Within budget? Yes/No and short reasoning

Keep it realistic and easy to understand for students.
"""
        )
        chain = prompt | llm
        response = chain.invoke(
            {
                "destination": state["destination"],
                "days": state["days"],
                "budget": state["budget"],
                "travel_style": state["travel_style"],
                "research_summary": state.get("research_summary", ""),
            }
        )
        state["budget_breakdown"] = response.content.strip()
        print("[Budget Agent] Done.", flush=True)
    except Exception as exc:
        state["error"] = f"Budget Agent failed: {exc}"
    return state


def itinerary_agent(state: TravelPlannerState) -> TravelPlannerState:
    """Itinerary Agent: generate day-by-day travel plan."""
    if state.get("error"):
        return state

    try:
        print("\n[Itinerary Agent] Building day-wise plan...", flush=True)
        llm = build_llm()
        prompt = ChatPromptTemplate.from_template(
            """
You are an Itinerary Agent.
Destination: {destination}
Days: {days}
Travel style: {travel_style}
Research summary:
{research_summary}
Budget details:
{budget_breakdown}

Create a day-wise itinerary for exactly {days} days.
For each day include:
- Morning
- Afternoon
- Evening
- Approximate daily spend

Ensure activities align with travel style and budget.
"""
        )
        chain = prompt | llm
        response = chain.invoke(
            {
                "destination": state["destination"],
                "days": state["days"],
                "travel_style": state["travel_style"],
                "research_summary": state.get("research_summary", ""),
                "budget_breakdown": state.get("budget_breakdown", ""),
            }
        )
        state["itinerary"] = response.content.strip()
        print("[Itinerary Agent] Done.", flush=True)
    except Exception as exc:
        state["error"] = f"Itinerary Agent failed: {exc}"
    return state


def final_review_agent(state: TravelPlannerState) -> TravelPlannerState:
    """Final Review Agent: combine and polish all outputs."""
    if state.get("error"):
        return state

    try:
        print("\n[Final Review Agent] Polishing final recommendation...", flush=True)
        llm = build_llm()
        prompt = ChatPromptTemplate.from_template(
            """
You are a Final Review Agent for a multi-agent travel planner.
Destination: {destination}
Days: {days}
Budget: {budget}
Travel style: {travel_style}

Task: Give ONLY section 4 below in 6-8 bullet points.
Section 4 title: Final Recommendation
Include:
- what to book early
- money-saving tips
- safety notes
- 2 optional activities if extra budget remains

Use the following context:
Research: {research_summary}
Budget: {budget_breakdown}
Itinerary: {itinerary}
"""
        )
        chain = prompt | llm
        response = chain.invoke(
            {
                "destination": state["destination"],
                "days": state["days"],
                "budget": state["budget"],
                "travel_style": state["travel_style"],
                "research_summary": state.get("research_summary", ""),
                "budget_breakdown": state.get("budget_breakdown", ""),
                "itinerary": state.get("itinerary", ""),
            }
        )
        final_recommendation = response.content.strip()
        state["final_plan"] = (
            "1) Destination Summary\n"
            f"{state.get('research_summary', 'No summary generated.')}\n\n"
            "2) Estimated Budget Breakdown\n"
            f"{state.get('budget_breakdown', 'No budget breakdown generated.')}\n\n"
            "3) Day-wise Itinerary\n"
            f"{state.get('itinerary', 'No itinerary generated.')}\n\n"
            "4) Final Recommendation\n"
            f"{final_recommendation}"
        )
        print("[Final Review Agent] Done.", flush=True)
    except Exception as exc:
        # Fallback output ensures assignment output is still complete even on timeout.
        state["final_plan"] = (
            "1) Destination Summary\n"
            f"{state.get('research_summary', 'No summary generated.')}\n\n"
            "2) Estimated Budget Breakdown\n"
            f"{state.get('budget_breakdown', 'No budget breakdown generated.')}\n\n"
            "3) Day-wise Itinerary\n"
            f"{state.get('itinerary', 'No itinerary generated.')}\n\n"
            "4) Final Recommendation\n"
            "- Book flights and first-night stay early.\n"
            "- Keep 10-15% budget for emergencies.\n"
            "- Prefer local transport and pre-book major activities.\n"
            "- Follow local safety rules and weather updates.\n"
            f"- Note: Final Review Agent timed out, fallback used ({exc})."
        )
        print("[Final Review Agent] Timeout handled with fallback summary.", flush=True)
    return state


def build_graph():
    """Create StateGraph with required flow:
    START -> Research -> Budget -> Itinerary -> Final Review -> END
    """
    graph_builder = StateGraph(TravelPlannerState)

    # Register nodes (agents)
    graph_builder.add_node("research", research_agent)
    graph_builder.add_node("budget", budget_agent)
    graph_builder.add_node("itinerary", itinerary_agent)
    graph_builder.add_node("final_review", final_review_agent)

    # Define flow edges
    graph_builder.add_edge(START, "research")
    graph_builder.add_edge("research", "budget")
    graph_builder.add_edge("budget", "itinerary")
    graph_builder.add_edge("itinerary", "final_review")
    graph_builder.add_edge("final_review", END)

    return graph_builder.compile()


def collect_user_input() -> TravelPlannerState:
    """Read dynamic user input from terminal with simple validation."""
    print("=== Multi-Agent Travel Planner ===")
    destination = input("Enter destination: ").strip()
    if not destination:
        raise ValueError("Destination cannot be empty.")

    days_text = input("Enter number of days: ").strip()
    budget_text = input("Enter total budget (number only): ").strip()
    travel_style = input(
        "Enter travel style (luxury / budget / adventure / relaxed): "
    ).strip()

    if not travel_style:
        raise ValueError("Travel style cannot be empty.")

    try:
        days = int(days_text)
        if days <= 0:
            raise ValueError
    except ValueError as exc:
        raise ValueError("Number of days must be a positive integer.") from exc

    try:
        budget = float(budget_text)
        if budget <= 0:
            raise ValueError
    except ValueError as exc:
        raise ValueError("Budget must be a positive number.") from exc

    return TravelPlannerState(
        destination=destination,
        days=days,
        budget=budget,
        travel_style=travel_style,
    )


def display_output(final_state: TravelPlannerState) -> None:
    """Display required assignment outputs."""
    print("\n\n=== Travel Plan Output ===")

    if final_state.get("error"):
        print(f"\nError: {final_state['error']}")
        return

    print("\n1) Destination Summary")
    print(final_state.get("research_summary", "No summary generated."))

    print("\n2) Estimated Budget Breakdown")
    print(final_state.get("budget_breakdown", "No budget breakdown generated."))

    print("\n3) Day-wise Itinerary")
    print(final_state.get("itinerary", "No itinerary generated."))

    print("\n4) Final Reviewed Recommendation")
    print(final_state.get("final_plan", "No final recommendation generated."))


def main() -> None:
    """Program entry point."""
    try:
        initial_state = collect_user_input()
        graph = build_graph()
        final_state = graph.invoke(initial_state)
        display_output(final_state)
    except Exception as exc:
        # Simple top-level error handling for beginner-friendly debugging
        print(f"\nApplication error: {exc}")


if __name__ == "__main__":
    main()
