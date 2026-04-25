# Multi-Agent Travel Planner System

A Multi-Agent AI System built using **LangChain** and **LangGraph** for generating personalized travel plans.

This project was created as part of the **Multi-Agent System Assignment**, focusing on agent collaboration, workflow orchestration, and shared state management.

---

## Project Overview

The system takes user input such as:

* Destination
* Number of Days
* Budget
* Travel Style (Luxury / Budget / Adventure / Relaxed)

It then uses multiple AI agents to collaboratively generate a complete travel plan.

---

## Agents Used

### 1. Research Agent

* Finds major attractions and destination highlights
* Suggests popular activities and places to visit

### 2. Budget Agent

* Estimates expenses for:

  * Stay
  * Food
  * Local Transport
  * Activities

### 3. Itinerary Agent

* Creates a day-by-day travel schedule

### 4. Final Review Agent

* Reviews all agent outputs
* Combines everything into a polished final recommendation

---

## LangGraph Workflow

```text
START → Research Agent → Budget Agent → Itinerary Agent → Final Review Agent → END
```

Each agent updates a shared state using `TypedDict`, allowing smooth context passing across the workflow.

---

## Tech Stack

* Python
* LangChain
* LangGraph
* OpenAI API

---

## File Structure

```text
multi_agent_system.py
README.md
```

---

## How to Run

### 1. Install Dependencies

```bash
pip install langchain langgraph openai python-dotenv
```

### 2. Set API Key

Create a `.env` file:

```env
OPENAI_API_KEY=your_api_key_here
```

### 3. Run the Project

```bash
python multi_agent_system.py
```

---

## Example Input

```text
Destination: Bali
Days: 5
Budget: 50000
Travel Style: Adventure
```

---

## Example Output

* Destination summary
* Budget breakdown
* Day-wise itinerary
* Final reviewed travel recommendation

---

## Learning Outcomes

Through this project, I learned:

* Multi-agent system design
* LangGraph workflow orchestration
* Shared state management
* Agent role separation
* Practical LLM application development

---
