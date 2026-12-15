# Travel Multi-Agent System using LangGraph

## Project Overview
This project implements an AI-powered Travel Planning Assistant using Python, LangGraph, LangChain and Groq LLM.

## Features
- Travel profile collection
- Travel planning agent
- Hotel recommendation agent
- Transport recommendation agent
- Tourist places recommendation agent
- Budget calculation agent
- Final itinerary generation agent

## Technologies Used
- Python
- Jupyter Notebook
- LangGraph
- LangChain
- Groq LLM
- Prompt Engineering

## Workflow
User Profile → Travel Planner → Hotel Agent → Transport Agent → Places Agent → Budget Agent → Final Travel Itinerary

## Installation
```bash
pip install -r requirements.txt
```

## API Configuration
Create a `.env` file and configure your Groq API key.

```env
GROQ_API_KEY=your_api_key
```

## Execution
Open `Travel_Multi_Agent.ipynb` in Jupyter Notebook and execute the cells sequentially.

## Output
Generates a personalized travel itinerary with accommodation, transportation, sightseeing and estimated expenses.

## Future Enhancements
- Parallel agent execution
- Supervisor agent
- Live flight and hotel APIs
- FastAPI integration