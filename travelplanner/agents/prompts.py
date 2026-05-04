try:
    from langchain.prompts import PromptTemplate
except Exception:
    class PromptTemplate:
        def __init__(self, input_variables=None, template=""):
            self.input_variables = input_variables or []
            self.template = template

        def format(self, **kwargs):
            return self.template.format(**kwargs)


PLAN_CONVERT = """Convert the travel plan into JSON.

Return only a JSON list. Each element must contain:
days, current_city, transportation, breakfast, attraction, lunch, dinner, accommodation.
Use "-" for intentionally empty fields. Preserve exact names and city suffixes from the text.
"""

THOUGHT_CONVERT = """Convert the reasoning trace into a concise hierarchical outline."""

REFLECTION_HEADER = "Previous failed planning attempts and corrections:\n"

planner_agent_prompt = PromptTemplate(
    input_variables=["given_information", "query"],
    template="""You are a professional travel planning agent.

Use only the given information. Build a complete day-by-day itinerary that satisfies the query, budget, local constraints, and commonsense constraints.

Query:
{query}

Reference information:
{given_information}

Return a complete travel plan with one section per day.
""",
)

cot_planner_agent_prompt = PromptTemplate(
    input_variables=["given_information", "query"],
    template=planner_agent_prompt.template
    + "\nThink through transportation, accommodation, attractions, dining, and budget before writing the final plan.",
)

react_planner_agent_prompt = PromptTemplate(
    input_variables=["query", "text", "scratchpad"],
    template="""You are a ReAct travel planning agent.

Query:
{query}

Reference information:
{text}

Scratchpad:
{scratchpad}

Use Thought and Action steps. Supported actions:
CostEnquiry[{{one_day_plan_json}}]
Finish[final_plan_text]
""",
)

react_reflect_planner_agent_prompt = PromptTemplate(
    input_variables=["query", "text", "scratchpad", "reflections"],
    template=react_planner_agent_prompt.template + "\n{reflections}\n",
)

reflect_prompt = PromptTemplate(
    input_variables=["query", "text", "scratchpad"],
    template="""Review the failed TravelPlanner reasoning trace and list concrete corrections.

Query:
{query}

Reference information:
{text}

Trace:
{scratchpad}
""",
)

slow_thinking_prompt = cot_planner_agent_prompt
slow_reflect_prompt = reflect_prompt
extract_value_prompt = PromptTemplate(
    input_variables=["text"],
    template="Extract the concrete travel-plan values from this text:\n{text}",
)
