try:
    from langchain.prompts import PromptTemplate
except Exception:
    class PromptTemplate:
        def __init__(self, input_variables=None, template=""):
            self.input_variables = input_variables or []
            self.template = template

        def format(self, **kwargs):
            return self.template.format(**kwargs)


HTP_SYSTEM_PROMPT = """You are the policy model pi_theta in HyperTree Planning.

Follow the HTP procedure:
1. Selection: inspect current hyperchains and choose divisible leaves whose expansion improves the planning outline.
2. Expansion: apply only rules from the HyperTree library and attach all parallel children required by the chosen rule.
3. Construction: continue top-down until every leaf is an executable subtask or the depth limit is reached.
4. Decision: choose the hyperchain that best satisfies the query constraints and minimizes downstream planning risk.

For TravelPlanner, every decision must preserve four parallel planning aspects:
transportation, accommodation, attractions, and dining. Do not collapse these aspects into a single chain.
"""

select_prompt = PromptTemplate(
    input_variables=["query", "current_tree", "leaves"],
    template=HTP_SYSTEM_PROMPT
    + """

Query:
{query}

Current hypertree:
{current_tree}

Divisible leaves:
{leaves}

Return only the integer id of the leaf that should be expanded next.
""",
)

expand_prompt = PromptTemplate(
    input_variables=["query", "current_tree", "selected_node", "rules"],
    template=HTP_SYSTEM_PROMPT
    + """

Query:
{query}

Current hypertree:
{current_tree}

Selected node:
{selected_node}

Available rules:
{rules}

Return the child nodes for the selected node as bracketed labels.
""",
)

decide_prompt = PromptTemplate(
    input_variables=["query", "hypertree", "candidate_hyperchains"],
    template=HTP_SYSTEM_PROMPT
    + """

Query:
{query}

Constructed hypertree:
{hypertree}

Candidate hyperchains:
{candidate_hyperchains}

Choose the final planning outline. Return a concise rationale and the selected outline.
""",
)

execute_prompt = PromptTemplate(
    input_variables=["given_information", "query", "solution_strategy"],
    template="""Use the hypertree planning outline to solve each leaf subtask with the external knowledge base.

Query:
{query}

Planning outline:
{solution_strategy}

Reference information:
{given_information}

Produce a stateful reasoning trace. Each subtask must record its evidence, chosen value, cost, and constraint status.
""",
)

convert_prompt = PromptTemplate(
    input_variables=["str_to_convert"],
    template="Convert this expansion into bracketed HyperTree node labels only:\n{str_to_convert}",
)

tree_convert_prompt = PromptTemplate(
    input_variables=["tree_to_convert"],
    template="Normalize this HyperTree as an indented outline:\n{tree_to_convert}",
)

plan_generation_prompt = PromptTemplate(
    input_variables=["query", "thinking_process"],
    template="""Generate the final TravelPlanner JSON plan from the reasoning trace.

Query:
{query}

Reasoning trace:
{thinking_process}

Return only valid JSON.
""",
)
