from __future__ import annotations

import os
import re
import time
from enum import Enum
from typing import List, Optional

try:
    from langchain.schema import HumanMessage
    from langchain_community.chat_models import ChatOpenAI
    from langchain_google_genai import ChatGoogleGenerativeAI
except Exception:
    HumanMessage = None
    ChatOpenAI = None
    ChatGoogleGenerativeAI = None

try:
    import tiktoken
except Exception:
    tiktoken = None

from agents.prompts import (
    REFLECTION_HEADER,
    cot_planner_agent_prompt,
    planner_agent_prompt,
    react_planner_agent_prompt,
    react_reflect_planner_agent_prompt,
    reflect_prompt,
)
from tools.planner.env import ReactEnv, ReactReflectEnv
from tools.planner.htp_planner import HTPlanner


MAX_ITERATIONS = 30


class ReflexionStrategy(Enum):
    REFLEXION = "reflexion"


class Planner:
    def __init__(
        self,
        agent_prompt=planner_agent_prompt,
        model_name: str = "gpt-4o",
    ) -> None:
        self.agent_prompt = agent_prompt
        self.scratchpad = ""
        self.model_name = model_name
        self.llm = _build_chat_model(model_name, max_tokens=4096, temperature=0)
        self.enc = tiktoken.encoding_for_model("gpt-3.5-turbo") if tiktoken else None
        print(f"PlannerAgent {model_name} loaded.")

    def run(self, text, query, number=None, log_file=None) -> str:
        prompt = self._build_agent_prompt(text, query)
        if log_file:
            log_file.write("\n---------------Planner\n" + prompt)
        if self.llm is None:
            return "No chat model is configured. Use --strategy hypertree for offline HTP planning."
        return _invoke_chat_model(self.llm, prompt, self.model_name)

    def _build_agent_prompt(self, text, query) -> str:
        return self.agent_prompt.format(given_information=text, query=query)


class ReactPlanner:
    def __init__(
        self,
        agent_prompt=react_planner_agent_prompt,
        model_name: str = "gpt-4o",
    ) -> None:
        self.agent_prompt = agent_prompt
        self.react_llm = _build_chat_model(model_name, max_tokens=1024, temperature=0)
        self.env = ReactEnv()
        self.query = None
        self.text = None
        self.max_steps = 30
        self.model_name = model_name
        self.enc = tiktoken.encoding_for_model("gpt-3.5-turbo") if tiktoken else None
        self.reset()

    def run(self, query, given_information, reset=True):
        self.query = query
        self.text = given_information
        if reset:
            self.reset()
        while not (self.is_halted() or self.is_finished()):
            self.step()
        return self.answer, self.scratchpad

    def step(self) -> None:
        self.scratchpad += f"\nThought {self.curr_step}:"
        self.scratchpad += " " + self.prompt_agent()
        self.scratchpad += f"\nAction {self.curr_step}:"
        action = self.prompt_agent()
        self.scratchpad += " " + action
        self.scratchpad += f"\nObservation {self.curr_step}: "
        action_type, action_arg = parse_action(action)
        if action_type == "CostEnquiry":
            try:
                input_arg = eval(action_arg)
                if not isinstance(input_arg, dict):
                    raise ValueError("Only one day plan dict is supported.")
                observation = f"Cost: {self.env.run(input_arg)}"
            except Exception as exc:
                observation = f"The sub plan can not be evaluated: {exc}"
        elif action_type == "Finish":
            self.finished = True
            observation = "The plan is finished."
            self.answer = action_arg
        else:
            observation = f"Action {action_type} is not supported."
        self.curr_step += 1
        self.scratchpad += observation

    def prompt_agent(self) -> str:
        if self.react_llm is None:
            self.finished = True
            return "Finish[No chat model is configured. Use --strategy hypertree for offline HTP planning.]"
        for _ in range(3):
            try:
                return format_step(_invoke_chat_model(self.react_llm, self._build_agent_prompt(), self.model_name))
            except Exception:
                time.sleep(5)
        return "Finish[The planner could not complete due to repeated model errors.]"

    def _build_agent_prompt(self) -> str:
        return self.agent_prompt.format(query=self.query, text=self.text, scratchpad=self.scratchpad)

    def is_finished(self) -> bool:
        return self.finished

    def is_halted(self) -> bool:
        if self.curr_step > self.max_steps:
            return True
        if not self.enc:
            return False
        return len(self.enc.encode(self._build_agent_prompt())) > 14000 and not self.finished

    def reset(self) -> None:
        self.scratchpad = ""
        self.answer = ""
        self.curr_step = 1
        self.finished = False


class ReactReflectPlanner(ReactPlanner):
    def __init__(
        self,
        agent_prompt=react_reflect_planner_agent_prompt,
        reflect_prompt=reflect_prompt,
        model_name: str = "gpt-4o",
    ) -> None:
        self.reflect_prompt = reflect_prompt
        self.reflect_llm = _build_chat_model(model_name, max_tokens=1024, temperature=0)
        super().__init__(agent_prompt=agent_prompt, model_name=model_name)
        self.env = ReactReflectEnv()
        self.reflections: List[str] = []
        self.reflections_str = ""

    def run(self, query, given_information, reset=True):
        self.query = query
        self.text = given_information
        if reset:
            self.reset()
        while not (self.is_halted() or self.is_finished()):
            self.step()
            if self.env.is_terminated and not self.finished:
                self.reflect(ReflexionStrategy.REFLEXION)
        return self.answer, self.scratchpad

    def reflect(self, strategy: ReflexionStrategy) -> None:
        if strategy != ReflexionStrategy.REFLEXION:
            raise NotImplementedError(f"Unknown reflection strategy: {strategy}")
        if self.reflect_llm is None:
            return
        reflection = format_step(_invoke_chat_model(self.reflect_llm, self._build_reflection_prompt(), self.model_name))
        self.reflections.append(reflection)
        self.reflections_str = format_reflections(self.reflections)

    def _build_agent_prompt(self) -> str:
        return self.agent_prompt.format(
            query=self.query,
            text=self.text,
            scratchpad=self.scratchpad,
            reflections=self.reflections_str,
        )

    def _build_reflection_prompt(self) -> str:
        return self.reflect_prompt.format(query=self.query, text=self.text, scratchpad=self.scratchpad)

    def reset(self) -> None:
        super().reset()
        self.reflections = []
        self.reflections_str = ""
        if hasattr(self, "env"):
            self.env.reset()


def _build_chat_model(model_name: str, max_tokens: int, temperature: float):
    if model_name == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if ChatGoogleGenerativeAI is None or not api_key:
            return None
        return ChatGoogleGenerativeAI(temperature=temperature, model="gemini-pro", google_api_key=api_key)
    if "gpt" in model_name:
        api_key = os.getenv("OPENAI_API_KEY")
        if ChatOpenAI is None or not api_key:
            return None
        return ChatOpenAI(model_name=model_name, temperature=temperature, max_tokens=max_tokens, openai_api_key=api_key)
    return None


def _invoke_chat_model(model, prompt: str, model_name: str) -> str:
    if model_name == "gemini":
        return str(model.invoke(prompt).content)
    if HumanMessage is not None:
        return str(model([HumanMessage(content=prompt)]).content)
    return str(model.invoke(prompt).content)


def format_step(step: str) -> str:
    return step.strip(".").strip("\n").strip().replace("\n", "").strip("```")


def parse_action(string):
    pattern = r"^(\w+)\[(.+)\]$"
    match = re.match(pattern, string)
    if not match:
        return None, None
    return match.group(1), match.group(2)


def format_reflections(reflections: List[str], header: str = REFLECTION_HEADER) -> str:
    if not reflections:
        return ""
    return header + "Reflections:\n- " + "\n- ".join([r.strip() for r in reflections])


__all__ = [
    "Planner",
    "ReactPlanner",
    "ReactReflectPlanner",
    "HTPlanner",
    "format_step",
    "parse_action",
    "format_reflections",
    "planner_agent_prompt",
    "cot_planner_agent_prompt",
    "react_planner_agent_prompt",
    "react_reflect_planner_agent_prompt",
    "reflect_prompt",
]
