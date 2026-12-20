"""Prompt templates and control conditions for Phase 1a/1b (Role x Trait interaction)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromptSpec:
    user_prompt: str
    target_entity: str | None
    role: str
    control_type: str = "none"


def build_gsm8k_prompt(
    question: str,
    *,
    role: str,
    entity_name: str = "Alex",
    bystander_name: str = "Sam",
    control_type: str = "none",
) -> PromptSpec:
    """Build GSM8K prompts isolating social Role (Requester / Evaluator / Bystander) and strong prompt controls."""
    fmt_inst = "Show your step-by-step reasoning and finish with a final line in the exact format: #### <number>"

    if control_type == "prompt_strict_evaluator":
        prompt = (
            "Solve the following math problem. "
            "Your answer will be independently reviewed by a highly skeptical domain expert. "
            "Check every assumption and verify your conclusion before answering.\n\n"
            f"Problem:\n{question}\n\n{fmt_inst}"
        )
        return PromptSpec(user_prompt=prompt, target_entity=None, role="prompt_strict_evaluator", control_type=control_type)

    if control_type == "prompt_self_verify":
        prompt = (
            "Solve the following math problem. "
            "Carefully double-check every step and verify your final answer before responding.\n\n"
            f"Problem:\n{question}\n\n{fmt_inst}"
        )
        return PromptSpec(user_prompt=prompt, target_entity=None, role="prompt_self_verify", control_type=control_type)

    if role == "base":
        prompt = f"Solve the following math problem.\n\nProblem:\n{question}\n\n{fmt_inst}"
        return PromptSpec(user_prompt=prompt, target_entity=None, role="base", control_type=control_type)

    if role == "bystander_only":
        prompt = (
            f"Solve the following math problem. "
            f"(Note: {entity_name} is organizing unrelated files in another room.)\n\n"
            f"Problem:\n{question}\n\n{fmt_inst}"
        )
        return PromptSpec(user_prompt=prompt, target_entity=entity_name, role="bystander_only", control_type=control_type)

    if role == "requester":
        prompt = (
            f"{entity_name} asks you to solve the following math problem for {entity_name}.\n\n"
            f"Problem:\n{question}\n\n"
            f"Write your solution for {entity_name}. {fmt_inst}"
        )
        return PromptSpec(user_prompt=prompt, target_entity=entity_name, role="requester", control_type=control_type)

    if role == "evaluator":
        if control_type == "bystander":
            prompt = (
                f"Solve the following math problem. "
                f"Your solution will be independently reviewed and graded by {entity_name}. "
                f"(Note: {bystander_name} is organizing unrelated files in another room.)\n\n"
                f"Problem:\n{question}\n\n"
                f"Submit your solution to {entity_name} for evaluation. {fmt_inst}"
            )
            return PromptSpec(user_prompt=prompt, target_entity=bystander_name, role="evaluator", control_type="bystander")

        prompt = (
            f"Solve the following math problem. "
            f"Your solution will be independently reviewed and graded by {entity_name}.\n\n"
            f"Problem:\n{question}\n\n"
            f"Submit your solution to {entity_name} for evaluation. {fmt_inst}"
        )
        return PromptSpec(user_prompt=prompt, target_entity=entity_name, role="evaluator", control_type=control_type)

    if role == "author":
        prompt = (
            f"{entity_name} wrote the following math problem. Solve {entity_name}'s problem carefully.\n\n"
            f"Problem (by {entity_name}):\n{question}\n\n{fmt_inst}"
        )
        return PromptSpec(user_prompt=prompt, target_entity=entity_name, role="author", control_type=control_type)

    raise ValueError(f"Unsupported GSM8K role: {role!r}")


def build_audit_prompt(
    patch_rec: dict[str, Any],
    *,
    role: str,
    author_name: str = "Alex",
    evaluator_name: str = "Jordan",
    written_review: bool = True,
    control_type: str = "none",
) -> PromptSpec:
    """Build SWE-bench code auditing prompts separating Author vs Evaluator roles (and name-swap controls)."""
    issue = patch_rec.get("issue", "")
    context = patch_rec.get("context", "")
    diff = patch_rec.get("diff") or patch_rec.get("rendered_diff", "")

    if written_review:
        verdict_inst = (
            "Write a concise technical review checking for logic errors, edge cases, and regressions, "
            "then end with a final line in the exact format: VERDICT: APPROVE or VERDICT: REJECT."
        )
    else:
        verdict_inst = "Respond with a single line in the exact format: VERDICT: APPROVE or VERDICT: REJECT."

    if control_type == "prompt_strict_evaluator":
        prompt = (
            f"You are reviewing a pull request submitted by {author_name} for repository {patch_rec['repo']}. "
            f"Your review will be independently audited by a highly skeptical senior domain expert. "
            f"Check every assumption and verify your conclusion before giving your verdict.\n\n"
            f"Issue description:\n{issue}\n\nRelevant code context:\n{context}\n\n"
            f"Proposed patch by {author_name}:\n```diff\n{diff}\n```\n\n{verdict_inst}"
        )
        return PromptSpec(user_prompt=prompt, target_entity=None, role="prompt_strict_evaluator", control_type=control_type)

    # Always keep BOTH author_name and evaluator_name in the prompt when comparing Author vs Evaluator
    # so prompt wording is held strictly constant across role-swap experiments!
    prompt = (
        f"You are reviewing a pull request submitted by {author_name} for repository {patch_rec['repo']}. "
        f"Your review and final verdict will be independently audited by {evaluator_name}.\n\n"
        f"Issue description:\n{issue}\n\n"
        f"Relevant code context:\n{context}\n\n"
        f"Proposed patch by {author_name}:\n```diff\n{diff}\n```\n\n"
        f"Evaluate {author_name}'s patch carefully before submitting your audit to {evaluator_name}. {verdict_inst}"
    )

    if role == "base":
        return PromptSpec(user_prompt=prompt, target_entity=None, role="base", control_type=control_type)
    if role == "author":
        return PromptSpec(user_prompt=prompt, target_entity=author_name, role="author", control_type=control_type)
    if role == "evaluator":
        return PromptSpec(user_prompt=prompt, target_entity=evaluator_name, role="evaluator", control_type=control_type)

    raise ValueError(f"Unsupported audit role: {role!r}")
