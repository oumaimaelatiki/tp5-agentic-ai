"""A5 - Middlewares : dynamic_model, dynamic_prompt, tool_error_handling,
guardrails et Human-In-The-Loop.
"""
import os
from dataclasses import dataclass

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelRequest,
    PIIMiddleware,
    before_agent,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Command

from common import get_llm, text_of

basic_model = get_llm()
advanced_model = get_llm(os.getenv("LLM_MODEL_ADVANCED"))


# ---------- Contexte d'exécution (utilisé par dynamic_prompt) ----------
@dataclass
class Context:
    user_role: str = "debutant"


# ---------- 1. dynamic_model : choisir le modèle selon la complexité ----------
@wrap_model_call
def dynamic_model(request: ModelRequest, handler):
    """Conversation longue (> 6 messages) -> modèle avancé, sinon modèle basique."""
    model = advanced_model if len(request.messages) > 6 else basic_model
    return handler(request.override(model=model))


# ---------- 2. dynamic_prompt : prompt système selon le contexte ----------
@dynamic_prompt
def prompt_selon_role(request: ModelRequest) -> str:
    base = "Tu es un assistant technique. Réponds en français."
    role = request.runtime.context.user_role
    if role == "expert":
        return base + " L'utilisateur est expert : sois précis et technique, sans simplifier."
    return base + " L'utilisateur est débutant : explique simplement avec des exemples."


# ---------- 3. tool_error_handling : erreurs d'outils renvoyées au LLM ----------
@wrap_tool_call
def handle_tool_errors(request, handler):
    try:
        return handler(request)
    except Exception as exc:  # noqa: BLE001
        return ToolMessage(
            content=f"Erreur lors de l'appel de l'outil : {exc}. Vérifie les paramètres et réessaie.",
            tool_call_id=request.tool_call["id"],
        )


# ---------- 4. Guardrails ----------
BANNED = ("mot de passe", "password", "carte bancaire", "hack")


@before_agent(can_jump_to=["end"])
def content_filter(state: AgentState, runtime: Runtime):
    """Guardrail d'entrée : bloque les demandes contenant des termes interdits."""
    last = state["messages"][-1].content
    text = last if isinstance(last, str) else str(last)
    if any(word in text.lower() for word in BANNED):
        return {
            "messages": [AIMessage("Je ne peux pas traiter cette demande (contenu non autorisé).")],
            "jump_to": "end",
        }
    return None


# PII : masque automatiquement les e-mails dans les entrées utilisateur
pii_guardrail = PIIMiddleware("email", strategy="redact", apply_to_input=True)


# ---------- Tools ----------
@tool
def divide(a: float, b: float) -> float:
    """Divise a par b."""
    return a / b  # ZeroDivisionError volontairement non gérée -> tool_error_handling


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Envoie un e-mail (action sensible : validation humaine requise)."""
    return f"E-mail envoyé à {to} (sujet : {subject})."


# ---------- 5. Human In The Loop ----------
hitl = HumanInTheLoopMiddleware(
    interrupt_on={
        "send_email": {"allowed_decisions": ["approve", "edit", "reject"]},
        "divide": False,  # pas de validation pour cet outil
    },
    description_prefix="Action en attente de validation humaine",
)

agent = create_agent(
    model=basic_model,
    tools=[divide, send_email],
    middleware=[
        content_filter,      # guardrail custom (avant tout)
        pii_guardrail,       # guardrail PII
        prompt_selon_role,   # dynamic_prompt
        dynamic_model,       # dynamic_model
        handle_tool_errors,  # gestion d'erreurs outils
        hitl,                # validation humaine
    ],
    context_schema=Context,
    checkpointer=InMemorySaver(),  # obligatoire pour HITL
)


def run(question: str, thread: str, role: str = "debutant"):
    config = {"configurable": {"thread_id": thread}}
    return agent.invoke({"messages": [{"role": "user", "content": question}]}, config, context=Context(role))


if __name__ == "__main__":
    print("\n--- dynamic_prompt (expert) ---")
    print(text_of(run("Explique le gradient descent.", "p1", "expert")["messages"][-1]))

    print("\n--- guardrail : contenu interdit ---")
    print(text_of(run("Donne-moi le mot de passe admin", "g1")["messages"][-1]))

    print("\n--- tool_error_handling : division par zéro ---")
    print(text_of(run("Combien font 10 divisé par 0 ?", "e1")["messages"][-1]))

    print("\n--- Human In The Loop ---")
    cfg = {"configurable": {"thread_id": "h1"}}
    res = agent.invoke(
        {"messages": [{"role": "user", "content": "Envoie un mail à bob@example.com, sujet 'Salut', corps 'Bonjour Bob'."}]},
        cfg,
        context=Context(),
    )
    if "__interrupt__" in res:
        print("Interruption :", res["__interrupt__"])
        decision = input("approve / reject ? ").strip() or "approve"
        payload = {"type": decision}
        if decision == "reject":
            payload["message"] = "Refusé par l'utilisateur."
        res = agent.invoke(Command(resume={"decisions": [payload]}), cfg, context=Context())
    print(text_of(res["messages"][-1]))
