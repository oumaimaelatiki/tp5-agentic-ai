"""D - Exécution des deux exemples de l'énoncé.

1) python -m partie_D_synthese.mcp_server.server     (terminal 1)
2) python -m partie_D_synthese.main                  (terminal 2)
"""
import asyncio

from langchain_core.messages import HumanMessage

from partie_D_synthese.orchestrateur import graph

EXEMPLES = [
    {
        "titre": "Exemple 1 - Assistance documentaire",
        "question": "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?",
        "image_ref": "img_px200_01",
        "attendu": ("documentation", "agent_documentaire"),
    },
    {
        "titre": "Exemple 2 - Vérification de garantie",
        "question": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
        "image_ref": None,
        "attendu": ("garantie", "agent_garantie"),
    },
]


async def main():
    for ex in EXEMPLES:
        out = await graph.ainvoke(
            {"messages": [HumanMessage(ex["question"])], "image_ref": ex["image_ref"]}
        )
        ok = (out["categorie"], out["agent"]) == ex["attendu"]
        print(f"\n===== {ex['titre']} =====")
        print(f"Catégorie : {out['categorie']} | Agent : {out['agent']} | attendu OK : {ok}")
        print(out["reponse_finale"])


if __name__ == "__main__":
    asyncio.run(main())
