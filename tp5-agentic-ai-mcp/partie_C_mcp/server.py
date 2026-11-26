"""C - Serveur MCP (streamable-http) exposant deux tools.

Lancer :        python -m partie_C_mcp.server
Endpoint MCP :  http://localhost:8000/mcp
Inspector :     npx @modelcontextprotocol/inspector
                -> Transport "Streamable HTTP", URL http://localhost:8000/mcp
"""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo-mcp-server", host="0.0.0.0", port=8000)

RATES_TO_EUR = {"EUR": 1.0, "USD": 0.92, "MAD": 0.093, "GBP": 1.17}

EMPLOYEES = {
    "alice": {"nom": "Alice Martin", "poste": "Data Scientist", "salaire_mad": 32000},
    "karim": {"nom": "Karim Benali", "poste": "Développeur", "salaire_mad": 28000},
    "sara": {"nom": "Sara El Idrissi", "poste": "Chef de projet", "salaire_mad": 38000},
}


@mcp.tool()
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convertit un montant entre devises (EUR, USD, MAD, GBP) avec des taux fixes."""
    src, dst = from_currency.upper(), to_currency.upper()
    if src not in RATES_TO_EUR or dst not in RATES_TO_EUR:
        return f"Devise non supportée. Devises disponibles : {', '.join(RATES_TO_EUR)}"
    result = amount * RATES_TO_EUR[src] / RATES_TO_EUR[dst]
    return f"{amount:.2f} {src} = {result:.2f} {dst}"


@mcp.tool()
def get_employee_info(name: str) -> dict:
    """Retourne les informations d'un employé (nom, poste, salaire en MAD) à partir de son prénom."""
    info = EMPLOYEES.get(name.strip().lower())
    return info if info else {"erreur": f"Employé '{name}' introuvable", "disponibles": list(EMPLOYEES)}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
