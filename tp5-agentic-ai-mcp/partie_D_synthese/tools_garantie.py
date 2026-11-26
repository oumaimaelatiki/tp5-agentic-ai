"""Outil LOCAL consulter_garantie : lecture seule d'un registre CSV."""
import calendar
import csv
import json
from datetime import date, datetime
from pathlib import Path

from langchain.tools import tool

REGISTRE = Path(__file__).parent / "data" / "registre_garanties.csv"


def add_months(d: date, months: int) -> date:
    total = d.month - 1 + months
    year, month = d.year + total // 12, total % 12 + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def verifier_garantie(numero_serie: str, today: date | None = None) -> dict:
    """Logique pure (testable) : retourne le statut de garantie d'un numéro de série."""
    today = today or date.today()
    with open(REGISTRE, newline="", encoding="utf-8") as f:  # mode lecture seule
        for row in csv.DictReader(f):
            if row["numero_serie"].strip().upper() == numero_serie.strip().upper():
                achat = datetime.strptime(row["date_achat"], "%Y-%m-%d").date()
                fin = add_months(achat, int(row["duree_mois"]))
                return {
                    "numero_serie": row["numero_serie"],
                    "modele": row["modele"],
                    "date_achat": achat.isoformat(),
                    "fin_garantie": fin.isoformat(),
                    "sous_garantie": today <= fin,
                    "jours_restants": max((fin - today).days, 0),
                }
    return {"numero_serie": numero_serie, "erreur": "Numéro de série introuvable dans le registre."}


@tool
def consulter_garantie(numero_serie: str) -> str:
    """Consulte le registre (lecture seule) et indique si l'appareil est sous garantie,
    à partir de son numéro de série (ex: PX200-0042)."""
    return json.dumps(verifier_garantie(numero_serie), ensure_ascii=False)
