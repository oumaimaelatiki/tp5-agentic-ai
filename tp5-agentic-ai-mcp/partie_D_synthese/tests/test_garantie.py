from datetime import date

from partie_D_synthese.tools_garantie import add_months, verifier_garantie


def test_add_months_fin_de_mois():
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)


def test_sous_garantie():
    r = verifier_garantie("PX200-0042", today=date(2026, 11, 25))
    assert r["sous_garantie"] is True and r["fin_garantie"] == "2027-03-15"


def test_garantie_expiree():
    r = verifier_garantie("PX200-0007", today=date(2026, 11, 25))
    assert r["sous_garantie"] is False and r["jours_restants"] == 0


def test_numero_inconnu():
    assert "erreur" in verifier_garantie("XXX")
