"""Regression tests for wrong-business suggestions found in user testing (v1):
'computer' / 'tablet' -> pharmacies, 'paracetamol' -> a fuel company, 'computers for schools'
in the new-suppliers view -> a rice company. Each test runs real requests through the model."""
import numpy as np
import pytest

from ihuza.rank import tender_features


@pytest.fixture(scope="module")
def model(client):
    from ihuza.api.main import state
    return state["model"]


def names(model, text, **kw):
    return [r["name"].upper() for r in model.rank_suppliers(text, k=10, **kw)]


IT_REQUESTS = ["computer", "computers", "laptop", "computer tablet", "laptops and tablets",
               "desktop computers and printers", "supply of computers, laptops and tablets "
               "for schools", "computer accessories", "computer mouse"]
PHARMA = ("PHARMA", "PHARMACIE", "PHARMACEUTI", "MEDICAL", "HEALTH CARE")


@pytest.mark.parametrize("text", IT_REQUESTS)
@pytest.mark.parametrize("mode", ["standard", "new_suppliers"])
def test_computer_requests_do_not_suggest_pharmacies(model, text, mode):
    got = names(model, text, mode=mode)
    assert not [n for n in got if any(p in n for p in PHARMA)], got


@pytest.mark.parametrize("text", ["paracetamol", "paracetamol tablets", "amoxicillin capsules"])
def test_medicine_requests_do_not_suggest_fuel_or_food(model, text):
    got = names(model, text)
    assert got, "a medicine request should find pharmaceutical suppliers"
    assert not [n for n in got if any(w in n for w in ("PETROL", "OIL ", "ENERGY", "RICE"))], got


@pytest.mark.parametrize("mode", ["standard", "new_suppliers"])
def test_new_supplier_view_stays_on_topic(model, mode):
    got = names(model, "supply of computers, laptops and tablets for schools", mode=mode)
    assert not [n for n in got if any(w in n for w in ("RICE", "GARAGE", "MECANIQUE"))], got


@pytest.mark.parametrize("text", ["computer", "cement", "fuel", "office chairs", "school uniforms",
                                  "tyres", "paracetamol", "printer toner", "rice and beans"])
def test_every_suggestion_passes_the_relevance_filter(model, text):
    """No supplier is shown on history alone: each one has a word match and has bid on or
    won in one of the request's product categories."""
    q = model.vectorize(text)
    f = tender_features(model.prof, q, np.array([-1]))
    sidx = model._sidx()
    for r in model.rank_suppliers(text, k=10):
        i = sidx[r["supplier_id"]]
        assert max(f["text"][0, i], f["winsim"][0, i]) >= model.MIN_TEXT, r
        assert f["cat"][0, i] >= model.MIN_CAT, r


def test_strong_matches_still_found(model):
    """The filter must not empty the list for normal requests."""
    for text in ["fuel", "cement", "tyres", "office chairs", "paracetamol", "laptop"]:
        assert len(model.rank_suppliers(text, k=5)) == 5, text
