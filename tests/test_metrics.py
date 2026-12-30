from invoice_bench.metrics.field_f1 import field_level_f1, normalize_value, values_match
from invoice_bench.metrics.ted import flatten_parse, tree_edit_distance_accuracy
from invoice_bench.utils.levenshtein import levenshtein


def test_normalize_value():
    assert normalize_value("$12.50") == "12.50"
    assert normalize_value("1028.12 EUR") == "1028.12"
    assert normalize_value("11,000") == "11000"
    assert values_match("1028.12 EUR", "1028.12")
    assert values_match("TAX:VAT (5.36%):  54.55 EUR", "54.55")


def test_values_match_thousands():
    assert values_match("60.000", "60000")
    assert values_match("11,000", "11000")


def test_field_f1_perfect():
    g = {"total": "10.00", "date": "2020-01-01"}
    p = {"total": "10.00", "date": "2020-01-01"}
    m = field_level_f1(g, p)
    assert m["f1"] == 1.0


def test_field_f1_gold_only_ignores_empty():
    g = {"total": "10.00", "date": ""}
    p = {"total": "10.00", "date": "spurious"}
    m = field_level_f1(g, p, fields=["total", "date"], gold_only=True)
    assert m["f1"] == 1.0


def test_field_f1_mismatch():
    g = {"total": "10.00"}
    p = {"total": "11.00"}
    m = field_level_f1(g, p, fields=["total"])
    assert m["f1"] == 0.0


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("abc", "abc") == 0


def test_ted_identical():
    tree = {"total": {"total_price": "10"}, "menu": [{"nm": "tea", "price": "2"}]}
    assert tree_edit_distance_accuracy(tree, tree) == 1.0


def test_flatten_parse():
    leaves = flatten_parse({"a": {"b": "1"}})
    assert ("a.b", "1") in leaves
