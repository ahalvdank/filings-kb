from decimal import Decimal

from filings_kb.grounding import date_values, excerpt_values, numeric_values, ungrounded


def test_scale_equivalence_billion_vs_millions_table():
    assert ungrounded({"amount_usd": "$3.499 billion"}, "reach-forward loss of $3,499 (in millions)", exempt_years=set()) == []


def test_rounded_attribute_is_not_grounded_by_precise_table_value():
    assert ungrounded({"amount_usd": "$3.5 billion"}, "reach-forward loss of $3,499 (in millions)", exempt_years=set()) == ["amount_usd"]


def test_precise_attribute_is_grounded_by_rounded_excerpt():
    assert ungrounded({"amount_usd": 3499412000}, "a charge of $3.5 billion", exempt_years=set()) == []


def test_plain_excerpt_number_does_not_round_match():
    assert ungrounded({"n": "1.4"}, "we had 1 customer", exempt_years=set()) == ["n"]


def test_comma_and_parentheses():
    assert ungrounded({"distributions": -43}, "Partner distributions(43)", exempt_years=set()) == []


def test_number_absent_is_flagged():  # ca07-style
    assert ungrounded({"espp_proceeds_usd": 972000000}, "We recognized share-based compensation.", exempt_years=set()) == ["espp_proceeds_usd"]


def test_fiscal_year_is_exempt():
    assert ungrounded({"fiscal_year": 2025}, "no year here", exempt_years={2025}) == []


def test_fiscal_year_not_exempt_when_other_year():
    assert ungrounded({"fiscal_year": 2024}, "no year here", exempt_years={2025}) == ["fiscal_year"]


def test_quarter_date_absent_is_flagged():  # ca04-style
    assert ungrounded({"related_transaction": "Q3 2025 conversion"}, "grant funding eliminated", exempt_years=set()) == ["related_transaction"]


def test_quarter_date_present_is_grounded():
    assert ungrounded({"t": "Q3 2025 conversion"}, "In the third quarter of 2025 we converted", exempt_years=set()) == []


def test_non_numeric_attribute_ignored():
    assert ungrounded({"category": "governance"}, "anything", exempt_years=set()) == []


def test_bool_and_none_ignored():
    assert ungrounded({"a": True, "b": None}, "x", exempt_years=set()) == []


def test_full_date_grounds_month_and_year():
    ex = "as of September 27, 2025"
    assert ungrounded({"d": "2025-09-27"}, ex, exempt_years=set()) == []
    assert ungrounded({"d": "September 2025"}, ex, exempt_years=set()) == []
    assert ungrounded({"d": 2025}, ex, exempt_years=set()) == []
    assert ungrounded({"d": "2025-09-28"}, ex, exempt_years=set()) == ["d"]


def test_nested_values_flag_the_top_level_key():
    assert ungrounded({"tiers": {"a": [5, 99]}}, "5 tiers", exempt_years=set()) == ["tiers"]


def test_units_hint_applies_scale():
    assert ungrounded({"x": 972000000}, "ESPP proceeds 972", exempt_years=set(), units_hint="in millions") == []


def test_numeric_values_scale_and_sign():
    assert numeric_values("$3.499 billion") == [Decimal("3499000000")]
    assert numeric_values("(43)") == [Decimal("-43")]
    assert numeric_values("12%") == [Decimal("12")]
    assert numeric_values(-43) == [Decimal("-43")]
    assert numeric_values("1,511 and 2.5 million") == [Decimal("1511"), Decimal("2500000")]


def test_numeric_values_exclude_dates():
    assert numeric_values("fiscal 2025") == []
    assert numeric_values("March 31, 2025") == []
    assert numeric_values("Q3 2025 revenue of $5") == [Decimal("5")]
    assert numeric_values(2024) == []


def test_numeric_values_never_float():
    assert all(isinstance(v, Decimal) for v in numeric_values(0.1))
    assert numeric_values(0.1) == [Decimal("0.1")]


def test_date_values_normalisation():
    assert date_values("fiscal 2025") == ["2025"]
    assert date_values("March 31, 2025") == ["2025-03-31"]
    assert date_values("Mar 2025") == ["2025-03"]
    assert date_values("third quarter of 2025") == ["Q3 2025"]
    assert date_values("Q3 2025") == ["Q3 2025"]
    assert date_values("2025-03-31") == ["2025-03-31"]
    assert date_values("nothing") == []


def test_excerpt_values_scale_expansion_and_dates():
    nums, dates = excerpt_values("Revenue 3,499 (in millions) on March 31, 2025")
    assert Decimal("3499") in nums and Decimal("3499000000") in nums
    assert {"2025-03-31", "2025-03", "2025"} <= dates


def test_date_values_period_code_forms():
    assert date_values("Q4_FY2022") == ["Q4 2022"]
    assert date_values("2021-Q1") == ["Q1 2021"]
    assert numeric_values("2021-Q1") == []


def test_identifier_tokens_are_not_numbers():
    assert numeric_values("Item 9B") == []
    assert numeric_values("10b5-1") == []
    assert numeric_values("10-K_Item_9B_10b5-1_plan") == []
    assert numeric_values("CUSIP 037833100") == []


def test_dollar_abbreviation_still_scales():
    assert numeric_values("$12M") == [Decimal("12000000")]
    assert numeric_values("$3.5B") == [Decimal("3500000000")]


def test_source_key_is_skipped():
    assert ungrounded({"source": "10-K_Item_9B_10b5-1_plan"}, "x", exempt_years=set()) == []
    assert ungrounded({"source": 123}, "x", exempt_years=set(), skip_keys=frozenset()) == ["source"]


def test_glued_table_cell_dates():
    assert ungrounded({"d": "2024-11-07"}, "November 7, 2024November 7, 2025", exempt_years=set()) == []


def test_percent_fraction_grounding():
    assert ungrounded({"c": 0.045}, "notes bearing 4.5% interest", exempt_years=set()) == []
    assert ungrounded({"c": 0.15}, "a 15% rate", exempt_years=set()) == []
    assert ungrounded({"c": 0.32}, "a 33% rate", exempt_years=set()) == ["c"]


def test_word_scaled_excerpt_also_grounds_unscaled_literal():
    assert ungrounded({"shares_millions": 11.2}, "repurchased 11.2 million shares", exempt_years=set()) == []
    assert ungrounded({"loss_usd_millions": 33}, "a loss of $33 million", exempt_years=set()) == []
