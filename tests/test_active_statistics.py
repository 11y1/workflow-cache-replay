import pytest
from sciready_cf.active.statistics import compare, entity_auc


def fixture():
    labels, rows = [], []
    for source, count in (("H01", 3), ("H02", 2), ("H03", 4), ("H04", 1)):
        for e in range(count):
            for view in range(2):
                tid = f"{source}:{e}:{view}"
                labels.append({"task_id": tid, "source": source, "entity": str(e)})
                for method, threshold in (("CAV-Plan", 2), ("static", 4), ("EC2", 3)):
                    for budget in range(9):
                        rows.append({"task_id": tid, "method": method, "budget": budget,
                                     "decision": "accept" if budget >= threshold else "defer", "verification": {"valid": True}})
    return labels, rows


def test_source_equality_entity_pairing_and_holm():
    labels, rows = fixture()
    result = compare(rows, labels, resamples=1000)
    assert result["primary_source_equal_auc"]["CAV-Plan"] == pytest.approx(6.5/8)
    assert result["comparisons"][0]["effect"] == pytest.approx(.25)
    assert result["comparisons"][0]["entity_counts"] == [3, 2, 4]
    assert all(r["p_holm"] >= r["p_raw"] for r in result["comparisons"])


def test_missing_and_duplicate_budgets_are_not_silently_averaged():
    labels, rows = fixture()
    with pytest.raises(ValueError, match="incomplete"): entity_auc(rows[1:], labels)
    with pytest.raises(ValueError, match="duplicate"): entity_auc(rows + [rows[0]], labels)


def test_unsafe_certificates_do_not_count_as_coverage():
    labels, rows = fixture()
    for r in rows: r["unsafe_determination"] = True
    assert set(entity_auc(rows, labels).values()) == {0.0}


def test_holdout_data_never_enters_fit_or_static_selection():
    from sciready_cf.active.selection import development_rows
    rows = [{"split": s, "workflow": w, "view": v} for s in ("fit", "select", "evaluate")
            for w in ("known", "held") for v in ("known", "held")]
    kept = development_rows(rows, "held", "held")
    assert kept == [{"split": "fit", "workflow": "known", "view": "known"}, {"split": "select", "workflow": "known", "view": "known"}]
