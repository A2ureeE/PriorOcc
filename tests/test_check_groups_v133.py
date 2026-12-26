"""Negative cases for the independent replay checks."""
import pytest

from tools.eval import check_groups_v133 as check


def test_absent_scores_do_not_compare_as_zero():
    check.close('', '')
    check.close('0.1', '0.100000001')
    for x, y in [('', '0.0'), ('1', ''), ('nan', 'nan'), ('0.2', '0.200001')]:
        with pytest.raises(ValueError):
            check.close(x, y)


def test_shared_only_ignores_unreported_nonvehicle_ap_but_still_checks_brier(tmp_path):
    source = tmp_path/'example.csv'
    source.write_text('seed,arm,scene,group,tp,brier,ap\n0,coarse,s,vegetation,1,0.2,0.8\n')
    entry = dict(seed='0', arm='coarse', scene='s', group='vegetation', tp='1', brier='0.2', ap='')
    records = {check.key(entry): entry}
    assert check.compare_scores(source, records, True) == 1
    with pytest.raises(ValueError):
        check.compare_scores(source, records, False)
    entry['brier'] = '0.3'
    with pytest.raises(ValueError):
        check.compare_scores(source, records, True)


def test_unknown_label_bounds_cover_all_extremes_and_proxy_is_optional():
    seen = ({'ped_tp': 6., 'ped_fp': 7.}, {'ped_tp': 8., 'ped_fp': 5.})
    extra = ({'ped_tp': .5, 'ped_fp': .5}, {'ped_tp': 0., 'ped_fp': 0.})
    unknown = {'ped_added': 2, 'ped_removed': 1}
    limits = check.bounds(seen, (), unknown, 'ped')
    assert (limits['tp_lower'], limits['tp_upper']) == (1., 4.)
    assert (limits['fp_lower'], limits['fp_upper']) == (-3., 0.)
    for a in (0., .5, 1.):
        for b in (0., .5, 1.):
            for c in (0., .5, 1.):
                assert limits['tp_lower'] <= 2.+a+b-c <= limits['tp_upper']
                assert limits['fp_lower'] <= -2.+(1-a)+(1-b)-(1-c) <= limits['fp_upper']
    with_proxy = check.bounds(seen, (extra,), unknown, 'ped')
    assert with_proxy['tp_upper'] == 3.5 and with_proxy['fp_lower'] == -3.5


def test_overview_pairs_with_the_same_seed_and_omits_unavailable_metrics():
    rows = []
    for seed in range(6):
        rows.append(dict(seed=seed, arm='coarse', scene='all', score=seed, ap=.5))
        rows.append(dict(seed=seed, arm='other', scene='all', score=seed+(-1)**seed, ap=''))
    result = [r for r in check.overview(rows) if r['arm'] == 'other']
    assert len(result) == 3 and all(r['metric'] == 'score' for r in result)
    assert all(r['coarse_delta'] == 0. for r in result)
    assert [r['higher'] for r in result] == [2, 1, 3]
