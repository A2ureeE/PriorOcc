import numpy as np
import torch

from tools.eval import history_v134 as history


def test_strict_rise_requires_current_and_prior_support():
    votes = torch.zeros((4, 6, 18))
    labels = torch.tensor([4, 4, 4, 4, 4, 11])
    i = torch.arange(6)
    votes[0, i, labels] = .8
    votes[1, i, labels] = torch.tensor([.3, .8, .9, .7, 0., .1])
    votes[2, i, labels] = torch.tensor([.4, .4, .4, .8, .3, .6])
    votes[3, i, labels] = .1
    flags = history.vetoes(votes, labels, labels)
    assert flags['rise'].tolist() == [True, False, False, False, False, False]
    assert flags['fall'].tolist() == [False, False, True, False, False, False]
    assert flags['all_labels'].tolist() == [True, False, False, False, False, True]


@torch.inference_mode()
def test_single_rule_equals_control_panel_and_only_withdraws_added_sites():
    torch.set_num_threads(1)
    random = torch.Generator().manual_seed(437)
    query = torch.randn((901, 6, 18), generator=random).softmax(-1).half()
    query[::10, 1] = 0.
    query[::8, 0] = 0.
    heads = []
    for i in range(2):
        head = history.fp.PathHead('flux')
        head.occupancy = history.fp.PathHead('dual')
        for p in head.parameters():
            p.copy_(torch.randn(p.shape, generator=random))
        head.occupancy.bias[17] += 4. * i
        heads.append(head)
    upper = history.motion.extra.restored(heads)
    changes = 0
    for k in range(5):
        params = history.core.parameters(heads, k)
        table = history.predict(query, k, params, panel=True)
        np.testing.assert_array_equal(table[0], heads[0].decide(query, k))
        np.testing.assert_array_equal(table[2], heads[1].decide(query, k))
        np.testing.assert_array_equal(table[3], upper.decide(query, k))
        np.testing.assert_array_equal(table[5], history.predict(query, k, params))
        np.testing.assert_array_equal(table[history.METHODS.index('all_labels')],
                                      history.predict(query, k, params, all_labels=True))
        altered = table[5:] != table[3]
        assert not np.any(altered & ((table[1] != 17) | (table[5:] != 17)))
        if not k:
            assert not altered.any()
        changes += altered[0].sum()
    assert changes > 0


def test_withdrawals_separate_lost_hits_true_free_and_other_classes():
    cm = np.zeros((len(history.METHODS), 6, 5, 18, 18), np.int64)
    cm[:, 0, 4, 4, 4] = 13
    cm[:, 0, 4, 10, 4] = 9
    cm[:, 0, 4, 17, 4] = 25
    for gt, n in ((4, 2), (10, 1), (17, 7)):
        cm[5, 0, 4, gt, 4] -= n
        cm[5, 0, 4, gt, 17] += n
    item = next(r for r in history.withdrawals(cm)
                if r['seconds'] == 2. and r['method'] == 'rise' and r['label'] == 'car')
    assert (item['removed'], item['lost_same_class'], item['removed_true_free'],
            item['other_occupied']) == (10, 2, 7, 1)
    scores = list(history.score_rows(cm))
    assert scores[5]['vs_upper_3d'] == 0 and scores[5]['vs_upper_4d'] > 0
