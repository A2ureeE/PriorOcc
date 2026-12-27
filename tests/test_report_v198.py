import numpy as np

from tools.eval import report_v198 as report

a = report.audit


def test_output_metric_groups_have_distinct_field_names():
    for columns in (a.ACTIONS,a.FLOOR,a.IMPACT,a.FRAME,a.PREFIX,report.GLOBAL):
        assert len(columns)==len(set(columns))


def test_future_mean_keeps_the_two_inactive_horizons():
    tables = {}
    for s in report.stats.SCENES:
        for k in range(5):
            x = np.eye(18,dtype=np.int64)
            table = dict.fromkeys(report.METHODS,x)
            if k in (1,2):
                y = x.copy()
                y[11,11] = 0
                y[11,17] = 1
                table['short'] = y
            tables[s,1,k] = table
    agg = report.global_tables(tables)
    road = report.GLOBAL.index('road')
    assert agg['all','future','short'][1][road]==50.
    assert agg['all','future','still'][1][road]==100.
    rows = list(report.global_rows([agg,agg]))
    assert len(rows)==len(agg)*3
    hit = next(r for r in rows if r[:4]==('avg','all','future','still'))
    index = len(report.TAGS)+len(report.GLOBAL)+len(report.CHANGED)+report.CHANGED.index('road')
    assert hit[index]==50.


def test_correcting_a_ground_error_never_reduces_global_iou():
    x = np.eye(18,dtype=np.int64)
    y = x.copy()
    y[12,12] = 0
    y[12,4] = 1
    assert report.metrics(y)[0]<report.metrics(x)[0]
    assert report.metrics(y)[report.GLOBAL.index('car')]<100.
