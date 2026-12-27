import pytest
from tools import train_priorocc34 as app


def test_default_run_matches_verified_update(tmp_path):
    args = app.parser().parse_args(['--version','v1.0-mini','--root','dataset',
                                   '--source','m1','--out',str(tmp_path/'new')])
    app.validate(args)
    assert (args.batch,args.lr,args.seed,args.epochs)==(4,1.e-5,327,1)
    assert app.method(args).__class__==app.prior.Study
    args.out = tmp_path
    with pytest.raises(ValueError):
        app.validate(args)


def test_zero_or_negative_limits_fail_before_allocating(tmp_path):
    args = app.parser().parse_args(['--version','v1.0-trainval','--root','data',
                                   '--source','m1','--out',str(tmp_path/'next'),'--batch','0'])
    with pytest.raises(ValueError):
        app.validate(args)
    args.batch = 4
    args.steps = -1
    with pytest.raises(ValueError):
        app.validate(args)
