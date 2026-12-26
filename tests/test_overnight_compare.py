import pytest

from tools.eval.overnight_compare import check_recipe


def entry(n=3, **kwargs):
    return dict(epochs=n,ego='acceleration',windows='inputs',backbone_origin='rgb',
                spatial_origin='space',route_origin='path',
                training=[dict(epoch=i+1) for i in range(n)]) | kwargs


def test_pairing_covers_views_shared_across_seeds_and_seed_specific_origins():
    book = {}
    check_recipe(book,'v131/open',0,entry())
    check_recipe(book,'v143/winner',1,entry(spatial_origin='b'))
    check_recipe(book,'v143/now',0,entry(use_history=False))
    check_recipe(book,'v150/reflect',0,entry(6))
    check_recipe(book,'v158/mentor',0,entry(route_origin='mentor'))
    for name,seed,bad in [
            ('v131/open',1,entry(windows='other')),('v150/reflect',0,entry()),
            ('v143/winner',0,entry(spatial_origin='b')),('v158/mentor',0,entry(backbone_origin='other')),
            ('v143/now',0,entry()),('v150/longer',0,entry(6,training=[dict(epoch=1)]*6))]:
        with pytest.raises(ValueError):
            check_recipe(book,name,seed,bad)
