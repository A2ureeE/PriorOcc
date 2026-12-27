"""Center 17 conditional class functions across columns without a static lookup."""


def contrast(code):
    """Leave out this ray from its camera row, separately for all six basis weights.

    With fixed query geometry each output is exactly a linear combination of
    log class scores evaluated on that very same query. Depth mass is unchanged.
    """
    if code.shape!=(4224,102) or not code.is_floating_point():
        raise ValueError('Expected six 16x44 feature grids with 102 semantic coefficients')
    x = code.view(6,16,44,102)
    baseline = ((x.sum(2,keepdim=True)-x)/43.).reshape_as(code)
    local = code-baseline
    return dict(context=baseline,contrast=local,sharpen=code+local,double=2.*code)
