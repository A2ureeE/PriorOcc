import numpy as np
from tools.eval import score_v272 as motion, ceiling_v272 as analysis


def evidence():
    z = np.zeros((4,13),'f')
    z[:,0] = [0,0,201,39999]
    z[:,1] = 1.
    z[:,3] = [4.,-4.,2.,-2.]
    z[:,4] = [0.,1.,0.,1.]
    z[:,10] = 1.
    z[0,7] = z[1,9] = 1.
    return z


def test_transverse_measurement_corrects_only_the_observed_component():
    z = evidence()
    prior = np.zeros((40000,2))
    prior[:,1] = 3.
    # Perfect reversal applies half a correction at closure=1px. There
    # are two independent measurements of column zero.
    result = motion.solve(z,prior,'center')
    np.testing.assert_allclose(result[[0,201,-1,1]],[[1,3],[2,3],[-1,3],[0,3]])
    agree = motion.solve(z,prior,'category')
    inverse = motion.solve(z,prior,'wrong')
    np.testing.assert_allclose(agree[0],[4,3])
    np.testing.assert_allclose(inverse[0],[-2,3])
    # (1,1) is inside the aperture of (0,0). The last cell isn't.
    np.testing.assert_allclose(agree[201],[4,3])
    np.testing.assert_allclose(agree[-1],prior[-1])
    np.testing.assert_array_equal(motion.solve(z[:0],prior,'cycle'),prior)
    assert motion.solve(z,prior,'cycle')[39999,0] == -1.


def test_best_view_and_direction_diagnostics_do_not_hide_missing_observations():
    z = evidence()
    rows = analysis.best_view(z)[[0,201,202]]
    assert rows.tolist()==[0,2,-1]
    vals = dict(zip(analysis.METRICS,analysis.readings(z,rows,np.array([2.,0.]),.5)))
    assert vals['oracle']==2./3. and vals['measured']==1.
    assert vals['reverse']==3. and vals['sign']==2./3.
    assert vals['quality']==vals['covered']==2./3.
    vals = dict(zip(analysis.METRICS,analysis.readings(z,rows,np.array([0.,2.]),.5)))
    assert vals['oracle']==2. and vals['reverse']==vals['measured']>2.
    assert vals['kept']==2. and vals['sign']==0.
