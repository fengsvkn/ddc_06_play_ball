import numpy as np
import pytest
from kendama.kalman import BallKalman
from kendama.tracking import CameraGeometry

def test_noisy_pendulum_outlier_dropout_and_covariance():
    k=BallKalman();rng=np.random.default_rng(9);R=np.eye(3)*.002**2;errors=[]
    for i,t in enumerate(np.arange(0,1.4,.02)):
        angle=.4*np.sin(6*t);p=np.array([.25*np.sin(angle),0,-.25*np.cos(angle)])
        if i not in [25,26,27]:
            assert k.update(p+rng.normal(0,.002,3),t,R)[0]
        s=k.state(t)
        if i>10:errors.append(np.linalg.norm(s['position']-p))
        assert np.linalg.eigvalsh(s['covariance']).min()>0
        if i==40:
            previous=k.last_seen;assert not k.update(p+[2,2,2],t+.001,R)[0];assert k.last_seen==previous
    assert np.percentile(errors,95)<.02
    assert k.state(1.8) is None
    assert k.update([0,0,-.25],1.8,R)[1]['reason']=='reinitialized_after_gap'
    assert not k.state(1.8)['valid']

def test_forecast_duplicate_time_and_ballistic():
    k=BallKalman();R=np.eye(3)*1e-6
    for t in np.arange(0,.16,.02):k.update([.2*t,0,.3+1.5*t-4.905*t*t],t,R)
    x=k.x.copy();P=k.P.copy();last=k.t
    a=k.forecast(last+.02);b=k.forecast(last+.02)
    np.testing.assert_allclose(a[0],b[0]);np.testing.assert_array_equal(k.x,x);np.testing.assert_array_equal(k.P,P)
    assert not k.update([0,0,0],last,R)[0]
    with pytest.raises(ValueError):k.forecast(last-.1)
    with pytest.raises(ValueError):k.forecast(float('nan'))
    assert k.landing(last,0) is None
    land=k.landing(last,0,True)
    assert land is not None and abs(land['position_m'][2])<1e-10

def test_distorted_projection_plane_roundtrip(project):
    g=CameraGeometry(project.path(project.runtime['calibration']))
    for p in [np.array([.37,0,.45]),np.array([.4,0,.8]),np.array([.25,.03,.5])]:
        uv=g.project(p);actual=g.on_plane(g.undistort(uv),p[1])
        np.testing.assert_allclose(actual,p,atol=1e-7)
        cov=g.covariance(g.undistort(uv),p[1],.9)
        assert np.linalg.eigvalsh(cov).min()>0
    assert g.project(g.WTC[:3,3]-g.WTC[:3,2]) is None
