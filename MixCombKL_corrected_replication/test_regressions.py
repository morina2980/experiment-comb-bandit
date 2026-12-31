"""Exact-design checks and a reachable rank-deficient regression for MixCombKL."""
import numpy as np
import Mixcombkl_original as old
import Mixcombkl_corrected as new

def test_branch():
    p=np.array([.75,.25]); u=np.array([.5,.5]); mu=np.array([.5,.5])
    bad=np.linalg.pinv(np.diag(p))@np.diag(u)@mu
    good=np.linalg.pinv(np.diag(u))@np.diag(u)@mu
    assert np.allclose(bad,[1/3,1])
    assert np.allclose(good,mu)

def test_decomposition_and_run():
    S=old.all_m_subsets(4,2); u=np.ones(6)/6; q=np.ones(4)/4
    # A valid decomposition of the uniform marginals has rank 2.
    sparse=np.array([.5,0,0,0,0,.5])
    assert np.allclose(S.T@sparse,2*q)
    cov=lambda p: S.T@(p[:,None]*S)
    assert np.linalg.matrix_rank(cov(sparse))==2
    gamma=.1
    mixed=(1-gamma)*sparse+gamma*u
    assert np.linalg.matrix_rank(cov(mixed))==4
    assert np.linalg.eigvalsh(cov(mixed)-gamma*cov(u)).min()>-1e-12
    # Actual unmodified LP optimizer in this environment.
    p=old.lp_decomposition(S,2*q)
    assert np.allclose(p,sparse), "LP tie-breaking differs; exact sparse fixture still valid"
    mu=np.array([1.,0.,1.,0.]); a=.25; T=1000
    env=old.BernoulliMsetsEnv(mu,S,rng=0)
    regret,rs,rb,log=old.mixcombkl(S,env,T=T,alpha=a,seed=0)
    gap=lambda r: (r[np.argmax(S@mu)]-r[np.argmin(S@mu)])/T
    assert abs(gap(rs))<1e-10
    print("Original:",regret[-1],gap(rs), "true gap=2")
    env=new.BernoulliMsetsEnv(mu,S,rng=0)
    # Match original gamma for isolated comparison.
    lam=np.linalg.eigvalsh(cov(u)).min()
    C=lam/2**1.5
    v=np.sqrt(2*np.log(1/q.min()))
    g=v/(v+np.sqrt(C*(C*2**2*4+2)*T))
    regret,rs,rb,log=new.mixcombkl(S,env,T=T,alpha=a,seed=0,gamma=g,eta=g*C)
    assert min(np.linalg.eigvalsh(cov(p)).min() for p in log["plist"])>=g*lam-1e-10
    print("Corrected:",regret[-1],gap(rs), "true gap=2")
if __name__=="__main__":
    test_branch()
    test_decomposition_and_run()
    print("PASS")
