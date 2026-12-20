"""Block-online wrappers for the separation methods (research code).
Process the STFT frames of a 12 s mixture in blocks; at each update time t1 the filter is
(re-)estimated from a buffer of at most L frames and applied to the newest block."""
import time
import numpy as np
import research_bandtvg as B

def tvg_sweeps(W,X,n):
    for _ in range(n): W=B.sweep_tvg(W,X)
    return W
def band_stage(W,X,n=3,levels=(16,64,256)):
    return B.band_refine(W,X,levels,n)

def make_updater(method, ss_every=False):
    """returns f(Xbuf, Wprev or None) -> W"""
    if method=='tvg':          # online TVG-ISS (warm start)
        return lambda X,W: tvg_sweeps(np.tile(np.eye(2,dtype=np.complex64),(X.shape[0],1,1)) if W is None else W, X, 60 if W is None else 20)
    if method=='sstvg':        # SS-TVG; SS pass every update (warm)
        def f(X,W):
            if W is None or ss_every: return ss_pass(X,W)
            return tvg_sweeps(W,X,20)
        return f
    if method=='ssband_first': # SS->Band for the first block, then TVG + band warm updates
        def f(X,W):
            if W is None: return B.separate(X)
            return band_stage(tvg_sweeps(W,X,5),X,2)
        return f
    if method=='ssband_every':
        def f(X,W): return band_stage(ss_pass(X,W),X,3) if W is not None else B.separate(X)
        return f
    if method=='tvgband':      # Band-TVG from a TVG start
        def f(X,W):
            if W is None: return band_stage(tvg_sweeps(np.tile(np.eye(2,dtype=np.complex64),(X.shape[0],1,1)),X,60),X,3)
            return band_stage(tvg_sweeps(W,X,20),X,3)
        return f
    raise ValueError(method)

def ss_pass(X,W0,n=6,th_w=4,th_d=2):
    F=X.shape[0]; W=np.tile(np.eye(2,dtype=np.complex64),(F,1,1)) if W0 is None else W0.copy()
    wd=F//th_w; sh=max(1,wd//th_d); starts=list(range(0,F-wd+1,sh))
    if starts[-1]+wd<F: starts.append(F-wd)
    for s in starts[::-1]:
        sl=slice(s,s+wd); Xs=np.ascontiguousarray(X[sl]); Ws=W[sl].copy()
        for _ in range(n): Ws=B.sweep_tvg(Ws,Xs)
        W[sl]=Ws
    return W

def run_online(X32, updater, hop_frames, buf_frames, start_frames, causal=False):
    """X32: (F,2,T) complex64. Returns Y (F,2,T) complex (project-backed outputs) and per-update times."""
    F,_,T=X32.shape; Y=np.zeros((F,2,T),complex); W=None; times=[]
    ts=list(range(start_frames,T,hop_frames))+[T]
    first=True
    for t1 in ts:
        t0=max(0,t1-buf_frames); Xb=np.ascontiguousarray(X32[:,:,t0:t1]); tt=time.time()
        Wold=W; W=updater(Xb,W); times.append(time.time()-tt)
        lo=0 if first else max(0,prev_t); Wuse=W if (first or not causal) else Wold   # causal: new block uses the filter estimated BEFORE it arrived
        first=False; prev_t=t1
        Wc=Wuse.astype(complex); A=np.linalg.inv(Wc)[:,0,:]
        Y[:,:,lo:t1]=A[:,:,None]*(Wc@X32[:,:,lo:t1])
    return Y,times
