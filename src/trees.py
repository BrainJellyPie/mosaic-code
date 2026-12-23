"""Gradient-boosted regression trees on quantile bins, compiled with gcc at the first import."""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.relpath(os.path.dirname(os.path.abspath(__file__)))
SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;
typedef struct{int a,b,f,t,l,r; float g,v;} Nd;
static void best(const u8*B,int d,const float*y,const int*ix,Nd*q,int ml){
  int n=q->b-q->a; q->g=-1; double S=0; for(int i=q->a;i<q->b;i++)S+=y[ix[i]];
  q->v=S/n; if(n<2*ml)return; double par=S*S/n;
  for(int f=0;f<d;f++){ float hs[256]; int hc[256]; memset(hs,0,sizeof hs); memset(hc,0,sizeof hc); int lo=255,hi=0;
    for(int i=q->a;i<q->b;i++){int b=B[(size_t)ix[i]*d+f];hs[b]+=y[ix[i]];hc[b]++; if(b<lo)lo=b; if(b>hi)hi=b;}
    if(lo==hi)continue; double L=0;int nl=0;
    for(int b=lo;b<hi;b++){L+=hs[b];nl+=hc[b]; if(!hc[b])continue; int nr=n-nl; if(nl<ml||nr<ml)continue;
      double g=L*L/nl+(S-L)*(S-L)/nr-par; if(g>q->g){q->g=g;q->f=f;q->t=b;}} }
}
/* nodes: T*(2*mxl-1) rows of (feature,bin,left,right); val: same rows */
void fit(const u8*B,int n,int d,const float*y,int T,float lr,int mxl,int ml,int*nodes,float*val,float*base){
  int M=2*mxl-1; Nd*N=malloc((M+2)*sizeof(Nd)); int*ix=malloc(n*4),*tm=malloc(n*4),*lv=malloc((mxl+1)*4); float*r=malloc(n*4);
  double m=0; for(int i=0;i<n;i++)m+=y[i]; m/=n; *base=m; for(int i=0;i<n;i++)r[i]=y[i]-m;
  for(int t=0;t<T;t++){ for(int i=0;i<n;i++)ix[i]=i; int c=1,L=1; N[0].a=0;N[0].b=n;N[0].l=-1; best(B,d,r,ix,&N[0],ml); lv[0]=0;
    while(L<mxl){ int w=-1; float g=1e-9; for(int k=0;k<L;k++) if(N[lv[k]].g>g){g=N[lv[k]].g;w=k;} if(w<0)break; Nd*q=&N[lv[w]]; int p=q->a,z=0;
      for(int i=q->a;i<q->b;i++){ if(B[(size_t)ix[i]*d+q->f]<=q->t)ix[p++]=ix[i]; else tm[z++]=ix[i];} memcpy(ix+p,tm,z*4);
      N[c].a=q->a;N[c].b=p;N[c].l=-1;N[c+1].a=p;N[c+1].b=q->b;N[c+1].l=-1; best(B,d,r,ix,&N[c],ml); best(B,d,r,ix,&N[c+1],ml); q->l=c;q->r=c+1; lv[w]=c;lv[L++]=c+1; c+=2; }
    for(int k=0;k<c;k++){int*o=nodes+4*((size_t)t*M+k); o[0]=N[k].f;o[1]=N[k].t;o[2]=N[k].l;o[3]=N[k].l>=0?N[k].r:-1; val[(size_t)t*M+k]=lr*N[k].v;}
    for(int k=0;k<L;k++) for(int i=N[lv[k]].a;i<N[lv[k]].b;i++) r[ix[i]]-=lr*N[lv[k]].v; }
  free(N);free(ix);free(tm);free(lv);free(r);}
void pred(const u8*E,int ne,int d,int T,int mxl,const int*nodes,const float*val,float base,float*out){
  int M=2*mxl-1; for(int i=0;i<ne;i++)out[i]=base;
  for(int t=0;t<T;t++){const int*N=nodes+4*(size_t)t*M; const float*v=val+(size_t)t*M;
    for(int i=0;i<ne;i++){int k=0; const u8*e=E+(size_t)i*d; while(N[4*k+2]>=0)k=e[N[4*k]]<=N[4*k+1]?N[4*k+2]:N[4*k+3]; out[i]+=v[k];}}}
"""


def _load():
    so, c = os.path.join(HERE, "_trees.so"), os.path.join(HERE, "_trees.c")
    if not os.path.exists(so) or not os.path.exists(c) or open(c).read() != SRC:
        tmp = f"{c}.{os.getpid()}.c"
        open(tmp, "w").write(SRC)
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", tmp, "-o", f"{so}.{os.getpid()}"], check=True)
        os.replace(f"{so}.{os.getpid()}", so)
        os.replace(tmp, c)
    lib = ctypes.CDLL(so)
    P = lambda t: np.ctypeslib.ndpointer(t, flags="C")
    i, f = ctypes.c_int, ctypes.c_float
    lib.fit.argtypes = [P(np.uint8), i, i, P(np.float32), i, f, i, i, P(np.int32), P(np.float32), ctypes.POINTER(f)]
    lib.pred.argtypes = [P(np.uint8), i, i, i, i, P(np.int32), P(np.float32), f, P(np.float32)]
    return lib


_lib = _load()


class Bins:
    def __init__(self, X):
        q = np.linspace(0, 1, 257)[1:-1]
        self.e = [np.unique(np.quantile(X[:, j], q)) for j in range(X.shape[1])]

    def __call__(self, X):
        return np.ascontiguousarray(np.stack([np.searchsorted(e, X[:, j], "left") for j, e in enumerate(self.e)], 1).astype(np.uint8))


class Boost:
    """Least-squares gradient boosting on binned inputs."""

    def __init__(self, B, y, T=60, lr=0.1, leaves=8, ml=10):
        M = 2 * leaves - 1
        self.T, self.leaves = T, leaves
        self.nodes, self.val = np.full((T * M, 4), -1, np.int32), np.zeros(T * M, np.float32)
        b = ctypes.c_float()
        _lib.fit(np.ascontiguousarray(B), len(B), B.shape[1], np.ascontiguousarray(y, np.float32), T, lr, leaves, ml, self.nodes, self.val, ctypes.byref(b))
        self.base = b.value

    def __call__(self, E):
        out = np.zeros(len(E), np.float32)
        _lib.pred(np.ascontiguousarray(E), len(E), E.shape[1], self.T, self.leaves, self.nodes, self.val, self.base, out)
        return out.astype(float)
