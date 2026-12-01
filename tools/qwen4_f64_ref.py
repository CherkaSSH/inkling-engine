import sys, numpy as np
sys.path.insert(0,'/tmp/llama.cpp-qwen4exp/gguf-py')

import gguf
from gguf import quants
def W(name, rdr=None):
    t=(rdr or T)[name]; a=quants.dequantize(t.data, t.tensor_type); return np.asarray(a,dtype=np.float64).reshape(-1, int(t.shape[0]))
def ref(d,name,ne0):
    return np.fromfile(f'{d}/{name}.f32',dtype=np.float32).astype(np.float64).reshape(-1,ne0)

import sys
MODEL=sys.argv[1] if len(sys.argv)>1 else '/tmp/mq/micro-qwen4exp-realqsa-Q4_K_M.gguf'
rd=gguf.GGUFReader(MODEL); T={t.name:t for t in rd.tensors}
def f32(n):
    t=T[n]; return np.asarray(quants.dequantize(t.data,t.tensor_type),dtype=np.float64).reshape(-1)
sig=lambda x:1/(1+np.exp(-x)); silu=lambda x:x*sig(x); sp=lambda x: np.where(x>20,x,np.log1p(np.exp(np.minimum(x,20))))
f16=lambda x: x.astype(np.float16).astype(np.float64)

QA = len(sys.argv)>4 and sys.argv[4]=='q8'
def q8(x):
    if not QA: return x
    sh=x.shape; b=x.reshape(-1,32).astype(np.float32)
    d=(np.abs(b).max(1,keepdims=True)/np.float32(127)).astype(np.float32)
    idv=np.where(d>0,np.float32(1)/np.where(d>0,d,1),0).astype(np.float32)
    q=np.sign(b*idv)*np.floor(np.abs(b*idv)+0.5)
    return (q.astype(np.float64)*d.astype(np.float64)).reshape(sh)
class _QT:
    __array_ufunc__=None
    def __init__(s,w): s.w=w
    def __rmatmul__(s,x): return q8(x)@s.w
class _QW:
    def __init__(s,w): s.w=w
    @property
    def T(s): return _QT(s.w.T)
    def __getattr__(s,k): return getattr(s.w,k)
    def __getitem__(s,k): return s.w[k]
_W=W
def W(n): return _QW(_W(n))

E,HC,V,NL=768,4,32768,12; eps=1e-6
Hk,Hv,S=8,16,64; nh,nkv,D,nih,Di,KP,NROT,BASE=24,2,256,4,128,4,64,1e7
def rms(x,w=1.0,e=eps): return x/np.sqrt((x*x).mean(-1,keepdims=True)+e)*w
def rope(x,pos):
    h=NROT//2; i=np.arange(h); th=pos[:,None]*BASE**(-2*i/NROT)
    if x.ndim==3: th=th[:,None,:]
    c,s=np.cos(th),np.sin(th); y=x.copy()
    y[...,:h]=x[...,:h]*c-x[...,h:NROT]*s; y[...,h:NROT]=x[...,:h]*s+x[...,h:NROT]*c; return y
ids=[int(x) for x in open(sys.argv[2] if len(sys.argv)>2 else '/tmp/mq/p64.ids').read().split()]
Tn=len(ids); pos=np.arange(Tn,dtype=np.float64)
def mix(res,pre):
    xn=rms(res.reshape(Tn,HC,E),W(pre+'norm.weight').reshape(HC,E)).reshape(Tn,HC*E)
    lo=silu(xn@W(pre+'down.weight').T/HC); g=lo@W(pre+'up.weight').T
    m=(xn*sig(g)).reshape(Tn,HC,E).sum(1)/HC
    inj=xn@W(pre+'inject.weight').T if pre+'inject.weight' in T else None
    return m,inj
def comb(res,out,inj): return res+(out[:,None,:]*2*sig(inj/HC)[:,:,None]).reshape(Tn,HC*E)
emb=_W('token_embd.weight')[ids]
res=np.tile(emb,(1,HC))
for il in range(NL):
    b=f'blk.{il}.'
    if b+'ple_key.weight' in T:
        tab=_W('per_layer_token_embd.weight'); fl=rd.fields
        g_=lambda k: [int(v) for v in fl['qwen4exp.ple.'+k].contents()]
        mult,offs,voc=g_('layer_multipliers'),g_('head_offsets'),g_('head_vocab_sizes'); ng=3; hpn=8; eos=1
        pe=np.zeros((Tn,16*48))
        for i in range(Tn):
            ctx=[ids[i]]; cut=False
            for s_ in range(1,ng):
                tk=None if cut or i-s_<0 else ids[i-s_]
                cut=cut or tk is None or tk==eos; ctx.append(eos if cut else tk)
            for n in range(2,ng+1):
                mx=(ctx[0]*mult[0])&(2**64-1)
                for j in range(1,n): mx^=(ctx[j]*mult[j])&(2**64-1)
                for g in range(hpn):
                    h=(n-2)*hpn+g; pe[i,h*48:(h+1)*48]=tab[mx%voc[h]+offs[h]]
        key=rms((pe@W(b+'ple_key.weight').T).reshape(Tn,HC,E),f32(b+'ple_norm_key.weight').reshape(HC,E))
        val=pe@W(b+'ple_value.weight').T
        q=rms(res.reshape(Tn,HC,E),f32(b+'ple_norm_query.weight').reshape(HC,E))
        s=(key*q).sum(-1)/np.sqrt(E); gt=sig(np.sign(s)*np.sqrt(np.maximum(abs(s),1e-6)))
        gv=val[:,None,:]*gt[:,:,None]
        nm=rms(gv,f32(b+'ple_norm_conv.weight').reshape(HC,E)).reshape(Tn,HC*E)
        cw=f32(b+'ple_conv1d.weight').reshape(HC*E,4); H=9
        pad=np.vstack([np.zeros((H,HC*E)),nm]); co=np.zeros_like(nm)
        for k in range(4): co+=pad[H-(3-k)*3:H-(3-k)*3+Tn]*cw[:,k]
        res=res+gv.reshape(Tn,-1)+silu(co)
    m,inj=mix(res,b+'hc_attn_')
    if b+'ssm_a' in T:
        qkv=m@W(b+'attn_qkv.weight').T; z=m@W(b+'attn_gate.weight').T
        be=m@W(b+'ssm_beta.weight').T; al=m@W(b+'ssm_alpha.weight').T
        cw=f32(b+'ssm_conv1d.weight').reshape(-1,4); pad=np.vstack([np.zeros((3,qkv.shape[1])),qkv])
        cv=silu(sum(pad[k:k+Tn]*cw[:,k] for k in range(4)))
        qh=cv[:,:Hk*S].reshape(Tn,Hk,S); kh_=cv[:,Hk*S:2*Hk*S].reshape(Tn,Hk,S); vh=cv[:,2*Hk*S:].reshape(Tn,Hv,S)
        qh=qh/np.sqrt((qh*qh).sum(-1,keepdims=True)+eps); kh_=kh_/np.sqrt((kh_*kh_).sum(-1,keepdims=True)+eps)
        a=f32(b+'ssm_a'); dt=f32(b+'ssm_dt.bias'); beta=sig(be); gg=sp(al+dt)*a
        St=np.zeros((Hv,S,S)); o=np.zeros((Tn,Hv,S))
        for t in range(Tn):
            for h in range(Hv):
                kk=h%Hk; St[h]*=np.exp(gg[t,h]); d=(vh[t,h]-St[h].T@kh_[t,kk])*beta[t,h]
                St[h]+=np.outer(kh_[t,kk],d); o[t,h]=St[h].T@qh[t,kk]/np.sqrt(S)
        o=rms(o,f32(b+'ssm_norm.weight'))*sig(z.reshape(Tn,Hv,S))
        out=o.reshape(Tn,-1)@W(b+'ssm_out.weight').T
    else:
        qf=(m@W(b+'attn_q.weight').T).reshape(Tn,nh,2*D)
        k=f16(rope(rms((m@W(b+'attn_k.weight').T).reshape(Tn,nkv,D),f32(b+'attn_k_norm.weight')),pos))
        v=f16((m@W(b+'attn_v.weight').T).reshape(Tn,nkv,D))
        q=f16(rope(rms(qf[:,:,:D],f32(b+'attn_q_norm.weight')),pos)); gate=qf[:,:,D:]
        iq=rope(rms((m@W(b+'indexer.q_proj.weight').T).reshape(Tn,nih,Di),f32(b+'indexer.q_norm.weight')),pos)
        raw=f16(m@W(b+'indexer.k_proj.weight').T); nbk=Tn//KP
        pooled=f16(rope(rms(raw[:nbk*KP].reshape(nbk,KP,Di).mean(1),f32(b+'indexer.k_norm.weight'))[:,None,:],np.arange(nbk)*KP*1.0)[:,0,:])
        ao=np.zeros((Tn,nh,D))
        for t in range(Tn):
            nv=(t+1)//KP; cells=list(range(nv*KP,t+1))
            if nv:
                sc=np.maximum(np.einsum('hd,bd->hb',iq[t],pooled[:nv]),0).sum(0)/np.sqrt(Di)
                sel=np.arange(nv) if nv<=512 else np.argsort(-sc,kind='stable')[:512]
                for bb in sel: cells+=list(range(bb*KP,bb*KP+KP))
            cells=np.array(sorted(cells))
            for h in range(nh):
                kv_=h//(nh//nkv); s=k[cells,kv_]@q[t,h]/np.sqrt(D); p=np.exp(s-s.max()); p/=p.sum()
                ao[t,h]=(p@v[cells,kv_])*sig(gate[t,h])
        out=ao.reshape(Tn,-1)@W(b+'attn_output.weight').T
    res=comb(res,out,inj)
    m,inj=mix(res,b+'hc_ffn_')
    lg=m@_W(b+'ffn_gate_inp.weight').T; p=np.exp(lg-lg.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
    G=_W(b+'ffn_gate_exps.weight').reshape(8,256,E); U=_W(b+'ffn_up_exps.weight').reshape(8,256,E); Dn=_W(b+'ffn_down_exps.weight').reshape(8,E,256)
    out=np.zeros((Tn,E)); mq=q8(m)
    for t in range(Tn):
        top=np.argsort(-lg[t],kind='stable')[:2]; w=p[t,top]/p[t,top].sum()
        for e_,ww in zip(top,w): out[t]+=ww*(Dn[e_]@q8(silu(G[e_]@mq[t])*(U[e_]@mq[t])))
    sh=(silu(m@W(b+'ffn_gate_shexp.weight').T)*(m@W(b+'ffn_up_shexp.weight').T))@W(b+'ffn_down_shexp.weight').T
    out=out+sh*sig(m@f32(b+'ffn_gate_inp_shexp.weight'))[:,None]
    res=comb(res,out,inj)
m,_=mix(res,'output_hc_')
logits=m[-1]@W('output.weight').T
logits.astype(np.float32).tofile(sys.argv[3] if len(sys.argv)>3 else '/tmp/mq/f64_p64.f32')
print('done',logits[:4])
