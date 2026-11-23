import struct, sys, collections
T={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def parse(path, maxarr=8):
    f=open(path,'rb')
    def r(fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
    def s(): n=r('Q'); return f.read(n).decode('utf8','replace')
    assert f.read(4)==b'GGUF'
    ver=r('I'); nt=r('Q'); nkv=r('Q')
    def val(t):
        if t in T: return r(T[t])
        if t==8: return s()
        if t==9:
            at=r('I'); n=r('Q')
            if at in T and n>maxarr:
                f.seek(struct.calcsize(T[at])*n,1); return f'<arr {at} x{n}>'
            vals=[val(at) for _ in range(n)]
            return vals if n<=maxarr else f'<arr x{n}> first={vals[:5]}'
    kv={}
    for _ in range(nkv):
        k=s(); t=r('I'); kv[k]=val(t)
    tens=[]
    for _ in range(nt):
        name=s(); nd=r('I'); dims=[r('Q') for _ in range(nd)]; tt=r('I'); off=r('Q')
        tens.append((name,dims,tt,off))
    return ver,kv,tens,f.tell()
if __name__=='__main__':
    ver,kv,tens,hdr=parse(sys.argv[1])
    for k,v in kv.items():
        if 'chat_template' in k: print(k, '<len',len(v),'>'); continue
        print(k,'=',v if not isinstance(v,str) or len(v)<300 else v[:300])
    print('ntensors',len(tens),'hdr',hdr)
    seen=set()
    for n,d,t,o in tens:
        import re
        key=re.sub(r'blk\.\d+\.','blk.N.',n)
        if key in seen and 'blk.N' in key: continue
        seen.add(key); print(n,d,t)
    c=collections.Counter(t for _,_,t,_ in tens); print(c)
