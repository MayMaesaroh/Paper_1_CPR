"""Small finite verification study for the CPR constraint model.
Run with Python 3.12, NumPy 2.3.5, SciPy 1.17.0.
This is model verification, not an implementation or benchmark of selective CPR.
All monetary coefficients are synthetic units of IDR 1,000.
"""
from pathlib import Path
from itertools import product
from collections import defaultdict
from copy import deepcopy
import csv, json, platform, hashlib
import numpy as np
import scipy
from scipy.optimize import milp, Bounds, LinearConstraint

HERE=Path(__file__).resolve().parent
OUT=HERE/'verification'; OUT.mkdir(exist_ok=True)

def base():
    return dict(id='',family='',baseline=3,handling=1,
      orders=[dict(id='o1',demand={'p1':2},spec='A',deadline=10,price=100,shipping=5,
                   slots=[dict(id='s11',depart=5,arrive=8,cost=2),dict(id='s12',depart=9,arrive=12,cost=1)]),
              dict(id='o2',demand={'p1':1},spec='A',deadline=13,price=100,shipping=5,
                   slots=[dict(id='s21',depart=7,arrive=9,cost=2),dict(id='s22',depart=10,arrive=12,cost=1)])],
      batches=[dict(id='bB',merchant='B',sku='p1',spec='A',stock=3,reserved=0,ready=0,unitcost=2,weight=1,authorized=True),
               dict(id='bC',merchant='C',sku='p1',spec='A',stock=3,reserved=0,ready=0,unitcost=3,weight=1,authorized=True)],
      bookings=[dict(id='jB',merchant='B',depart=2,arrive=3,cap=3,fixed=4),dict(id='jC',merchant='C',depart=2,arrive=4,cap=3,fixed=5)],
      quota={'B|p1':3,'C|p1':3})

def build_cases():
    cases=[]
    for a,b,q,k,t in product([1,2,3],[0,1,2],[0,1,2],[1,2,3],[3,6,11]):
        s=base();s['id']=f'G{len(cases)+1:03}';s['family']='grid'
        s['batches'][0].update(stock=a,reserved=1);s['batches'][1]['stock']=b
        s['quota']['B|p1']=q;s['quota']['C|p1']=2
        s['bookings'][0].update(cap=k,arrive=t);cases.append(s)
    specs=[('T01','Zero deficit'),('T02','Protected reservations'),('T03','Specification mismatch'),
           ('T04','Late assistance'),('T05','Shared voluntary quota'),('T06','Shared booking capacity'),
           ('T07','Split eligible assistance'),('T08','Fixed activation cost'),('T09','Shared fixed charge'),
           ('T10','Two distinct SKUs'),('T11','Negative net additional cost'),
           ('T12','Two stage handling time'),('T13','Unauthorized assistance')]
    for cid,label in specs:
        s=base();s.update(id=cid,family='targeted',label=label)
        B,C=s['batches'];jB,jC=s['bookings']
        if cid=='T01':
            for o in s['orders']:o['demand']={'p1':0}
        if cid=='T02':B.update(stock=2,reserved=2);C['stock']=1
        if cid=='T03':B['spec']='B';C['stock']=1
        if cid=='T04':jB['arrive']=11;C['stock']=1
        if cid=='T05':s['quota'].update({'B|p1':1,'C|p1':1})
        if cid=='T06':jB['cap']=1;C['stock']=1
        if cid=='T07':B['stock']=1;C['stock']=2
        if cid=='T08':B['unitcost']=1;jB['fixed']=9;C['unitcost']=2;jC['fixed']=1
        if cid=='T09':C['stock']=0
        if cid=='T10':
            s['orders'][0]['demand']={'p1':1};s['orders'][1]['demand']={'p2':1}
            C.update(sku='p2',weight=2);s['quota']={'B|p1':3,'C|p2':3}
        if cid=='T11':s['baseline']=30
        if cid=='T12':jB['arrive']=4;s['handling']=2;C['stock']=0
        if cid=='T13':B['authorized']=False;C['stock']=1
        cases.append(s)
    return cases

def candidate_index(s):
    # The linear formulation prefilters only declared local eligibility.
    e=[]
    for oi,o in enumerate(s['orders']):
        for bi,b in enumerate(s['batches']):
            for ji,j in enumerate(s['bookings']):
                if (b['sku'] in o['demand'] and b['spec']==o['spec'] and b['authorized']
                  and j['merchant']==b['merchant'] and b['ready']<=j['depart']):
                    e.append((oi,bi,ji))
    return e

def solve_linear(s):
    e=candidate_index(s);ny=len(s['bookings']);nx=len(e)
    zs=[(oi,li) for oi,o in enumerate(s['orders']) for li in range(len(o['slots']))]
    n=nx+ny+len(zs);c=np.zeros(n);ub=np.ones(n);rows=[];lo=[];hi=[]
    def add(d,lower=-np.inf,upper=np.inf):
        a=np.zeros(n)
        for idx,v in d.items():a[idx]+=v
        rows.append(a);lo.append(lower);hi.append(upper)
    for k,(oi,bi,ji) in enumerate(e):
        b=s['batches'][bi];ub[k]=min(s['orders'][oi]['demand'][b['sku']],max(0,b['stock']-b['reserved']))
        c[k]=b['unitcost']
    for ji,j in enumerate(s['bookings']):c[nx+ji]=j['fixed']
    for zi,(oi,li) in enumerate(zs):
        slot=s['orders'][oi]['slots'][li];c[nx+ny+zi]=slot['cost']
        if slot['arrive']>s['orders'][oi]['deadline']:ub[nx+ny+zi]=0
    for oi,o in enumerate(s['orders']):
        for sku,q in o['demand'].items():
            add({k:1 for k,(oo,bi,j) in enumerate(e) if oo==oi and s['batches'][bi]['sku']==sku},q,q)
        add({nx+ny+z:1 for z,(oo,l) in enumerate(zs) if oo==oi},1,1)
    for bi,b in enumerate(s['batches']):
        add({k:1 for k,(o,bb,j) in enumerate(e) if bb==bi},upper=max(0,b['stock']-b['reserved']))
    for key,q in s['quota'].items():
        add({k:1 for k,(o,bi,j) in enumerate(e) if s['batches'][bi]['merchant']+'|'+s['batches'][bi]['sku']==key},upper=q)
    for ji,j in enumerate(s['bookings']):
        d={k:s['batches'][bi]['weight'] for k,(o,bi,jj) in enumerate(e) if jj==ji};d[nx+ji]=-j['cap'];add(d,upper=0)
        d={k:-1 for k,(o,b,jj) in enumerate(e) if jj==ji};d[nx+ji]=1;add(d,upper=0)
    for k,(oi,bi,ji) in enumerate(e):
        M=ub[k];d={k:1}
        for z,(oo,li) in enumerate(zs):
            if oo==oi and s['bookings'][ji]['arrive']+s['handling']<=s['orders'][oi]['slots'][li]['depart']:
                d[nx+ny+z]=-M
        add(d,upper=0)
    r=milp(c,integrality=np.ones(n),bounds=Bounds(np.zeros(n),ub),constraints=LinearConstraint(np.array(rows),np.array(lo),np.array(hi)),options={'time_limit':30.0,'mip_rel_gap':0.0,'presolve':True})
    if r.status==2:return dict(status='INFEASIBLE',gross=None,net=None,validator=True)
    if r.status!=0:return dict(status='UNKNOWN',gross=None,net=None,validator=False,message=r.message)
    rounded=np.rint(r.x)
    if np.max(np.abs(r.x-rounded))>1e-7:raise ValueError('Non-integral witness')
    alloc={key:int(rounded[k]) for k,key in enumerate(e)}
    slots={oi:li for z,(oi,li) in enumerate(zs) if rounded[nx+ny+z]==1}
    plan={'alloc':alloc,'slots':slots,'prices':{i:o['price'] for i,o in enumerate(s['orders'])},'shipping':{i:o['shipping'] for i,o in enumerate(s['orders'])}}
    ok,gross=validate(s,plan)
    if not ok or abs(gross-r.fun)>1e-6:raise ValueError('Independent witness validation failed '+s['id'])
    return dict(status='OPTIMAL',gross=gross,net=gross-s['baseline'],validator=ok,plan=plan)

def validate(s,p):
    # Direct business-rule checks, independent from the MILP matrix.
    used=defaultdict(int);stock=defaultdict(int);quota=defaultdict(int);totals=defaultdict(int);cost=0
    if set(p['slots'])!=set(range(len(s['orders']))):return False,None
    for oi,o in enumerate(s['orders']):
        if p['prices'].get(oi)!=o['price'] or p['shipping'].get(oi)!=o['shipping']:return False,None
        li=p['slots'][oi]
        if not isinstance(li,int) or not 0<=li<len(o['slots']):return False,None
        slot=o['slots'][li]
        if slot['arrive']>o['deadline']:return False,None
        cost+=slot['cost']
    for (oi,bi,ji),q in p['alloc'].items():
        if not isinstance(q,int) or q<0:return False,None
        if q==0:continue
        o=s['orders'][oi];b=s['batches'][bi];j=s['bookings'][ji];slot=o['slots'][p['slots'][oi]]
        if (b['sku'] not in o['demand'] or not b['authorized'] or b['spec']!=o['spec'] or b['merchant']!=j['merchant']
            or b['ready']>j['depart'] or j['arrive']+s['handling']>slot['depart']):return False,None
        stock[bi]+=q;quota[b['merchant']+'|'+b['sku']]+=q;used[ji]+=q*b['weight'];totals[oi,b['sku']]+=q;cost+=q*b['unitcost']
    for oi,o in enumerate(s['orders']):
        for sku,q in o['demand'].items():
            if totals[oi,sku]!=q:return False,None
    for bi,q in stock.items():
        if q>max(0,s['batches'][bi]['stock']-s['batches'][bi]['reserved']):return False,None
    for key,q in quota.items():
        if q>s['quota'].get(key,0):return False,None
    for ji,q in used.items():
        if q>s['bookings'][ji]['cap']:return False,None
        cost+=s['bookings'][ji]['fixed']
    return True,cost

def enum_oracle(s):
    # Enumerate complete declared domains, including ineligible allocations;
    # the direct validator decides eligibility, sharing, timing and cost.
    keys=[];domains=[]
    for oi,o in enumerate(s['orders']):
        for bi,b in enumerate(s['batches']):
            for ji,j in enumerate(s['bookings']):
                # Only matching SKU and merchant are structural index definitions.
                if b['sku'] in o['demand'] and b['merchant']==j['merchant']:
                    keys.append((oi,bi,ji));domains.append(range(o['demand'][b['sku']]+1))
    best=None;checked=0;feasible=0
    for values in product(*domains):
        alloc=dict(zip(keys,values))
        # Demand equalities are a safe enumeration filter only.
        if any(sum(v for (oo,bi,j),v in alloc.items() if oo==oi and s['batches'][bi]['sku']==sku)!=q for oi,o in enumerate(s['orders']) for sku,q in o['demand'].items()):continue
        for ss in product(*(range(len(o['slots'])) for o in s['orders'])):
            checked+=1
            p=dict(alloc=alloc,slots=dict(enumerate(ss)),prices={i:o['price'] for i,o in enumerate(s['orders'])},shipping={i:o['shipping'] for i,o in enumerate(s['orders'])})
            ok,cost=validate(s,p)
            if ok:feasible+=1;best=cost if best is None else min(best,cost)
    return dict(status='INFEASIBLE' if best is None else 'OPTIMAL',gross=best,checked=checked,feasible=feasible)

def main():
    cases=build_cases();results=[];mutation=[]
    expected={'T01':True,'T02':False,'T03':False,'T04':False,'T05':False,'T06':False,'T07':True,'T08':True,'T09':True,'T10':True,'T11':True,'T12':False,'T13':False}
    for s in cases:
        m=solve_linear(s);o=enum_oracle(s)
        assert m['status']==o['status'] and m['gross']==o['gross'],(s['id'],m,o)
        if s['id'] in expected:assert (m['status']=='OPTIMAL')==expected[s['id']],s['id']
        results.append(dict(id=s['id'],family=s['family'],label=s.get('label',''),status=m['status'],gross=m['gross'],baseline=s['baseline'],net=m['net'],oracle_status=o['status'],oracle_gross=o['gross'],enumerated_candidates=o['checked'],feasible_candidates=o['feasible'],agreement=True,valid_witness=m['validator']))
        if m.get('plan'):
            for field in ['prices','shipping']:
                p=deepcopy(m['plan']);p[field][0]+=1
                rejected=not validate(s,p)[0];assert rejected
                mutation.append(dict(id=s['id'],field=field,rejected=rejected))
    for filename,data in [('cases.json',cases),('results.json',results),('mutation_checks.json',mutation)]:
        (OUT/filename).write_text(json.dumps(data,indent=2))
    for filename,data in [('results.csv',results),('mutation_checks.csv',mutation)]:
        with (OUT/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    from scipy.optimize._highspy import _core
    meta=dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,highs='.'.join(str(getattr(_core,'HIGHS_VERSION_'+x)) for x in ['MAJOR','MINOR','PATCH']),platform=platform.platform(),monetary_unit='synthetic IDR 1000',study='finite model verification only',grid_cases=243,targeted_cases=13,total=len(cases),feasible=sum(r['status']=='OPTIMAL' for r in results),infeasible=sum(r['status']=='INFEASIBLE' for r in results),unknown=sum(r['status']=='UNKNOWN' for r in results),agreement=sum(r['agreement'] for r in results),mutations_rejected=sum(m['rejected'] for m in mutation),mutations_total=len(mutation),enumerated_candidates=sum(r['enumerated_candidates'] for r in results),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
    for r in results[-13:]:print(r['id'],r['label'],r['status'],r['gross'],r['net'])
if __name__=='__main__':main()
