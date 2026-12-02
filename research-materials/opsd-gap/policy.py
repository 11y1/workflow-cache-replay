"""Compile the two cost policies for the four neighbour observations."""
from functools import lru_cache
from itertools import permutations, product
from time import perf_counter

EMPTY=(-1,)*4

class Gap:
    def __init__(self, size):
        self.size=size
        self.worlds=tuple(product(range(size+1),repeat=4))
        self.answers={}
        for w in self.worlds:
            a,b,c,d=w
            left=b or (size+a if a else 0)
            right=c or (size+d if d else 0)
            self.answers[w]=(-left,right) if left and right and left+right<=2*size+1 else ()
        self.windows={}
        for i in range(4):
            direction=-1 if i<2 else 1
            offset=size if i in (0,3) else 0
            self.windows[i]=tuple(direction*(offset+j) for j in range(1,size+1))

    @lru_cache(None)
    def compatible(self,state):
        return tuple(product(*(range(self.size+1) if v<0 else (v,) for v in state)))

    @lru_cache(None)
    def result(self,state):
        outcomes={self.answers[w] for w in self.compatible(state)}
        return next(iter(outcomes)) if len(outcomes)==1 else None

    @lru_cache(None)
    def relevant(self,state):
        out=[]
        for i,x in enumerate(state):
            if x>=0:continue
            if any(self.answers[w]!=self.answers[setbit(w,i,0)] for w in self.compatible(state)):
                out.append(i)
        return tuple(out)

def setbit(state, idx, value):
    return state[:idx]+(int(value),)+state[idx+1:]

def tag(state):
    return "".join("u" if b<0 else str(b) for b in state)

def compile_tables(model, weights, prices, allow_range):
    """Costs include acquisition and independent replay. Every availability pattern remains possible."""
    masses=dict(zip(model.worlds,weights))
    @lru_cache(None)
    def branches(state,i):
        ws=model.compatible(state); total=sum(masses[w] for w in ws)
        prob=[0]*(model.size+1)
        for w in ws: prob[w[i]]+=masses[w]
        return tuple((n,v/total) for n,v in enumerate(prob))
    def solve(order):
        table={}
        @lru_cache(None)
        def visit(state):
            if model.result(state) is not None:
                return 0.
            enabled=model.relevant(state)
            remaining=[i for i,b in enumerate(state) if b<0]
            # A completion reads every remaining individual observation in a fixed loop.
            alternatives=[(sum(prices["point"][i] for i in remaining),"scan")]
            if allow_range:
                alternatives.append((prices["range"],"window"))
            choices=enabled if order is None else (next(i for i in order if i in enabled),)
            for i in choices:
                value=prices["point"][i]+sum(p*visit(setbit(state,i,v)) for v,p in branches(state,i))
                alternatives.append((value,str(i)))
            best,choice=min(alternatives)
            table[tag(state)]=choice
            return best
        return visit(EMPTY),table
    start=perf_counter()
    adaptive_cost,adaptive=solve(None)
    adaptive_setup=perf_counter()-start
    start=perf_counter()
    candidates=[]
    for order in permutations(range(4)):
        value,table=solve(order)
        candidates.append((value,order,table))
    fixed_cost,order,fixed=min(candidates,key=lambda x:(x[0],x[1]))
    return dict(adaptive=adaptive,fixed=fixed,order=order,adaptive_model_cost=adaptive_cost,
                fixed_model_cost=fixed_cost,orders_examined=24,
                adaptive_setup_s=adaptive_setup,fixed_setup_s=perf_counter()-start)
