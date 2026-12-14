"""Independent finite checks for the two-statistic upper bound. No floating-point comparisons."""
from itertools import product
from math import comb
from fractions import Fraction as Q

def med2(a):
    return a[len(a)//2]+a[(len(a)-1)//2]

def local(stop):
    checks=wrong=0
    for n in range(2,stop+1):
        for word in product(range(3),repeat=n):
            x=[];y=[];outside=[]
            for j,t in enumerate(word):
                (x,y,outside)[t].append(j)
            a,b=len(x),len(y)
            if not a or not b or med2(x)>=med2(y):continue
            checks+=1
            count=sum(i<j for i in x for j in y)
            margin=a*b-2*count
            assert 4*count>=a*b
            s=a+b;net=0;u=v=0
            for t in word:
                u+=t==0
                v+=t==1
                diff=u*b-v*a
                assert a*b+2*diff<=4*count
                if t==2:net+=diff
            mean=a*sum(y)-b*sum(x)
            assert 2*mean==-s*margin+2*net
            if margin>0 and mean>0:
                wrong+=1
                assert margin*(2*n-s)<a*b*(n-s)
    print('Checked',checks,'strictly median-ordered pairs of rank subsets, including',wrong,'wrong strict agreements.')
    assert wrong>0

def global_check():
    for k in range(100):
        for j in range(k+1):
            assert comb(k+2,j+1)<=(k+2)*comb(k,j)
    # Dynamic program maximizes the proposed envelope over all binary tree shapes of size n.
    for n in range(2,47):
        dp=[Q(0),Q(0)]
        for s in range(2,n+1):
            dp.append(max(dp[a]+dp[s-a]+Q(a*(s-a)*(n-s),2*n-s) for a in range(1,s)))
        # Summing only the first 32 terms for 1/(2-x) gives an upper bound.
        ub=Q(n*(n-1),2)-sum(Q(n**(k+2)-n,(k+2)*n**k*2**(k+1)) for k in range(32))
        assert 0<=dp[n]<=ub
    # log(2) = 2 atanh(1/3). Bracket the tail by a geometric series.
    lo=sum(Q(2,(2*j+1)*3**(2*j+1)) for j in range(32))
    hi=lo+Q(9,4*65*3**65)
    assert Q(113705638880,10**12)<Q(3,2)-2*hi<Q(3,2)-2*lo<Q(113705638881,10**12)
    print('Checked split coefficients through degree 99 and shape envelopes through 46 leaves.')

def limits():
    # Realize the sharp local bound at nine fractions of the total rank set.
    for i in range(1,10):
        n=200000
        a=b=i*10000
        cap=Q(n-2*a,2*n-2*a)
        k=int(b*cap)-2
        j=a//2+1
        u=n-a-b
        x=list(range(k,k+j))+list(range(k+j+u+b-k,n))
        y=list(range(k))+list(range(k+j+u,k+j+u+b-k))
        assert len(x)==a and len(y)==b and med2(x)<med2(y) and sum(x)<sum(y)
        delta=1-2*Q(j*(b-k),a*b)
        assert 0<delta<cap and cap-delta<Q(1,1500)
    print('Checked near-sharp local examples at nine relative sizes.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    local(12)
    global_check()
    limits()
