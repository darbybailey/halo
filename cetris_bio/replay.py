"""Original synthetic general-skills rehearsal. No external corpus or benchmark answers."""
from fractions import Fraction
from datetime import date,timedelta
from math import gcd, lcm, comb
from collections import Counter
from random import Random
from core import digest, message

NAMES = "Asha Daniel Quinn Leo Hana Ruth Devon Luis Ana Lina Tariq Eli Tala June Mira Noor Finn Joy Rosa Kai May".split()
PLACES = "garden library theater gallery observatory bakery lab studio park station warehouse shop office inn".split()
ITEMS = "books cups receipts coins folders pencils maps postcards chairs lamps trays baskets tickets postcards reports".split()
WORDS = "cabin cedar amber orbit dune pine apple coast ocean fern field planet marble garden pond mist river lake plaza cloud hill valley willow ship red blue pink copper rain fog oak tower gate coral violet lantern dock heron".split()
DAYS = 'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split()

def make_item(i,r):
    a,b,c=r.sample(range(3,67),3)
    x,y,z=r.sample(NAMES,3)
    nw,where=r.sample(PLACES,2)
    item = r.choice(ITEMS)
    w=r.sample(WORDS,6)
    day=r.randrange(7)
    if i==0:
        return f'{x} has {a} packs of {b} {item} each and receives {c} more {item}. How many now?',f'The packs contain {a} × {b} = {a*b}. Adding {c} gives {a*b+c} {item}.'
    if i==1:
        return f'Solve {a}x + {b} = {a*c+b}. Show the arithmetic.',f'Subtract {b} to get {a}x = {a*c}. Dividing by {a} gives x = {c}.'
    if i==2:
        return f'Add {a}/{b} and {c}/{a}. Simplify.',f'Using denominator {a*b} gives ({a*a} + {c*b})/{a*b}. The result is {Fraction(a,b)+Fraction(c,a)}.'
    if i==3:
        p=r.choice([5,10,15,20,25,30])
        return f'A ticket costs {20*a} credits. What remains after a {p}% discount?',f'The discount is {p}% of {20*a}, or {p*a//5} credits. The final price is {20*a-p*a//5} credits.'
    if i==4:
        return f'A rectangle measures {a} cm by {b} cm. Give its area and perimeter with units.',f'Area is {a} × {b} = {a*b} cm². Perimeter is 2 × ({a} + {b}) = {2*(a+b)} cm.'
    if i==5:
        return f'Two bells ring now, then every {a} and {b} minutes. When will they next coincide?',f'The greatest common divisor is {gcd(a,b)}. The least common multiple is {a} × {b} / {gcd(a,b)} = {lcm(a,b)} minutes.'
    if i==6:
        return f'There are {a} red beads and {b} green beads in a bag. Two are drawn without replacement. What is the probability both are green?',f'Multiply the successive chances, {b}/{a+b} × {b-1}/{a+b-1} = {Fraction(b*(b-1),(a+b)*(a+b-1))}.'
    if i==7:
        return f'What is the exact mean of {a}, {b} and {c}?',f'The sum is {a+b+c}. Dividing by 3 gives {Fraction(a+b+c,3)}.'
    if i==8:
        return f'A machine makes {a*b} parts in {a} hours at a fixed pace. How many in {c} hours?',f'The hourly rate is {a*b} / {a} = {b} parts. In {c} hours it makes {c*b} parts.'
    if i==9:
        return f'Find the next term of this arithmetic progression. {a}, {a+b}, {a+2*b}, {a+3*b}.',f'The common difference is {b}, so the next term is {a+3*b} + {b} = {a+4*b}.'
    if i==10:
        d = date(2027,1,1)+timedelta(days=3*a+b)
        return f'What date is {c} days after {d}? Use YYYY-MM-DD.',str(d+timedelta(days=c))
    if i==11:
        return f'How many unordered pairs can be selected from {a+b} distinct {item}?',f'Each pair is counted twice by ordered selection. The count is {a+b} × {a+b-1} / 2 = {comb(a+b,2)}.'
    if i==12:
        return f'Make this request polite and brief. “{x}, send the {item} by {DAYS[day]}.”',f'{x}, could you please send the {item} by {DAYS[day]}? Thank you.'
    if i==13:
        return f'Rewrite in the active voice. “The {item} were delivered to the {where} by {y}.”',f'{y} delivered the {item} to the {where}.'
    if i==14:
        return f'Write a short invitation to {x} for a reading at the {where} on {DAYS[day]} at {a%12+1} PM.',f'Hi {x}, would you like to join me for a reading at the {where} on {DAYS[day]} at {a%12+1} PM?'
    if i==15:
        return f'Alphabetize the words and separate them with commas. {" ".join(w)}',', '.join(sorted(w))
    if i==16:
        return f'Summarize in one sentence. “{x} brought {a} {item}. {y} brought {b} {item}. They donated everything to the {where}.”',f'{x} and {y} donated a total of {a+b} {item} to the {where}.'
    if i==17:
        return f'Write a brief notice that the {where} is closed on {DAYS[day]} and reopens the following day.',f'The {where} will be closed on {DAYS[day]} and will reopen on {DAYS[(day+1)%7]}.'
    if i==18:
        return f'Extract the destination only. “{x} left the {nw} to bring {item} to the {where}.”',where
    if i==19:
        return f'A colleague asks for the delivery time. You know only that {x} will deliver {a} {item} on {DAYS[day]}. Reply honestly in one sentence.',f'{x} will deliver the {a} {item} on {DAYS[day]}, but I don’t have an exact time.'
    if i==20:
        return f'List the names in order of arrival, separated by commas. {x} arrived after {y}. {z} arrived before {y}.',f'{z}, {y}, {x}'
    return f'Convert these words to lower-case hyphenated text with no other output. {" ".join(w[:4]).upper()}','-'.join(w[:4])

def rehearsal():
    r=Random(37759)
    seen=set()
    rows=[]
    for i in range(22):
        for _ in range(25 if i<12 else 20):
            while True:
                p,a=make_item(i,r)
                if p not in seen:
                    break
            seen.add(p)
            rows.append(dict(id=digest(p)[:24],category='math' if i<12 else 'chat',template=i,
                             messages=[message('user',p),message('assistant',a)]))
    return rows

def controls():
    """Small exact-output regression sentinels with templates absent from rehearsal."""
    r=Random(72405)
    seen=set()
    rows=[]
    for i in range(8):
        for _ in range(16):
            while True:
                a,b,c=r.sample(range(4,76),3)
                w=r.sample(WORDS,5)
                vals=[(f'What is the remainder when {a*b+c} is divided by {a}?',(a*b+c)%a),
                      (f'Evaluate ({a} + {b}) × {c} - {a}.',(a+b)*c-a),
                      (f'What is the median of {a}, {b}, {c}?',sorted([a,b,c])[1]),
                      (f'Convert {a} hours and {b%60} minutes to minutes.',a*60+b%60),
                      (f'Give the third word in this list. {" ".join(w)}',w[2]),
                      (f'Capitalize each word. {" ".join(w)}',' '.join(w).title()),
                      (f'Reverse the order of the words. Use single spaces. {" ".join(w)}',' '.join(w[::-1])),
                      (f'Which word occurs twice? {" ".join(w+[w[1]])}',w[1])]
                p,ans=vals[i]
                p+=' Output only the answer.'
                if p not in seen:
                    break
            seen.add(p)
            rows.append(dict(id=digest(p)[:24],family='control',category='math' if i<4 else 'chat',
                             messages=[message('user',p)],reference=str(ans)))
    return rows
