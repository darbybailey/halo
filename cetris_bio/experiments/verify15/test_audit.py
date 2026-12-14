"""CPU tests for objective, grammar, contamination, tied choices and composed certificates."""
import unittest, random
import audit, build, core, challenge, sweep, compose

class TestOrientation(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(build.validate(),dict(train=54,dev=12,test=20))
        dev,test,train=[{k['id'] for k in build.cases(s)} for s in ('dev','test','train')]
        hard={k['id'] for k in challenge.counterexamples()}
        self.assertEqual(len(hard),96)
        self.assertFalse(hard&(dev|test|train))
        self.assertFalse(dev&test or dev&train or test&train)
        self.assertEqual(audit.baseline(list(challenge.counterexamples()))['median']['optimal'],0)

    def test_masks(self):
        for k in build.cases('dev'):
            best,target,costs=audit.key(k['tree'])
            for i,c in enumerate(costs):
                row=audit.assess(k,build.symbols(i,k['n']-1))
                self.assertEqual(row['optimal'],int(c==best))
                self.assertEqual(row['canonical'],int(i==target))
                self.assertEqual(row['excess_valid'],c-best)
            for bad in ('', 'K', 'K F!','x '+'K '*(k['n']-2),'K '*k['n'],'F '*k['n']+'OTHER'):
                self.assertEqual(audit.assess(k,bad)['valid'],0)

    def test_order(self):
        keys=list(build.cases('dev'))
        answers=[dict(id=k['id']+'-'+mode,output=build.symbols(k['mask'],k['n']-1)) for k in keys for mode in build.MODES]
        self.assertEqual(audit.totals(audit.collect(keys,answers))['comparison']['optimal'],128)
        for wrong in (answers[:-1],answers+[answers[-1]],answers[::-1],[answers[1]]+answers[1:]):
            with self.assertRaises(ValueError):audit.collect(keys,wrong)

    def test_joint(self):
        self.assertEqual(sweep.audit(sweep.fixtures('exact'))['counts']['exact'],64)
        self.assertLess(sweep.audit(sweep.fixtures('constant'))['counts']['exact'],64)
        for a,b,q in sweep.problem_set():
            self.assertIn(core.shape(b),{core.shape(t) for t in build.pools(len(core.layout(b)))['test']})
            with self.assertRaises(ValueError):compose.shortlist(a,b,[])
            left=core.layout(a,1)
            ranked=compose.reduce_right(b,left)
            for j in (0,1,2,3):
                self.assertEqual(core.count(left,core.layout(b,j)),
                    core.count(''.join(sorted(left)),core.layout(ranked,j)))

if __name__=='__main__':unittest.main()
