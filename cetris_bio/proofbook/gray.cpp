// SPDX-License-Identifier: 0BSD
// All orders up to simultaneous reversal. Independent of variable elimination.
// Postorder input uses leaves 0..n-1 and internal nodes n..2*n-2.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>
using namespace std;
#ifdef NDEBUG
#error Assertions are required.
#endif
using U = uint64_t;
struct Vertex { U a,b; };
vector<Vertex> tree(int n) {
    vector<U> a;
    for (int i=0;i<n;i++) a.push_back(U{1}<<i);
    vector<Vertex> out;
    for(int k=0;k<n-1;k++){
        int i,j;
        assert(cin>>i>>j);
        assert(i>=0 && i<n+k && j>=0 && j<n+k && !(a[i]&a[j]));
        out.push_back(Vertex{a[i],a[j]});
        a.push_back(a[i]|a[j]);
    }
    assert(a.back()==(U{1}<<n)-1);
    return out;
}
int main(){
    int n;
    while(cin>>n){
        assert(n>=3&&n<=32);
        auto l=tree(n),r=tree(n);
        const int m=n-1;
        vector<vector<pair<int,int>>> changes(m);
        array<int,32> h{};
        int pairs=0;
        auto count=[](U v){return __builtin_popcountll(v);};
        for(int i=0;i<m;i++)for(int j=0;j<m;j++){
            const auto [a,b]=l[i];const auto [c,d]=r[j];
            int u=count(a&c)*count(b&d),v=count(a&d)*count(b&c);
            pairs+=u+v;
            int z=u-v;
            if(z)changes[i].push_back({j,-2*z});
            h[j]+=z;
        }
        assert(pairs==n*(n-1)/2);
        // Bit zero changes most often. Fix the most expensive bit positive.
        stable_sort(changes.begin(),changes.end(),[](const auto& a,const auto& b){return a.size()<b.size();});
        int score=0,zero=0;
        for(int j=0;j<m;j++){score+=abs(h[j]);zero+=(h[j]==0);}
        int best=score;
        U ways=U{1}<<zero, stop=U{1}<<(m-1),mask=0;
        for(U k=1;k<stop;k++){
            int bit=__builtin_ctzll(k);
            int s=1-2*int((mask>>bit)&1);
            mask^=U{1}<<bit;
            for(auto [j,w]:changes[bit]){
                int old=h[j],v=old+s*w;
                score+=abs(v)-abs(old);
                zero+=int(v==0)-int(old==0);
                h[j]=v;
            }
            if(score>=best){
                if(score>best){best=score;ways=0;}
                ways+=U{1}<<zero;
            }
        }
        assert((pairs-best)%2==0);
        // Each free zero field gives two choices. Restore simultaneous reversal.
        cout<<n<<" "<<stop<<" "<<(pairs-best)/2<<" "<<2*ways<<endl;
    }
}
