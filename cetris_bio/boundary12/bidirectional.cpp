// For every crossing permutation, enumerate both plane trees that are locally optimal
// and defeated by strict agreement of the mean and median at some node on EACH side.
// A putative optimum is then checked against every flip set on each side separately.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <cassert>
using namespace std;
constexpr int N=13;
int n,st[N+1],enc[1<<N],med[1<<N],tot[1<<N];
using P=array<int,N>;
struct Rule {uint8_t opt,excess; int8_t local;};
vector<Rule> rule;
int card(int k){return __builtin_popcount(unsigned(k));}
void init(){
 st[0]=1;for(int i=1;i<=n;i++)st[i]=3*st[i-1];
 rule.resize(st[n]);
 for(int a=1;a<(1<<n);a++){
   int b=a-1;b&=a;int z=__builtin_ctz(a);
   enc[a]=enc[b]+st[z];tot[a]=tot[b]+z;
   int u=a;for(int i=0;i<(card(a)-1)/2;i++)u&=u-1;
   med[a]=__builtin_ctz(u)+__builtin_ctz(card(a)%2?u:u&(u-1));
 }
 for(int a=1;a<(1<<n);a++)
  for(int c=((1<<n)-1)^a,b=c;b;b=(b-1)&c){
   int x=0;for(int u=a;u;u&=u-1)x+=card(((u&-u)-1)&b);
   int y=card(a)*card(b)-x;
   int d=med[a]-med[b],e=tot[a]*card(b)-tot[b]*card(a);
   int k=min(x,y),v=d*e>0?(d>0?y:x):k;
   rule[enc[a]+2*enc[b]]={(uint8_t)k,(uint8_t)(v-k),(int8_t)(x<=y)};
  }
}
struct Node {int l,m,h;};
struct Tree { Node a[N]; int t=0;bool bad=false;
  string repr(int l,int h,const P& p)const{
    if(h==l+1)return to_string(p[l]);
    for(int i=0;i<t;i++)if(a[i].l==l&&a[i].h==h){
      int m=a[i].m;return "("+repr(l,m,p)+","+repr(m,h,p)+")";
    }
    throw 1;
  }
};
struct DP{
 int s[N+1];int ok[N+1][N+1]{};vector<Tree> trees[N+1][N+1];
 // 0 impossible, 1 locally optimal subtree exists, 2 also admits a strict error.
 bool possible(const P& p){
  s[0]=0;for(int i=0;i<n;i++)s[i+1]=s[i]+st[p[i]];
  for(int l=n-1;l>=0;l--){
   ok[l][l+1]=1;
   for(int h=l+2;h<=n;h++){
    int z=0;
    for(int m=l+1;m<h;m++)if(ok[l][m]&&ok[m][h]){
      Rule v=rule[2*s[h]-s[m]-s[l]];if(!v.local)continue;
      z=max(z,v.excess?2:max(ok[l][m],ok[m][h]));
      if(z==2)break;
    }
    ok[l][h]=z;
   }
  }
  return ok[0][n]==2;
 }
 void materialize(){
  for(int l=n-1;l>=0;l--){
   trees[l][l+1].resize(1);
   for(int h=l+2;h<=n;h++){
    auto& dest=trees[l][h];dest.clear();
    for(int m=l+1;m<h;m++)if(ok[l][m]&&ok[m][h]){
     Rule v=rule[2*s[h]-s[m]-s[l]];if(!v.local)continue;
     for(auto& x:trees[l][m])for(auto& y:trees[m][h]){
      bool failure=x.bad||y.bad||v.excess;
      if(!l&&h==n&&!failure)continue;
      Tree k=x;k.bad=failure;
      for(int i=0;i<y.t;i++)k.a[k.t++]=y.a[i];
      k.a[k.t++]={l,m,h};dest.push_back(k);
     }
    }
   }
  }
  assert(!trees[0][n].empty());
 }
};
vector<int> flips;
bool rescued(const Tree& a,const Tree& b,const P& p,int cost,int& best){
 best=999;
 for(int k:flips){
   P x=p;
   for(int u=k;u;u&=u-1){
    Node r=a.a[__builtin_ctz(u)];
    rotate(x.begin()+r.l,x.begin()+r.m,x.begin()+r.h);
   }
   int s[N+1];s[0]=0;
   for(int i=0;i<n;i++)s[x[i]+1]=st[i];
   for(int i=1;i<=n;i++)s[i]+=s[i-1];
   int z=0,d=0;
   for(int i=0;i<b.t;i++){
    Node v=b.a[i];
    Rule r=rule[2*s[v.h]-s[v.m]-s[v.l]];
    z+=r.opt;d+=r.excess;
   }
   if(z<cost || z+d==cost)return true;
   best=min(best,z+d);
 }
 return false;
}
int main(int argc,char**argv){
 if(argc!=4)return 1;
 n=stoi(argv[1]);int part=stoi(argv[2]),parts=stoi(argv[3]);
 if(n<2||n>N||parts<1||parts>n||part<0||part>=parts)return 2;
 init();DP a,b;
 for(int k=0;k<(1<<(n-2));k++)flips.push_back(k);
 stable_sort(flips.begin(),flips.end(),[](int i,int j){return card(i)<card(j);});
 uint64_t total=0,one=0,both=0,candidates=0,passed=0;
 P p{},q{},id{};iota(id.begin(),id.end(),0);
 for(int f=part;f<n;f+=parts){
  p=id;rotate(p.begin(),p.begin()+f,p.begin()+f+1);
  do{
   total++;
   if(!a.possible(p))continue;
   ++one;
   for(int i=0;i<n;i++)q[p[i]]=i;
   if(!b.possible(q))continue;
   ++both;
   a.materialize();b.materialize();
   int cost=0;for(int i=0;i<n;i++)for(int j=0;j<i;j++)cost+=p[j]>p[i];
   for(auto& u:a.trees[0][n])for(auto& v:b.trees[0][n]){
    ++candidates;int x=0,y=0;
    if(rescued(u,v,p,cost,x))continue;
    ++passed;
    if(rescued(v,u,q,cost,y))continue;
    cout<<"MISS "<<n<<" "<<u.repr(0,n,p)<<" "<<v.repr(0,n,id)<<" "<<cost<<" "<<x<<" "<<y<<endl;
    return 0;
   }
  }while(next_permutation(p.begin()+1,p.begin()+n));
 }
 cout<<"PASS "<<n<<" "<<part<<" "<<parts<<" "<<total<<" "<<one<<" "<<both<<" "<<candidates<<" "<<passed<<endl;
}
