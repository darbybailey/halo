// Independent 11-leaf check. Generate all ordered rank-set obstructions, then
// use a leaf-pair bit mask for each possible node flip. No layout scorer shared.
#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>
#include <array>
#include <numeric>
#include <cstdint>
using namespace std;
using U=uint64_t; using V=vector<int>;
constexpr int n=11;
int sum(const V& x){return accumulate(x.begin(),x.end(),0);}
int med(const V& x){return x[x.size()/2]+x[(x.size()-1)/2];}
int cross(const V& x,const V& y){int c=0;for(int a:x)for(int b:y)c+=a>b;return c;}
bool wrong(const V& x,const V& y){
 return 2*cross(x,y)<int(x.size()*y.size()) && med(x)>med(y) && sum(x)*int(y.size())>sum(y)*int(x.size());
}
U pack(const V& x){U k=0;for(int a:x) k=16*k+a;return k;}
V unpack(U k){V x(n);for(int i=n-1;i>=0;--i){x[i]=k%16;k/=16;}return x;}
vector<U> pool; int types=0;
void generate(int i,V& x,V& y,V& z){
 if(i<n){for(V* p:{&x,&y,&z}){p->push_back(i);generate(i+1,x,y,z);p->pop_back();}return;}
 if(x.empty()||y.empty()||!wrong(x,y))return;
 ++types;
 V w(n);
 do{do{do{
  for(int at=0;at<=int(z.size());at++){
   auto t=copy_n(z.begin(),at,w.begin());
   t=copy(x.begin(),x.end(),t);t=copy(y.begin(),y.end(),t);
   copy(z.begin()+at,z.end(),t);pool.push_back(pack(w));
  }
 }while(next_permutation(z.begin(),z.end()));}while(next_permutation(y.begin(),y.end()));}while(next_permutation(x.begin(),x.end()));
}
U edge[n][n];
struct T{array<U,n-1> row{};int count=0;bool bad=false;};
using Forest=vector<T>;
// Subtrees in printed order, with decisions represented by sets of leaf pairs.
struct Parser{
 V a,labels;Forest cache[n][n+1];bool seen[n][n+1]{};
 const Forest& get(int lo,int hi){
  auto& out=cache[lo][hi];if(seen[lo][hi])return out;seen[lo][hi]=true;
  if(lo+1==hi){out.push_back(T{});return out;}
  for(int k=lo+1;k<hi;k++){
   V x(a.begin()+lo,a.begin()+k),y(a.begin()+k,a.begin()+hi);
   if(2*cross(x,y)>int(x.size()*y.size()))continue;
   sort(x.begin(),x.end());sort(y.begin(),y.end());
   bool bad=wrong(x,y);U m=0;
   for(int i=lo;i<k;i++)for(int j=k;j<hi;j++)m|=edge[labels[i]][labels[j]];
   for(auto& l:get(lo,k))for(auto& r:get(k,hi)){
    bool fail=l.bad||r.bad||bad;if(hi-lo==n&&!fail)continue;
    T s=l;s.bad=fail;for(int j=0;j<r.count;j++)s.row[s.count++]=r.row[j];
    s.row[s.count++]=m;out.push_back(s);
   }
  }
  return out;
 }
};
int pop(U x){return __builtin_popcountll(x);}
// At fixed left flips, each right node can choose its best contribution independently.
bool better(U x,const T& r,int k){
 int c=0;for(U d:r.row){int y=pop(x&d);c+=min(y,pop(d)-y);if(c>=k)return false;}return true;
}
bool improve(U x,const T& l,const T& r){
 int k=pop(x);
 for(U d:l.row)if(better(x^d,r,k))return true;
 U z=x;
 for(int j=1;j<512;j++){
  z^=l.row[__builtin_ctz(j)];if(better(z,r,k))return true;
 }
 return false;
}
// Reconstruct all ranks from the bit mask of disagreements with increasing order.
// Right child blocks consist of consecutive labels in input order.
bool tied_solution(U initial,const T& left,const T& right){
 for(int k=0;k<1024;k++){
  U state=initial;
  for(int u=0;u<10;u++)if((k>>u)&1)state^=left.row[u];
  V rank(n);
  for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)rank[(state&edge[i][j])?i:j]++;
  V sorted=rank;sort(sorted.begin(),sorted.end());
  for(int i=0;i<n;i++)assert(sorted[i]==i);
  int cost=0;
  for(U row:right.row){
   int low=0,high=0;
   for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)if(edge[i][j]&row){low|=1<<i;high|=1<<j;}
   assert(!(low&high));
   V x,y;
   for(int t=0;t<n;t++){if((low>>t)&1)x.push_back(rank[t]);if((high>>t)&1)y.push_back(rank[t]);}
   sort(x.begin(),x.end());sort(y.begin(),y.end());
   int d=med(x)-med(y),e=sum(x)*int(y.size())-sum(y)*int(x.size());
   int f=cross(x,y),g=int(x.size()*y.size())-f;
   cost+=(d>0&&e>0)?g:((d<0&&e<0)?f:min(f,g));
  }
  if(cost==pop(initial))return true;
 }
 return false;
}
int main(){
 V a,b,c,id(n);iota(id.begin(),id.end(),0);U h=1;
 for(int i:id)for(int j:id)if(i<j){edge[i][j]=edge[j][i]=h;h*=2;}
 generate(0,a,b,c);
 cout<<"obstructions "<<types<<" placements "<<pool.size()<<endl;
 sort(pool.begin(),pool.end());pool.erase(unique(pool.begin(),pool.end()),pool.end());
 int bi=0,ok=0;U tests=0,survive=0;
 for(U w:pool){
  V p=unpack(w),q(n);for(int i:id)q[p[i]]=i;
  if(!binary_search(pool.begin(),pool.end(),pack(q)))continue;
  bi++;
  Parser left{p,p};const auto& L=left.get(0,n);if(L.empty())continue;
  Parser right{q,id};const auto& R=right.get(0,n);if(R.empty())continue;
  ++ok;U x=0;
  for(int i:id)for(int j:id)if(i<j&&p[i]>p[j])x|=edge[p[i]][p[j]];
  for(auto& l:L)for(auto& r:R){
   ++tests;
   if(!improve(x,l,r)){++survive;if(!tied_solution(x,l,r))return 4;}
  }
 }
 cout<<"unique "<<pool.size()<<" both "<<bi<<" possible "<<ok<<" candidates "<<tests<<" no_strict_improvement "<<survive<<" all_rescued_by_tie"<<endl;
 return ok==4310&&tests==6250802&&survive==460?0:1;
}
