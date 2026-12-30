#include <cstdint>
#include <cstddef>
using B=unsigned __int128;
constexpr B ALL=(B(1)<<100)-1;
constexpr B left(){B r=0; for(int i=0;i<10;i++)r|=B(1)<<(10*i);return r;}
constexpr B LEFT=left(),RIGHT=LEFT<<9;
static inline B shift(B a,int d){
 switch(d){case 0:return (a&~RIGHT)<<1;case 1:return (a&~LEFT)>>1;case 2:return a<<10;default:return a>>10;}
}
static inline B expand(B a){return (shift(a,0)|shift(a,1)|shift(a,2)|shift(a,3))&ALL;}
static inline B flood(B a,B e){for(;;){B n=a|(expand(a)&e);if(n==a)return a&e;a=n;}}
static inline B rays(B a,B e){B z=0;for(int d=0;d<4;d++)for(B p=shift(a,d)&e;p;p=shift(p,d)&e)z|=p;return z;}
extern "C" int dj_features(const float* x,float* y, size_t n, size_t stride){
 for(size_t k=0;k<n;k++){
 B v[4]={}; for(int c=0;c<4;c++)for(int i=0;i<100;i++)if(x[k*stride+c*100+i]!=0.f)v[c]|=B(1)<<i;
 B m=v[0],own=v[1],opp=v[2],wall=v[3];
 if(!own||!opp||(own&(own-1))||(opp&(opp-1))||(own&opp)||((own|opp)&wall)||((own|opp|wall)&~m))return 0;
 B e=m&~(own|opp|wall);
 B a=flood(own,e&~rays(opp,e)),b=flood(opp,e&~rays(own,e));
 B o[8]={a,b,flood(own,e),flood(opp,e),a&~b,b&~a,a&b,e&~(a|b)};
 for(int c=0;c<8;c++)for(int i=0;i<100;i++)y[k*800+c*100+i]=float((o[c]>>i)&1);
 }
 return 1;
}
