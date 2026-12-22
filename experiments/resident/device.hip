// Isolated device consumer. Full context capacity, one attention visit.
// Input codes and scales are identical in the mapped and private layouts.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "resident.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <climits>
#include "derived.inc"
using namespace resident;
#define CK(x) do { auto rc=(x); if(rc!=hipSuccess){fprintf(stderr,"line %d %s\n",__LINE__,hipGetErrorString(rc));exit(2);} } while(0)
constexpr int B=4,H=24,HK=8,D=128,R=98304,S=8,E=1024,N=R/Layout::rows,slot=HK*R*136;
template<class T> T *alloc(size_t n){
    T *p;
    CK(hipMalloc(&p,n*sizeof(T)));
    CK(hipMemset(p,0,n*sizeof(T)));
    return p;
}
// Scatter full private view, or copy just the non-shared tail from another
// table. Eight 16-byte lanes per row plus its 4 fp16 scales.
__global__ void transfer(uint8_t *arena, const Page *to, const Page *from,
                         const uint8_t *raw,int start,int count,int plane){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=count*HK*8)return;
    int h=(i/8)%HK, r=start+i/(HK*8), lane=i%8;
    auto dst=Layout::lookup(to,plane,h,r);
    auto src=from?Layout::lookup(from,plane,h,r):
        Layout::Row{size_t(h*R+r)*128,HK*R*128+size_t(h*R+r)*8};
    auto in=from?arena:raw;
    ((uint4*)(arena+dst.code))[lane]=((const uint4*)(in+src.code))[lane];
    if(!lane)*(uint64_t*)(arena+dst.scale)=*(const uint64_t*)(in+src.scale);
}
__device__ unsigned mix(unsigned v){
    v^=v>>16;v*=0x7feb352dU;v^=v>>15;v*=0x846ca68bU;return v^(v>>16);
}
__global__ void seed(uint8_t *data,int length,int cut,int plane,int t){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=length*HK*4)return;
    int h=i/4/length,r=(i/4)%length,j=(h*R+r)*4+(i&3);
    unsigned v=8*j+plane*23777u+(r<cut?0u:t*7321121u);
    for(int z=0;z<8;z++)((uint32_t*)data)[8*j+z]=mix(v+z);
    ((__half*)(data+HK*R*128))[j]=__float2half((16+(mix(v)%16))/4096.f);
}
__global__ void fill(float *x,int n,unsigned salt) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i<n)x[i]=(int(mix(i+salt)&65535)-32768)/32768.f;
}
int main(int argc,char**argv) {
    if(argc!=3){fprintf(stderr,"usage: device DEPTH SHARED_ROWS\n");return 1;}
    const int depth=atoi(argv[1]),cut=atoi(argv[2]);
    if(depth<1024 || depth>R-1024 || cut<0 || cut>depth)return 1;
    const int np=B*N-(B-1)*(cut/int(Layout::rows));
    Pool pool(B,B,np,R);
    auto arena=alloc<uint8_t>(size_t(np)*Layout::page_bytes);
    auto maps=alloc<Page>(B*N);
    auto raw=alloc<uint8_t>(size_t(B)*2*slot);
    Handle keys[B];
    hipEvent_t done; CK(hipEventCreate(&done));
    auto fence=[&](Pool::Fence f){
        CK(hipGetLastError()); CK(hipEventRecord(done)); CK(hipEventSynchronize(done));
        if(!pool.complete(f,true))abort();
    };
    auto table=[&](Pool::View v){return maps+v.state*N;};
    Prefix shared{std::vector<int32_t>(cut,7),{}};
    int ends[B]={depth,depth+17,depth+253,depth+945};
    for(int t=0;t<B;t++){
        for(int p=0;p<2;p++)seed<<<(ends[t]*HK*4+255)/256,256>>>(raw+(p*B+t)*slot,ends[t],cut,p,t);
        if(t&&cut){
            auto k=pool.fork(keys[0],t,shared);
            if(!k.fence)abort();
            keys[t]=k.child;
            auto from=table(pool.source(k.fence));
            auto v=pool.destination(k.fence);
            CK(hipMemcpy(table(v),v.pages.data(),N*sizeof(Page),hipMemcpyHostToDevice));
            int tail=cut%Layout::rows;
            if(tail)for(int p=0;p<2;++p)
                transfer<<<(tail*HK*8+255)/256,256>>>(arena,table(v),from,nullptr,cut-tail,tail,p);
            fence(k.fence);
        }else{
            keys[t]=pool.open(t);
            if(!keys[t].generation)abort();
            auto f=pool.read(keys[t]);auto v=pool.source(f);
            CK(hipMemcpy(table(v),v.pages.data(),N*sizeof(Page),hipMemcpyHostToDevice));
            fence(f);
        }
        auto put=[&](int start,int count){
            auto f=pool.write(keys[t],{std::vector<int32_t>(count,7+t),{}});
            for(int p=0;p<2;++p)
                transfer<<<(count*HK*8+255)/256,256>>>(arena,table(pool.destination(f)),nullptr,
                     raw+(p*B+t)*slot,start,count,p);
            fence(f);
        };
        if(!t&&cut)put(0,cut);
        if(!cut||t)put(cut,ends[t]-cut);
    }
    // Parent suffix comes last, so the cloned state never contains those rows.
    if(cut && ends[0]>cut){
        int n=ends[0]-cut;
        auto f=pool.write(keys[0],{std::vector<int32_t>(n,1),{}});
        for(int p=0;p<2;p++)transfer<<<(n*HK*8+255)/256,256>>>(arena,table(pool.destination(f)),nullptr,raw+p*B*slot,cut,n,p);
        fence(f);
    }
    const int n=B*H*D;
    auto floats=[](int size,unsigned salt){auto ptr=alloc<float>(size);fill<<<(size+255)/256,256>>>(ptr,size,salt);return ptr;};
    auto q=floats(n,17),gate=floats(n,997),sink=floats(B*H,3),tbl=floats(B*H*E,9182);
    auto out=alloc<float>(n),tmp=alloc<float>(B*H*S*(D+2));
    auto cnt=alloc<unsigned>(B*H); auto bs=alloc<DStepSlot>(B);
    for(int round=0;round<2;round++){
        if(round)pool.retire(keys[0]);
        int active=B-round;
        DStepSlot lanes[B]={};Pool::Fence holds[B]={};
        for(int i=0;i<active;i++){
            int t=round?B-1-i:i;
            holds[i]=pool.read(keys[t]);
            if(pool.source(holds[i]).state!=unsigned(t))abort();
            lanes[i].kv=t;lanes[i].pos=ends[t]-1;
        }
        CK(hipMemcpy(bs,lanes,sizeof(lanes),hipMemcpyHostToDevice));
        std::vector<float> gold(n),actual(n);
#define ARGS(K,V) q,(const __half*)(K),(const __half*)(V),HK,H/HK,0,0,0,R,tbl,E,sink,1.f/sqrtf(128.f),gate,out,nullptr,nullptr,512,tmp,cnt,bs,slot/2,INT_MAX,512
        CK(hipMemset(out,255,n*4));
        k_attn<true,1,true,true><<<dim3(H,active,S),256>>>(ARGS(raw,raw+B*slot));
        CK(hipGetLastError());CK(hipMemcpy(gold.data(),out,n*4,hipMemcpyDeviceToHost));
        CK(hipMemset(out,255,n*4));
        mapped_attn<true,1,true,true><<<dim3(H,active,S),256>>>(ARGS(arena,arena+Layout::plane_bytes),maps);
        CK(hipGetLastError());CK(hipMemcpy(actual.data(),out,n*4,hipMemcpyDeviceToHost));
        for(int i=0;i<active;i++)fence(holds[i]);
        for(int i=0;i<active*H*D;i++)if(!std::isfinite(gold[i])||memcmp(&gold[i],&actual[i],4)) {
            fprintf(stderr,"mismatch %d %a %a\n",i,gold[i],actual[i]);return 3;
        }
        printf("matched %d writers depth %d cut %d pages %d\n",active,depth,cut,np);
    }
    CK(hipEventDestroy(done));
    for(void *p:std::vector<void*>{arena,maps,raw,q,gate,sink,tbl,out,tmp,cnt,bs})CK(hipFree(p));
}
