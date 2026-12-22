// A layout experiment only. No model, attention math, checkpoint or MTP.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#define CHECK(x) do {auto err=(x); if(err!=hipSuccess){fprintf(stderr,"%d: %s\n",__LINE__,hipGetErrorString(err)); exit(2);}}while(0)
constexpr int pages = 256;
enum Layout { linear, descending, shared };

// Concatenate complete immutable low pages and private descending pages.
// The high side starts its first private page at physical page 255 even
// when the prefix is nonempty. Only complete pages may be shared.
template<Layout L,int H> __device__ inline int physical(int row,int common){
    if constexpr (L == linear) return row;
    int page=row/H;
    if constexpr (L == descending) return (pages-1-page)*H+row%H;
    return page<common ? row : (pages-1-(page-common))*H+row%H;
}
__host__ __device__ unsigned pattern(unsigned x, unsigned owner){
    return (x*2654435761u) ^ (owner*0x8da6b343u);
}
// One 64-thread wave consumes one logical row. 136 words for a K or V
// row and 64 for a raw/pooled index row. Preserves row order within tiles.
template<Layout L,int H,int W> __global__ void consume(const unsigned* src,unsigned* output,int common,int n,int hop){
    int r=blockIdx.x*4+threadIdx.x/64;
    if (r>=n) return;
    int i=hop==1?r:(r*hop)%n;
    int off=physical<L,H>(i,common)*W;
    unsigned sum=0;
    for(int j=threadIdx.x%64;j<W;j+=64)sum+=src[off+j];
    for(int d=32;d;d/=2)sum+=__shfl_down(sum,d,64);
    if(threadIdx.x%64==0)output[r]=sum;
}
// Populate by an independent forward loop on the CPU. Check all words by
// copying back in logical order on the GPU, outside the timing interval.
template<Layout L,int H,int W> __global__ void verify(const unsigned* src,unsigned* errors,int common,int prefix,int n){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<n*W && src[physical<L,H>(idx/W,common)*W+idx%W]!=pattern(idx,idx/W<prefix?1:2)) atomicAdd(errors,1);
}
template<Layout L,int H,int W> void measure(int n,int prefix,unsigned *d,unsigned *out,int hop,int pass){
    const int common=L==shared ? prefix/H : 0;
    std::vector<unsigned> x(pages*H*W,0xdeadbeef);
    for(int j=0;j<n;++j){
        int pg=j/H;
        int phys=(L==linear || pg<common) ? j : (pages-(pg-common+1))*H+j%H;
        for(int k=0;k<W;++k)x[phys*W+k]=pattern(j*W+k,j<prefix?1:2);
        if(L==shared && pg>=common)
            for(int k=0;k<W;++k)x[j*W+k]=pattern(j*W+k,3); // overwrite parent's private tail
    }
    CHECK(hipMemcpy(d,x.data(),x.size()*4,hipMemcpyHostToDevice));
    CHECK(hipMemset(out,0,4));
    verify<L,H,W><<<(n*W+255)/256,256>>>(d,out,common,prefix,n);
    unsigned errors; CHECK(hipMemcpy(&errors,out,4,hipMemcpyDeviceToHost));
    if(errors) {fprintf(stderr,"row verification failed %u\n",errors);exit(3);}
    hipEvent_t a,b;CHECK(hipEventCreate(&a));CHECK(hipEventCreate(&b));
    auto scan=[&](){consume<L,H,W><<<(n+3)/4,256>>>(d,out,common,n,hop);};
    scan();CHECK(hipEventRecord(a));
    for(int r=0;r<48;++r)scan();
    CHECK(hipEventRecord(b)); CHECK(hipEventSynchronize(b));
    float ms;CHECK(hipEventElapsedTime(&ms,a,b));CHECK(hipEventDestroy(a));CHECK(hipEventDestroy(b));
    std::vector<unsigned> y(n);
    CHECK(hipMemcpy(y.data(),out,n*4,hipMemcpyDeviceToHost));
    for(int r=0;r<n;++r){
        int i=r*hop%n;unsigned sum=0;
        for(int k=0;k<W;++k)sum+=pattern(i*W+k,i<prefix?1:2);
        if(y[r]!=sum)exit(4);
    }
    printf("layout %d %d %d %d %d %d %d %.4f\n",pass,L,H,W,n,prefix,hop,ms*1000/48);
}
template<int H,int W> void test(unsigned *d,unsigned *o){
    const int n=81937/(1024/H),prefix=32779/(1024/H);
    for(int hop:{1,127})for(int k=0;k<2;++k){
        if(!k)measure<linear,H,W>(n,prefix,d,o,hop,k);
        measure<descending,H,W>(n,prefix,d,o,hop,k);
        measure<shared,H,W>(n,prefix,d,o,hop,k);
        if(k)measure<linear,H,W>(n,prefix,d,o,hop,k);
    }
}
int main(){
    int count;CHECK(hipGetDeviceCount(&count));if(count!=1)return 5;
    unsigned *d,*o;
    CHECK(hipMalloc(&d,262144*544));CHECK(hipMalloc(&o,262144*4));
    test<1024,136>(d,o);test<1024,64>(d,o);test<256,64>(d,o);
    CHECK(hipFree(o));CHECK(hipFree(d));puts("verified");
}
