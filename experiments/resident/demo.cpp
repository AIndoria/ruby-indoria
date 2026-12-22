// Exercise the same byte addresses the HIP reader uses. No device required.
#include "resident.h"
#include <cstdio>
#include <cassert>
#include <cstring>
using namespace resident;
using Bytes=std::vector<unsigned char>;
int main(){
    constexpr unsigned N=9;
    Pool a(5,5,N,512);
    Bytes slab(N*Layout::page_bytes,0xee);
    auto stamp=[&](Pool::View v,int from,int end,unsigned char x,bool check=false){
        for(int r=from;r<end;r++)for(int plane=0;plane<16;plane++)for(int h=0;h<8;h++){
            auto off=Layout::lookup(v.pages.data(),plane,h,r);
            auto val=(unsigned char)(x+r+plane*7+h*3);
            auto patch=[&](size_t at,int n,unsigned char expected){
                assert(at+n<=slab.size());
                if(check)for(int i=0;i<n;i++)assert(slab[at+i]==expected);
                else memset(&slab[at],expected,n);
            };
            patch(off.code,128,val);patch(off.scale,8,val^0xab);
        }
    };
    Prefix old{std::vector<int32_t>(300,7),{{40,25,"image-A"}}};
    auto root=a.open(0);
    auto f=a.write(root,old);
    assert(f&&!a.ready(root)&&!a.fork(root,1,old).fence);
    stamp(a.destination(f),0,300,5);
    assert(a.complete(f,true));
    auto changed=old;
    changed.images[0].id="image-B";
    assert(!a.fork(root,1,changed).fence);
    changed=old;changed.ids[299]++;
    assert(!a.fork(root,1,changed).fence);
    auto b=a.fork(root,1,old);
    auto c=a.fork(root,2,old);
    auto d=a.fork(root,3,old);
    auto copy=[&](Pool::Fence t){
        auto src=a.source(t),dst=a.destination(t);
        assert(src.state!=dst.state && src.pages[0]==dst.pages[0] && src.pages[1]!=dst.pages[1]);
        for(int i=256;i<300;++i)for(int j=0;j<16;j++)for(int h=0;h<8;h++){
            auto u=Layout::lookup(src.pages.data(),j,h,i),v=Layout::lookup(dst.pages.data(),j,h,i);
            memcpy(&slab[v.code],&slab[u.code],128);
            memcpy(&slab[v.scale],&slab[u.scale],8);
        }
    };
    copy(b.fence); copy(c.fence);
    assert(a.complete(c.fence,true)&&a.complete(b.fence,true));
    auto r1=a.read(b.child),r2=a.read(b.child);
    auto first=a.source(r1).pages[0];
    assert(a.retire(root)); // last child's DMA still references the retired state
    auto other=a.open(0);
    assert(other.generation && !a.read(root));
    auto w=a.write(other,old);
    assert(a.destination(w).state!=a.source(d.fence).state);
    stamp(a.destination(w),0,300,100);
    assert(a.complete(w,true));
    copy(d.fence);
    assert(a.complete(d.fence,true));
    auto w2=a.write(c.child,{{42},{}});
    stamp(a.destination(w2),300,301,77);
    assert(a.complete(w2,true));
    auto r3=a.read(c.child);
    stamp(a.source(r3),300,301,77,true);
    assert(a.complete(r3,true));
    // Invalidate the old family after one logical slot already hosts identical
    // input in a different generation. Delay two unrelated read completions.
    assert(a.invalidate(root.generation)==3 && a.ready(other));
    assert(!a.write(b.child,{{7},{}}));
    auto again=a.open(1);
    auto ra=a.read(again);
    assert(a.source(ra).pages[0]!=first);
    assert(!a.complete(r2,true)&&!a.complete(r2,true));
    stamp(a.source(r1),0,300,5,true);
    assert(!a.complete(r1,true));
    auto fresh=a.open(2);
    auto rf=a.write(fresh,old);
    assert(a.destination(rf).pages[0]==first || a.destination(rf).pages[1]==first);
    stamp(a.destination(rf),0,300,102);
    assert(!a.complete(r1,true));
    assert(a.complete(rf,true)&&a.complete(ra,true));
    auto bad=a.fork(fresh,3,old);
    assert(bad.fence);
    stamp(a.destination(bad.fence),256,270,6);
    assert(!a.complete(bad.fence,false)&&!a.read(bad.child));
    auto abort=a.fork(fresh,3,old);
    assert(abort.fence&&a.retire(abort.child));
    copy(abort.fence);
    assert(!a.complete(abort.fence,true));
    assert(a.retire(again)&&a.retire(other)&&a.retire(fresh));
    assert(a.free_pages()==N&&!a.outstanding());
    puts("PASS real byte planes, image/token divergence, partial copy, retirement, overlapping reads, ABA, cancelled transfer");
    // Count full reservations at deployment geometry. No synthetic GPU memory
    // observations. Slots map to complete private recurrent state rows.
    for(unsigned cut:{0u,2815u,2816u,32511u,32767u,32768u,65536u,93951u,94208u}){
        Pool p(5,5,4*384,98304);
        auto h=p.open(0);
        Prefix prefix{std::vector<int32_t>(cut,5),{}};
        if(cut)assert(p.complete(p.write(h,prefix),true));
        for(int j=1;j<4;++j){
            if(cut){auto k=p.fork(h,j,prefix);assert(k.fence&&p.complete(k.fence,true));}
            else assert(p.open(j).generation);
        }
        auto spare=p.free_pages();
        auto fifth=p.open(4);
        assert(bool(fifth.generation)==(spare>=384) && p.ready(h));
        if(!fifth.generation)assert(p.free_pages()==spare);
        if(fifth.generation)assert(p.retire(fifth));
        auto short_job=p.open(4,8192);
        assert(bool(short_job.generation)==(spare>=32));
        if(short_job.generation){
            assert(!p.write(short_job,{std::vector<int32_t>(8193,8),{}}));
            assert(p.complete(p.write(short_job,{std::vector<int32_t>(8192,8),{}}),true));
        }
        printf("cut %u available %zu pages full %s bounded-8192 %s\n",cut,spare,
               fifth.generation?"yes":"no",short_job.generation?"yes":"no");
    }
}
