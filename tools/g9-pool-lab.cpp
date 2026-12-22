// Offline two-slot capacity probe. Compare public target and MTP score rows
// with a separate run using ordinary, private 128K histories.
#include "config.h"
#include "device.h"
#include "gguf_file.h"
#include "qwen35.h"
#include <chrono>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
using namespace g9;
using Clock=std::chrono::steady_clock;
static void check(bool ok, const char *what) { if(!ok) throw std::runtime_error(what); }
int main(int argc,char **argv) try {
    setbuf(stdout,nullptr);
    check(argc==4,"usage: g9-pool-lab model static|pool rows");
    const bool pooled=!strcmp(argv[2],"pool");
    check(pooled||!strcmp(argv[2],"static"),"mode");
    GGUFFile f; f.open(argv[1]);
    auto c=load_config(f).qwen;
    QwenOptions o;
    o.n_slots=2; o.n_ctx=pooled?262144:131072; o.kv_q8=true;
    o.row_pool=pooled; o.second_ctx=pooled?131072:0;
    o.prefill_chunk=256; o.load_mtp=true;
    Qwen35 m(f,c,o);
    check(m.has_mtp(),"no MTP");
    std::unique_ptr<CheckpointStore> ck[2];
    std::vector<int32_t> history[2];
    for(int s=0;s<2;++s) {
        m.use_slot(s); m.reset();
        auto &t=history[s];
        for(int i=0;i<(s?2221:83);i++)t.push_back(1000+(i*67+s*433)%5007);
        m.prefill(t.data(),t.size(),true);
        check(m.n_past()==int(t.size()),"bad prefix length");
        m.prepare_checkpoint();
        ck[s].reset(new CheckpointStore(m.state_regions(),2,0));
        ck[s]->save(t,m.stream());
        printf("slot %d rows %d snapshot_bytes %zu\n",s,m.n_past(),ck[s]->bytes_per_checkpoint());
    }
    const size_t N=m.n_vocab();
    std::vector<float> golden(4*N), got(4*N);
    FILE *fp=fopen(argv[3],pooled?"rb":"wb");
    check(fp,"open comparison file");
    if(pooled)check(fread(golden.data(),4,4*N,fp)==4*N&&fgetc(fp)==EOF,"reference size");
    auto verify=[&](){
        for(int s=0;s<2;s++){
            m.use_slot(s);
            int n=history[s].size();
            check(m.n_past()==n,"lost position");
            int32_t next=1405+s;
            const float *draft=m.mtp(m.hpend(),&next,1,n,true);
            check(m.mtp_nlog()==int(N),"partial draft");
            m.row_to_host(draft,got.data()+(2*s)*N);
            m.row_to_host(m.decode(next),got.data()+(2*s+1)*N);
            int r=ck[s]->restore_longest(history[s],m.stream());
            check(r==n,"restore");
            m.set_n_past(r);
            m.restore_checkpoint_prefix(history[s].data(),r);
            m.set_pos_off(0);
        }
        for(float x:got)check(std::isfinite(x),"nonfinite row");
        if(pooled){
            for(size_t i=0;i<4*N;i++)if(memcmp(&got[i],&golden[i],4)){
                printf("mismatch row %zu column %zu %a %a\n",i/N,i%N,got[i],golden[i]);
                throw std::runtime_error("score mismatch");
            }
        } else check(fwrite(got.data(),4,4*N,fp)==4*N,"write scores");
        printf("scores %s %zu\n",pooled?"matched":"stored",4*N);
    };
    verify(); fclose(fp);
    if(!pooled)return 0;
    auto change=[&](int a,int b,bool accept=true){
        const int before=m.slot_ctx(0);
        size_t moved;
        auto start=Clock::now();
        bool ok=m.reserve_rows(a,b,moved);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        printf("request %d %d accepted %d split %d %d moved %zu ms %.4f\n",a,b,int(ok),m.slot_ctx(0),m.slot_ctx(1),moved,ms);
        check(accept==ok && m.slot_ctx(0)+m.slot_ctx(1)==262144,"allocation");
        if(ok)check(m.slot_ctx(0)>=a && m.slot_ctx(1)>=b,"grant");
        else check(m.slot_ctx(0)==before&&!moved,"rejection mutated state");
    };
    change(81920,16384); verify();
    change(131073,81920); verify();
    change(163840,81920); verify();
    change(204800,81920,false); verify();
    change(229376,16384); verify();
    change(81920,180224); verify();
    change(262144,0,false); verify();
    ck[1].reset(); m.use_slot(1); m.reset();
    change(262144,0);
    check(m.slot_ctx(1)==0,"exclusive");
    change(131072,131072);
    m.use_slot(1); m.reset();
    m.bench_depth(81920);
    puts("synthetic high slot 81920 zero rows");
    change(132096,81920);
    change(163840,81920);
    change(81920,180224);
    size_t free,total; G9_CK(hipMemGetInfo(&free,&total));
    printf("complete free %zu total %zu\n",free,total);
    return 0;
} catch(const std::exception &ex) { fprintf(stderr,"FAIL %s\n",ex.what()); return 1; }
