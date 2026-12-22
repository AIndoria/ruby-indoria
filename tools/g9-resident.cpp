// Offline lab. Run modes in separate processes. A single private state builds
// the gold logits. Other modes keep every history resident and rotate columns.
#include "inkling.h"
#include "device.h"
#include "text.h"
#include <cstdio>
#include <fstream>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <algorithm>
using namespace g9;
using namespace resident;
using IDs = std::vector<int32_t>;

static void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
static int number(const char *s) {
    char *end;
    long n=strtol(s,&end,10);
    require(*s && !*end && n>=0 && n<=98304,"invalid row count");
    return int(n);
}
int main(int argc,char **argv) try {
    require(argc>=11 && argc<=15,"g9-resident MODEL solo|private|paged|plan DOCUMENT PREFIX GOLD WIDTH CTX0 CTX1 CTX2 CTX3 [CTX4 ...]");
    const std::string mode=argv[2];
    const bool solo=mode=="solo", paged=mode=="paged", plan=mode=="plan";
    require(solo||paged||plan||mode=="private","unknown mode");
    const int cut=number(argv[4]), width=number(argv[6]), count=argc-7;
    require(width>=1&&width<=count,"invalid writer width");
    int cap[8]={}, nmax=0, pages=0;
    for(int s=0;s<count;s++){
        cap[s]=number(argv[7+s]); nmax=std::max(nmax,cap[s]);
        require(cap[s]>=1024 && cap[s]%256==0,"expected 256-row alignment");
        if(cut && s<4) require(cap[s]==cap[0] && cut<=cap[s]-256,"family requires equal grants and a private suffix");
        if(mode=="private") require(cap[s]==cap[0],"use solo as asymmetric reference");
        pages+=cap[s]/256;
    }
    pages-=3*(cut/256);
    // A new writer cannot recycle the immutable pages still used by siblings.
    const int recovered=cap[0]-cut/256*256;
    const char *env=std::getenv("G9_RESIDENT_REPLACEMENT");
    const int replacement=env?number(env):std::min(8192,recovered);
    require(replacement>=256 && replacement<=nmax && replacement%256==0,"invalid replacement grant");
    const int spare=std::max(0,(replacement-recovered)/256);
    pages+=spare;
    // Caller bounds each independent job. Never infer a hard limit from prose.
    Pool pool(count,count,pages,nmax);
    const int epochs=2, rounds=4;
    Handle jobs[8]={};
    const auto alloc=[&](int s,int limit){
        jobs[s]=pool.open(s,limit);
        require(jobs[s].generation,"rejected reservation");
    };
    if(plan){
        for(int s=0;s<count;s++){
            if(cut && s>0 && s<4){
                auto child=pool.fork(jobs[0],s,{IDs(cut,1),{}});
                require(child.fence && pool.complete(child.fence,true),"fork");
                jobs[s]=child.child;
            }else{
                alloc(s,cap[s]);
                const int rows=(s==0 && cut)?cut:cap[s]-256;
                require(pool.complete(pool.write(jobs[s],{IDs(rows,1+s),{}}),true),"prefill");
            }
        }
        require(pool.free_pages()==size_t(spare) && pool.retire(jobs[0]),"reservation accounting");
        if(recovered+spare*256<cap[0])
            require(!pool.open(0,cap[0]).generation,"reused live prefix");
        alloc(0,replacement);
        require(pool.complete(pool.write(jobs[0],{IDs(replacement,7),{}}),true),"replacement fill");
        for(int s=0;s<count;s++)require(pool.ready(jobs[s]),"lost worker");
        printf("residents=%d width=%d cut=%d pages=%d full_kv_MiB=%.2f replacement=%d spare_pages=%d after_reuse_free=%zu\n",
               count,width,cut,pages,pages*4.25,replacement,spare,pool.free_pages());
        return 0;
    }
    Text tx(argv[1]);
    // Nonzero cut: one common source. Zero: independent files BASE.0, BASE.1, ...
    // In either mode '-' is only allowed for the short, unshared smoke run.
    const std::string base(argv[3]);
    auto document=[&](const std::string &path,int rows){
        std::ifstream doc(path,std::ios::binary);
        require(bool(doc),"document open");
        const std::string input((std::istreambuf_iterator<char>(doc)),{});
        auto ids=tx.tokenize(input,true,false);
        require(ids.size()>=size_t(rows),"supply a genuine document at least as long as the requested fill");
        ids.resize(rows);
        return ids;
    };
    IDs history=cut?document(base,cut):IDs{};
    IDs independent[8];
    if(!cut && base!="-")for(int s=0;s<count;s++){
        independent[s]=document(base+"."+std::to_string(s),cap[s]-256);
        for(int j=0;j<s;j++)require(independent[j]!=independent[s],"identical independent prompts");
    }
    auto prefix=[&](int s)->const IDs& {return cut && s<4?history:independent[s];};
    GGUFFile file; file.open(argv[1]); auto config=load_config(file);
    require(config.arch==Arch::INKLING,"Inkling only");
    InkOptions o; o.n_slots=solo?1:count; o.kv_q8=true; o.n_ctx=nmax;
    o.full_pages=paged?pages:0;
    FILE *gold=fopen(argv[5],solo?"wbx":"rb");
    require(gold,"supply a new path for solo or an existing reference");
    int meta[12]={independent[0].empty()?1:2,count,cut,config.ink.n_vocab_unpadded};
    std::copy(cap,cap+8,meta+4);
    const bool growth=std::getenv("G9_RESIDENT_GROW") && number(std::getenv("G9_RESIDENT_GROW"))==1;
    if(growth){
        require(replacement>256,"growth needs a second page");
        meta[0]+=2; // The synthetic crossing prompt differs from the ordinary control.
    }
    int header[12];
    if(solo)require(fwrite(meta,sizeof meta,1,gold)==1,"header write");
    else require(fread(header,sizeof header,1,gold)==1&&!memcmp(header,meta,sizeof meta),"wrong reference geometry");
    // Device-wide snapshots include other processes. These are neither peaks
    // nor throughput measurements. Plan mode exits before initializing HIP.
    auto snapshot=[](const char *phase) {
        size_t free=0,total=0;
        G9_CK(hipMemGetInfo(&free,&total));
        fprintf(stderr,"memory %s free=%zu total=%zu\n",phase,free,total);
    };
    snapshot("before");
    Inkling m(file,config.ink,o);
    snapshot("loaded");
    const int V=m.n_vocab();
    std::vector<float> result(V),expected(V);
    auto complete=[&](Pool::Fence ticket){
        G9_CK(hipStreamSynchronize(m.stream()));
        if(paged)require(pool.complete(ticket,true),"cancelled write");
    };
    auto note=[&](int e,int s,int r,int col){
        m.logits_to_host(result.data(),col);
        for(float x:result)require(std::isfinite(x),"non-finite logit");
        const long at=sizeof meta+long(((e*count+s)*rounds+r))*V*sizeof(float);
        require(fseek(gold,at,SEEK_SET)==0,"seek");
        if(solo)require(fwrite(result.data(),sizeof(float),V,gold)==size_t(V),"write reference");
        else {
            require(fread(expected.data(),sizeof(float),V,gold)==size_t(V),"short reference");
            if(memcmp(expected.data(),result.data(),V*sizeof(float))){
                fprintf(stderr,"different logits epoch=%d resident=%d round=%d\n",e,s,r);
                throw std::runtime_error("stop before timing");
            }
        }
    };
    int slot[8],pending[8];
    auto open=[&](int s,int capacity){
        slot[s]=solo?0:s;
        if(paged){
            alloc(s,capacity);
            auto ticket=pool.read(jobs[s]);
            auto v=pool.source(ticket);
            slot[s]=v.state;m.bind_pages(v);complete(ticket);
        } else {m.use_slot(slot[s]);m.reset();}
    };
    auto feed=[&](int s,const IDs& ids){
        m.use_slot(slot[s]);
        for(int i=0;i<int(ids.size());){
            int k=std::min(m.n_ubatch(),int(ids.size())-i);
            auto t=paged?pool.write(jobs[s],{IDs(ids.begin()+i,ids.begin()+i+k),{}}):0;
            require(!paged||t,"append refused");
            m.forward(ids.data()+i,k,false);
            complete(t);i+=k;
        }
    };
    auto question=[&](int s,bool replacement){
        const char *tasks[]={"Summarize the document.","Check dates and chronology.","Find contradictions.","Identify the sources.",
                             "How do tides work?","Explain hydraulic brakes.","Explain cache locality.","Translate good morning into French."};
        auto ids=tx.tokenize(replacement?"Name three desert birds.":tasks[s],replacement||prefix(s).empty(),false);
        require(!ids.empty(),"empty question");
        pending[s]=ids.back(); ids.pop_back();
        if(replacement && growth){
            // All three modes get the same input. The third decode must use
            // the first page appended after prefill, even in a four-step run.
            auto pad=tx.tokenize(" cache",false,false);
            require(!ids.empty() && ids.size()<=254 && !pad.empty(),"unexpected crossing prompt");
            ids.insert(ids.begin()+1,254-ids.size(),pad.front());
        }
        feed(s,ids);
    };
    auto step=[&](int e,int r,const std::vector<int>& group){
        int slots[8],tokens[8]; Pool::Fence held[8]={};
        for(size_t i=0;i<group.size();i++){
            int s=group[i]; slots[i]=slot[s];tokens[i]=pending[s];
            if(paged){
                held[i]=pool.write(jobs[s],{{tokens[i]},{}});
                require(held[i] && pool.destination(held[i]).committed==size_t(m.n_past_of(slot[s])),"pending-token position");
            }
        }
        m.decode_batch(slots,tokens,int(group.size()));
        for(size_t i=0;i<group.size();i++){
            note(e,group[i],r,int(i));
            pending[group[i]]=int(std::max_element(result.begin(),result.end())-result.begin());
        }
        if(paged)for(size_t i=0;i<group.size();i++)complete(held[i]);
    };
    if(solo){
        for(int s=0;s<count;s++){
            open(s,cap[s]);feed(s,prefix(s));question(s,false);
            for(int e=0;e<epochs;e++){
                if(e==1 && !s){open(s,cap[s]);question(s,true);}
                for(int r=0;r<rounds;r++)step(e,r,{s});
            }
        }
    } else {
        for(int s=0;s<4;s++){
            if(s && cut && paged){
                auto child=pool.fork(jobs[0],s,{history,{}});
                require(child.fence,"fork failed");
                jobs[s]=child.child;auto src=pool.source(child.fence),dst=pool.destination(child.fence);
                slot[s]=dst.state;m.bind_pages(dst,&src);complete(child.fence);
            }else{open(s,cap[s]);feed(s,prefix(s));}
        }
        for(int s=0;s<4;s++)question(s,false);
        snapshot("family");
        for(int e=0;e<epochs;e++){
            if(e){
                if(paged)require(pool.retire(jobs[0]),"retire failed");
                const bool dynamic=paged && growth;
                open(0,dynamic?256:replacement);question(0,true);
                if (dynamic) {
                    const auto ticket=pool.grow(jobs[0],replacement);
                    require(ticket,"extension refused");
                    m.extend_pages(pool.destination(ticket));
                    complete(ticket);
                }
            }
            for(int r=0;r<rounds;r++){
                // The other conversations arrive after all four have emitted a token.
                const int first=(!e&&!r)?4:count;
                std::vector<int> order;
                for(int i=0;i<first;i++)order.push_back((i+r+e)%first);
                for(int i=0;i<first;i+=width)
                    step(e,r,std::vector<int>(order.begin()+i,order.begin()+std::min(first,i+width)));
                if(first<count){
                    // Give new arrivals their own first pending token, without advancing the family.
                    for(int s=4;s<count;s++){open(s,cap[s]);feed(s,prefix(s));question(s,false);step(e,r,{s});}
                    snapshot("arrivals");
                }
            }
        }
    }
    snapshot("finished");
    require(!pool.outstanding() && !fclose(gold),"incomplete result");
    printf("%s %d rows x %d logits\n",mode.c_str(),epochs*rounds*count,V);
    return 0;
} catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return 2;}
