#pragma once
#include "page.h"
#include "img_ident.h"
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace resident {
// Single scheduler thread. Caller owns one contiguous backing store, device
// tables and private ring/conv/sampler state for each physical state ID.
// Submit only after begin succeeds. Keep this object and backing store alive
// through the last completion. Cancellation never signals completion.
struct Handle { unsigned slot; uint64_t generation; };
struct Prefix {
    std::vector<int32_t> ids;        // consumed IDs only, not the sampled pending token
    std::vector<g9::ImgKey> images;   // absolute spans with full media identities
};
class Pool {
public:
    using Fence=uint64_t;
    struct View {
        unsigned state;
        const std::vector<Page>& pages;
        size_t committed;
        unsigned limit;
    };
    struct Fork { Handle child; Fence fence; };
private:
    // Indices are fixed for the entire physical lifetime of their owner.
    struct Index {
        std::vector<unsigned> &free;
        unsigned i;
        explicit Index(std::vector<unsigned> &f):free(f),i(f.back()){f.pop_back();}
        ~Index(){free.push_back(i);}
        Index(const Index&)=delete;
    };
    struct Entry {
        Index state;
        Handle h;
        uint64_t revision=0;
        unsigned limit=0;
        Prefix past;
        std::vector<std::shared_ptr<Index>> owners;
        std::vector<Page> table;
        unsigned readers=0;
        bool busy=false;
        Entry(std::vector<unsigned>& states,Handle key):state(states),h(key){}
        View view() const {return {state.i,table,past.ids.size(),limit};}
    };
    using Ref=std::shared_ptr<Entry>;
    struct Op { Ref src,dst; Prefix append; };
    std::vector<unsigned> pages,states;
    std::vector<Ref> slots;
    std::unordered_map<Fence,Op> flying;
    unsigned capacity;
    uint64_t serial=0;
    uint64_t fresh(){
        if (serial==UINT64_MAX) throw std::overflow_error("exhausted identity space");
        return ++serial;
    }
    Ref find(Handle h) const {
        if(h.slot>=slots.size())return {};
        auto e=slots[h.slot];
        return e && e->h.generation==h.generation ? e : nullptr;
    }
    Ref allocate(unsigned slot, unsigned limit,const Ref& src={}){
        if(slot>=slots.size() || slots[slot] || states.empty())return {};
        const size_t shared=src ? src->past.ids.size()/Layout::rows : 0;
        if(!limit || limit>capacity || (src && src->past.ids.size()>limit))return {};
        const size_t n=(limit-1)/Layout::rows+1;
        if(n-shared>pages.size())return {};
        auto e=std::make_shared<Entry>(states,Handle{slot,fresh()});
        e->limit=limit;
        e->revision=src ? src->revision : e->h.generation;
        e->owners.reserve(n); e->table.reserve(n);
        for(size_t i=0;i<n;i++){
            e->owners.push_back(i<shared ? src->owners[i] : std::make_shared<Index>(pages));
            e->table.push_back(e->owners.back()->i);
        }
        if(src)e->past=src->past;
        e->past.ids.reserve(limit);
        return e;
    }
    Fence bind(Ref src,Ref dst,Prefix more={}){
        auto id=fresh();
        flying.emplace(id,Op{src,dst,std::move(more)});
        if(src)++src->readers;
        if(dst)dst->busy=true;
        return id;
    }
public:
    Pool(unsigned nslots,unsigned nstates,unsigned npages,unsigned ctx):slots(nslots),capacity(ctx){
        if(!ctx)throw std::invalid_argument("empty context");
        for(unsigned i=npages;i;--i)pages.push_back(i-1);
        for(unsigned i=nstates;i;--i)states.push_back(i-1);
    }
    Pool(const Pool&)=delete;
    Pool& operator=(const Pool&)=delete;
    size_t free_pages() const {return pages.size();}
    size_t outstanding() const {return flying.size();}
    bool ready(Handle h) const {auto e=find(h);return e&&!e->busy;}
    // The root generation is the revision ticket. It remains meaningful
    // after its original slot is gone. Retiring one writer is not a revision.
    unsigned invalidate(uint64_t revision){
        unsigned n=0;
        for(auto &e:slots)if(e && e->revision==revision){e.reset();++n;}
        return n;
    }
    bool retire(Handle h){
        if(!find(h))return false;
        slots[h.slot].reset();
        return true;
    }
    // A fresh entry represents an empty context. Reset its private device
    // state before consuming the first token. A zero generation means miss.
    // A smaller grant is valid only for a caller-supplied hard bound
    // including rendered media rows and the entire remaining reply budget.
    Handle open(unsigned slot,unsigned bound=0){
        auto e=allocate(slot,bound ? bound : capacity);
        if(!e)return {};
        slots[slot]=e;
        return e->h;
    }
    // Grow in place. The caller must append the new page IDs to the device
    // table and signal completion before issuing any further operations.
    // A busy or over-budget request does not change the original grant.
    Fence grow(Handle h, unsigned bound) {
        auto e=find(h);
        if (!e || e->busy || e->readers || bound<=e->limit || bound>capacity) return 0;
        const size_t n=(bound-1)/Layout::rows+1, add=n-e->owners.size();
        if (add>pages.size()) return 0;
        std::vector<std::shared_ptr<Index>> extra;
        extra.reserve(add);
        for (size_t i=0;i<add;++i) extra.push_back(std::make_shared<Index>(pages));
        e->table.reserve(n);
        e->owners.reserve(n);
        e->past.ids.reserve(bound);
        // Complete every potentially throwing allocation before publication.
        auto id=bind({},e);
        for (auto &p:extra) {
            e->table.push_back(p->i);
            e->owners.push_back(std::move(p));
        }
        e->limit=bound;
        return id;
    }
    Fence read(Handle h){
        auto e=find(h);
        return e&&!e->busy ? bind(e,{}) : 0;
    }
    Fence write(Handle h,Prefix more){
        auto e=find(h);
        if(!e||e->busy||e->readers||more.ids.empty())return 0;
        size_t start=e->past.ids.size();
        if(more.ids.size()>e->limit-start)return 0;
        size_t next=start;
        for(auto &im:more.images){
            if(im.at<0||size_t(im.at)<next||im.rows<=0||im.id.empty())return 0;
            next=size_t(im.at)+im.rows;
            if(next>start+more.ids.size())return 0;
        }
        e->past.images.reserve(e->past.images.size()+more.images.size());
        return bind({},e,std::move(more));
    }
    // The caller supplies the expected consumed prefix from the request,
    // including image identities. One pool per model/configuration epoch.
    // A revision retires the old handle even when the text later reverts.
    Fork fork(Handle h,unsigned child,const Prefix& expected){
        auto src=find(h);
        if(!src||src->busy||src->past.ids.empty()||src->past.ids!=expected.ids||
           src->past.images!=expected.images)return {};
        auto dst=allocate(child,src->limit,src);
        if(!dst)return {};  // leave parent usable, defer or use private path
        auto ticket=bind(src,dst);
        slots[child]=dst;
        return {dst->h,ticket};
    }
    // The final, incomplete page belongs to the child. Copy only its valid
    // rows, plus the parent's private state. Never copy pending sampled IDs
    // into the consumed prefix. Retain source AND destination through DMA.
    View source(Fence f) const {
        auto &p=flying.at(f).src;
        if(!p)throw std::logic_error("no source");
        return p->view();
    }
    View destination(Fence f) const {
        auto &p=flying.at(f).dst;
        if(!p)throw std::logic_error("no destination");
        return p->view();
    }
    // Invoke on actual event completion, or after draining an interrupted
    // submission. Unknown completion status must keep the ticket pinned.
    // False means discard this result. Already accepted children can outlive
    // their parent, but cancelling the destination prevents publication.
    bool complete(Fence f,bool ok){
        auto it=flying.find(f);
        if(it==flying.end())return false;
        Op op=std::move(it->second);
        flying.erase(it);
        if(op.src)--op.src->readers;
        auto e=op.dst;
        if(!e)return ok && find(op.src->h)==op.src;
        e->busy=false;
        if(find(e->h)!=e)return false;
        if(!ok){retire(e->h);return false;}
        for(int32_t id:op.append.ids)e->past.ids.push_back(id);
        for(auto &im:op.append.images)e->past.images.emplace_back(std::move(im));
        return true;
    }
};
}
