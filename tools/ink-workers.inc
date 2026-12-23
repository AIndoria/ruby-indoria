// Included inside the server setup after the ordinary chat renderer. This is
// a single authenticated orchestrator, with no tool execution or callbacks.
struct WorkerRecord {
    uint64_t rev;
    std::string evidence;
    std::shared_ptr<Job> job;
};
struct WorkerBook {
    std::mutex mu;
    uint64_t next=0;
    std::map<std::string,WorkerRecord> records;
};
if (getenv("G9_INK_WORKERS") && std::string(getenv("G9_INK_WORKERS"))=="1") {
    auto *slots=dynamic_cast<InkSlots*>(&eng);
    if (!slots || !getenv("G9_INK_POOL_PAGES") || api_key.empty()) {
        fprintf(stderr,"experimental workers require paged Inkling and an API key\n");
        return 1;
    }
    auto book=std::make_shared<WorkerBook>();
    svr.Post("/experimental/workers/(prepare|fork|collect|retire)",
        [&,book,slots](const httplib::Request &rq, httplib::Response &res) {
        auto send=[&](int status,json obj) {
            res.status=status;
            res.set_content(obj.dump(-1,' ',false,json::error_handler_t::replace),"application/json");
        };
        json in;
        if (auto err=parse_body(rq,in);!err.empty()) return oai_err(res,400,err);
        try {
            std::string op=rq.matches[1].str();
            std::string evidence,task;
            std::shared_ptr<Job> parent;
            if (op=="prepare") {
                evidence=in.at("evidence").get<std::string>();
                if (evidence.empty()) return oai_err(res,400,"empty evidence");
            } else {
                auto handle=in.at("handle").get<std::string>();
                auto revision=in.at("revision").get<uint64_t>();
                std::lock_guard<std::mutex> guard(book->mu);
                auto found=book->records.find(handle);
                if (found==book->records.end() || revision!=found->second.rev)
                    return oai_err(res,409,"stale or unknown worker");
                auto j=found->second.job;
                if (op=="retire") {
                    slots->retire_worker(j);
                    book->records.erase(found);
                    return send(200,{{"status","retired"},{"revision",revision}});
                }
                std::lock_guard<std::mutex> read(j->mu);
                if (!j->fin) return send(202,{{"status","pending"},{"revision",revision}});
                if (!j->err.empty() || j->out.finish=="cancelled")
                    return oai_err(res,409,j->err.empty()?"cancelled":j->err);
                if (op=="collect") {
                    json out={{"revision",revision},{"prompt_tokens",j->T.size()}};
                    if (j->prepare_root) {
                        out["status"]="prepared";
                        out["pending_token"]=false;
                    } else {
                        out["status"]="complete";
                        out["finish"]=j->out.finish;
                        out["reused_tokens"]=j->out.n_reused;
                        out["shared_pages"]=j->parent->T.size()/256;
                        out["content"]=Text::inkling_parse(j->out.text,false,false).content;
                    }
                    return send(200,out);
                }
                if (!j->prepare_root) return oai_err(res,409,"fork requires a prepared root");
                parent=j;
                evidence=found->second.evidence;
                task=in.at("task").get<std::string>();
                if (task.empty()) return oai_err(res,400,"empty task");
            }
            const auto budget=parent ? in.value("max_tokens",int64_t(512)) : 1;
            if (budget<1 || budget>n_ctx) return oai_err(res,400,"invalid reply budget");
            auto render=[&](const std::string &suffix) {
                json msg={{"role","user"},{"content",evidence+"\n\nAssignment:\n"+suffix}};
                return prepare(json{{"messages",json::array({msg})},{"temperature",0.0},{"max_tokens",budget}});
            };
            auto p=render(parent ? task : "A");
            if (!parent) {
                // Stop before the rendered assignment. Recheck actual IDs on
                // every fork, including any tokenizer merges at the boundary.
                auto b=render("9");
                size_t n=0;
                while (n<p.toks.size() && n<b.toks.size() && p.toks[n]==b.toks[n]) ++n;
                if (n && n%256==0) --n;
                if (!n) return oai_err(res,400,"empty rendered prefix");
                p.toks.resize(n);
            } else if (p.toks.size()<=parent->T.size() ||
                       !std::equal(parent->T.begin(),parent->T.end(),p.toks.begin())) {
                return oai_err(res,409,"rendered prefix changed");
            }
            if (p.toks.size()+budget+8>size_t(n_ctx)) return oai_err(res,400,"context limit");
            auto j=std::make_shared<Job>();
            j->T=std::move(p.toks);
            j->r=std::move(p.g);
            j->r.gone=std::make_shared<std::atomic<bool>>(false);
            j->prepare_root=!parent;
            j->parent=parent;
            std::lock_guard<std::mutex> guard(book->mu);
            if (parent && parent->gone()) return oai_err(res,409,"retired during rendering");
            if (book->records.size()>=32) return oai_err(res,429,"retire unused handles");
            std::random_device rand;
            std::string handle;
            for (int i=0;i<4;++i) handle+=std::to_string(rand())+"-";
            auto rev=++book->next;
            handle+=std::to_string(rev);
            book->records.emplace(handle,WorkerRecord{rev,parent?"":std::move(evidence),j});
            slots->submit_worker(j);
            send(202,{{"handle",handle},{"revision",rev}});
        } catch(const std::exception &e) { oai_err(res,400,e.what()); }
    });
}
