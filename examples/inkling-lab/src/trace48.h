#pragma once
#include <array>

// Kept separate from the normal forward pass. A requested intermediate forces a
// scheduler boundary and can change fusion, batch replay, and buffer lifetimes.
struct Trace48 {
    enum Kind { INPUT, SCORES, IDS, WEIGHTS, GATE, SITU, DOWN, SUM, OUT, COUNT };
    static constexpr const char *names[COUNT]={
        "ffn_inp", "ffn_moe_probs_biased", "ffn_moe_argsort", "ffn_moe_weights_scaled",
        "ffn_moe_gate_up", "ffn_moe_situ", "ffn_moe_down", "ffn_moe_out", "l_out"};
    struct Sample {
        string name;
        vector<float> values;
        int visit;
    };
    vector<Sample> samples;
    array<int,COUNT> counts{};
    vector<int32_t> selected;
    struct Raw {
        size_t offsets[24][2]{};
        vector<uint8_t> data;
        explicit Raw(const string &dir){
            ifstream f(dir+"/full.gguf",ios::binary|ios::ate);
            require(f && f.tellg()>0 && f.tellg()<(32<<20),"无法读取原始专家");
            data.resize(size_t(f.tellg()));
            f.seekg(0);
            require(bool(f.read((char*)data.data(),data.size())),"无法加载原始专家");
            ifstream plan(dir+"/plan.txt");
            for(int i=0;i<24;i++){
                int type; uint32_t crc;
                for(int j=0;j<2;j++){
                    size_t &off=offsets[i][j];
                    require(bool(plan>>type>>off) && type==int(i%2?GGML_TYPE_Q4_0:GGML_TYPE_IQ4_NL)
                        && off<data.size() && data.size()-off>=128u*(2304u<<j),"原始专家偏移异常");
                }
                require(bool(plan>>crc),"分片表不完整");
            }
        }
    };
    const Raw &raw;
    bool ext;
    int verified=0,bad=0,htpMM=0;
    string error;
    // Diagnostic CPU replay only. The ordinary runs never modify the routing.
    vector<const Sample *> plan;
    int applied=0, changed=0;
    Trace48(const Raw &r,bool e):raw(r),ext(e){}
    void follow(const Trace48 &source){
        for(const auto &s:source.samples) if(s.name.find("ffn_moe_argsort-")==0) plan.push_back(&s);
        require(!plan.empty(),"缺少参考路由");
    }
    void replay(ggml_tensor *t,int visit){
        require(!ext && t->buffer && ggml_backend_buffer_is_host(t->buffer) &&
            size_t(visit)<plan.size() && plan[visit]->name==t->name &&
            plan[visit]->visit==visit && plan[visit]->values.size()==selected.size(),"路由重放位置不符");
        for(int m=0;m<t->ne[1];++m){
            int32_t row[8];
            for(int i=0;i<8;i++){
                float x=plan[visit]->values[8*m+i];
                require(x>=0 && x<128 && x==int(x),"重放路由编号非法");
                row[i]=int(x);
                require(find(row,row+i,row[i])==row+i,"重放路由重复");
            }
            changed+=!equal(row,row+8,selected.begin()+m*8);
            // Only the first eight IDs in the strided argsort output feed top-k.
            ggml_backend_tensor_set(t,row,m*t->nb[1],sizeof(row));
            ggml_backend_tensor_get(t,selected.data()+m*8,m*t->nb[1],sizeof(row));
            require(equal(row,row+8,selected.begin()+m*8),"路由重放回读不符");
            ++applied;
        }
    }

    static int kind(const ggml_tensor *t) {
        const string_view name(t->name);
        const auto dash=name.find('-');
        if(dash==name.npos || dash+1>=name.size() || name.find_first_not_of("0123456789",dash+1)!=name.npos) return -1;
        const string_view prefix=name.substr(0,dash);
        for(int i=0;i<COUNT;i++) if(prefix==names[i])return i;
        return -1;
    }
    // Use the actual MUL_MAT_ID index and weight inputs. The full model has a
    // strided view of 128 indices, while the slot map returns 8 dense indices.
    void check(const ggml_tensor *t,int ip,bool gate) {
        const auto *w=t->src[0], *ids=t->src[2];
        const size_t bytes=gate?4608:2304;
        require(t->op==GGML_OP_MUL_MAT_ID && ip>=0 && ip<24 && w && ids &&
            w->type==(ip%2?GGML_TYPE_Q4_0:GGML_TYPE_IQ4_NL) && w->ne[0]==64 &&
            w->ne[1]==(gate?128:64) && w->nb[2]==bytes && w->ne[2]==(ext?16:128)
            && ids->type==GGML_TYPE_I32 && ids->ne[0]==8 && ids->nb[0]==4 &&
            ids->ne[1]>=1 && ids->ne[1]<=2 && selected.size()==size_t(ids->ne[1])*8,
            string("专家矩阵形状或路由异常 ")+t->name);
        if(t->buffer && strcmp(ggml_backend_buffer_name(t->buffer),"HTP0")==0) ++htpMM;
        uint8_t buf[4608];
        for(int m=0;m<ids->ne[1];m++){
            int32_t row[8];
            ggml_backend_tensor_get(ids,row,m*ids->nb[1],sizeof(row));
            for(int k=0;k<8;k++){
                int slot=row[k],e=selected[8*m+k];
                require(slot>=0 && slot<w->ne[2] && e>=0 && e<128,"非法槽号或专家编号");
                // Hexagon tensor_get unpacks tiled IQ4_NL/Q4_0 to native GGUF bytes.
                ggml_backend_tensor_get(w,buf,slot*bytes,bytes);
                const auto *want=raw.data.data()+raw.offsets[ip][gate?1:0]+bytes*e;
                if((!ext && slot!=e) || memcmp(want,buf,bytes)!=0){
                    if(!bad) logf1("权重不符 · %s · 访问 %d · 行 %d · 排名 %d · 专家 %d · 实际索引 %d",
                        t->name,counts[IDS]-1,m,k,e,slot);
                    ++bad;
                }
                ++verified;
            }
        }
    }
    void record(ggml_tensor *t,int k){
        const int visit=counts[k]++;
        const int ip=atoi(strchr(t->name,'-')+1);
        Sample s{t->name,{},visit};
        if(k==IDS){
            require(t->type==GGML_TYPE_I32 && t->ne[0]==128 && (t->ne[1]==1 || t->ne[1]==2) && t->nb[0]==4,
                "排序输出形状异常");
            selected.resize(8*t->ne[1]);
            for(int r=0;r<t->ne[1];r++)ggml_backend_tensor_get(t,selected.data()+8*r,r*t->nb[1],32);
            if(!plan.empty()) replay(t,visit);
            s.values.assign(selected.begin(),selected.end());
        }else{
            require(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t)<=2048,
               string("跟踪张量布局异常 ")+t->name);
            s.values.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t,s.values.data(),0,ggml_nbytes(t));
            if(k==GATE || k==DOWN) check(t,ip,k==GATE);
        }
        samples.push_back(std::move(s));
    }
    static bool capture(ggml_tensor *t,bool ask,void *ptr){
        auto &self=*static_cast<Trace48*>(ptr);
        int k=kind(t);
        if(ask) return self.error.empty() && k>=0 && strchr(t->name,'-');
        try {if(k>=0)self.record(t,k);}
        catch(const exception &e){ self.error=e.what(); }
        catch(...){ self.error="回读失败"; }
        return true;
    }
    bool report(int steps) const {
        logf1("%s · 跟踪 %zu 节点 · HTP0 专家输出缓冲 %d/%d · 权重逐字节核对 %d 处 · 不符 %d",
            ext?"外置":"内置",samples.size(),htpMM,counts[GATE]+counts[DOWN],verified,bad);
        if(!error.empty()) note("跟踪中断 · "+error);
        bool ok=error.empty() && !bad && verified==(8+steps)*48*8*2;
        for(int k=0;k<COUNT;k++)if(counts[k]!=(4+steps)*48){
            logf1("跟踪缺项 · %s · %d/%d",names[k],counts[k],(4+steps)*48);ok=false;
        }
        return ok;
    }
    // Relative L2 uses CPU as reference. Expert-wise outputs are comparable
    // only when the two sorted top-k lists have the same order.
    static bool drift(const Trace48 &c,const Trace48 &h,bool forced){
        require(!c.samples.empty() && c.samples.size()==h.samples.size(),"后端跟踪数量不一致");
        int rows=0,sets=0,orders=0,overlap=0;
        int current=-1;
        bool aligned=true;
        const Sample *scores=nullptr;
        array<bool,COUNT> printed{};
        double input=0,gate=0;
        for(size_t i=0;i<c.samples.size();i++){
            const auto &a=c.samples[i],&b=h.samples[i];
            require(a.visit==b.visit && a.name==b.name && a.values.size()==b.values.size(),"后端跟踪未对齐");
            const int micro=a.visit/48,v=a.visit%48;
            int k=0;
            while(k<COUNT && a.name.compare(0,a.name.find('-'),names[k])!=0)++k;
            require(k<COUNT,"未知跟踪节点");
            if(a.visit!=current){current=a.visit;aligned=true;scores=nullptr;gate=-1;}
            const auto &x=a.values,&y=b.values;
            if(k==SCORES)scores=&a;
            if(k==IDS){
                for(size_t r=0;r<x.size();r+=8){
                    ++rows;
                    int common=0;
                    for(int j=0;j<8;j++)common+=find(y.begin()+r,y.begin()+r+8,x[r+j])!=y.begin()+r+8;
                    overlap+=common;
                    if(equal(x.begin()+r,x.begin()+r+8,y.begin()+r))continue;
                    ++orders;aligned=false;
                    if(common==8)continue;
                    if(!sets++){
                        string l,hids;
                        for(int j=0;j<8;j++){l+=" "+to_string(int(x[r+j]));hids+=" "+to_string(int(y[r+j]));}
                        logf1("首次集合变化 · 微批 %d · 访问 %d · 行 %zu · CPU%s · HTP%s",micro,v,r/8,l.c_str(),hids.c_str());
                        if(scores && scores->values.size()==x.size()*16){
                            auto first=scores->values.begin()+r*16;
                            vector<float> sorted(first,first+128);
                            sort(sorted.rbegin(),sorted.rend());
                            logf1("CPU 第 8/9 名分差 %.7g · 进入该层 MoE 前相对 L2 %.6g",sorted[7]-sorted[8],input);
                        }
                    }
                }
                continue;
            }
            if(!aligned && (k==WEIGHTS || k==GATE || k==SITU || k==DOWN))continue;
            double square=0,norm=0,mx=0;
            for(size_t j=0;j<x.size();j++){
                require(isfinite(x[j]) && isfinite(y[j]),"后端跟踪发现非有限值");
                double delta=double(x[j])-y[j];
                square+=delta*delta;norm+=double(x[j])*x[j];mx=max(mx,fabs(delta));
            }
            double rel=sqrt(square/max(norm,1e-30));
            if(rel>0.05 && !printed[k]){
                logf1("相对 L2 首超 5%% · 微批 %d · 访问 %d · %s · %.5g · 最大绝对差 %.6g",micro,v,a.name.c_str(),rel,mx);
                printed[k]=true;
            }
            if(k==INPUT)input=rel;
            if(k==GATE)gate=rel;
            if(k==OUT && ((!micro && (v==0 || v==5 || v==17 || v==29 || v==41)) || (v==47 && micro<6)))
                logf1("微批 %d · 访问 %d · 相对 L2  输入 %.5g · gate/up %.5g · 输出 %.5g",micro,v,input,gate,rel);
        }
        logf1("%s · 路由 %d 行 · 顺序不同 %d · 集合不同 %d · 专家重合 %d/%d",
            forced?"CPU 沿用 HTP 路由":"CPU 自然路由与 HTP",rows,orders,sets,overlap,8*rows);
        return rows>0 && (!forced || (!orders && c.applied==rows));
    }
    static bool compare(const Trace48 &a,const Trace48 &b){
        if(a.samples.size()!=b.samples.size() || a.samples.empty())return false;
        int ordered=0,different=0,rows=0;
        bool any=false,large=false;
        for(size_t i=0;i<a.samples.size();i++){
            const auto &p=a.samples[i],&q=b.samples[i];
            if(p.name!=q.name || p.visit!=q.visit || p.values.size()!=q.values.size()){
                note("跟踪顺序不同 · "+p.name+" / "+q.name);return false;
            }
            const auto &x=p.values,&y=q.values;
            if(p.name.find("ffn_moe_argsort-")==0){
                for(size_t r=0;r<x.size();r+=8){
                    rows++;
                    if(equal(x.begin()+r,x.begin()+r+8,y.begin()+r))continue;
                    bool same=is_permutation(x.begin()+r,x.begin()+r+8,y.begin()+r);
                    if(!ordered || (!same && !different)){
                        string l,h;
                        for(int j=0;j<8;j++){l+=" "+to_string(int(x[r+j]));h+=" "+to_string(int(y[r+j]));}
                        logf1("首次路由%s · 微批 %d · 访问 %d · %s · 行 %zu · 内%s · 外%s",
                            same?"顺序变化":"集合变化",p.visit/48,p.visit%48,p.name.c_str(),r/8,l.c_str(),h.c_str());
                    }
                    ordered++;different+=!same;
                }
            }else{
                float mx=0;size_t idx=0;
                for(size_t j=0;j<x.size();j++){
                    if(!isfinite(x[j]) || !isfinite(y[j])){note("非有限张量 · "+p.name);return false;}
                    float d=fabs(x[j]-y[j]);if(d>mx){mx=d;idx=j;}
                }
                if((mx>0 && !any) || (mx>=1e-4f && !large))
                    logf1("首次浮点%s · 微批 %d · 访问 %d · %s[%zu] · %.9g / %.9g · 差 %.9g",
                        any?"超限":"差异",p.visit/48,p.visit%48,p.name.c_str(),idx,x[idx],y[idx],mx);
                any|=mx>0;large|=mx>=1e-4f;
            }
        }
        logf1("跟踪对照 · top-8 共 %d 行 · 序列不同 %d · 集合不同 %d · 浮点%s",
            rows,ordered,different,large?"超限":any?"有微差":"逐值一致");
        return !ordered && !large;
    }
};
