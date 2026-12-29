#pragma once
#include <zlib.h>

// Ship the full weights once. Match all 24 Android-packed shards to offline host CRCs.
using PackExpert=size_t(*)(void *, const void *, int, int64_t, int64_t);
static void pack48(const string &dir, PackExpert pack) {
    require(pack!=nullptr,"缺少 Hexagon 专家打包函数");
    ifstream src(dir+"/full.gguf",ios::binary);
    ifstream plan(dir+"/plan.txt");
    require(src.good() && plan.good(),"缺少 48 层测试数据");
    constexpr size_t stride=6912;
    vector<uint8_t> raw(128*4608), shard(128*stride);
    for(int i=0;i<24;i++){
        for(int rows:{64,128}){
            int dtype=-1;
            size_t offset=0, bytes=64*rows/32*18;
            require((bool)(plan>>dtype>>offset) && dtype==int((i%2)?GGML_TYPE_Q4_0:GGML_TYPE_IQ4_NL)
                && pack(nullptr,nullptr,dtype,64,rows)==bytes,"分片打包参数不符");
            src.seekg(offset);
            require((bool)src.read((char*)raw.data(),128*bytes),"读取合成权重失败");
            for(int e=0;e<128;e++){
                auto dst=shard.data()+e*stride+(rows==64?0:2304);
                require(pack(dst,raw.data()+e*bytes,dtype,64,rows)==bytes,"量化专家重排失败");
            }
        }
        uint32_t crc=0;
        require((bool)(plan>>crc) && crc32(0,shard.data(),shard.size())==crc,
                "第 "+to_string(i)+" 层的打包结果与宿主机 CRC32 不符");
        char name[40];
        snprintf(name,sizeof(name),"/tiled/layer_%03d.bin",i);
        ofstream dst(dir+name,ios::binary|ios::trunc);
        dst.write((const char*)shard.data(),shard.size());
        dst.close();
        require(dst.good(),"写入测试分片失败，请检查缓存空间");
    }
    note("打包校验通过 · 24 个分片 · 3072 个专家 · IQ4_NL / Q4_0");
}

#include "trace48.h"
#include "edge.h"
#include "bias.h"
struct Run48 {
    vector<float> logits;
    vector<llama_token> top;
};
struct Diff48 {
    int first=-1,firstTop=-1,matched=0,peak=0;
    float worst=0,pre=0;
    double rmse=0;
    bool ok() const {return first<0;}
};
static Diff48 match48(const Run48 &a,const Run48 &b,const char *title,bool prefix=false){
    require(!a.top.empty() && !b.top.empty() && a.logits.size()==64*a.top.size() &&
        b.logits.size()==64*b.top.size() && (prefix || (a.top.size()==33 && b.top.size()==33)),
        "诊断输出数量有误");
    int steps=min(a.top.size(),b.top.size());
    Diff48 d;
    for(int i=0;i<steps;i++){
        bool hit=a.top[i]==b.top[i];
        if(!hit && d.firstTop<0)d.firstTop=i;
        d.matched+=hit;
        for(int j=64*i;j<64*i+64;j++){
            float delta=fabs(a.logits[j]-b.logits[j]);
            require(isfinite(delta),"logits 差值非有限");
            if(d.first<0 && (!hit || delta>=1e-4f)) d.first=i;
            if(delta>d.worst){d.worst=delta;d.peak=j;}
            if(!i)d.pre=d.worst;
            d.rmse+=double(delta)*delta;
        }
    }
    d.rmse=sqrt(d.rmse/(64*steps));
    logf1("%s · 预填 %.7g · 最大 %.8g @%d/%d · RMS %.6g · 首超限 %d · 首个 top1 分歧 %d · top1 %d/%d",
        title,d.pre,d.worst,d.peak/64,d.peak%64,d.rmse,d.first,d.firstTop,d.matched,steps);
    return d;
}
static Run48 forward48(llama_context *ctx,bool ext,int steps){
    Run48 result;
    result.logits.reserve((steps+1)*64);
    result.top.reserve(steps+1);
    llama_moe_io_telemetry before{},middle{},after{};
    if(ext) require(llama_moe_get_io_telemetry(ctx,&before),"无法读取专家计数器");
    llama_token seed[]={0,5,11,23,37,42,51,9};
    auto t0=Clock::now();
    decode(ctx,seed,8);
    result.top.push_back(greedy(ctx,64,&result.logits));
    double pre=since(t0);
    if(ext) require(llama_moe_get_io_telemetry(ctx,&middle),"预填充计数缺失");
    vector<double> lat;
    for(int step=0;step<steps;step++){
        llama_token id=(13+step*29)%64;
        auto t=Clock::now();
        decode(ctx,&id,1);
        result.top.push_back(greedy(ctx,64,&result.logits));
        lat.push_back(since(t)*1000);
    }
    llama_synchronize(ctx);
    require(result.top.size()==size_t(steps+1),"输出步数异常");
    if(steps==32){
        sort(lat.begin(),lat.end());
        logf1("预填 %.1f ms · 解码 P50 %.2f ms · P95 %.2f ms · logits CRC %08x",
            pre*1000,(lat[15]+lat[16])/2,lat[30],
            unsigned(crc32(0,(const Bytef*)result.logits.data(),result.logits.size()*sizeof(float))));
    }
    if(ext){
        require(llama_moe_get_io_telemetry(ctx,&after),"无法获取外置读数");
        auto bytes=after.total_pread_bytes-before.total_pread_bytes;
        logf1("未命中 · 预填 %lld · 解码 %.2f/步 · 总读取 %.2f MiB · 解码等待 %.2f ms/步",
            (long long)(middle.total_miss-before.total_miss),
            double(after.total_miss-middle.total_miss)/steps,bytes/1048576.,
            (after.total_wait_ns-middle.total_wait_ns)/1e6/steps);
        require(bytes>0 && after.total_pread_bytes>middle.total_pread_bytes,"未观测到解码分片读取");
    }
    return result;
}
enum class Probe48 { NORMAL, SYNC, TRACE, EDGE, NOFA, BIAS };
struct Pair48 { Run48 first,repeat; };
static Pair48 run48(const string &dir,ggml_backend_dev_t dev,bool ext,int ubatch=2,
        bool repeat=false,int steps=32,Probe48 probe=Probe48::NORMAL,Trace48 *trace=nullptr,edge::Capture *cap=nullptr,
        edge::BiasAudit *audit=nullptr){
    const bool htp=ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU;
    logf1("%s · %s · 微批 %d · 解码 %d 步",htp?"HTP0 混合":"CPU",ext?"外置":"内置",ubatch,steps);
    auto p=llama_model_default_params();
    ggml_backend_dev_t devices[]={htp?dev:nullptr,nullptr};
    p.n_gpu_layers=htp?99:0; p.devices=devices;
    p.use_extra_bufts=htp; p.use_mmap=false; p.load_mode=LLAMA_LOAD_MODE_NONE;
    string ex=dir+(htp?"/tiled":"/raw");
    if(ext){p.moe_experts_path=ex.c_str();p.moe_slot_bank=16;}
    string model=dir+(htp && ext?"/resident.gguf":"/full.gguf");
    unique_ptr<FILE,decltype(&fclose)> f(fopen(model.c_str(),"rb"),fclose);
    require(f!=nullptr,"缺少 48 层 GGUF");
    Model m(llama_model_load_from_file_ptr(f.get(),p),llama_model_free);
    require(m && llama_model_n_layer(m.get())==48 && llama_vocab_n_tokens(llama_model_get_vocab(m.get()))==64,
            "48 层 GGUF 文件流加载失败");
    auto cp=llama_context_default_params();
    cp.offload_kqv=cp.op_offload=htp;
    cp.n_ctx=256; cp.n_batch=128; cp.n_ubatch=ubatch; cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=probe==Probe48::NOFA?LLAMA_FLASH_ATTN_TYPE_DISABLED:LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if(probe==Probe48::BIAS){
        require(audit && !ext && !repeat && ubatch==2,"偏置检查参数有误");
        cp.cb_eval=edge::BiasAudit::eval;
        cp.cb_eval_user_data=audit;
    }
    if(probe==Probe48::EDGE){
        require(cap && !ext,"第二层诊断只允许内置模型");
        cp.cb_eval=edge::Capture::eval;
        cp.cb_eval_user_data=cap;
    }
    if(probe==Probe48::SYNC) cp.cb_eval=[](ggml_tensor *,bool ask,void *){return !ask;};
    if(probe==Probe48::TRACE){
        require(trace && trace->ext==ext,"缺少路由跟踪器");
        cp.cb_eval=Trace48::capture;
        cp.cb_eval_user_data=trace;
    }
    Context ctx(llama_init_from_model(m.get(),cp),llama_free);
    require(ctx && llama_n_ubatch(ctx.get())==uint32_t(ubatch),"48 层上下文或微批大小有误");
    Pair48 result;
    result.first=forward48(ctx.get(),ext,steps);
    if(repeat){
        note("清空 KV 与循环状态，原上下文重放");
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        result.repeat=forward48(ctx.get(),ext,steps);
    }
    return result;
}
static bool loop48(const string &dir,ggml_backend_dev_t dev,bool *cpuWarning=nullptr){
    const bool htp=ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU;
    note("24 物理层 / 48 次访问 · 128 选 8 · 16 槽 · 步 0 为预填结束，-1 表示未发生");
    note("无回调 · 固定输入 · 8 + 32 token");
    auto a=run48(dir,dev,false,2,true);
    auto b=run48(dir,dev,true,2,true);
    auto ab=match48(a.first,b.first,"默认内外");
    bool good=ab.ok();
    bool repA=match48(a.first,a.repeat,"内置重放").ok();
    bool repB=match48(b.first,b.repeat,"外置重放").ok();
    bool repAB=match48(a.repeat,b.repeat,"重放内外").ok();
    bool repCross=match48(a.first,b.repeat,"内置与外置重放").ok();
    good&=repA && repB && repAB && repCross;
    note("同机 CPU 参照 · 仅供定位，跨后端不参与判定");
    auto cpu=ggml_backend_dev_by_name("CPU");
    require(cpu,"缺少 CPU 后端");
    auto ref=htp?run48(dir,cpu,false).first:a.first;
    auto ca=match48(ref,a.first,"CPU 对内置");
    auto cb=match48(ref,b.first,"CPU 对外置");
    if(cpuWarning) *cpuWarning=ca.worst>=0.005f || cb.worst>=0.005f || ca.matched!=33 || cb.matched!=33;
    note("对照 A · 仅改为微批 1，消除双行路由");
    auto a1=run48(dir,dev,false,1).first;
    auto b1=run48(dir,dev,true,1).first;
    bool single=match48(a1,b1,"微批 1 内外").ok();
    note("对照 B · 微批 2，每个调度分段后同步，不回读中间值");
    auto as=run48(dir,dev,false,2,false,32,Probe48::SYNC).first;
    auto bs=run48(dir,dev,true,2,false,32,Probe48::SYNC).first;
    bool sync=match48(as,bs,"同步内外").ok();
    sync&=match48(a.first,as,"内置默认与同步").ok();
    sync&=match48(b.first,bs,"外置默认与同步").ok();
    note("对照 C · 逐层跟踪会改变调度 · 微批和访问均从 0 开始");
    Trace48::Raw raw(dir);
    Trace48 ta(raw,false),tb(raw,true);
    int steps=max(2,ab.first);
    auto at=run48(dir,dev,false,2,false,steps,Probe48::TRACE,&ta).first;
    auto bt=run48(dir,dev,true,2,false,steps,Probe48::TRACE,&tb).first;
    bool traced=ta.report(steps);
    traced&=tb.report(steps);
    if(ta.error.empty() && tb.error.empty())traced&=Trace48::compare(ta,tb);
    traced&=match48(at,bt,"跟踪内外",true).ok();
    traced&=match48(a.first,at,"内置默认与跟踪",true).ok();
    traced&=match48(b.first,bt,"外置默认与跟踪",true).ok();
    if(htp){
        logf1("共享输入同步标记 · %d 个混合上下文 / 预期 8",sharedWaitCount);
        good&=sharedWaitCount==8;
        if(ta.htpMM==0 || tb.htpMM==0){note("未观察到 HTP0 专家输出缓冲");good=false;}
    }
    if(ta.error.empty() && !ta.bad){
        note("对照 D · CPU 与混合逐层对比 · gate/up 为 -1 表示专家顺序不同，跳过该项");
        Trace48 tc(raw,false);
        auto ct=run48(dir,cpu,false,2,false,steps,Probe48::TRACE,&tc).first;
        auto cbase=match48(ref,ct,"CPU 默认与跟踪",true);
        match48(ct,at,"自然路由 CPU 与混合",true);
        if(tc.report(steps) && cbase.ok()){
            traced&=Trace48::drift(tc,ta,false);
            note("对照 E · CPU 只沿用混合推理记录的 top-8 编号，重新计算权重和其余算子");
            Trace48 fixed(raw,false);
            fixed.follow(ta);
            auto ft=run48(dir,cpu,false,2,false,steps,Probe48::TRACE,&fixed).first;
            logf1("CPU 重放路由 · 应用 %d 行 · 改写 %d 行",fixed.applied,fixed.changed);
            traced&=fixed.report(steps) && Trace48::drift(fixed,ta,true);
            match48(ft,at,"固定路由 CPU 与混合",true);
            match48(ct,ft,"CPU 自然与固定路由",true);
        }else traced=false;
    }
    logf1("汇总 · 默认内外 %s · 内重放 %s · 外重放 %s · 微批1 %s · 同步 %s · 跟踪 %s",
        ab.ok()?"通过":"失败",repA?"通过":"失败",repB?"通过":"失败",single?"通过":"失败",
        sync?"通过":"失败",traced?"通过":"失败");
    return good && single && sync && traced;
}

static Run48 edgeRun(const string &dir,ggml_backend_dev_t dev,edge::Capture &c){
    auto r=run48(dir,dev,false,2,false,0,Probe48::EDGE,nullptr,&c).first;
    require(c.error.empty(),"采集失败 · "+c.error);
    require(c.done && c.nodes.size()>=2 && c.nodes.front().name=="l_out-0" &&
        c.nodes.back().name=="ffn_inp-1","未找到第二层起止节点");
    return r;
}

static int diagnoseEdge(const string &dir,ggml_backend_dev_t dev){
    auto cpu=ggml_backend_dev_by_name("CPU");
    require(cpu,"CPU 不可用");
    bool htp=ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU;
    note("第 2 层（编号 1）· 48 层模型 · 仅内置专家 · 8 个固定输入 + 32 步");
    note("A · 无回调基线 · 完整 logits");
    auto a=run48(dir,cpu,false).first;
    auto b=run48(dir,dev,false).first;
    auto ab=match48(a,b,"微批 2 · CPU 与测试后端");
    bool warn=ab.worst>=0.005 || ab.matched!=33;
    note("B · 仅对比首个预填微批的前 2 个 token · 附带检查预填结束 logits");
    unique_ptr<ggml_backend,decltype(&ggml_backend_free)> replay(ggml_backend_dev_init(cpu,nullptr),ggml_backend_free);
    require(bool(replay),"无法创建 CPU 重算后端");
    edge::Capture ref,raw,bounds;
    bounds.sparse=true;
    auto c=edgeRun(dir,cpu,ref);
    auto s=edgeRun(dir,dev,bounds);
    auto h=edgeRun(dir,dev,raw);
    warn|=!match48(a,c,"CPU 默认与逐算子",true).ok();
    warn|=!match48(b,s,"测试后端默认与仅看边界",true).ok();
    warn|=!match48(b,h,"测试后端默认与逐算子",true).ok();
    auto describe=[&](const char *title,const edge::Capture &x,const edge::Capture &y){
        edge::Delta start(x.nodes.front().result,y.nodes.front().result);
        edge::Delta end(x.nodes.back().result,y.nodes.back().result);
        logf1("%s · 第 1 层输出相对 L2 %.6g · 第 2 层 MoE 前相对 L2 %.6g · 最大差 %.7g",
            title,start.rel,end.rel,end.mx);
        if(start.invalid() || end.invalid()){warn=true;note("边界出现非有限值，上述差值仅计有限对");}
    };
    describe("CPU 与仅看边界",ref,bounds);
    describe("CPU 与逐算子",ref,raw);
    describe("仅看边界与逐算子",bounds,raw);
    int seen=0;
    for(auto &v:raw.nodes)seen+=v.buffer=="HTP0";
    logf1("测试后端 · HTP0 输出缓冲 %d/%zu · 同步标记 %d",seen,raw.nodes.size(),sharedWaitCount);
    note("C · 全程为 CPU 原图与混合图的相对 L2，同输入为 CPU 按混合图实际输入重算该算子的相对 L2");
    note("定位门槛 · 非有限值，或相对 L2 > 5% 且最大绝对差 > 0.0005 · -1 表示未发生或没有可比值");
    note("只比较已写入的 KV，因果遮罩允许 -Inf，单独逐字节对照");
    bool complete=true;
    auto attempt=[&](const char *label,auto run){
        try{run();}
        catch(const exception &e){complete=false;logf1("%s 未完成 · %s · 继续独立对照",label,e.what());}
    };
    attempt("C/D",[&](){
        auto report=edge::compare(ref,raw,replay.get());
        warn|=report.first>=0 || report.firstBad>=0 || report.invalid>=0;
        if(report.firstBad>=0){
            note("D · 独立诊断运行 · 只在本次微批中用 CPU 同输入重算值替换指定节点，观察层末变化");
            auto repair=[&](vector<int> ids,const char *label){
                edge::Capture retry;
                retry.backend=replay.get();retry.correct=ids;retry.expected=&raw;
                edgeRun(dir,dev,retry);
                require(size_t(retry.replaced)==ids.size(),"重算替换数不完整");
                logf1("替换 %d 处 · 首处 #%d %s",retry.replaced,ids.front(),raw.nodes.at(ids.front()).label().c_str());
                describe(label,ref,retry);
            };
            repair({report.firstBad},"CPU 与替换首处后");
            if(report.faults.size()>1)repair(report.faults,"CPU 与替换全部超限处后");
        }else if(report.first>=0){
            note("D · 同输入未超限，检查上方首个全程超限节点的输入及 KV 写入");
        }else note("D · 单步未出现明显偏差，未替换任何输出");
    });
    note("E · 直接执行 PAD → MUL_MAT → SUB · 禁止调度回退 · 整图与逐步提交对照");
    attempt("E",[&](){
        unique_ptr<ggml_backend,decltype(&ggml_backend_free)> direct(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
        require(bool(direct),"无法创建直接执行后端");
        for(int n:{33,17,31,32,34,65,1025})for(int tokens:{2,1}){
            attempt("微图",[&](){warn|=!edge::directBias(direct.get(),ref,n,tokens);});
        }
    });
    note("F · 全部 48 次访问 · 同样回调下对比只读与修正 · 独立诊断，不改基线");
    Run48 observed;
    for(int pass=0;pass<2;pass++)attempt(pass?"F 修正":"F 只读",[&](){
        edge::BiasAudit audit;audit.repair=pass!=0;
        note(pass?"仅在输入正常且输出非有限或绝对误差超 0.0005 时替换偏置算子":"只读偏置算子");
        Run48 trial;
        try{trial=run48(dir,dev,false,2,false,32,Probe48::BIAS,nullptr,nullptr,&audit).first;}
        catch(const exception &e){logf1("偏置测试中断 · %s",e.what());audit.summary(48*36);throw;}
        warn|=!audit.summary(48*36);
        auto cross=match48(a,trial,pass?"CPU 与偏置修正":"CPU 与偏置只读");
        warn|=cross.worst>=0.005 || cross.matched!=33;
        if(!pass){
            observed=trial;
            warn|=!match48(b,observed,"默认与偏置只读").ok();
        }else if(!observed.top.empty())match48(observed,trial,"偏置只读与修正");
    });
    note("G · 无回调 · 微批 1");
    attempt("G",[&](){
        auto mCpu=run48(dir,cpu,false,1).first;
        auto m=run48(dir,dev,false,1).first;
        match48(b,m,"测试后端微批 2 与 1");
        match48(a,mCpu,"CPU 微批 2 与 1");
        auto ub=match48(mCpu,m,"微批 1 · CPU 与测试后端");
        warn|=ub.worst>=0.005 || ub.matched!=33;
    });
    note("H · 无回调 · 微批 2 · 两端都关闭 Flash Attention");
    attempt("H",[&](){
        auto ncpu=run48(dir,cpu,false,2,false,32,Probe48::NOFA).first;
        auto ndev=run48(dir,dev,false,2,false,32,Probe48::NOFA).first;
        auto nf=match48(ncpu,ndev,"关闭 FA · CPU 与测试后端");
        warn|=nf.worst>=0.005 || nf.matched!=33;
        match48(b,ndev,"测试后端 · FA 开与关");
        match48(a,ncpu,"CPU · FA 开与关");
    });
    if(!complete){note("诊断结束 · 部分检查未完成，请复制全部日志");return 4;}
    if(htp && (!seen || !sharedWaitCount)){note("未确认 HTP0 输出或共享输入同步");return 3;}
    note(warn?"诊断结束 · 检出数值差异，请复制全部日志":"诊断结束 · 基线及逐算子均未见明显偏差");
    return warn?6:1;
}
