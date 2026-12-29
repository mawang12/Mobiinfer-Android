#include "llama.h"
#include "profile.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#ifdef __ANDROID__
#include <jni.h>
#include <android/log.h>
#endif

using namespace std;
using Clock = chrono::steady_clock;
static double since(Clock::time_point t) {
    return chrono::duration<double>(Clock::now()-t).count();
}
static DspCollector collector;
static mutex logMutex;
static string pending, output;
static bool compact48=false;
static int sharedWaitCount=0;
static void note(const string &s) {
#ifdef __ANDROID__
    __android_log_write(ANDROID_LOG_INFO,"InklingLab",s.c_str());
    lock_guard<mutex> lock(logMutex);
    if (pending.size() < 48000) pending += s.substr(0,1200) + "\n";
#else
    fprintf(stderr,"%s\n",s.c_str());
#endif
}
template<class ...T> static void logf1(const char *fmt, T...args) {
    char buf[1024]; snprintf(buf,sizeof(buf),fmt,args...); note(buf);
}
static void logger(ggml_log_level level, const char *msg, void *) {
    if (level == GGML_LOG_LEVEL_DEBUG) {
        if(strstr(msg," profile-op ")) collector.accept(msg);
        return;
    }
    if (level == GGML_LOG_LEVEL_CONT) return;
    string s(msg);
    if(compact48 && s.find("Inkling shared input synchronization enabled")!=string::npos){
        if(++sharedWaitCount==1) note("已启用共享输入微批同步 · "+s);
        return;
    }
    if(compact48 && level==GGML_LOG_LEVEL_INFO && s.find("[hexagon-cfg]")==string::npos &&
        s.find("crc-verify-summary:")==string::npos && s.find("wire ABI")==string::npos &&
        s.find("hwinfo:")==string::npos) return;
    if(compact48 && level==GGML_LOG_LEVEL_WARN &&
        (s.find("vocab missing newline token")!=string::npos || s.find("special_eos_id")!=string::npos))return;
    if (level == GGML_LOG_LEVEL_INFO && s.find("ggml-hex:")==string::npos &&
        s.find("htp-probe")==string::npos && s.find("offloaded")==string::npos &&
        s.find("buffer size")==string::npos && s.find("MoE experts shared")==string::npos &&
        s.find("crc-verify-summary:")==string::npos && s.find("[moe-ssd] init pack=")==string::npos &&
        s.find("O_DIRECT:")==string::npos) return;
    while (!s.empty() && (s.back()=='\n' || s.back()=='\r')) s.pop_back();
    if(!s.empty()) note(s);
}
static void require(bool ok, const string &s) {
    if (!ok) throw runtime_error(s);
}
static ggml_backend_dev_t boot(bool htp,const string &dir) {
    if (!dir.empty()) {
        setenv("ADSP_LIBRARY_PATH",dir.c_str(),1);
        setenv("GGML_HEXAGON_LIBHTP_DIR",dir.c_str(),1);
    }
    setenv("GGML_HEXAGON_DEVICES","1",1);
    if (!htp) setenv("GGML_DISABLE_HEXAGON","1",1);
    setenv("OMP_WAIT_POLICY","PASSIVE",1);
    setenv("LLAMA_MOE_IO_THREADS","2",1);
    setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH","0",1);
    setenv("LLAMA_MOE_O_DIRECT","0",1);
    llama_log_set(logger,nullptr);
    note(htp ? "正在连接 FastRPC / HTP0" : "正在初始化 CPU");
    llama_backend_init();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(htp?"HTP0":"CPU");
    require(dev!=nullptr,htp?"未找到 HTP0，请查看 FastRPC 日志。可单独运行 CPU 测试。":"CPU 后端不可用");
    logf1("设备  %s · %s",ggml_backend_dev_name(dev),ggml_backend_dev_description(dev));
    if (htp) {
        auto reg = ggml_backend_dev_backend_reg(dev);
        using Fn = int(*)(ggml_backend_reg_t);
        auto getArch = (Fn)ggml_backend_reg_get_proc_address(reg,"ggml_backend_hexagon_get_arch");
        if(getArch) logf1("Hexagon v%d",getArch(reg));
    }
    return dev;
}

// Deliberately bypass the scheduler here. A pass on HTP0 must come from the device itself.
static float checkFA(ggml_backend_t backend, int M, bool quant, int S) {
    constexpr int D=128, H=24, K=8, B=1025;
    logf1("FLASH_ATTN_EXT · M=%d  KV=%d %s  24/8 heads  1,025 bins",M,S,quant?"Q8_0":"F16");
    unique_ptr<ggml_context,decltype(&ggml_free)> ctx(
        ggml_init({2u<<20,nullptr,true}),ggml_free);
    auto c=ctx.get();
    require(c,"创建 ggml 上下文失败");
    auto q=ggml_new_tensor_4d(c,GGML_TYPE_F32,D,M,H,1);
    auto k=ggml_new_tensor_4d(c,quant?GGML_TYPE_Q8_0:GGML_TYPE_F16,D,S,K,1);
    auto v=ggml_dup_tensor(c,k);
    auto mask=ggml_new_tensor_4d(c,GGML_TYPE_F16,S,M,1,1);
    auto sinks=ggml_new_tensor_1d(c,GGML_TYPE_F32,H);
    auto bias=ggml_new_tensor_3d(c,GGML_TYPE_F32,B,H,M);
    auto ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,S,M);
    auto dst=ggml_flash_attn_ext(c,q,k,v,mask,1.f/sqrtf(D),0.f,0.f);
    ggml_flash_attn_ext_set_sinks(dst,sinks);
    ggml_flash_attn_ext_set_bias(dst,bias,ids);
    ggml_set_name(dst,"inkling_fa_test");
    auto graph=ggml_new_graph_custom(c,32,false);
    ggml_build_forward_expand(graph,dst);
    unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors(c,backend),ggml_backend_buffer_free);
    require(buf!=nullptr,"FA 缓冲区分配失败");
    require(ggml_backend_supports_op(backend,dst),"所选后端不支持该索引偏置 FA，未回退到 CPU");
    vector<float> table(B*H*M,0.f), got(M*H*D,NAN);
    vector<int32_t> idx(S*M);
    vector<uint8_t> values(ggml_nbytes(v));
    for(int j=0;j<S*K;j++) {
        bool pos=((j+j/32)&1)!=0;
        uint8_t *row=values.data()+j*v->nb[1];
        if(quant) {
            require(v->nb[0]==34,"Q8_0 layout mismatch");
            for(int d=0;d<D/32;d++){
                ggml_fp16_t one=ggml_fp32_to_fp16(1.f);
                memcpy(row+34*d,&one,2);
                memset(row+34*d+2,pos?1:255,32);
            }
        } else {
            ggml_fp16_t sign=ggml_fp32_to_fp16(pos?1.f:-1.f);
            for(int d=0;d<D;d++) memcpy(row+2*d,&sign,2);
        }
    }
    for(int r=0;r<M;r++){
        for(int j=0;j<S;j++) idx[r*S+j]=(((j+j/32)^r)&1)?B-1:0;
        for(int h=0;h<H;h++){
            float b=(1+(h+3*r)%16)/16.f;
            table[(r*H+h)*B]=-b;
            table[(r*H+h)*B+B-1]=b;
        }
    }
    vector<char> zeros(ggml_nbytes(k),0);
    for(auto t:{q,k,mask,sinks}) ggml_backend_tensor_set(t,zeros.data(),0,ggml_nbytes(t));
    ggml_backend_tensor_set(v,values.data(),0,ggml_nbytes(v));
    ggml_backend_tensor_set(bias,table.data(),0,ggml_nbytes(bias));
    ggml_backend_tensor_set(ids,idx.data(),0,ggml_nbytes(ids));
    auto start=Clock::now();
    require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"FA 图计算失败");
    ggml_backend_tensor_get(dst,got.data(),0,ggml_nbytes(dst));
    double ms=since(start)*1000;
    float err=0;
    for(int i=0;i<M*H;i++){
        // QK=0, V=+/-1 in equal numbers, one additional zero-logit sink.
        float b=table[i*B+idx[(i/H)*S+1]];
        float ref=sinhf(b)/(coshf(b)+1.f/S);
        for(int d=0;d<D;d++){
            float val=got[i*D+d];
            require(isfinite(val),"FA 输出含 NaN 或 Inf");
            err=max(err,fabs(val-ref));
        }
    }
    logf1("M=%d · 最大绝对误差 %.6f · %.1f ms（含首次调度）",M,err,ms);
    return err;
}

using Model=unique_ptr<llama_model,decltype(&llama_model_free)>;
using Context=unique_ptr<llama_context,decltype(&llama_free)>;
static llama_token greedy(llama_context *ctx,int nv, vector<float>*capture=nullptr){
    const float *v=llama_get_logits_ith(ctx,-1);
    require(v,"无法获取 logits");
    for(int i=0;i<nv;i++) if(!isfinite(v[i])) throw runtime_error("logits 包含 NaN 或 Inf");
    if(capture) capture->insert(capture->end(),v,v+nv);
    return max_element(v,v+nv)-v;
}
static void decode(llama_context *ctx,llama_token *tokens,int n) {
    int rc=llama_decode(ctx,llama_batch_get_one(tokens,n));
    require(rc==0,"llama_decode 失败，返回码 "+to_string(rc));
}
// Count tensor placements only. Returning false on "ask" avoids requesting any
// extra copies. Output buffer placement does not measure time spent on the DSP.
struct Placement {
    int mm=0, htpMM=0, moe=0, htpMoe=0, fa=0, htpFA=0, indexed=0;
    static bool observe(ggml_tensor *t,bool ask,void *data) {
        if(!ask) return true;
        auto &p=*static_cast<Placement*>(data);
        if(t->op!=GGML_OP_MUL_MAT && t->op!=GGML_OP_MUL_MAT_ID && t->op!=GGML_OP_FLASH_ATTN_EXT) return false;
        const bool htp=t->buffer && strcmp(ggml_backend_buffer_name(t->buffer),"HTP0")==0;
        if(t->op==GGML_OP_MUL_MAT){p.mm++;p.htpMM+=htp;}
        if(t->op==GGML_OP_MUL_MAT_ID){p.moe++;p.htpMoe+=htp;}
        if(t->op==GGML_OP_FLASH_ATTN_EXT){p.fa++;p.htpFA+=htp;p.indexed+=t->src[6] && t->src[7];}
        return false;
    }
};
struct LoopRun {
    Placement place;
    DspRecords dsp;
    vector<float> logits;
    vector<llama_token> tokens;
    bool placed() const {return place.htpMM+place.htpMoe+place.htpFA>0;}
};

static float compareLogits(const vector<float> &a,const vector<float> &b){
    require(a.size()==448 && b.size()==a.size(),"自检输出长度有误");
    float delta=0;
    for(size_t i=0;i<a.size();i++){
        require(isfinite(a[i]) && isfinite(b[i]),"logits 或参考值含 NaN 或 Inf");
        delta=max(delta,fabs(a[i]-b[i]));
    }
    return delta;
}

static LoopRun runLoop(const string &dir,ggml_backend_dev_t dev,bool ext,bool profile){
    const bool htp=dev && ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU;
    const bool tiled=htp && ext;
    LoopRun run;
    logf1("Inkling2 Loop · %s · %s",htp?"HTP0 + CPU":"CPU",
        !ext?"内置专家 · 6 物理层 / 10 逻辑层":
        tiled?"外置 hexagon-tiled-v1 · CRC32 · 4 槽 / top-2":"外置原始分片 · 4 槽 / top-2");
    auto p=llama_model_default_params();
    ggml_backend_dev_t devices[]={htp?dev:nullptr,nullptr};
    p.n_gpu_layers=htp?99:0; p.devices=devices;
    p.use_extra_bufts=htp; p.use_mmap=false; p.load_mode=LLAMA_LOAD_MODE_NONE;
    const string ex=dir+(tiled?"/tiled":"/experts");
    if(ext){p.moe_experts_path=ex.c_str();p.moe_slot_bank=4;}
    // Only Hexagon supplies the alloc-only buffer for stripped tensors.
    const string model=dir+(tiled?"/resident.gguf":"/test.gguf");
    Model m(llama_model_load_from_file(model.c_str(),p),llama_model_free);
    require(m && llama_model_n_layer(m.get())==10 && llama_vocab_n_tokens(llama_model_get_vocab(m.get()))==64,"自检模型加载失败");
    auto cp=llama_context_default_params();
    if(dev){cp.cb_eval=Placement::observe;cp.cb_eval_user_data=&run.place;}
    cp.offload_kqv=cp.op_offload=htp;
    cp.n_ctx=64; cp.n_batch=16; cp.n_ubatch=2; cp.n_threads=cp.n_threads_batch=2;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    Context ctx(llama_init_from_model(m.get(),cp),llama_free);
    require(ctx!=nullptr,"自检上下文创建失败");
    llama_token seed[]={0,5,11,23,37,42};
    if(profile) collector.start();
    decode(ctx.get(),seed,6);
    for(int i=0;i<7;i++){
        auto token=greedy(ctx.get(),64,&run.logits);
        run.tokens.push_back(token);
        if(i<6) decode(ctx.get(),&token,1);
    }
    llama_synchronize(ctx.get());
    if(profile) run.dsp=collector.finish();
    if(dev){
        const auto &place=run.place;
        logf1("HTP0 输出缓冲区计数 · 矩阵 %d/%d · 专家 %d/%d · FA %d/%d · 带索引偏置 %d/%d",
            place.htpMM,place.mm,place.htpMoe,place.moe,place.htpFA,place.fa,place.indexed,place.fa);
    }
    if(profile){
        const auto &d=run.dsp;
        logf1("DSP 有效计时记录 · 批次 %d · 矩阵 %d · 专家 %d · FA %d",d.batches,d.mm.records,d.moe.records,d.fa.records);
        logf1("后端内核标记 HVX/HMX · 矩阵 %d/%d · 专家 %d/%d · FA %d/%d",
              d.mm.hvx,d.mm.hmx,d.moe.hvx,d.moe.hmx,d.fa.hvx,d.fa.hmx);
    }
    if(ext){
        llama_moe_io_telemetry io{};
        require(llama_moe_get_io_telemetry(ctx.get(),&io),"未能获取外置专家 I/O 记录");
        logf1("外置专家 I/O · 按需未命中 %lld · 读取 %lld 字节 · 等待 %.2f ms",
              (long long)io.total_miss,(long long)io.total_pread_bytes,io.total_wait_ns/1e6);
        require(io.total_pread_bytes>0,"未观察到外置专家读取");
    }
    vector<float> ref(448);
    ifstream file(dir+"/reference.f32",ios::binary);
    require((bool)file.read((char*)ref.data(),ref.size()*sizeof(float)),"缺少自检参考数据");
    float err=compareLogits(run.logits,ref);
    logf1("448 个 logits · 对比宿主机最大绝对误差 %.6f",err);
    require(err<0.02f,"与 x86 参考值偏差超过 0.02");
    return run;
}

static void compareRuns(const char *title,const LoopRun &a,const LoopRun &b,float tol){
    const float err=compareLogits(a.logits,b.logits);
    int same=0;
    for(size_t i=0;i<a.tokens.size();++i) same+=a.tokens[i]==b.tokens.at(i);
    logf1("%s · 最大误差 %.8f · 贪心 token 一致 %d/7",title,err,same);
    require(err<tol && same==7,string(title)+" 未通过，误差或贪心 token 超出要求");
}

static int checkTiled(const string &dir,ggml_backend_dev_t dev){
    note("外置专家对照 · 自带合成模型 · 允许 CPU 回退 · 已启用 DSP 计时");
    auto cpuDev=ggml_backend_dev_by_name("CPU");
    require(cpuDev,"无法获取同机 CPU 基线");
    auto cpu=runLoop(dir,cpuDev,false,true);
    require(!cpu.placed() && !cpu.dsp.batches,"CPU 基线出现意外的 HTP0 活动");
    auto embedded=runLoop(dir,dev,false,true);
    auto tiled=runLoop(dir,dev,true,true);
    compareRuns("同机 CPU vs HTP0 内置",cpu,embedded,0.02f);
    compareRuns("同机 CPU vs HTP0 外置",cpu,tiled,0.02f);
    compareRuns("HTP0 内置 vs 外置",embedded,tiled,1e-4f);
    for(auto run:{&embedded,&tiled}){
        const auto &p=run->place;
        if(!run->dsp.complete() || !p.htpMM || !p.htpMoe || !p.htpFA || p.indexed!=90 || p.fa!=90){
            note("数值及外置读取通过，HTP0 执行记录或索引偏置覆盖不足。");
            return 3;
        }
    }
    note("PASS · 内外置专家对照通过，两次混合推理均收到矩阵、专家及 FA 的 DSP 计时记录");
    return 1;
}

static int selftest(ggml_backend_dev_t dev,bool htp,const string &dir,bool hybrid=false){
    if(hybrid){
        require(htp,"混合自检需要 HTP");
        note("合成模型端到端测试 · 请求 HTP0 卸载，允许 CPU 回退");
        if(!runLoop(dir,dev,false,false).placed()){
            note("数值通过，未观察到 HTP0 上的矩阵、专家或 FA 输出。");
            return 3;
        }
        note("PASS · 混合推理数值通过，观察到 HTP0 输出缓冲区");
        return 1;
    }
    float worst=0;
    {
        unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
        require(backend!=nullptr,"后端初始化失败，请检查驱动和 DSP 库");
        for(bool quant:{false,true}) for(int rows:{1,7})
            worst=max(worst,checkFA(backend.get(),rows,quant,(quant||htp)?1024:64));
        if(!htp){
            note("长序列 CPU · F16 存储 / F32 累加");
            for(int rows:{1,7}) worst=max(worst,checkFA(backend.get(),rows,false,1024));
        }
    }
    if(!htp){
        auto embedded=runLoop(dir,nullptr,false,false);
        auto raw=runLoop(dir,nullptr,true,false);
        compareRuns("同机内置 vs 外置专家",embedded,raw,1e-4f);
    }
    require(worst<0.005f,"FA 最大误差超过 0.005，请核对各项结果");
    note(htp ? "PASS · HTP0 直接执行了四组索引偏置 FA" : "PASS · CPU 索引偏置和内外置 MoE 均通过");
    return 1;
}
static bool progress(float value,void *state) {
    int &reported=*(int*)state;
    int tenth=(int)(value*10);
    if(tenth>reported){reported=tenth; logf1("加载权重  %d%%",tenth*10);}
    return true;
}
static void generate(ggml_backend_dev_t dev,bool htp,int fd,string prompt,
                     const string &experts,int limit,bool chat,bool fa) {
    struct stat st{};
    require(fstat(fd,&st)==0 && S_ISREG(st.st_mode) && st.st_size>=32,"请选择保存在手机本地的可随机读取 GGUF");
    char magic[4];
    require(pread(fd,magic,4,0)==4 && !memcmp(magic,"GGUF",4),"文件头不是 GGUF");
    bool ext=!experts.empty();
    logf1("GGUF  %.2f GiB · %s",st.st_size/1073741824.,ext?"外置专家":"单文件");
    require(!htp || ext || st.st_size<=5LL*1024*1024*1024,
            "12 GB 测试配置限制单文件 HTP 加载至 5 GiB。请使用小模型或已拆分的外置专家包。");
    if(ext && htp) note(getenv("LLAMA_MOE_HTP_PACKED_DIR")?"HTP · 使用预打包分片":"HTP · 原始分片按需重排");
    auto p=llama_model_default_params();
    ggml_backend_dev_t devices[2]={htp?dev:nullptr,nullptr};
    p.devices=devices;
    p.n_gpu_layers=htp?99:0;
    p.use_mmap=!ext;
    p.load_mode=ext?LLAMA_LOAD_MODE_NONE:LLAMA_LOAD_MODE_MMAP;
    p.use_extra_bufts=htp;
    p.use_direct_io=false;
    int reported=0;
    p.progress_callback=progress; p.progress_callback_user_data=&reported;
    if(ext){
        p.moe_experts_path=experts.c_str();p.moe_slot_bank=16;
        note("MoE · 16 槽，微批 2，缓冲读取，关闭预取");
    }
    int copy=dup(fd);
    require(copy>=0,"打开模型失败");
    unique_ptr<FILE,decltype(&fclose)> f(fdopen(copy,"rb"),fclose);
    if(!f){close(copy);throw runtime_error("无法读取模型");}
    auto start=Clock::now();
    Model m(llama_model_load_from_file_ptr(f.get(),p),llama_model_free);
    require(m!=nullptr,"模型加载失败，请核对文件、分片及专家格式");
    char desc[256]={};
    llama_model_desc(m.get(),desc,sizeof(desc));
    logf1("%s · 加载 %.2f s",desc,since(start));
    auto vocab=llama_model_get_vocab(m.get());
    require(vocab && llama_vocab_n_tokens(vocab)>0 && llama_vocab_type(vocab)!=LLAMA_VOCAB_TYPE_NONE,"模型缺少分词器");
    if(chat) {
        const char *tmpl=llama_model_chat_template(m.get(),nullptr);
        llama_chat_message msg={"user",prompt.c_str()};
        vector<char> formatted(65536);
        int n=tmpl?llama_chat_apply_template(tmpl,&msg,1,true,formatted.data(),formatted.size()):-1;
        if(n>0 && n<(int)formatted.size()) prompt.assign(formatted.data(),n);
        else note("内置模板不可用，使用原始提示词");
    }
    vector<llama_token> tokens(1024);
    int n=llama_tokenize(vocab,prompt.data(),prompt.size(),tokens.data(),tokens.size(),true,true);
    require(n>0 && n+limit<=1024,"提示词为空或超出 1024 上下文，请缩短输入");
    auto cp=llama_context_default_params();
    cp.n_ctx=1024; cp.n_batch=128; cp.n_ubatch=ext?2:64;
    cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=fa?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv=htp;
    Context ctx(llama_init_from_model(m.get(),cp),llama_free);
    require(ctx!=nullptr,"上下文创建失败，请确认内存及后端兼容性");
    logf1("上下文 %u · 微批 %u · FA 请求%s · 贪心生成",llama_n_ctx(ctx.get()),llama_n_ubatch(ctx.get()),fa?"开启":"关闭");
    auto t0=Clock::now();
    for(int i=0;i<n;i+=128) decode(ctx.get(),tokens.data()+i,min(128,n-i));
    int nv=llama_vocab_n_tokens(vocab);
    auto next=greedy(ctx.get(),nv);
    double pp=since(t0);
    logf1("预填充 %d tokens · %.2f tok/s · 首 token %.2f s（不含加载）",n,n/pp,pp);
    t0=Clock::now();
    int emitted=0, steps=0;
    while(emitted<limit && !llama_vocab_is_eog(vocab,next)){
        char piece[8192];
        int len=llama_token_to_piece(vocab,next,piece,sizeof(piece),0,true);
        require(len>=0 && len<=(int)sizeof(piece),"解码 token 失败");
        {lock_guard<mutex> lock(logMutex);output.append(piece,len);}
        if(++emitted>=limit) break;
        decode(ctx.get(),&next,1);
        steps++;
        next=greedy(ctx.get(),nv);
    }
    double tg=since(t0);
    logf1("生成 %d tokens · 解码 %d 步 · %.2f tok/s · 总计 %.2f s",emitted,steps,steps?steps/tg:0.,since(start));
    if(!emitted) note("模型直接返回了结束标记，请尝试关闭对话模板");
}
#include "loop48.h"
#include "shapes.h"
#include "remap48.h"
#ifdef __ANDROID__
static string fromJava(JNIEnv *e, jbyteArray a) {
    string s(e->GetArrayLength(a),'\0');
    e->GetByteArrayRegion(a,0,s.size(),(jbyte*)s.data());
    return s;
}
extern "C" JNIEXPORT jint JNICALL Java_org_mobiinfer_inklab_Engine_run(
    JNIEnv *e,jclass,jboolean htp,jint mode,jbyteArray lib,jbyteArray fixture,jint fd,
    jbyteArray input,jbyteArray experts,jint limit,jboolean chat,jboolean fa) {
    try {
        const string dir=fromJava(e,fixture);
        const bool is48=mode==3 || mode==8;
        compact48=is48;
        if(is48){
            sharedWaitCount=0;
            require(htp && fd<0,"请使用 HTP0 自检");
            setenv("LLAMA_MOE_HTP_PACKED_DIR",(dir+"/tiled").c_str(),1);
            setenv("LLAMA_MOE_VERIFY_CRC","1",1);
            setenv("LLAMA_MOE_VERIFY_CRC_ONCE","0",1);
            setenv("GGML_HEXAGON_PROFILE","0",1);
        }
        if(mode==2){
            require(htp && fd<0,"不兼容的对照设置");
            setenv("GGML_HEXAGON_PROFILE","1",1);
            setenv("LLAMA_MOE_HTP_PACKED_DIR",(dir+"/tiled").c_str(),1);
            setenv("LLAMA_MOE_VERIFY_CRC","1",1);
            setenv("LLAMA_MOE_VERIFY_CRC_ONCE","0",1);
        }
        auto dev=boot(htp,fromJava(e,lib));
        if(mode==8)return diagnoseEdge(dir,dev);
        if(is48){
            note("准备合成分片，逐层核对宿主机 CRC32");
            auto reg=ggml_backend_dev_backend_reg(dev);
            pack48(dir,(PackExpert)ggml_backend_reg_get_proc_address(reg,"ggml_backend_pack_moe_expert"));
            bool warning=false;
            bool ok=loop48(dir,dev,&warning);
            ok&=shapes::checkRemap(dir,dev);
            if(!ok){note("未通过 · 请复制完整日志，保留同步标记和各组结果");return 4;}
            note("PASS · 48 层混合推理内外置、重放、同步及跟踪对照均通过");
            if(warning){
                note("CPU 与混合结果仍有差异（最大绝对差 ≥ 0.005 或首选 token 不同），请复制日志");
                return 5;
            }
            note("CPU 与混合最大绝对差 < 0.005，首选 token 一致");
            return 1;
        }
        if(mode==4){require(htp && fd<0,"请使用 HTP0 自检"); shapes::run(dev); return 1;}
        if(mode==2) return checkTiled(dir,dev);
        if(fd<0) return selftest(dev,htp,dir,mode==1);
        else generate(dev,htp,fd,fromJava(e,input),fromJava(e,experts),limit,chat,fa);
        return 1;
    } catch(const exception &err) { note(string("失败 · ")+err.what()); }
    catch(...) {note("未知 native 错误");}
    return 2;
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_org_mobiinfer_inklab_Engine_read(JNIEnv *e,jclass,jboolean text) {
    lock_guard<mutex> lock(logMutex);
    string &s=text?output:pending;
    auto a=e->NewByteArray(s.size());
    if(a){e->SetByteArrayRegion(a,0,s.size(),(const jbyte*)s.data()); if(!text)s.clear();}
    return a;
}
#else
int main(int argc,char **argv) {
    auto dev=boot(false,"");
    selftest(dev,false,"out/assets/fixture");
    // Exercise the same graph observer on the host. A CPU run must never
    // be reported as HTP offload.
    require(selftest(dev,true,"out/assets/fixture",true)==3,"误将 CPU 输出计为 HTP0");
    note("宿主机负向测试 · 后续三个路径均指定 CPU，预期 DSP 记录为零");
    require(checkTiled("out/assets/fixture",dev)==3,"CPU 模拟运行误报 DSP 计时记录");
    if(argc>1) {
        int fd=open(argv[1],O_RDONLY);
        generate(dev,false,fd,"What is 2+2? Answer briefly.","",12,true,true);
        printf("%s\n",output.c_str());
        close(fd);
    }
    return 0;
}
#endif
