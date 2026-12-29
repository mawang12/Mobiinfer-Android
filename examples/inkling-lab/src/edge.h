#pragma once
#include <array>

// Only the 64-wide synthetic fixture and the first two prompt tokens.
// Snapshot inputs before dispatch. In-place operators can alias their outputs.
namespace edge {
struct Invalid {
    int nan=0,pos=0,neg=0;
    size_t first=0;
    float value=0;
    int count() const {return nan+pos+neg;}
    void add(float v,size_t i){
        if(isfinite(v))return;
        if(!count()){first=i;value=v;}
        if(isnan(v))nan++;else if(v>0)pos++;else neg++;
    }
    void show(size_t id,const string &side,const array<int64_t,4> &ne)const{
        if(!count())return;
        uint32_t bits;memcpy(&bits,&value,sizeof(bits));
        size_t a=ne[0],b=ne[1],c=ne[2];
        logf1("  #%zu %s · NaN %d / +Inf %d / -Inf %d · 首个 [%zu] 坐标 (%zu,%zu,%zu,%zu) · 0x%08x",
            id,side.c_str(),nan,pos,neg,first,first%a,first/a%b,first/(a*b)%c,first/(a*b*c),unsigned(bits));
    }
};
struct Delta {
    Invalid left,right;
    size_t pairs=0;
    double rel=0,mx=0;
    size_t pos=0;
    Delta(const vector<float>&x,const vector<float>&y){
        require(!x.empty() && x.size()==y.size(),"对比形状不同");
        double n=0,e=0;
        for(size_t i=0;i<x.size();++i){
            left.add(x[i],i);right.add(y[i],i);
            if(!isfinite(x[i]) || !isfinite(y[i]))continue;
            if(!pairs)pos=i;
            ++pairs;
            double d=double(x[i])-y[i]; n+=double(x[i])*x[i];e+=d*d;
            if(fabs(d)>mx){mx=fabs(d);pos=i;}
        }
        rel=pairs?sqrt(e/max(1e-24,n)):-1; if(!pairs)mx=-1;
    }
    bool invalid() const {return left.count() || right.count();}
    bool large() const {return invalid() || (rel>0.05 && mx>0.0005);}
};
struct Input {
    ggml_type type=GGML_TYPE_COUNT;
    array<int64_t,4> ne{};
    array<size_t,4> nb{};
    vector<uint8_t> bytes;
    void read(const ggml_tensor *t){
        type=t->type;
        require(type==GGML_TYPE_F16 || type==GGML_TYPE_F32 || type==GGML_TYPE_I32 || type==GGML_TYPE_I64,
            string("不支持的单步输入类型 ")+ggml_type_name(type));
        copy_n(t->ne,4,ne.begin());copy_n(t->nb,4,nb.begin());
        size_t len=ggml_nbytes(t);
        require(len>0 && len<=262144 && len%ggml_type_size(type)==0,"单步读取范围异常");
        bytes.resize(len);ggml_backend_tensor_get(t,bytes.data(),0,len);
    }
    ggml_tensor *clone(ggml_context *ctx)const{
        if(bytes.empty())return nullptr;
        auto *s=ggml_new_tensor_1d(ctx,type,bytes.size()/ggml_type_size(type));
        copy_n(ne.begin(),4,s->ne);copy_n(nb.begin(),4,s->nb);
        require(ggml_nbytes(s)==bytes.size(),"克隆长度异常");
        memcpy(s->data,bytes.data(),bytes.size());
        return s;
    }
    vector<float> values(bool kv)const{
        vector<float> out;
        for(int l=0;l<ne[3];++l)for(int k=0;k<ne[2];++k)
        for(int j=0;j<(kv?min<int64_t>(ne[1],2):ne[1]);++j)for(int i=0;i<ne[0];++i){
            auto *p=bytes.data()+l*nb[3]+k*nb[2]+j*nb[1]+i*nb[0];
            float v=0;
            if(type==GGML_TYPE_F32) memcpy(&v,p,4);
            else if(type==GGML_TYPE_F16){ggml_fp16_t h;memcpy(&h,p,2);v=ggml_fp16_to_fp32(h);}
            else if(type==GGML_TYPE_I32){int32_t z;memcpy(&z,p,4);v=float(z);}
            else{int64_t z;memcpy(&z,p,8);v=float(z);}
            out.push_back(v);
        }
        return out;
    }
};
struct Node {
    string name,opname,buffer;
    enum ggml_op op=GGML_OP_NONE;
    array<int64_t,4> ne{};
    array<int32_t,GGML_MAX_OP_PARAMS/4> params{};
    array<Input,GGML_MAX_SRC> src;
    vector<float> result,local;
    static bool wanted(ggml_tensor *t){
        if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t)<=0)return false;
        switch(t->op){
            case GGML_OP_GET_ROWS:case GGML_OP_RMS_NORM:case GGML_OP_CONCAT:case GGML_OP_REPEAT:
            case GGML_OP_MUL_MAT:case GGML_OP_SOFT_MAX:case GGML_OP_MUL:case GGML_OP_ADD:
            case GGML_OP_SSM_CONV:case GGML_OP_SCALE:case GGML_OP_PAD:case GGML_OP_SUB:
            case GGML_OP_L2_NORM:case GGML_OP_FLASH_ATTN_EXT:case GGML_OP_CONT:
            case GGML_OP_UNARY: return true;
            default:return false;
        }
    }
    void before(ggml_tensor *t,bool sparse){
        name=t->name;op=t->op;opname=ggml_op_desc(t);
        buffer=t->buffer?ggml_backend_buffer_name(t->buffer):"?";
        copy_n(t->ne,4,ne.begin());
        static_assert(sizeof(params)==sizeof(t->op_params));
        memcpy(params.data(),t->op_params,sizeof(params));
        require(ggml_nelements(t)<=8192,"单步输出过大");
        if(name=="l_out-0" || sparse)return;
        for(int i=0;i<GGML_MAX_SRC;++i)if(t->src[i])src[i].read(t->src[i]);
    }
    void readback(ggml_tensor *t){
        require(t->op==op && name==t->name,"单步回读顺序异常");
        result.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t,result.data(),0,result.size()*sizeof(float));
    }
    void replay(ggml_backend_t cpu){
        if(name=="l_out-0")return;
        size_t arena=1024*1024;
        for(auto &s:src)arena+=s.bytes.size();
        unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({arena,nullptr,false}),ggml_free);
        require(bool(ctx),"CPU 单步内存不足");
        auto *out=ggml_new_tensor(ctx.get(),GGML_TYPE_F32,4,ne.data());
        out->op=op;out->flags|=GGML_TENSOR_FLAG_COMPUTE;
        memcpy(out->op_params,params.data(),sizeof(params));
        for(int i=0;i<GGML_MAX_SRC;++i)out->src[i]=src[i].clone(ctx.get());
        auto *g=ggml_new_graph_custom(ctx.get(),2,false);
        ggml_graph_add_node(g,out);
        require(ggml_backend_graph_compute(cpu,g)==GGML_STATUS_SUCCESS,"CPU 单步失败 "+name);
        auto *p=static_cast<float*>(out->data);
        local.assign(p,p+ggml_nelements(out));
    }
    string label()const{
        char text[192];
        snprintf(text,sizeof(text),"%s %s [%lld×%lld×%lld] %s",name.c_str(),opname.c_str(),
            (long long)ne[0],(long long)ne[1],(long long)ne[2],buffer.c_str());
        return text;
    }
};
struct Capture {
    vector<Node> nodes;
    string error;
    bool active=false,done=false;
    bool sparse=false;
    vector<int> correct;
    const Capture *expected=nullptr;
    ggml_backend_t backend=nullptr;
    int replaced=0;
    static bool eval(ggml_tensor *t,bool ask,void *data){
        auto &c=*static_cast<Capture*>(data);
        if(c.done || !c.error.empty())return !ask;
        try{
            if(ask){
                if(!strcmp(t->name,"l_out-0"))c.active=true;
                if(!c.active)return false;
                // ask precedes dispatch of the entire pending range. Finish
                // side effects before taking the next input snapshot.
                if(!c.sparse && (t->op==GGML_OP_SET_ROWS || t->op==GGML_OP_CPY))return true;
                if(!Node::wanted(t))return false;
                if(c.sparse && strcmp(t->name,"l_out-0") && strcmp(t->name,"ffn_inp-1"))return false;
                require(c.nodes.size()<220,"第二层采集范围过大");
                c.nodes.emplace_back();c.nodes.back().before(t,c.sparse);
            }else{
                if(t->op==GGML_OP_SET_ROWS || t->op==GGML_OP_CPY)return true;
                auto &s=c.nodes.back();
                s.readback(t);
                if(find(c.correct.begin(),c.correct.end(),int(c.nodes.size()-1))!=c.correct.end()){
                    require(c.expected && c.nodes.size()<=c.expected->nodes.size(),"复跑节点数量不符");
                    const auto &prior=c.expected->nodes.at(c.nodes.size()-1);
                    require(s.op==prior.op && s.ne==prior.ne && s.name==prior.name,"复跑节点已改变");
                    s.replay(c.backend);
                    require(s.local.size()==s.result.size() && all_of(s.local.begin(),s.local.end(),[](float f){return isfinite(f);}),"重算输出异常");
                    ggml_backend_tensor_set(t,s.local.data(),0,s.local.size()*4);
                    s.readback(t);
                    require(s.result==s.local,"单步替换后回读不符");
                    ++c.replaced;
                }
                if(s.name=="ffn_inp-1")c.done=true;
            }
        }catch(const exception&e){c.error=e.what();}
        catch(...){c.error="未知采集异常";}
        return ask?c.error.empty():true;
    }
};
struct Report {
    int first=-1,firstBad=-1,fa=-1,invalid=-1,nInvalid=0,nReplay=0;
    vector<int> faults;
};
static Report compare(const Capture &a,Capture &b,ggml_backend_t cpu){
    require(a.done && b.done && a.nodes.size()==b.nodes.size(),"两条路径算子数量不符");
    Report r;
    int shown=0,localShown=0;
    double peak=0;
    string worst;
    for(size_t i=0;i<a.nodes.size();i++){
        auto &x=a.nodes[i]; auto &y=b.nodes[i];
        require(x.op==y.op && x.opname==y.opname && x.ne==y.ne,"两条路径算子未对齐 "+x.name+" / "+y.name);
        const bool fa=y.op==GGML_OP_FLASH_ATTN_EXT;
        if(fa)r.fa=i;
        Delta full(x.result,y.result);
        bool contaminated=false;
        vector<pair<int,Delta>> inputs;
        for(int j=0;j<GGML_MAX_SRC;j++){
            if(y.src[j].bytes.empty() || x.src[j].bytes.empty() || (fa && (j==3 || j==7)))continue;
            bool kv=fa && (j==1 || j==2);
            inputs.emplace_back(j,Delta(x.src[j].values(kv),y.src[j].values(kv)));
            contaminated|=inputs.back().second.right.count()!=0;
        }
        y.local.clear();
        if(!contaminated)y.replay(cpu);
        const bool replayed=!y.local.empty();
        if(replayed)r.nReplay++;
        Delta local(replayed?y.local:y.result,y.result);
        bool bad=replayed && !local.left.count() && local.large();
        bool invalid=full.invalid() || local.invalid() || any_of(inputs.begin(),inputs.end(),
            [](const auto &p){return p.second.invalid();});
        if(invalid){
            if(r.invalid<0)r.invalid=int(i);
            r.nInvalid++;
        }
        if(replayed && !local.invalid() && local.rel>peak){peak=local.rel;worst=y.label();}
        bool milestone=i==0 || (i>=57 && i<=65) || y.name=="attn_out-1" || y.name=="ffn_inp-1" ||
            y.name=="Qcur-1" || y.name=="Kcur-1" || y.name=="Vcur-1" || y.name=="Rcur-1" ||
            fa || y.op==GGML_OP_SSM_CONV || (y.op==GGML_OP_MUL_MAT && y.ne[1]==3);
        bool first=full.large() && r.first<0;
        if(first)r.first=int(i);
        if(bad){
            if(r.firstBad<0)r.firstBad=int(i);
            r.faults.push_back(i);
        }
        if(milestone || invalid || first || (bad && localShown++<6) || (full.large() && shown++<3)){
            logf1("#%zu %s · 全程 %.6g · 同输入 %.6g · 同输入最大 %.6g%s%s",i,y.label().c_str(),full.rel,
                replayed?local.rel:-1,replayed?local.mx:-1,invalid?" · 含非有限值，指标仅计有限对":"",
                contaminated?" · 输入异常，跳过单步重算":"");
        }
        if(invalid){
            full.left.show(i,"CPU 输出",x.ne);full.right.show(i,"测试后端输出",y.ne);
            if(replayed)local.left.show(i,"CPU 同输入重算",y.ne);
            if(full.right.count() && replayed){
                size_t at=full.right.first;
                logf1("  同一位置 [%zu] · CPU %.7g · CPU 同输入 %.7g · 测试后端 %.7g",at,x.result[at],y.local[at],y.result[at]);
            }
        }
        if(invalid || first || (int(i)==r.firstBad) || fa){
            if(fa)for(int j:{3,7})if(!y.src[j].bytes.empty()){
                logf1("  src[%d] %s · 全字节%s",j,j==3?"遮罩":"桶索引",x.src[j].bytes==y.src[j].bytes?"相同":"不同");
            }
            for(auto &item:inputs){
                int j=item.first; auto &diff=item.second;
                bool kv=fa && (j==1 || j==2);
                auto ne=y.src[j].ne;
                if(kv)ne[1]=min<int64_t>(2,ne[1]);
                auto name="src["+to_string(j)+"]";
                logf1("  %s %s %s · 相对 L2 %.6g · 最大差 %.6g",name.c_str(),ggml_type_name(y.src[j].type),
                    kv?"已写入的 KV":"",diff.rel,diff.mx);
                diff.left.show(i,"CPU "+name,ne);diff.right.show(i,"测试后端 "+name,ne);
            }
            if(full.pairs)logf1("  全程峰值 [%zu] · CPU %.7g · 混合 %.7g",full.pos,x.result[full.pos],y.result[full.pos]);
            if(replayed && local.pairs)logf1("  同输入峰值 [%zu] · CPU 重算 %.7g · 原值 %.7g",local.pos,y.local[local.pos],y.result[local.pos]);
        }
    }
    logf1("对齐 %zu 个节点 · 同输入重算 %d 个 · 有限输出最大相对 L2 %.6g %s",a.nodes.size(),r.nReplay,peak,worst.c_str());
    logf1("首个非有限值 #%d · 涉及 %d 个节点 · 首个全程超限 #%d · 首个可重算超限 #%d · 可替换 %zu 处",r.invalid,r.nInvalid,r.first,r.firstBad,r.faults.size());
    require(r.fa>0 && a.nodes.size()>60,"缺少第二层的完整注意力路径");
    return r;
}
} // namespace edge
