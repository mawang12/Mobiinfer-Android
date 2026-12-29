#include "pad-ops.c"
#include "binary-ops.c"
int main(void){
    const uint64_t pa=((uint64_t)__rdcfg(__vtcm_base))<<16;
    add_translation_extended(1,(void*)(uintptr_t)pa,pa,PAGE_4M,7,6,0,0,3);
    static struct htp_context ctx;
    static dma_queue dq;
    init_sim_ctx(&ctx,&dq,6);
    ctx.vtcm_base=(void*)(uintptr_t)pa;ctx.vtcm_size=4u<<20;
    for(int collapse=0;collapse<=1;collapse++){
    printf("collapsed=%d\n",collapse);
    static float out[264] __attribute__((aligned(128)));
    struct htp_tensor a={.type=HTP_TYPE_F32,.data=(uintptr_t)x,.ne={4,33,1,1},.nb={4,16,528,528},.size=528};
    struct htp_tensor b={.type=HTP_TYPE_F32,.data=(uintptr_t)s,.ne={4,4,2,1},.nb={4,16,64,128},.size=128};
    struct htp_tensor y={.type=HTP_TYPE_F32,.data=(uintptr_t)out,.ne={33,4,2,1},.nb={4,132,528,1056},.size=1056};
    struct htp_mm_kernel_params kp={0};
    struct htp_tensor yc=y;
    if(collapse){
    b.ne[1]=8;b.ne[2]=1;b.nb[2]=128;
    yc.ne[1]=8;yc.ne[2]=1;yc.nb[2]=1056;
    kp.kernel_type=HTP_MM_KERNEL_HVX_F32_F32_VTCM;kp.n_hvx=6;kp.n_prefetch=16;
    struct htp_mm_hvx_vtcm_layout L;
    uint32_t rows=0;
    if(!htp_mm_hvx_solve_vtcm_params(kp.kernel_type,HTP_TYPE_F32,4,8,6,132,16,16,0,16,ctx.vtcm_size,&L,&rows))return 1;
    kp.m_chunk=rows<8?rows:0;kp.act_row_size=128;kp.vtcm_size=L.total_bytes;kp.vtcm_bias_size=L.bias_bytes;
    kp.div_ne1=init_fastdiv_values(8);kp.div_ne12=init_fastdiv_values(1);kp.div_ne12_ne1=init_fastdiv_values(8);
    kp.div_r2=init_fastdiv_values(1);kp.div_r3=init_fastdiv_values(1);
    }else{
    kp.kernel_type=HTP_MM_KERNEL_HVX_SMALLK;kp.flags=HTP_MM_FLAG_SWAP;kp.n_hvx=6;kp.m_chunk=64;kp.n_chunk=1;
    kp.div_ne1=init_fastdiv_values(4);kp.div_ne12=init_fastdiv_values(2);kp.div_ne12_ne1=init_fastdiv_values(8);
    kp.div_r2=init_fastdiv_values(2);kp.div_r3=init_fastdiv_values(1);
    }
    struct htp_ops_context o={0};
    o.ctx=&ctx;o.op=HTP_OP_MUL_MAT;o.n_hvx=6;o.src[0]=&a;o.src[1]=&b;o.dsts[0]=&yc;
    memcpy(o.kernel_params,&kp,sizeof(kp));
    for(int p=0;p<2;p++){
        memset(ctx.vtcm_base,p?0xff:0,65536);
        memset(out,255,sizeof(out));
        static float padded[132] __attribute__((aligned(128)));
        struct htp_tensor raw=a;
        raw.ne[1]=32;raw.size=raw.nb[2]=raw.nb[3]=512;raw.data=(uintptr_t)x;
        a.data=(uintptr_t)padded;
        struct htp_ops_context po={0};
        po.ctx=&ctx;po.op=HTP_OP_PAD;po.src[0]=&raw;po.dsts[0]=&a;po.op_params[3]=1;
        struct htp_pad_kernel_params pp={.kernel_type=HTP_PAD_KERNEL_HVX,.n_hvx=6,.total_rows=33,.elem_size=4};
        pp.div_ne1=pp.div_ne1_ne2=init_fastdiv_values(33);
        memcpy(po.kernel_params,&pp,sizeof(pp));memset(padded,255,sizeof(padded));
        int pr=op_pad(&po);
        printf("PAD rc=%d matches=%d\n",pr,memcmp(x,padded,sizeof(padded))==0);
        CHECK(pr==HTP_STATUS_OK && !memcmp(x,padded,sizeof(padded)),"pad failure %d",p);
        int rc=op_matmul(&o);
        float mx=0;int bad=0;
        for(int i=0;i<264;i++){float d=fabsf(out[i]-want[i]);if(!(d<1e-5f))bad++;mx=fmaxf(d,mx);}
        printf("matrix rc=%d cb=%d bad=%d mx=%g first=%g last=%g\n",rc,(int)kp.m_chunk,bad,mx,out[0],out[263]);
        CHECK(rc==HTP_STATUS_OK && bad==0,"matrix failure %d",p);
        static float sub[264] __attribute__((aligned(128)));
        struct htp_tensor z=y;
        if(!p)z.data=(uintptr_t)sub;
        struct htp_tensor f={.type=HTP_TYPE_F32,.data=(uintptr_t)sk,.ne={1,4,2,1},.nb={4,4,16,32},.size=32};
        struct htp_ops_context so={0};
        so.ctx=&ctx;so.op=HTP_OP_SUB;so.src[0]=&y;so.src[1]=&f;so.dsts[0]=&z;
        struct htp_binary_kernel_params bp={.kernel_type=HTP_BINARY_KERNEL_SCALAR,.n_hvx=6,.n_srcs=2,.split_at_ne01=1,
            .src0_row_size_aligned=256,.src1_row_size_aligned=128,.dst_row_size_aligned=256,.src1_size=128};
        bp.div_ne01=bp.div_ne11=init_fastdiv_values(4);
        bp.div_ne02=bp.div_ne12=init_fastdiv_values(2);
        bp.div_ne012=init_fastdiv_values(8);bp.div_ne13=init_fastdiv_values(1);
        struct htp_binary_vtcm_layout layout;
        htp_binary_vtcm_layout_build(&layout,&bp,ctx.vtcm_size);
        bp.rows_per_buffer=layout.rows_per_buffer;bp.vtcm_size=layout.total_bytes;
        memcpy(so.kernel_params,&bp,sizeof(bp));
        memset(sub,255,sizeof(sub));int sr=op_binary(&so);
        float *result=(float*)(uintptr_t)z.data;
        mx=0;bad=0;
        for(int i=0;i<264;i++){float d=fabsf(result[i]-after[i]);if(!(d<1e-5f))bad++;mx=fmaxf(d,mx);}
        printf("SUB inplace=%d rc=%d bad=%d mx=%g first=%g last=%g\n",p,sr,bad,mx,result[0],result[263]);
        CHECK(sr==HTP_STATUS_OK && bad==0,"sub failure %d",p);
    }
    }
    if(g_failures)return 1;
    printf("PASS: 33-bin bias chain\n");return 0;
}
