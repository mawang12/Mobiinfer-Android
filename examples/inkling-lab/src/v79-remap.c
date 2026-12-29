
// Standalone v79 simulator, real matmul-ops.c with the project's sequential
// work queue and memcpy DMA stubs. Both paths use the same six HVX workers.
static void check_inkling(int wt,int M,int N){
    static struct htp_context ctx;
    static dma_queue dma0;
    const unsigned K=64,B=N==64?8:1,n=8*M*N,bytes=N*36;
    uint8_t *w=aligned_alloc(128,128*bytes);
    uint8_t *bank=aligned_alloc(128,16*bytes);
    float *x=aligned_alloc(128,K*B*M*4);
    float *y[2]={aligned_alloc(128,n*4),aligned_alloc(128,n*4)};
    int32_t ids[256] __attribute__((aligned(128)))={0};
    int32_t slots[32] __attribute__((aligned(128)))={0};
    int route[]={127,4,96,64,72,12,39,0,96,78,0,101,31,127,65,42};
    fill_tiled_weights(w,wt,128*bytes/576,0x56789u);
    for(unsigned tile=0;tile<128*bytes/576;tile++){
        uint16_t *scale=(uint16_t*)(w+tile*576+512);
        for(unsigned j=0;j<32;j++)scale[j]=0x2000+((tile+j*47)%1024);
    }
    for(unsigned j=0;j<K*B*M;j++)x[j]=((int)((j*41+7)%23)-11)*0.015625f;
    for(int i=0;i<8*M;i++){
        int j=0;while(route[j]!=route[i])j++;
        slots[i]=(j*7+3)%16;
        ids[(i/8)*128+i%8]=route[i];
        memcpy(bank+bytes*slots[i],w+bytes*route[i],bytes);
    }
    for(unsigned e=0;e<2;e++){
        unsigned E=e?16:128,P=e?8:128;
        struct htp_tensor tw={.type=wt,.data=(uintptr_t)(e?bank:w),.flags=HTP_TENSOR_TILED|HTP_TENSOR_WEIGHT,
            .ne={K,N,E,1},.nb={18,36,bytes,E*bytes},.size=E*bytes};
        struct htp_tensor tx={.type=HTP_TYPE_F32,.data=(uintptr_t)x,
            .ne={K,B,M,1},.nb={4,4*K,4*K*B,4*K*B*M},.size=K*B*M*4};
        struct htp_tensor ti={.type=HTP_TYPE_I32,.data=(uintptr_t)(e?slots:ids),
            .ne={8,M,1,1},.nb={4,P*4,P*M*4,P*M*4},.size=((M-1)*P+8)*4};
        struct htp_tensor ty={.type=HTP_TYPE_F32,.data=(uintptr_t)y[e],
            .ne={N,8,M,1},.nb={4,4*N,32*N,32*N*M},.size=4*n};
        struct htp_mm_kernel_params kp={0};
        kp.kernel_type=HTP_MM_KERNEL_HVX_QUANT_BLOCK;
        kp.n_hvx=6; kp.n_prefetch=8; kp.tile_size=htp_tensor_get_tile_size(wt);
        kp.aligned_tile_size=htp_tensor_get_tile_padded_size(wt);
        kp.act_row_size=htp_mm_tiled_act_row_size(wt,K);
        kp.div_ne1=init_fastdiv_values(B);
        kp.div_ne12=init_fastdiv_values(M);
        kp.div_ne12_ne1=init_fastdiv_values(M*B);
        init_sim_ctx(&ctx,&dma0,6);
        struct htp_ops_context octx={0};
        octx.ctx=&ctx; octx.op=HTP_OP_MUL_MAT_ID;octx.n_hvx=6;
        octx.src[0]=&tw;octx.src[1]=&tx;octx.src[2]=&ti;octx.dsts[0]=&ty;
        memcpy(octx.kernel_params,&kp,sizeof(kp));
        memset(y[e],e?0x01:0xFF,n*4);
        int rc=op_matmul_id(&octx);
        CHECK(rc==HTP_STATUS_OK,"MUL_MAT_ID rc=%d",rc);
    }
    unsigned diff=0,bad=count_bad_f32(y[0],n)+count_bad_f32(y[1],n);
    float mx=0,amp=0;
    for(unsigned i=0;i<n;i++){
        diff+=y[0][i]!=y[1][i];mx=fmaxf(mx,fabsf(y[0][i]-y[1][i]));
        amp=fmaxf(amp,fabsf(y[0][i]));
    }
    printf("type=%d M=%d N=%d diff=%u max=%g magnitude=%g bad=%u\n",wt,M,N,diff,mx,amp,bad);
    CHECK(!diff && !bad && amp>0,"remap parity");
    free(w);free(bank);free(x);free(y[0]);free(y[1]);
}
int main(void){
    for(int m=1;m<=2;m++)for(int n=64;n<=128;n*=2){
        check_inkling(HTP_TYPE_IQ4_NL,m,n);
        check_inkling(HTP_TYPE_Q4_0,m,n);
    }
    if(g_failures)return 1;
    printf("PASS: test-decode-mmid-nx-sim\n");return 0;
}
