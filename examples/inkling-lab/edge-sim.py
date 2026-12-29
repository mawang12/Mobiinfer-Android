from pathlib import Path
import numpy as np,os
h=Path(os.environ['ROOT'])/'ggml/src/ggml-hexagon'
t=h/'tests'
s=(t/'test-fa-longctx-sim.c').read_text()
a=s.index('static int run_fa_q8(');b=s.index('static int run_hmx_fa_q8(')
r=s[a:b]
r=r.replace('table && M == 1','force_hvx').replace('G, D, D,','G, 32, 32,').replace('/*has_sinks=*/false','/*has_sinks=*/true').replace('true, true, false, n_heads','true, true, true, n_heads')
r=r.replace('tq.nb[1] = D * sizeof(float);','tq.nb[1] = D * sizeof(float)*n_heads;').replace('tq.nb[2] = M * tq.nb[1];','tq.nb[2] = D*sizeof(float);').replace('tq.nb[3] = n_heads * tq.nb[2];','tq.nb[3] = M*tq.nb[1];')
r=r.replace('(D / 32u) * sizeof(block_q8_0)','D * sizeof(__fp16)').replace('HTP_TYPE_Q8_0','HTP_TYPE_F16').replace('tk.nb[0] = sizeof(block_q8_0);','tk.nb[0] = 2;').replace('tk.nb[1] = kv_row_bytes;','tk.nb[1] = kv_row_bytes*n_kv_heads;').replace('tk.nb[2] = nek1 * kv_row_bytes;','tk.nb[2] = kv_row_bytes;').replace('tk.nb[3] = n_kv_heads * tk.nb[2];','tk.nb[3] = nek1*tk.nb[1];')
r=r.replace('octx.src[6]    = table;', '''static float zero[128] __attribute__((aligned(128)))={0};
    const struct htp_tensor sink = {.data=(dma_addr_t)(uintptr_t)zero,.type=HTP_TYPE_F32,.ne={4,1,1,1},.nb={4,16,16,16}};
    octx.src[4]=&sink;
    octx.src[6]    = table;''')
s=s[:a]+'static bool force_hvx;\n'+r+s[b:]
a=s.index('static void test_indexed_bias');b=s.index('static void test_block_all_zero_edge_cases')
r=''
for name,data in [('q','Qcur-1'),('k','Kcur-1'),('v','Vcur-1'),('b','node_293'),('expect','kqv_out-1')]:
 r+='static float '+name+'[] __attribute__((aligned(128)))={'+','.join(map(str,np.fromfile('dump/'+data,'f')))+'};\n'
r+='''static void test_indexed_bias(uint8_t * vtcm_base, size_t budget, uint32_t n_hvx){
    enum { M=2, G=2, D=16, S=256, B=33 };
    static int32_t bins[M][S] __attribute__((aligned(128)));
    const struct htp_tensor idx={.data=(dma_addr_t)(uintptr_t)bins,.type=HTP_TYPE_I32,.ne={S,M,1,1},.nb={4,S*4,S*M*4,S*M*4}};
    const struct htp_tensor tab={.data=(dma_addr_t)(uintptr_t)b,.type=HTP_TYPE_F32,.ne={B,4,M,1},.nb={4,B*4,B*16,B*16*M}};
    memcpy(g_q_f32,q,sizeof(q)); memset(g_k_q8,0,S*32*2);memset(g_v_q8,0,S*32*2);
    for(int i=0;i<64;i++){((__fp16*)g_k_q8)[i]=k[i];((__fp16*)g_v_q8)[i]=v[i];}
    for(int i=0;i<2;i++)for(int j=0;j<S;j++){bins[i][j]=j<=i?i-j:32;g_mask_f16[i*S+j]=j<=i?0:-INFINITY;}
    for(int u=0;u<2;u++){
        force_hvx=u; run_stats_t stats;
        int st=run_fa_q8(vtcm_base,budget,1,M,G,2,D,S,256,0,g_dst_a,&stats,&tab,&idx);
        CHECK(!st,"replay status=%d",st);
        float ss=0,ref=0,mx=0;
        for(int i=0;i<128;i++){
            float diff=expect[i]-g_dst_a[i];
            ss+=diff*diff; ref+=expect[i]*expect[i]; mx=fmaxf(mx,fabsf(diff));
            if(i%16==0)printf("h%d ref=%f dsp=%f\\n",i/16,expect[i],g_dst_a[i]);
        }
        printf("%s layer 1 FA relative L2 %f max %f\\n",u?"HVX":"HMX",sqrtf(ss/ref),mx);
        CHECK(ss/ref<0.0001f,"FA drift!");
    }
}
'''
s=s[:a]+r+s[b:]
Path('test-fa-longctx-sim.c').write_text(s)
p=(t/'run-fa-longctx-sim-test.sh').read_text().replace('HEX_DIR=$(cd "$HERE/.." && pwd)','HEX_DIR='+str(h))
Path('sim.sh').write_text(p)
