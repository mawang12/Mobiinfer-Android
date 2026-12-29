#include "profile.h"
#include <cassert>
int main(){
    DspCollector c;
    const char *mm="ggml-hex: HTP0 profile-op MUL_MAT|a -> b|d|t|s|hvx-smallk nhvx 6 vtcm 0|usec 0 cycles 12 start 10 mhz 0.0";
    const char *moe="ggml-hex: HTP0 profile-op SWIGLU+MUL_MAT_ID_SLAB_N|x|d|t|s|hmx-tiled nhvx 6|usec 2 cycles 43 start 9 mhz 21.5";
    const char *fa="ggml-hex: HTP0 profile-op FLASH_ATTN_EXT|a x NONE -> out|d|t|s|hvx nhvx 6|usec 10 cycles 32 start 90 mhz 3.2";
    c.accept(mm);
    c.start();
    c.accept("ggml-hex: HTP0 execute-op MUL_MAT|x|usec 1 cycles 3");
    c.accept("ggml-hex: HTP1 profile-op MUL_MAT|x|usec 1 cycles 3");
    c.accept("ggml-hex: HTP0 profile-op MUL_MAT_ID|x|usec 0 cycles 0 start 0 mhz 0.0");
    c.accept("ggml-hex: HTP0 profile-op MUL_MAT_ID|usec ?");
    c.accept("ggml-hex: HTP0 profile-op ADD|MUL_MAT_ID|usec 1 cycles 234");
    c.accept("ggml-hex: HTP0 profile-op OPBATCH|----|n-ops 3|----|----|----|usec 22 cycles 4444 start 0 mhz 0");
    c.accept(mm);c.accept(moe);c.accept(fa);
    auto d=c.finish();
    assert(d.complete() && d.batches==1 && d.mm.records==1 && d.mm.hvx==1 && d.moe.records==1 &&
           d.moe.hmx==1 && d.fa.records==1 && d.fa.hvx==1);
    c.start();
    c.accept(fa);
    assert(!c.finish().complete());
    puts("DSP profile parser tests passed");
}
