#include "htp-repack.h"
#include "ggml.h"
#include <cstdint>
// This helper is linked on the host only. The fixture uses 64-column
// contiguous weights with 64 or 128 rows and no partial tiles.
extern "C" int unpack_fixture(void *raw, void *tiled, int type, int rows, size_t bytes){
    if ((type!=GGML_TYPE_IQ4_NL && type!=GGML_TYPE_Q4_0) ||
        (rows!=64 && rows!=128)) return 0;
    ggml_tensor t{};
    t.type=(ggml_type)type;
    t.ne[0]=64; t.ne[1]=rows; t.ne[2]=t.ne[3]=1;
    t.nb[0]=ggml_type_size(t.type);
    t.nb[1]=ggml_row_size(t.type,t.ne[0]);
    t.nb[2]=t.nb[3]=t.nb[1]*rows;
    if(t.nb[2]!=bytes) return 0;
    t.data=tiled;
    htp_unpack_tensor_tiled(raw,&t,0,bytes);
    return 1;
}
