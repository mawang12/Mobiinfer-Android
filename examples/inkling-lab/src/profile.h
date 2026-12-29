#pragma once
#include <cstdio>
#include <mutex>
#include <string_view>

// GGML_HEXAGON_PROFILE=1: ggml_hexagon_dump_op_prof() is called after
// dspqueue replies, once for each descriptor. Ignore unexecuted, zero-filled
// descriptors when an opbatch ends early. Kernel names come from the host
// solver and should not be treated as hardware utilization counters.
struct DspRecords {
    struct Group {
        int records=0, hvx=0, hmx=0;
        void add(std::string_view params) {
            ++records;
            if(params.substr(0,3)=="hvx") ++hvx;
            if(params.substr(0,3)=="hmx") ++hmx;
        }
    };
    Group mm, moe, fa;
    int batches=0;
    bool complete() const { return batches && mm.records && moe.records && fa.records; }
    void parse(std::string_view msg) {
        constexpr std::string_view prefix="ggml-hex: HTP0 profile-op ";
        if(msg.substr(0,prefix.size())!=prefix) return;
        msg.remove_prefix(prefix.size());
        auto first=msg.find('|');
        if(first==msg.npos) return;
        auto op=msg.substr(0,first);
        auto end=msg.rfind("|usec ");
        if(end==msg.npos || end<=first) return;
        unsigned usec=0;
        unsigned long long cycles=0;
        if(std::sscanf(msg.data()+end,"|usec %u cycles %llu",&usec,&cycles)!=2 || (!usec && !cycles)) return;
        auto start=msg.rfind('|',end-1)+1;
        auto params=msg.substr(start,end-start);
        if(op=="OPBATCH") ++batches;
        else if(op.find("MUL_MAT_ID")!=op.npos) moe.add(params);
        else if(op.find("FLASH_ATTN_EXT")!=op.npos) fa.add(params);
        else if(op.find("MUL_MAT")!=op.npos) mm.add(params);
    }
};

class DspCollector {
    std::mutex mu;
    DspRecords data;
    bool active=false;
public:
    void start() {
        std::lock_guard<std::mutex> lock(mu);
        data={}; active=true;
    }
    void accept(const char *line) {
        std::lock_guard<std::mutex> lock(mu);
        if(active) data.parse(line);
    }
    DspRecords finish() {
        std::lock_guard<std::mutex> lock(mu);
        active=false;
        return data;
    }
};
