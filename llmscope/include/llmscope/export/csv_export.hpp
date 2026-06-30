#pragma once
#include "../core/intern.hpp"
#include "../core/types.hpp"
#include <ostream>
#include <span>

namespace llmscope {

// Flat CSV export of a trace event stream. One row per node event. Intended for
// quick analysis in a spreadsheet or pandas.
inline void to_csv(std::ostream& os, std::span<const TraceEvent> events,
                   const StringInternTable& names) {
    os << "seq,trace_id,span_id,session,token,layer,block,type,device,latency_ms,"
          "out_d0,out_d1,out_d2,out_d3,dtype,stat_valid,mean,stddev,min,max,sparsity,anomaly\n";
    for (const auto& e : events) {
        os << e.seq << ',' << to_hex(e.ctx.trace) << ',' << to_hex(e.ctx.span) << ','
           << e.session_id << ',' << e.token_index << ',' << names.resolve(e.layer_id) << ','
           << e.layer_index << ',' << to_string(e.type) << ',' << to_string(e.device) << ','
           << e.latency_ms() << ',' << e.out_shape.dims[0] << ',' << e.out_shape.dims[1] << ','
           << e.out_shape.dims[2] << ',' << e.out_shape.dims[3] << ',' << to_string(e.out_shape.dtype)
           << ',' << (e.stats.valid ? 1 : 0) << ',' << e.stats.mean << ',' << e.stats.stddev << ','
           << e.stats.min << ',' << e.stats.max << ',' << e.stats.sparsity << ',' << e.anomaly << '\n';
    }
}

}  // namespace llmscope
