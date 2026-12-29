#pragma once
#include "kernel_operator.h"
#include "shape.h"

namespace skiff {
using namespace AscendC;

// Same reductions as v0.1: 2,048 FP32 logits, max subtraction, then normalization.
// tmp and sum each have >= 1,024 elements; bc needs one 64-element broadcast.
__aicore__ inline void normalize(LocalTensor<float> w, LocalTensor<float> tmp,
                                 LocalTensor<float> sum, LocalTensor<float> bc) {
    Muls(w, w, 0.08838834764831845f, history);
    PipeBarrier<PIPE_V>();
    Max(tmp, w, w[1024], 1024);
    PipeBarrier<PIPE_V>();
    for (int j = 512; j >= 64; j /= 2) {
        Max(tmp, tmp, tmp[j], j);
        PipeBarrier<PIPE_V>();
    }
    WholeReduceMax(sum, tmp, 64, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Brcb(bc, sum, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams scalar{1, 1, 0, 8, 8, 0};
    Sub(w, w, bc, 64, 32, scalar);
    PipeBarrier<PIPE_V>();
    Exp(w, w, history);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sum, w, 64, 32, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(tmp, sum, 32, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Brcb(bc, tmp, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    Div(w, w, bc, 64, 32, scalar);
    PipeBarrier<PIPE_V>();
}
}  // namespace skiff
