#include "tflm_ops.h"

#include "layernorm_fusion.h"

void tflm_register_project_ops(ProjectOpResolver* resolver) {
    resolver->AddAdd(aaml::WrapLayerNormAdd(tflite::Register_ADD()));
    resolver->AddBatchMatMul();
    resolver->AddCast();
    resolver->AddDequantize();
    resolver->AddFullyConnected();
    resolver->AddGather();
    resolver->AddMean(aaml::WrapLayerNormMean(tflite::Register_MEAN()));
    resolver->AddMul(aaml::WrapLayerNormMul(tflite::Register_MUL()));
    resolver->AddQuantize();
    resolver->AddReshape();
    resolver->AddRsqrt(
        aaml::WrapLayerNormRsqrt(tflite::ops::micro::Register_RSQRT()));
    resolver->AddSoftmax();
    resolver->AddSquaredDifference(aaml::WrapLayerNormSquaredDifference(
        tflite::Register_SQUARED_DIFFERENCE()));
    resolver->AddStridedSlice();
    resolver->AddSub(aaml::WrapLayerNormSub(tflite::Register_SUB()));
    resolver->AddTanh();
    resolver->AddTranspose();
    resolver->AddRelu();
}