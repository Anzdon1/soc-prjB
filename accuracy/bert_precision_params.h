#ifndef _BERT_PRECISION_PARAMS_H_
#define _BERT_PRECISION_PARAMS_H_

// ---------------------------------------------------
// 1. Before Attention: Q, K, V 
// ---------------------------------------------------
#define BERT_QKV_FIXED_POINT 0
#define BERT_QKV_W_WL     32
#define BERT_QKV_W_FL     16

#define BERT_QKV_DATA_WL  32
#define BERT_QKV_DATA_FL  16

// ---------------------------------------------------
// 2. After Attention: Dense
// ---------------------------------------------------
#define BERT_DENSE_FIXED_POINT 0
#define BERT_DENSE_W_WL     32
#define BERT_DENSE_W_FL     16

#define BERT_DENSE_DATA_WL  32
#define BERT_DENSE_DATA_FL  16

// ---------------------------------------------------
// 3. Feed-Forward Network 1 (FFN1) - Linear layer 1
// ---------------------------------------------------
#define BERT_FFN1_FIXED_POINT 0

#define BERT_FFN1_W_WL    32
#define BERT_FFN1_W_FL    16

#define BERT_FFN1_DATA_WL 32
#define BERT_FFN1_DATA_FL 16

// ---------------------------------------------------
// 4. Feed-Forward Network 2 (FFN2) - Linear layer 2
// ---------------------------------------------------
#define BERT_FFN2_FIXED_POINT 0

#define BERT_FFN2_W_WL    32
#define BERT_FFN2_W_FL    16 

#define BERT_FFN2_DATA_WL 32
#define BERT_FFN2_DATA_FL 16

#endif // _BERT_PRECISION_PARAMS_H_