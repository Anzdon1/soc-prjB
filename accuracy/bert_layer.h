#include <math.h>
#include "bert_precision.h"
#include "bert_precision_params.h"

enum BertLayerType {
    LAYER_QKV_PROJECTION,      
    LAYER_ATTN_PROJECTION,      
    LAYER_FFN1,               
    LAYER_FFN2,
    LAYER_DEFAULT
};

// -----------------------------------------------------------------------------
// Floating Point Implementations
// -----------------------------------------------------------------------------

void BertMatrixVector_float(int seq_batch, int row, int col,
                    float *matrix, float *vector, float *bias, float *out){

    for (int s=0; s<seq_batch; s++){
        for (int in_c=0; in_c<row; in_c++){
            for (int out_c=0; out_c<col; out_c++){
                out[col*s+out_c] += matrix[col*in_c+out_c] * vector[row*s+in_c]; 
            }
        }

        for (int out_c=0; out_c<col; out_c++){
            out[col*s+out_c] += bias[out_c];
        }
    }
}


void BertAttention_float(int seq_batch, int dim, int head, int mask, float *query, float *key, float *value, float *output){

    float *attn_out = (float*)malloc(sizeof(float)*seq_batch*dim*head);
    float **score = (float**)malloc(sizeof(float*)*head);
    float **norm_score = (float**)malloc(sizeof(float*)*head);
    
    // Allocate and clear scores
    for (int h=0; h<head; h++){
        score[h] = (float*)calloc(seq_batch*seq_batch, sizeof(float));
        norm_score[h] = (float*)malloc(sizeof(float)*seq_batch*seq_batch);
    }

    // 1. Query * Key MatMul (Dot Product)
    for (int s=0; s<seq_batch; s++){
        for (int h=0; h<head; h++){
            for (int d=0; d<dim; d++){
                for (int token=0; token<seq_batch; token++){
                    score[h][seq_batch*s+token] += query[head*dim*s+dim*h+d]* key[head*dim*token+dim*h+d];
                }
            }
        }
    }

    // 2. Softmax with masking (Non-linear, kept in float)
    for (int h=0; h<head; h++){
        for (int s=0; s<seq_batch; s++){
            float exp_sum = 0;
            for (int token=0; token<seq_batch; token++){
                float scaled_score = expf(1.0f + score[h][seq_batch*s+token]/8.0f); 
                if (token < mask){
                    exp_sum += scaled_score;
                    score[h][seq_batch*s+token] = scaled_score;
                } else {
                    score[h][seq_batch*s+token] = 0.0f;
                }
            }

            for (int token=0; token<seq_batch; token++){
                norm_score[h][seq_batch*s+token] = score[h][seq_batch*s+token] / exp_sum;
            }
        }
    }

    // 3. Norm_Score * Value MatMul (Weighted Sum)
    for (int h=0; h<head; h++){
        for (int s=0; s<seq_batch; s++){
            for (int token=0; token<seq_batch; token++){
                for (int d=0; d<dim; d++){
                    output[head*dim*s+dim*h+d] += norm_score[h][seq_batch*s+token] * value[head*dim*token+dim*h+d];
                }
            }
        }
    }

    // Free memory
    for (int h=0; h<head; h++){
        free(score[h]);
        free(norm_score[h]);
    }
    free(score);
    free(norm_score);
    free(attn_out);
}


void BertResidualAddition_float(int seq_batch, int dim, float *vector1, float *vector2, float *out){
    for (int s=0; s<seq_batch; s++){
        for (int out_c=0; out_c<dim; out_c++){
            out[dim*s+out_c] = vector1[dim*s+out_c] + vector2[dim*s+out_c];
        }
    }
}


float BertGelu_float(float x){
    // Use float version of tanh
    float y = 0.5 * x * (1 + tanhf(sqrt(2.0 / PI) * (x + A * x * x * x)));
    return y;
}


void BertGeluArr_float(int seq_batch, int dim, float *in){
    for (int s=0; s<seq_batch; s++){
        for (int d=0; d<dim; d++){
            float gelu_in = in[dim*s+d];
            in[dim*s+d] = BertGelu_float(gelu_in);
        }
    }

}

void BertTanhArr_float(int seq_batch, int dim, float *in){
    for (int s=0; s<seq_batch; s++){
        for (int d=0; d<dim; d++){
            float tanh_in = in[dim*s+d];
            in[dim*s+d] = tanhf(tanh_in);
        }
    }
}

// -----------------------------------------------------------------------------
// Fixed Point Implementations
// -----------------------------------------------------------------------------

template < uint32_t __FPDATA_WL__, uint32_t __W_FPDATA_WL__, uint32_t __FPDATA_FL__, uint32_t __W_FPDATA_FL__ >
void BertMatrixVector_fixed(int seq_batch, int row, int col,
                            float *matrix_fp, float *vector_fp, float *bias_fp, float *out_fp) {

    for (int s=0; s<seq_batch; s++){
        for (int out_c=0; out_c<col; out_c++){
            int acc_fixed = float_to_fixed<__FPDATA_FL__, __FPDATA_WL__>(out_fp[col*s+out_c]);
            int bias_fixed = float_to_fixed<__FPDATA_FL__, __FPDATA_WL__>(bias_fp[out_c]);

            for (int in_c=0; in_c<row; in_c++){
                
                int weight_fixed = float_to_fixed_weights<__W_FPDATA_FL__, __W_FPDATA_WL__>(matrix_fp[col*in_c+out_c]);
                int input_fixed = float_to_fixed<__FPDATA_FL__, __FPDATA_WL__>(vector_fp[row*s+in_c]);
                
                int mul_res = mul_fixed<__FPDATA_WL__, __FPDATA_FL__, __W_FPDATA_FL__>(input_fixed, weight_fixed);
                acc_fixed = add_fixed<__FPDATA_WL__>(acc_fixed, mul_res);
            }
            
            acc_fixed = add_fixed<__FPDATA_WL__>(acc_fixed, bias_fixed);

            out_fp[col*s+out_c] = fixed_to_float<__FPDATA_FL__>(acc_fixed);
        }
    }
}


// -----------------------------------------------------------------------------
// Dispatcher Functions and Main
// -----------------------------------------------------------------------------
void BertMatrixVector(enum BertLayerType layer_type, int seq_batch, int row, int col,
                    float *matrix, float *vector, float *bias, float *out){
    
switch (layer_type) {
    case LAYER_QKV_PROJECTION:
        if (BERT_QKV_FIXED_POINT) {
            BertMatrixVector_fixed<BERT_QKV_DATA_WL, BERT_QKV_W_WL, BERT_QKV_DATA_FL, BERT_QKV_W_FL>(
                seq_batch, row, col, matrix, vector, bias, out);
        }
        else {
            BertMatrixVector_float(seq_batch, row, col, matrix, vector, bias, out);
        }
        break;
    case LAYER_ATTN_PROJECTION:
        if (BERT_DENSE_FIXED_POINT) {
            BertMatrixVector_fixed<BERT_DENSE_DATA_WL, BERT_DENSE_W_WL, BERT_DENSE_DATA_FL, BERT_DENSE_W_FL>(
                seq_batch, row, col, matrix, vector, bias, out);
        }
        else {
            BertMatrixVector_float(seq_batch, row, col, matrix, vector, bias, out);
        }
        break;
    case LAYER_FFN1:
        if (BERT_FFN1_FIXED_POINT) {
            BertMatrixVector_fixed<BERT_FFN1_DATA_WL, BERT_FFN1_W_WL, BERT_FFN1_DATA_FL, BERT_FFN1_W_FL>(
                seq_batch, row, col, matrix, vector, bias, out);
        }
        else {
            BertMatrixVector_float(seq_batch, row, col, matrix, vector, bias, out);
        }
        break;
    case LAYER_FFN2:
        if (BERT_FFN2_FIXED_POINT) {
            BertMatrixVector_fixed<BERT_FFN2_DATA_WL, BERT_FFN2_W_WL, BERT_FFN2_DATA_FL, BERT_FFN2_W_FL>(
                seq_batch, row, col, matrix, vector, bias, out);
        }
        else {
            BertMatrixVector_float(seq_batch, row, col, matrix, vector, bias, out);
        }
        break;
    case LAYER_DEFAULT:
        BertMatrixVector_float(seq_batch, row, col, matrix, vector, bias, out);
        break;
    }
}

void BertAttention(int seq_batch, int dim, int head, int mask, float *query, float *key, float *value, float *output){
    BertAttention_float(seq_batch, dim, head, mask, query, key, value, output);
}

void BertResidualAddition(int seq_batch, int dim, float *vector1, float *vector2, float *out){
    BertResidualAddition_float(seq_batch, dim, vector1, vector2, out);
}

// Activation functions remain in float, as fixed-point non-linearities are highly complex.
float BertGelu(float x){
    return BertGelu_float(x);
}

void BertGeluArr(int seq_batch, int dim, float *in){
    BertGeluArr_float(seq_batch, dim, in);
}

void BertTanhArr(int seq_batch, int dim, float *in){
    BertTanhArr_float(seq_batch, dim, in);
}