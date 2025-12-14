// Copyright (c) 2011-2021 Columbia University, System Level Design Group
// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <stdlib.h>

#ifdef __riscv
#define MB_ADDR 0xB0000000
#else
#define MB_ADDR 0x50000000
#endif

typedef int32_t token_t;

//Conversion Functions
static inline int float2fixed(float value, int tot_bits, int n_int_bits)
{
        unsigned shift_int = 0x3f800000 + 0x800000 * (tot_bits - n_int_bits);
        float *shift = (float *) &shift_int;

        return (int)(value * (*shift));
}

static inline float fixed2float(int value, int tot_bits,int n_int_bits)
{
        unsigned shift_int = 0x3f800000 - 0x800000 * (tot_bits - n_int_bits);
        float *shift = (float *) (&shift_int);

        return (*shift) * (float)value;
}

static void print_float(float x)
{
    int neg = 0;
    if (x < 0) { neg = 1; x = -x; }
    int scaled = (int)(x * 10000.0f + 0.5f);   // 4 decimal places
    int ipart  = scaled / 10000;
    int fpart  = scaled % 10000;
    if (neg) printf("-");
    printf("%d.%04d \t", ipart, fpart);
}


//Programmer view for BERT Layer
#include <math.h>
#include <time.h>
#define ERR_THRESHOLD      0.05f
#define PI                 3.14159265358979323846f
#define A                  0.044715f
#define SQRT_2_OVER_PI     0.7978845608028654f

static inline float fast_tanh(float x){
    if (x > 5.0f)  return  1.0f;
    if (x < -5.0f) return -1.0f;

    float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}


static inline float fast_exp(float x)
{
    // Clamp to avoid crazy values; adjust limits if you want.
    if (x < -10.0f) x = -10.0f;
    if (x >  10.0f) x =  10.0f;

    // Polynomial approximation of exp(x) around 0:
    // exp(x) ≈ 1 + x + x^2/2 + x^3/6 + x^4/24
    float x2 = x * x;
    float x3 = x2 * x;
    float x4 = x2 * x2;

    return 1.0f
         + x
         + 0.5f       * x2
         + (1.0f/6.0f)* x3
         + (1.0f/24.0f)* x4;
}

static inline float BertGelu(float x){
    float x3    = x * x * x;
    float inner = SQRT_2_OVER_PI * (x + A * x3);
    float t     = fast_tanh(inner);
    return 0.5f * x * (1.0f + t);
}

// int BertValidate(int seq_batch, int col, float *cpu_out, float *pytorch_out){

//     int err = 0;

// 	for (int s=0; s<seq_batch; s++){
// 		for (int out_c=0; out_c<col; out_c++){

// 			float cpu = cpu_out[col*s+out_c];
// 			float golden = pytorch_out[col*s+out_c];

// 			if (golden != cpu){
// 				float MSE = (golden - cpu) * (golden - cpu) / (golden + 0.0000000001);
// 				// if (MSE > ERR_THRESHOLD){
// 				if ((golden - cpu) > ERR_THRESHOLD){
// 					printf("   Error: output[%d] = %f (expected: %f) \n", col*s+out_c, cpu, golden);
// 					err += 1;
// 				}
// 			}
// 		}
// 	}
// 	return err;
// }

void BertMatrixVector(int seq_batch, int row, int col, float *matrix, float *vector, float *bias, float *out){

	for (int i=0; i<seq_batch*col; i++){
		out[i] = 0.0f;
	}

	for (int s=0; s<seq_batch; s++){
		for (int in_c=0; in_c<row; in_c++){
			for (int out_c=0; out_c<col; out_c++){
				// if ((out_c < 16) && (s < 4)){
				// 	printf("\n psum for out[%d, %d]: ", s, out_c);
				// 	print_float(out[col*s+out_c]);
				// 	printf("\n mat[%d][%d]: ", in_c, out_c);
				// 	print_float(matrix[col*in_c+out_c]);
				// 	printf("\n vec[%d]: ", in_c);
				// 	print_float(vector[row*s+in_c]);
				// }
				out[col*s+out_c] += matrix[col*in_c+out_c] * vector[row*s+in_c]; 
			}
		}

		for (int out_c=0; out_c<col; out_c++){
			// if ((out_c < 16) && (s < 4)){
			// 	printf("\n accumulated out[%d, %d]: ", s, out_c);
			// 	print_float(out[col*s+out_c]);
			// 	printf("\n bias[%d]: ", out_c);
			// 	print_float(bias[out_c]);
			// }
			out[col*s+out_c] += bias[out_c];
			// if ((out_c < 16) && (s < 4)){
			// 	printf("\n final out[%d, %d]: ", s, out_c);
			// 	print_float(out[col*s+out_c]);
			// }
		}
	}

}


void BertAttention(int seq_batch, int dim, int head, int mask, float *query, float *key, float *value, float *output){

	// fprintf(stderr, "  > running BertAttention \n");

	float *attn_out = (float*)aligned_malloc(sizeof(float)*seq_batch*dim*head);
	float **score = (float**)aligned_malloc(sizeof(float*)*head);
	float **norm_score = (float**)aligned_malloc(sizeof(float*)*head);
	for (int h=0; h<head; h++){
		score[h] = (float*)aligned_malloc(sizeof(float)*seq_batch*seq_batch);
		norm_score[h] = (float*)aligned_malloc(sizeof(float)*seq_batch*seq_batch);
	}

	for (int h=0; h<head; h++){
		for (int i=0; i<seq_batch*seq_batch; i++){
			score[h][i] = 0.0f;
			norm_score[h][i] = 0.0f;
		}
	}
	for (int i=0; i<seq_batch*dim*head; i++){
		output[i] = 0.0f;
	}

	// query * key matmul
	for (int s=0; s<seq_batch; s++){
		for (int h=0; h<head; h++){
			for (int d=0; d<dim; d++){
				for (int token=0; token<seq_batch; token++){
					// printf("head %d dim %d token %d | query %f key %f score %f\n",
                    //         h, d, token, query[head*dim*s+dim*h+d], key[head*dim*token+dim*h+d], score[h][seq_batch*s+token]);
					score[h][seq_batch*s+token] += query[head*dim*s+dim*h+d]* key[head*dim*token+dim*h+d];
				}
			}
		}
	}

	/*
		softmax with masking
		-------------- token ------------
		| <- unmasked->	| <- masked ->	|
		|				|   0   0   0	|
		seq_batch		|   0   0   0	|
		|				|   0   0   0	|
		|				|   0   0   0	|
		-------------- token ------------
	*/
	for (int h=0; h<head; h++){
		for (int s=0; s<seq_batch; s++){
			float exp_sum = 0;
			for (int token=0; token<seq_batch; token++){
				// fprintf(stderr, " score check seq_batch %d head %d seq_token %d | %f\n", s, h, token, score[h][seq_batch*s+token]);
				float scaled_score = fast_exp(1 + score[h][seq_batch*s+token]/8); 
				if (token < mask){
					exp_sum += scaled_score;
					score[h][seq_batch*s+token] = scaled_score;
				} else {
					score[h][seq_batch*s+token] = 0;
				}
			}

			for (int token=0; token<seq_batch; token++){
				norm_score[h][seq_batch*s+token] = score[h][seq_batch*s+token] / exp_sum;
				// if ((s<4) && (token<3)){
				// 	fprintf(stderr, " softmax check seq_batch %d head %d seq_token %d | %f\n", s, h, token, norm_score[h][seq_batch*s+token]);
				// }
			}
		}
	}

	for (int h=0; h<head; h++){
		for (int s=0; s<seq_batch; s++){
			for (int token=0; token<seq_batch; token++){
				for (int d=0; d<dim; d++){
					// printf("batch %d head %d d %d | norm %f value %f + sum %f\n", s, h, d, norm_score[h][seq_batch*s+token], value[head*dim*token+dim*h+d], output[head*dim*s+dim*h+d]);
					output[head*dim*s+dim*h+d] += norm_score[h][seq_batch*s+token] * value[head*dim*token+dim*h+d];
				}
			}
		}
	}

	// for (int h=0; h<head; h++){
	// 	for (int s=0; s<seq_batch; s++){
	// 		for (int d=0; d<dim; d++){
	// 			printf("batch %d head %d d %d | output %f\n", s, h, d, output[head*dim*s+dim*h+d]);
	// 		}
	// 	}
	// }
}

void BertResidualAddition(int seq_batch, int dim, float *vector1, float *vector2, float *out){
	for (int s=0; s<seq_batch; s++){
		for (int out_c=0; out_c<dim; out_c++){
			out[dim*s+out_c] = vector1[dim*s+out_c] + vector2[dim*s+out_c];
		}
	}
}

float BertGeluArr(int seq_batch, int dim, float *in){
	for (int s=0; s<seq_batch; s++){
		for (int d=0; d<dim; d++){
			float gelu_in = in[dim*s+d];
			in[dim*s+d] = BertGelu(gelu_in);
		}
	}

}

float BertTanhArr(int seq_batch, int dim, float *in){
	for (int s=0; s<seq_batch; s++){
		for (int d=0; d<dim; d++){
			float tanh_in = in[dim*s+d];
			in[dim*s+d] = fast_tanh(tanh_in);
		}
	}
}

int _argmax(float *arr, int size) {
    int idx = 0;
    float max_val = -10000;
    for (int i=0; i<size; i++) {
		printf("logits idx %d: %f\n", i, arr[i]);
        if (arr[i] > max_val) {
            max_val = arr[i];
            idx = i;
        }
    }
    return idx;
}

void _print_label(int idx) {
    if (idx == 1) {
        printf("Positive\n");
    } else if (idx == 0) {
        printf("Negative\n");
    } else {
        printf("Unknown class: %d\n", idx);
    }
}

// Parameters and offsets for model. (Do not modify)
#define MAX_SEQ 32
#define D_MODEL 128
#define N_HEAD 2
#define N_BLOCK 1
#define qkv_w_size D_MODEL * D_MODEL
#define qkv_b_size D_MODEL
#define dense_w_size D_MODEL * D_MODEL
#define dense_b_size D_MODEL
#define ffn1_w_size D_MODEL * D_MODEL * 4
#define ffn1_b_size D_MODEL *4
#define ffn2_w_size D_MODEL * 4 * D_MODEL
#define ffn2_b_size D_MODEL
#define pooler_w_size D_MODEL * D_MODEL
#define pooler_b_size D_MODEL
#define classi_w_size D_MODEL * 2
#define classi_b_size 2
#define seq_in_size MAX_SEQ * D_MODEL

int SEN_GOLD[10] = {1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
char SEN_TYPE[10][50] = {"love", "happy", "great", "thoughtful", "confident", "slow", "boring", "noisy", "cringe", "hollow"};
int SEN_MASK[10] = {10, 19, 21, 11, 8, 19, 22, 10, 13, 12};
    
// Function to store the model into the allocated buffers. (Do not modify)
static void load_model(float* query_w, float* query_b, float* key_w, float* key_b, float* value_w, float* value_b, 
				float* dense_w, float* dense_b,float* ffn1_w, float* ffn1_b, float* ffn2_w, float* ffn2_b, 
				float* pooler_w, float* pooler_b, float* classi_w, float* classi_b, float** seq_in){
    
    // memory offset where the model is stored
    float* data=(float*) MB_ADDR;

    // query
    for (int i=0; i<qkv_w_size; i++)
        query_w[i] = (float) data[i];
    for (int i=0; i<qkv_b_size; i++)
        query_b[i] = (float) data[qkv_w_size + i];

    // key
    for (int i=0; i<qkv_w_size; i++)
        key_w[i] = (float) data[qkv_w_size + qkv_b_size + i];
    for (int i=0; i<qkv_b_size; i++)
        key_b[i] = (float) data[2*qkv_w_size + qkv_b_size + i];
    
    // value
    for (int i=0; i<qkv_w_size; i++)
        value_w[i] = (float) data[2*qkv_w_size + 2*qkv_b_size + i];
    for (int i=0; i<qkv_b_size; i++)
        value_b[i] = (float) data[3*qkv_w_size + 2*qkv_b_size + i];

    // dense
    for (int i=0; i<dense_w_size; i++)
        dense_w[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + i];
    for (int i=0; i<dense_b_size; i++)
        dense_b[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + i];

    // ffn1
    for (int i=0; i<ffn1_w_size; i++)
        ffn1_w[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + dense_b_size + i];
    for (int i=0; i<ffn1_b_size; i++)
        ffn1_b[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + dense_b_size + ffn1_w_size + i];
    
    // ffn2
    for (int i=0; i<ffn2_w_size; i++)
        ffn2_w[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + dense_b_size + ffn1_w_size + ffn1_b_size + i];
    for (int i=0; i<ffn2_b_size; i++)
        ffn2_b[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + dense_b_size + ffn1_w_size + ffn1_b_size + ffn2_w_size + i];

    // pooler
    for (int i=0; i<pooler_w_size; i++)
        pooler_w[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + dense_b_size + ffn1_w_size + ffn1_b_size + ffn2_w_size + ffn2_b_size + i];
    for (int i=0; i<pooler_b_size; i++)
        pooler_b[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + dense_b_size + ffn1_w_size + ffn1_b_size + ffn2_w_size + ffn2_b_size + pooler_w_size + i];

    // classifier
    for (int i=0; i<classi_w_size; i++)
        classi_w[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + dense_b_size + ffn1_w_size + ffn1_b_size + ffn2_w_size + ffn2_b_size + pooler_w_size + pooler_b_size + i];
    for (int i=0; i<classi_b_size; i++)
        classi_b[i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + dense_b_size + ffn1_w_size + ffn1_b_size + ffn2_w_size + ffn2_b_size + pooler_w_size + pooler_b_size + classi_w_size + i];

	// seq_in
    for (int test=0; test<10; test++){
        for (int i=0; i<seq_in_size; i++){
            seq_in[test][i] = (float) data[3*qkv_w_size + 3*qkv_b_size + dense_w_size + dense_b_size + ffn1_w_size + ffn1_b_size + ffn2_w_size + ffn2_b_size + pooler_w_size + pooler_b_size + classi_w_size + classi_b_size +seq_in_size * test + i];
		}
	}
}
