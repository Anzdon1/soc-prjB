#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define MAX_SEQ 32
#define D_MODEL 128
#define N_HEAD 2
#define N_BLOCK 1

#include "bert_model.h"
#include "bert_layer.h"

int argmax(float *arr, int size) {
    int idx = 0;
    float max_val = -10000;
    for (int i=0; i<size; i++) {
		// fprintf(stderr, "logits idx %d: %f\n", i, arr[i]);
        if (arr[i] > max_val) {
            max_val = arr[i];
            idx = i;
        }
    }
    return idx;
}

void print_label(int idx) {
    if (idx == 1) {
        fprintf(stderr, "Positive\n");
    } else if (idx == 0) {
        fprintf(stderr, "Negative\n");
    } else {
        fprintf(stderr, "Unknown class: %d\n", idx);
    }
}

int main(int argc, char **argv){
   	const char *filter = NULL;
    if (argc >= 4) {
        filter = argv[3];
        fprintf(stderr, "Run only sentence with type = '%s'\n", filter);
    }

// Initialize the buffer, parameter and load model to them
	fprintf(stderr, "Allocate buffer for model parameter\n");
	float* query_w = (float *)malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* query_b = (float *)malloc(sizeof(float)*D_MODEL);
	float* key_w = (float *)malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* key_b = (float *)malloc(sizeof(float)*D_MODEL);
	float* value_w = (float *)malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* value_b = (float *)malloc(sizeof(float)*D_MODEL);
	float* dense_w = (float *)malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* dense_b = (float *)malloc(sizeof(float)*D_MODEL);
	float* ffn1_w = (float *)malloc(sizeof(float)*D_MODEL*D_MODEL*4);
	float* ffn1_b = (float *)malloc(sizeof(float)*D_MODEL*4);
	float* ffn2_w = (float *)malloc(sizeof(float)*D_MODEL*D_MODEL*4);
	float* ffn2_b = (float *)malloc(sizeof(float)*D_MODEL);
	float* pooler_w = (float *)malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* pooler_b = (float *)malloc(sizeof(float)*D_MODEL);
	float* classi_w = (float *)malloc(sizeof(float)*D_MODEL*2);
	float* classi_b = (float *)malloc(sizeof(float)*2);
	
	fprintf(stderr, "Load BERT parameter\n");
	load_bert(query_w, query_b, key_w, key_b, value_w, value_b,
				dense_w, dense_b, ffn1_w, ffn1_b, ffn2_w, ffn2_b, 
				pooler_w, pooler_b, classi_w, classi_b);


	for (int sen=0; sen<10; sen++){
        if (filter != NULL && strcmp(filter, SEN_TYPE[sen]) != 0)
            continue;

		fprintf(stderr, "\nRun BERT for sentence %d: %s in length %d\n", sen, SEN_TYPE[sen], SEN_MASK[sen]);
		float* block_in = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL);
		float* cpu_query_o = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL);
		float* cpu_key_o = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL);
		float* cpu_value_o = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL);
		float* cpu_attn_o = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL);
		float* cpu_dense_o = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL);
		float* cpu_rsd1_o = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL);
		float* cpu_ffn1_o = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL*4);
		float* cpu_ffn2_o = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL);
		float* cpu_rsd2_o = (float *)malloc(sizeof(float)*MAX_SEQ*D_MODEL);
		float* cpu_pooler_o = (float *)malloc(sizeof(float)*D_MODEL);
		float* cpu_classifier_o = (float *)malloc(sizeof(float)*2);
		load_intermediate(sen, block_in);

	// run query
        BertMatrixVector(LAYER_QKV_PROJECTION, MAX_SEQ, D_MODEL, D_MODEL, query_w, block_in, query_b, cpu_query_o);

	// run key
        BertMatrixVector(LAYER_QKV_PROJECTION, MAX_SEQ, D_MODEL, D_MODEL, key_w, block_in, key_b, cpu_key_o);

	// run value
        BertMatrixVector(LAYER_QKV_PROJECTION, MAX_SEQ, D_MODEL, D_MODEL, value_w, block_in, value_b, cpu_value_o);

    // run attention 
		BertAttention(MAX_SEQ, D_MODEL/N_HEAD, N_HEAD, SEN_MASK[sen], cpu_query_o, cpu_key_o, cpu_value_o, cpu_attn_o);

	// run dense 
        BertMatrixVector(LAYER_ATTN_PROJECTION, MAX_SEQ, D_MODEL, D_MODEL, dense_w, cpu_attn_o, dense_b, cpu_dense_o);

	// run residual 
		BertResidualAddition(MAX_SEQ, D_MODEL, block_in, cpu_dense_o, cpu_rsd1_o);

	// run ffn1 
        BertMatrixVector(LAYER_FFN1, MAX_SEQ, D_MODEL, D_MODEL*4, ffn1_w, cpu_rsd1_o, ffn1_b, cpu_ffn1_o);
		BertGeluArr(MAX_SEQ, D_MODEL*4, cpu_ffn1_o);
  
    // run ffn2 
        BertMatrixVector(LAYER_FFN2, MAX_SEQ, D_MODEL*4, D_MODEL, ffn2_w, cpu_ffn1_o, ffn2_b, cpu_ffn2_o);

    // run residual 
		BertResidualAddition(MAX_SEQ, D_MODEL, cpu_rsd1_o, cpu_ffn2_o, cpu_rsd2_o);

    // run pooler 
        BertMatrixVector(LAYER_DEFAULT, 1, D_MODEL, D_MODEL, pooler_w, cpu_rsd2_o, pooler_b, cpu_pooler_o);
		BertTanhArr(1, D_MODEL, cpu_pooler_o);

	// run classifier 
        BertMatrixVector(LAYER_DEFAULT, 1, D_MODEL, 2, classi_w, cpu_pooler_o, classi_b, cpu_classifier_o);

	// print the answer
		int idx = argmax(cpu_classifier_o, 2);
		fprintf(stderr, "  negative score: %f | positive score %f \n", cpu_classifier_o[0], cpu_classifier_o[1]);
		print_label(idx);
	}
}