/* Copyright (c) 2011-2022 Columbia University, System Level Design Group */
/* SPDX-License-Identifier: Apache-2.0 */

#include <stdio.h>
#ifndef __riscv
#include <stdlib.h>
#endif

#include <esp_accelerator.h>
#include <esp_probe.h>
#include "bert_layer.h"
#include "monitors.h"

// Size of the contiguous chunks for scatter/gather. (Do not modify)
#define DMA_RATIO 1
#define CHUNK_SHIFT 20
#define CHUNK_SIZE BIT(CHUNK_SHIFT)
#define NCHUNK(_sz) ((_sz % CHUNK_SIZE == 0) ?      \
            (_sz / CHUNK_SIZE) :        \
            (_sz / CHUNK_SIZE) + 1)

// Provided attention and elementwise layers (residual addition + gelu) as examples
// HINT: You can choose to integrate an accelerator for these layers
#define DEV_ATTN 0x075
#define NAME_ATTN "sld,attn_sysc_catapult"
#define DEV_ELT 0x071
#define NAME_ELT "sld,elt_sysc_catapult"
            
// TODO: integrate the device number and name for the target layers you want
// HINT: You can choose any number of accelerator for different layers
//      e.g., defining DEV_FFN2, NAME_FFN2 for the second feed-forward layer
#define DEV_FFN1 0x073
#define NAME_FFN1 "sld,ffn_layer1_sysc_catapult"
#define DEV_FFN2 0x077
#define NAME_FFN2 "sld,ffn_layer2_sysc_catapult"
// Provided default ffn_accelerator
#define DEV_FFN 0x074
#define NAME_FFN "sld,ffn_sysc_catapult"

#define FX_WL 32
#define FX_IL 16

// User defined registers (Do not modify)
#define ATTN_SEQ_LEN 0x54
#define ATTN_MODELDIM 0x50
#define ATTN_ADDRQ 0x4c
#define ATTN_ADDRK 0x48
#define ATTN_ADDRV 0x44
#define ATTN_ADDRO 0x40

#define ELT_SEQ_LEN 0x58
#define ELT_INDIM 0x54
#define ELT_DO_GELU 0x50
#define ELT_DO_ADD 0x4c
#define ELT_ADDRA 0x48
#define ELT_ADDRB 0x44
#define ELT_ADDRO 0x40

#define FFN_SEQ_LEN 0x58
#define FFN_INDIM 0x54
#define FFN_OUTDIM 0x50
#define FFN_ADDRI 0x4c
#define FFN_ADDRW 0x48
#define FFN_ADDRB 0x44
#define FFN_ADDRO 0x40


int main(int argc, char * argv[])
{

    int n;
    int nattn, nelt, nffn1;

    struct esp_device *espdevs_attn;
    struct esp_device *dev_attn;
    struct esp_device *espdevs_elt;
    struct esp_device *dev_elt;

    //TODO: make device per each feed-forward accelerator
    struct esp_device *espdevs_ffn1;
    struct esp_device *dev_ffn1;
    struct esp_device *espdevs_ffn2;
    struct esp_device *dev_ffn2;

    unsigned done;
    unsigned **ptable;
    token_t *mem;
    unsigned coherence;
    int num_correct = 0;

    //TODO: change this to match the tile index of the CPU tile
    const int CPU_TILE_IDX = 1;
    //ESP monitors variables
    esp_monitor_args_t mon_args;
    mon_args.read_mode = ESP_MON_READ_SINGLE;
    mon_args.tile_index = CPU_TILE_IDX;
    mon_args.mon_index = MON_DVFS_BASE_INDEX + 3;
    unsigned int cycle_start, cycle_end, cycle_diff;
    
    // TODO: Carefully set the memory size based on 
    // how many accelerator that you want to invoke
    // to provide the overwriting.
    unsigned mem_size = 131072;

    // Search for the device
    printf("Scanning device tree... \n");

    // TODO: Copy the below based on the target layer you want to integrate
    // Attention layer
    nattn = probe(&espdevs_attn, VENDOR_SLD, DEV_ATTN, NAME_ATTN);
    if (nattn == 0) {
        printf("attention accelerator not found\n");
        return 0;
    }
    printf("**************** %s.%d ****************\n\n", NAME_ATTN, 0);
    dev_attn = &espdevs_attn[0];
    if (ioread32(dev_attn, PT_NCHUNK_MAX_REG) == 0) {
        printf("  -> scatter-gather DMA is disabled. Abort.\n");
        return 0;
    }
    if (ioread32(dev_attn, PT_NCHUNK_MAX_REG) < NCHUNK(mem_size)) {
        printf("  -> Not enough TLB entries available. Abort.\n");
        return 0;
    }

    // Element-wise layer
    nelt = probe(&espdevs_elt, VENDOR_SLD, DEV_ELT, NAME_ELT);
    if (nelt == 0) {
        printf("element-wise accelerator not found\n");
        return 0;
    }
    printf("**************** %s.%d ****************\n\n", NAME_ELT, 0);
    dev_elt = &espdevs_elt[0];
    if (ioread32(dev_elt, PT_NCHUNK_MAX_REG) == 0) {
        printf("  -> scatter-gather DMA is disabled. Abort.\n");
        return 0;
    }
    if (ioread32(dev_elt, PT_NCHUNK_MAX_REG) < NCHUNK(mem_size)) {
        printf("  -> Not enough TLB entries available. Abort.\n");
        return 0;
    }

    // Feed-forward layer
    nffn1 = probe(&espdevs_ffn1, VENDOR_SLD, DEV_FFN1, NAME_FFN1);
    if (nffn1 == 0) {
        printf("FFN1 accelerator not found\n");
        return 0;
    }
    printf("**************** %s.%d ****************\n\n", NAME_FFN1, 0);
    dev_ffn1 = &espdevs_ffn1[0];
    if (ioread32(dev_ffn1, PT_NCHUNK_MAX_REG) == 0) {
        printf("  -> scatter-gather DMA is disabled. Abort.\n");
        return 0;
    }
    if (ioread32(dev_ffn1, PT_NCHUNK_MAX_REG) < NCHUNK(mem_size)) {
        printf("  -> Not enough TLB entries available. Abort.\n");
        return 0;
    }

    int i, sen;

    // Allocate memory and page table (Do not modify)
    mem = aligned_malloc(sizeof(token_t) * mem_size);
    printf("  memory buffer base-address = %p\n", mem);
    ptable = aligned_malloc(NCHUNK(mem_size) * sizeof(unsigned *));
    for (i=0; i < NCHUNK(mem_size); i++)
        ptable[i] = (unsigned *) &mem[i * (CHUNK_SIZE / sizeof(token_t))];
    printf("  ptable = %p\n", ptable);
    printf("  nchunk = %lu\n", NCHUNK(mem_size));

    // TODO: customize coherence mode, available options:
    // ACC_COH_NONE - non-coherent, always available
    // ACC_COH_LLC - llc-coherent, requires caches enabled
    // ACC_COH_RECALL - coherent DMA, requires caches enabled
    // ACC_COH_FULL - fully coherent, requires cachens enabled and L2 cache in acc tile
    coherence = ACC_COH_NONE;

    printf("\n----------------------------------------\n");

// BERT-Tiny network description
    // Initialize the parameter buffer and load model to them
	printf("Allocate buffer for model parameter\n");
	float* query_w = (float *)aligned_malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* query_b = (float *)aligned_malloc(sizeof(float)*D_MODEL);
	float* key_w = (float *)aligned_malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* key_b = (float *)aligned_malloc(sizeof(float)*D_MODEL);
	float* value_w = (float *)aligned_malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* value_b = (float *)aligned_malloc(sizeof(float)*D_MODEL);
	float* dense_w = (float *)aligned_malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* dense_b = (float *)aligned_malloc(sizeof(float)*D_MODEL);
	float* ffn1_w = (float *)aligned_malloc(sizeof(float)*D_MODEL*D_MODEL*4);
	float* ffn1_b = (float *)aligned_malloc(sizeof(float)*D_MODEL*4);
	float* ffn2_w = (float *)aligned_malloc(sizeof(float)*D_MODEL*D_MODEL*4);
	float* ffn2_b = (float *)aligned_malloc(sizeof(float)*D_MODEL);
	float* pooler_w = (float *)aligned_malloc(sizeof(float)*D_MODEL*D_MODEL);
	float* pooler_b = (float *)aligned_malloc(sizeof(float)*D_MODEL);
	float* classi_w = (float *)aligned_malloc(sizeof(float)*D_MODEL*2);
	float* classi_b = (float *)aligned_malloc(sizeof(float)*2);
    float **seq_in = (float **)aligned_malloc(sizeof(float*)*10);
    float **query_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **key_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **value_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **attn_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **dense_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **ffn1_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **ffn2_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **rsd1_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **rsd2_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **pooler_o = (float **)aligned_malloc(sizeof(float*)*10);
    float **classifier_o = (float **)aligned_malloc(sizeof(float*)*10);
    for (i=0; i<10; i++){
        seq_in[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL);
        query_o[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL);
        key_o[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL);
        value_o[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL);
        attn_o[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL);
        dense_o[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL);
        rsd1_o[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL);
        ffn1_o[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL*4);
        ffn2_o[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL);
        rsd2_o[i] = (float *)aligned_malloc(sizeof(float)*MAX_SEQ*D_MODEL);
        pooler_o[i] = (float *)aligned_malloc(sizeof(float)*D_MODEL);
        classifier_o[i] = (float *)aligned_malloc(sizeof(float)*2);
    }
    
    printf("Load BERT parameter & sample sentences\n\n");
	load_model(query_w, query_b, key_w, key_b, value_w, value_b,
				dense_w, dense_b, ffn1_w, ffn1_b, ffn2_w, ffn2_b, 
				pooler_w, pooler_b, classi_w, classi_b, seq_in);

    //Start the inference task for 10 sample sentences
	for (sen=0; sen<10; sen++)
    {
        printf("######################################################\n");
        printf("######## Start Inference task for sentence %d ########\n",sen+1);
        printf("######################################################\n");

        if (sen == 0)
            cycle_start = esp_monitor(mon_args, NULL);

// BERT-Tiny Inference
// TODO: Freely change the layer to be executed in hardware accelerator or software function in bert_layer.h
    // run query
        BertMatrixVector(MAX_SEQ, D_MODEL, D_MODEL, query_w, seq_in[sen], query_b, query_o[sen]);

    // run key
        BertMatrixVector(MAX_SEQ, D_MODEL, D_MODEL, key_w, seq_in[sen], key_b, key_o[sen]);
        
    // run value
        BertMatrixVector(MAX_SEQ, D_MODEL, D_MODEL, value_w, seq_in[sen], value_b, value_o[sen]);
        
    // run attention
        printf("\n ######## Attention Layer :  Deploy to accelerator  ########");
        for (int i=0; i<MAX_SEQ*D_MODEL; i++)
            mem[i] = float2fixed(query_o[sen][i], FX_WL, FX_IL);
        for (int i=0; i<MAX_SEQ*D_MODEL; i++)
            mem[MAX_SEQ*D_MODEL + i] = float2fixed(key_o[sen][i], FX_WL, FX_IL);
        for (int i=0; i<MAX_SEQ*D_MODEL; i++)
            mem[2*MAX_SEQ*D_MODEL + i] = float2fixed(value_o[sen][i], FX_WL, FX_IL);

        iowrite32(dev_attn, COHERENCE_REG, coherence);
    #ifndef __sparc
        iowrite32(dev_attn, PT_ADDRESS_REG, (unsigned long long) ptable);
    #else
        iowrite32(dev_attn, PT_ADDRESS_REG, (unsigned) ptable);
    #endif
        iowrite32(dev_attn, PT_NCHUNK_REG, NCHUNK(mem_size));
        iowrite32(dev_attn, PT_SHIFT_REG, CHUNK_SHIFT);
        iowrite32(dev_attn, SRC_OFFSET_REG, 0x0);
        iowrite32(dev_attn, DST_OFFSET_REG, 0x0);

        // Write accelerator-specific configuration parameters
        iowrite32(dev_attn, ATTN_SEQ_LEN, SEN_MASK[sen]);
        iowrite32(dev_attn, ATTN_MODELDIM, D_MODEL);
        iowrite32(dev_attn, ATTN_ADDRQ, 0);
        iowrite32(dev_attn, ATTN_ADDRK, MAX_SEQ*D_MODEL);
        iowrite32(dev_attn, ATTN_ADDRV, 2*MAX_SEQ*D_MODEL);
        iowrite32(dev_attn, ATTN_ADDRO, 3*MAX_SEQ*D_MODEL);

        // Flush caches depending on coherence mode, do not change here
        //     *flushes triggered by mode:
        //     *ACC_COH_NONE - flushes L2 and LLC caches
        //     *ACC_COH_LLC - flushes L2 caches
        //     *ACC_COH_RECALL - no flush required
        //     *ACC_COH_FULL - no flush required
        esp_flush(coherence);

        // Start accelerators
        printf(" ######## Attention Layer :  Run to accelerator  ########");
        iowrite32(dev_attn, CMD_REG, CMD_MASK_START);

        // Wait for completion
        done = 0;
        while (!done) {
            done = ioread32(dev_attn, STATUS_REG);
            done &= STATUS_MASK_DONE;
        }
        iowrite32(dev_attn, CMD_REG, 0x0);
        for (int j=0; j<MAX_SEQ*D_MODEL; j++){
            attn_o[sen][j] = fixed2float(mem[3*MAX_SEQ*D_MODEL + j], FX_WL, FX_IL);
        }
        // BertAttention(MAX_SEQ, D_MODEL/N_HEAD, N_HEAD, SEN_MASK[sen], query_o[sen], key_o[sen], value_o[sen], attn_o[sen]);

    // run dense
        BertMatrixVector(MAX_SEQ, D_MODEL, D_MODEL, dense_w, attn_o[sen], dense_b, dense_o[sen]);

    // run residual
        printf("\n ######## Element-wise Layer :  Deploy to accelerator  ########");
        for (int i=0; i<MAX_SEQ*D_MODEL; i++)
            mem[i] = float2fixed(dense_o[sen][i], FX_WL, FX_IL);
        for (int i=0; i<MAX_SEQ*D_MODEL; i++)
            mem[MAX_SEQ*D_MODEL + i] = float2fixed(seq_in[sen][i], FX_WL, FX_IL);
        iowrite32(dev_elt, COHERENCE_REG, coherence);
    #ifndef __sparc
        iowrite32(dev_elt, PT_ADDRESS_REG, (unsigned long long) ptable);
    #else
        iowrite32(dev_elt, PT_ADDRESS_REG, (unsigned) ptable);
    #endif
        iowrite32(dev_elt, PT_NCHUNK_REG, NCHUNK(mem_size));
        iowrite32(dev_elt, PT_SHIFT_REG, CHUNK_SHIFT);
        iowrite32(dev_elt, SRC_OFFSET_REG, 0x0);
        iowrite32(dev_elt, DST_OFFSET_REG, 0x0);

        // Write accelerator-specific configuration parameters
        iowrite32(dev_elt, ELT_SEQ_LEN, MAX_SEQ);
        iowrite32(dev_elt, ELT_INDIM, D_MODEL);
        iowrite32(dev_elt, ELT_DO_GELU, 0);
        iowrite32(dev_elt, ELT_DO_ADD, 1);
        iowrite32(dev_elt, ELT_ADDRA, 0);
        iowrite32(dev_elt, ELT_ADDRB, MAX_SEQ*D_MODEL);
        iowrite32(dev_elt, ELT_ADDRO, MAX_SEQ*D_MODEL*2);
        // Flush caches depending on coherence mode, do not change here
        //     *flushes triggered by mode:
        //     *ACC_COH_NONE - flushes L2 and LLC caches
        //     *ACC_COH_LLC - flushes L2 caches
        //     *ACC_COH_RECALL - no flush required
        //     *ACC_COH_FULL - no flush required
        esp_flush(coherence);

        // Start accelerators
        printf(" ######## Element-wise Layer :  Run to accelerator  ########");
        iowrite32(dev_elt, CMD_REG, CMD_MASK_START);
        // Wait for completion
        done = 0;
        while (!done) {
            done = ioread32(dev_elt, STATUS_REG);
            done &= STATUS_MASK_DONE;
        }
        iowrite32(dev_elt, CMD_REG, 0x0);
        for (int j=0; j<MAX_SEQ*D_MODEL; j++){
            rsd1_o[sen][j] = fixed2float(mem[(MAX_SEQ*D_MODEL*2) + j], FX_WL, FX_IL);
        }   
        // BertResidualAddition(MAX_SEQ, D_MODEL, seq_in[sen], dense_o[sen], rsd1_o[sen]);

    // run ffn1
        printf("\n ######## FFN1 Layer :  Deploy to accelerator  ########");
        int ffn1_input_size = MAX_SEQ*D_MODEL;
        int ffn1_weight_size = D_MODEL*D_MODEL*4;
        int ffn1_bias_size = D_MODEL*4;
        int ffn1_output_size = MAX_SEQ*D_MODEL*4;

        for (int i=0; i<ffn1_input_size; i++)
            mem[i] = float2fixed(rsd1_o[sen][i], FX_WL, FX_IL);
        
        for (int i=0; i<ffn1_weight_size; i++)
            mem[ffn1_input_size + i] = float2fixed(ffn1_w[i], FX_WL, FX_IL);
        
        for (int i=0; i<ffn1_bias_size; i++)
            mem[ffn1_input_size + ffn1_weight_size + i] = float2fixed(ffn1_b[i], FX_WL, FX_IL);

        iowrite32(dev_ffn1, COHERENCE_REG, coherence);
    #ifndef __sparc
        iowrite32(dev_ffn1, PT_ADDRESS_REG, (unsigned long long) ptable);
    #else
        iowrite32(dev_ffn1, PT_ADDRESS_REG, (unsigned) ptable);
    #endif
        iowrite32(dev_ffn1, PT_NCHUNK_REG, NCHUNK(mem_size));
        iowrite32(dev_ffn1, PT_SHIFT_REG, CHUNK_SHIFT);
        iowrite32(dev_ffn1, SRC_OFFSET_REG, 0x0);
        iowrite32(dev_ffn1, DST_OFFSET_REG, 0x0);

        // Write accelerator-specific configuration parameters
        iowrite32(dev_ffn1, FFN_SEQ_LEN, MAX_SEQ);
        iowrite32(dev_ffn1, FFN_INDIM, D_MODEL);
        iowrite32(dev_ffn1, FFN_OUTDIM, D_MODEL*4);
        iowrite32(dev_ffn1, FFN_ADDRI, 0);
        iowrite32(dev_ffn1, FFN_ADDRW, ffn1_input_size);
        iowrite32(dev_ffn1, FFN_ADDRB, ffn1_input_size + ffn1_weight_size);
        iowrite32(dev_ffn1, FFN_ADDRO, ffn1_input_size + ffn1_weight_size + ffn1_bias_size); 
        // Flush caches depending on coherence mode, do not change here
        //     *flushes triggered by mode:
        //     *ACC_COH_NONE - flushes L2 and LLC caches
        //     *ACC_COH_LLC - flushes L2 caches
        //     *ACC_COH_RECALL - no flush required
        //     *ACC_COH_FULL - no flush required
        esp_flush(coherence);

        // Start accelerators
        printf(" ######## FFN1 Layer :  Run to accelerator  ########");
        iowrite32(dev_ffn1, CMD_REG, CMD_MASK_START);
        // Wait for completion
        done = 0;
        while (!done) {
            done = ioread32(dev_ffn1, STATUS_REG);
            done &= STATUS_MASK_DONE;
        }
        iowrite32(dev_ffn1, CMD_REG, 0x0);
        for (int j=0; j<ffn1_output_size; j++){
            ffn1_o[sen][j] = fixed2float(mem[ffn1_input_size + ffn1_weight_size + ffn1_bias_size + j], FX_WL, FX_IL);
        }
        // BertMatrixVector(MAX_SEQ, D_MODEL, D_MODEL*4, ffn1_w, rsd1_o[sen], ffn1_b, ffn1_o[sen]);        

    // run GELU
        printf("\n ######## Element-wise Layer :  Deploy to accelerator  ########");
        for (int i=0; i<MAX_SEQ*D_MODEL*4; i++)
            mem[i] = float2fixed(ffn1_o[sen][i], FX_WL, FX_IL);
        iowrite32(dev_elt, COHERENCE_REG, coherence);
    #ifndef __sparc
        iowrite32(dev_elt, PT_ADDRESS_REG, (unsigned long long) ptable);
    #else
        iowrite32(dev_elt, PT_ADDRESS_REG, (unsigned) ptable);
    #endif
        iowrite32(dev_elt, PT_NCHUNK_REG, NCHUNK(mem_size));
        iowrite32(dev_elt, PT_SHIFT_REG, CHUNK_SHIFT);
        iowrite32(dev_elt, SRC_OFFSET_REG, 0x0);
        iowrite32(dev_elt, DST_OFFSET_REG, 0x0);

        // Write accelerator-specific configuration parameters
        iowrite32(dev_elt, ELT_SEQ_LEN, MAX_SEQ);
        iowrite32(dev_elt, ELT_INDIM, D_MODEL*4);
        iowrite32(dev_elt, ELT_DO_GELU, 1);
        iowrite32(dev_elt, ELT_DO_ADD, 0);
        iowrite32(dev_elt, ELT_ADDRA, 0x0);
        iowrite32(dev_elt, ELT_ADDRB, 0x0);
        iowrite32(dev_elt, ELT_ADDRO, MAX_SEQ*D_MODEL*4);
        // Flush caches depending on coherence mode, do not change here
        //     *flushes triggered by mode:
        //     *ACC_COH_NONE - flushes L2 and LLC caches
        //     *ACC_COH_LLC - flushes L2 caches
        //     *ACC_COH_RECALL - no flush required
        //     *ACC_COH_FULL - no flush required
        esp_flush(coherence);

        // Start accelerators
        printf(" ######## Element-wise Layer :  Run to accelerator  ########");
        iowrite32(dev_elt, CMD_REG, CMD_MASK_START);
        // Wait for completion
        done = 0;
        while (!done) {
            done = ioread32(dev_elt, STATUS_REG);
            done &= STATUS_MASK_DONE;
        }
        iowrite32(dev_elt, CMD_REG, 0x0);
        for (int j=0; j<MAX_SEQ*D_MODEL*4; j++){
            ffn1_o[sen][j] = fixed2float(mem[(MAX_SEQ*D_MODEL*4) + j], FX_WL, FX_IL);
        }   
        // BertGeluArr(MAX_SEQ, D_MODEL*4, ffn1_o[sen]);

    // run ffn2
        BertMatrixVector(MAX_SEQ, D_MODEL*4, D_MODEL, ffn2_w, ffn1_o[sen], ffn2_b, ffn2_o[sen]);

    // run residual
        BertResidualAddition(MAX_SEQ, D_MODEL, rsd1_o[sen], ffn2_o[sen], rsd2_o[sen]);

    // run pooler
        BertMatrixVector(1, D_MODEL, D_MODEL, pooler_w, rsd2_o[sen], pooler_b, pooler_o[sen]);
        BertTanhArr(1, D_MODEL, pooler_o[sen]);
        
    // run classifier
        BertMatrixVector(1, D_MODEL, 2, classi_w, pooler_o[sen], classi_b, classifier_o[sen]);

        if (sen == 0)
            cycle_end = esp_monitor(mon_args, NULL);

    // Verify the result
        int pred_label;
        int score_neg = (int) (classifier_o[sen][0] * 100);
        int score_pos = (int) (classifier_o[sen][1] * 100);
        printf("\n negative score: ");
        print_float(classifier_o[sen][0]);
        printf("\n positive score: ");
        print_float(classifier_o[sen][1]);
        if (score_pos > score_neg){
            pred_label = 1;
        } else {
            pred_label = 0;
        }

        int golden = SEN_GOLD[sen];
        if (pred_label == golden){
            num_correct++;
        }
        printf("\n Sentence %d (%s): pred=%d vs golden=%d\n\n", sen+1, SEN_TYPE[sen], pred_label, golden);
    }
    printf("\n\n -> RESULTS:");
    printf("\n---------------------------------");
    printf("\n TEST ACCURACY: %d/10", num_correct);

    cycle_diff = sub_monitor_vals(cycle_start, cycle_end);
    printf("\n Single Inference execution time: %d \n", cycle_diff);
    printf("---------------------------------");

    aligned_free(ptable);
    aligned_free(mem);

    return 0;
}
