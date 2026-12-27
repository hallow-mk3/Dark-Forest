#include "darkforest_qec.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static const char* SAMPLE_STIM =
    "QUBIT_COORDS(0, 0) 0\n"
    "QUBIT_COORDS(1, 0) 1\n"
    "QUBIT_COORDS(2, 0) 2\n"
    "R 0 1 2\n"
    "REPEAT 4 {\n"
    "    SHIFT_COORDS(0, 0, 1)\n"
    "    CNOT 0 1\n"
    "    CNOT 2 1\n"
    "    DEPOLARIZE2(0.01) 0 1\n"
    "    DEPOLARIZE2(0.01) 2 1\n"
    "    MR 1\n"
    "    DETECTOR(1, 0, 0) rec[-1]\n"
    "}\n"
    "M 0 2\n"
    "DETECTOR(1, 0, 1) rec[-1] rec[-2] rec[-3]\n"
    "OBSERVABLE_INCLUDE(0) rec[-2]\n";

int main(void) {
    const char* ver = df_qec_version();
    assert(ver != NULL && strlen(ver) > 0);
    printf("Dark Forest QEC C ABI version: %s\n", ver);

    /* Null-guard + thread-local error reporting */
    assert(df_qec_decoder_from_stim_str(NULL, 0.0, DF_QEC_MODE_REALTIME) == NULL);
    assert(strlen(df_qec_last_error()) > 0);
    assert(df_qec_decoder_num_detectors(NULL) == 0);
    assert(df_qec_decoder_bytes_per_shot(NULL) == 0);

    /* Compile in-memory Stim circuit */
    DfQecDecoder* dec = df_qec_decoder_from_stim_str(SAMPLE_STIM, 0.0, DF_QEC_MODE_REALTIME);
    if (!dec) {
        fprintf(stderr, "Failed to create decoder: %s\n", df_qec_last_error());
        return 1;
    }
    size_t nd = df_qec_decoder_num_detectors(dec);
    size_t bps = df_qec_decoder_bytes_per_shot(dec);
    assert(nd == 5 && bps == 1);

    /* Single hard decode */
    uint8_t zero_shot[1] = {0};
    uint8_t flip = 255;
    assert(df_qec_decoder_decode_shot(dec, zero_shot, bps, &flip) == 0);
    assert(flip == 0);

    /* Single soft IQ decode */
    double soft_llrs[5] = {8.0, 8.0, 8.0, 8.0, 8.0};
    assert(df_qec_decoder_decode_shot_soft(dec, zero_shot, bps, soft_llrs, nd, &flip) == 0);
    assert(flip == 0);

    /* Batch decode */
    uint8_t batch[4] = {0, 0, 0, 0};
    uint8_t flips[4] = {9, 9, 9, 9};
    assert(df_qec_decoder_decode_batch_b8(dec, batch, sizeof(batch), 4, flips) == 0);
    for (int i = 0; i < 4; ++i) {
        assert(flips[i] == 0);
    }

    /* Streaming decoder lifecycle */
    DfStreamingQecDecoder* stream = df_qec_stream_from_decoder(dec, 0, 0);
    if (!stream) {
        fprintf(stderr, "Failed to create stream: %s\n", df_qec_last_error());
        df_qec_decoder_free(dec);
        return 1;
    }
    size_t dpr = df_qec_stream_dets_per_round(stream);
    assert(dpr >= 1);
    uint8_t round_bits[16] = {0};
    size_t total_committed = 0;
    for (int r = 0; r < 12; ++r) {
        uint8_t committed = 0;
        DfStreamChunk chunk;
        memset(&chunk, 0, sizeof(chunk));
        assert(df_qec_stream_push_round(stream, round_bits, dpr, &committed, &chunk) == 0);
        if (committed) {
            total_committed += chunk.committed_rounds;
        }
    }
    DfStreamChunk tail;
    memset(&tail, 0, sizeof(tail));
    assert(df_qec_stream_flush(stream, &tail) == 0);
    total_committed += tail.committed_rounds;
    assert(total_committed == 12);

    assert(df_qec_stream_reset(stream) == 0);
    df_qec_stream_free(stream);
    df_qec_decoder_free(dec);

    printf("PASS: C99 FFI smoke test (version=%s, nd=%zu, dpr=%zu, committed=%zu)\n",
           ver, nd, dpr, total_committed);
    return 0;
}
