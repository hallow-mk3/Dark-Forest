#ifndef DARKFOREST_QEC_H
#define DARKFOREST_QEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to a Dark Forest Production QEC Decoder instance. */
typedef struct DfQecDecoder DfQecDecoder;

/** Opaque handle to a Dark Forest Streaming Sliding-Window QEC Decoder instance. */
typedef struct DfStreamingQecDecoder DfStreamingQecDecoder;

/** Result emitted when the streaming decoder commits a batch of rounds. */
typedef struct DfStreamChunk {
    size_t start_round;
    size_t committed_rounds;
    uint8_t logical_flip_delta;
    double latency_us;
    size_t defects_in_window;
} DfStreamChunk;

/** Decode mode constants. */
#define DF_QEC_MODE_REALTIME     0u
#define DF_QEC_MODE_BALANCED     1u
#define DF_QEC_MODE_MAX_ACCURACY 2u

/** Return the NUL-terminated library version string (static lifetime). */
const char* df_qec_version(void);

/**
 * Return the last error message recorded on the calling thread (or "" if none).
 * The returned pointer remains valid until the next df_qec_* call on the same thread.
 */
const char* df_qec_last_error(void);

/**
 * Compile a Stim circuit file into a Production QEC Decoder.
 * Pass base_p > 0.0 to apply Willow gate-timing noise prior, or <= 0.0 to use
 * embedded Stim noise instructions directly. Returns NULL on error.
 */
DfQecDecoder* df_qec_decoder_from_stim_file(const char* stim_path, double base_p, uint32_t mode);

/**
 * Compile an in-memory Stim circuit string into a Production QEC Decoder.
 * Pass base_p > 0.0 to apply Willow gate-timing noise prior, or <= 0.0 to use
 * embedded Stim noise instructions directly. Returns NULL on error.
 */
DfQecDecoder* df_qec_decoder_from_stim_str(const char* stim_text, double base_p, uint32_t mode);

/** Load a precompiled DEM JSON file into a Production QEC Decoder. Returns NULL on error. */
DfQecDecoder* df_qec_decoder_from_dem_json(const char* dem_json_path, uint32_t mode);

/**
 * Strictly causal zero-label calibration from packed .b8 detection events.
 * Returns 0 on success, negative error code on failure.
 */
int32_t df_qec_decoder_calibrate_b8(
    DfQecDecoder* dec,
    const uint8_t* det_bytes,
    size_t len_bytes,
    size_t n_shots
);

/**
 * Decode a single packed .b8 shot into *out_flip (0 or 1).
 * Returns 0 on success, negative error code on failure.
 */
int32_t df_qec_decoder_decode_shot(
    const DfQecDecoder* dec,
    const uint8_t* shot_bytes,
    size_t len_bytes,
    uint8_t* out_flip
);

/**
 * Decode a single packed .b8 shot with continuous soft analog IQ readout LLRs.
 * `soft_llrs` must contain `n_detectors == df_qec_decoder_num_detectors(dec)` values.
 * Returns 0 on success, negative error code on failure.
 */
int32_t df_qec_decoder_decode_shot_soft(
    const DfQecDecoder* dec,
    const uint8_t* shot_bytes,
    size_t len_bytes,
    const double* soft_llrs,
    size_t n_detectors,
    uint8_t* out_flip
);

/**
 * Decode n_shots packed .b8 shots in parallel into out_flips[0..n_shots].
 * Thread-safe and zero-clone. Returns 0 on success, negative error code on failure.
 */
int32_t df_qec_decoder_decode_batch_b8(
    const DfQecDecoder* dec,
    const uint8_t* det_bytes,
    size_t len_bytes,
    size_t n_shots,
    uint8_t* out_flips
);

/** Save calibrated hyperedge probabilities to a JSON checkpoint file. */
int32_t df_qec_decoder_save_weights(const DfQecDecoder* dec, const char* path);

/** Load calibrated hyperedge probabilities from a JSON checkpoint file. */
int32_t df_qec_decoder_load_weights(DfQecDecoder* dec, const char* path);

/** Return the number of detectors per shot expected by this decoder. */
size_t df_qec_decoder_num_detectors(const DfQecDecoder* dec);

/** Return the number of packed .b8 bytes per shot expected by this decoder. */
size_t df_qec_decoder_bytes_per_shot(const DfQecDecoder* dec);

/** Return the number of logical observables tracked by this decoder (1..=64). */
size_t df_qec_decoder_num_observables(const DfQecDecoder* dec);

/** Return the approximate resident heap memory footprint in bytes. */
size_t df_qec_decoder_memory_bytes(const DfQecDecoder* dec);

/**
 * Decode a single packed .b8 shot into a 64-bit observable flip bitmask (*out_mask).
 * Returns 0 on success, negative error code on failure.
 */
int32_t df_qec_decoder_decode_shot_multi(
    const DfQecDecoder* dec,
    const uint8_t* shot_bytes,
    size_t len_bytes,
    uint64_t* out_mask
);

/** Free a decoder handle allocated by df_qec_decoder_from_*. */
void df_qec_decoder_free(DfQecDecoder* dec);

/**
 * Construct a StreamingQecDecoder seeded from a (possibly calibrated) DfQecDecoder.
 * Pass window_rounds == 0 and/or commit_rounds == 0 to use distance defaults.
 * Returns NULL on error.
 */
DfStreamingQecDecoder* df_qec_stream_from_decoder(
    const DfQecDecoder* dec,
    size_t window_rounds,
    size_t commit_rounds
);

/** Return the number of detector bits expected per streaming round. */
size_t df_qec_stream_dets_per_round(const DfStreamingQecDecoder* stream);

/**
 * Push one round of detector bits (`0` or `1`, length `dets_per_round`).
 * Sets `*out_committed` to `1` and fills `*out_chunk` when a window commits, else `0`.
 * Returns 0 on success, negative error code on failure.
 */
int32_t df_qec_stream_push_round(
    DfStreamingQecDecoder* stream,
    const uint8_t* det_bits,
    size_t len,
    uint8_t* out_committed,
    DfStreamChunk* out_chunk
);

/** Flush all remaining buffered rounds into `*out_chunk` and clear the ring buffer. */
int32_t df_qec_stream_flush(DfStreamingQecDecoder* stream, DfStreamChunk* out_chunk);

/** Reset stream buffers and telemetry while preserving calibrated probabilities. */
int32_t df_qec_stream_reset(DfStreamingQecDecoder* stream);

/** Return the approximate resident heap memory footprint of the streaming decoder in bytes. */
size_t df_qec_stream_memory_bytes(const DfStreamingQecDecoder* stream);

/** Free a streaming decoder handle allocated by df_qec_stream_from_decoder. */
void df_qec_stream_free(DfStreamingQecDecoder* stream);

#ifdef __cplusplus
}
#endif

#endif /* DARKFOREST_QEC_H */
