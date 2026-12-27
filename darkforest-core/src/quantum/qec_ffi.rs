//! **C99 FFI ABI for Dark Forest Production QEC Decoder**
//!
//! Exposes an opaque, panic-safe (`catch_unwind`) C ABI matching
//! `darkforest-core/include/darkforest_qec.h` for embedding Dark Forest QEC
//! into C/C++, FPGA/cryo-control stacks, Qiskit/Cirq hosts, and lab DAQ software.
//!
//! Return codes:
//! - `0`: success
//! - `-1`: null pointer or invalid UTF-8 / argument
//! - `-2`: runtime error (compile, calibration, I/O, buffer size)
//! - `-3`: caught Rust panic across FFI boundary

use crate::quantum::hypergraph_decoder::{DecodeMode, ProductionQecDecoder};
use crate::quantum::stim_dem::CircuitNoiseParams;
use crate::quantum::streaming_qec::{StreamingConfig, StreamingQecDecoder};
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl Into<String>) {
    let sanitized = msg.into().replace('\0', " ");
    let cs = CString::new(sanitized).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cs;
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        if !cell.borrow().as_bytes().is_empty() {
            *cell.borrow_mut() = CString::new("").unwrap();
        }
    });
}

/// Opaque heap-allocated handle to a `ProductionQecDecoder`.
pub struct DfQecDecoder {
    inner: ProductionQecDecoder,
}

/// Opaque heap-allocated handle to a `StreamingQecDecoder`.
pub struct DfStreamingQecDecoder {
    inner: StreamingQecDecoder,
}

/// C-compatible mirror of `CommitChunk`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DfStreamChunk {
    pub start_round: usize,
    pub committed_rounds: usize,
    pub logical_flip_delta: u8,
    pub latency_us: f64,
    pub defects_in_window: usize,
}

#[inline]
fn decode_mode_from_u32(mode: u32) -> DecodeMode {
    match mode {
        0 => DecodeMode::Realtime,
        1 => DecodeMode::Balanced,
        _ => DecodeMode::MaxAccuracy,
    }
}

/// Return the NUL-terminated crate version string (static lifetime).
#[no_mangle]
pub extern "C" fn df_qec_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Return the last error message recorded on the calling thread (`""` if none).
#[no_mangle]
pub extern "C" fn df_qec_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Compile a Stim circuit file into a `DfQecDecoder` using `CircuitNoiseParams::willow_prior(base_p)`.
/// Returns `NULL` on error.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_from_stim_file(
    stim_path: *const c_char,
    base_p: f64,
    mode: u32,
) -> *mut DfQecDecoder {
    if stim_path.is_null() {
        set_last_error("stim_path is null");
        return std::ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let path_str = match CStr::from_ptr(stim_path).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 stim_path: {e}"));
                return std::ptr::null_mut();
            }
        };
        let params = if base_p > 0.0 {
            Some(CircuitNoiseParams::willow_prior(base_p))
        } else {
            None
        };
        match ProductionQecDecoder::from_stim_file(
            Path::new(path_str),
            params,
            decode_mode_from_u32(mode),
        ) {
            Ok(inner) => {
                clear_last_error();
                Box::into_raw(Box::new(DfQecDecoder { inner }))
            }
            Err(e) => {
                set_last_error(format!("{e}"));
                std::ptr::null_mut()
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_from_stim_file");
        std::ptr::null_mut()
    })
}

/// Compile an in-memory Stim circuit string into a `DfQecDecoder`.
/// Returns `NULL` on error.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_from_stim_str(
    stim_text: *const c_char,
    base_p: f64,
    mode: u32,
) -> *mut DfQecDecoder {
    if stim_text.is_null() {
        set_last_error("stim_text is null");
        return std::ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let text = match CStr::from_ptr(stim_text).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 stim_text: {e}"));
                return std::ptr::null_mut();
            }
        };
        let params = if base_p > 0.0 {
            Some(CircuitNoiseParams::willow_prior(base_p))
        } else {
            None
        };
        match ProductionQecDecoder::from_stim_str(text, params, decode_mode_from_u32(mode)) {
            Ok(inner) => {
                clear_last_error();
                Box::into_raw(Box::new(DfQecDecoder { inner }))
            }
            Err(e) => {
                set_last_error(format!("{e}"));
                std::ptr::null_mut()
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_from_stim_str");
        std::ptr::null_mut()
    })
}

/// Load a precompiled DEM JSON file into a `DfQecDecoder`. Returns `NULL` on error.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_from_dem_json(
    dem_json_path: *const c_char,
    mode: u32,
) -> *mut DfQecDecoder {
    if dem_json_path.is_null() {
        set_last_error("dem_json_path is null");
        return std::ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let path_str = match CStr::from_ptr(dem_json_path).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 dem_json_path: {e}"));
                return std::ptr::null_mut();
            }
        };
        match ProductionQecDecoder::from_dem_json(Path::new(path_str), decode_mode_from_u32(mode)) {
            Ok(inner) => {
                clear_last_error();
                Box::into_raw(Box::new(DfQecDecoder { inner }))
            }
            Err(e) => {
                set_last_error(format!("{e}"));
                std::ptr::null_mut()
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_from_dem_json");
        std::ptr::null_mut()
    })
}

/// Calibrate decoder weights causally (zero labels) from packed `.b8` detection events.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_calibrate_b8(
    dec: *mut DfQecDecoder,
    det_bytes: *const u8,
    len_bytes: usize,
    n_shots: usize,
) -> i32 {
    if dec.is_null() || det_bytes.is_null() {
        set_last_error("null pointer passed to df_qec_decoder_calibrate_b8");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let d = &mut (*dec).inner;
        let bytes = slice::from_raw_parts(det_bytes, len_bytes);
        match d.calibrate_from_b8(bytes, n_shots) {
            Ok(()) => {
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(format!("{e}"));
                -2
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_calibrate_b8");
        -3
    })
}

/// Decode a single packed `.b8` shot (`len_bytes >= (num_detectors + 7) / 8`).
/// Writes `0` or `1` to `*out_flip`.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_decode_shot(
    dec: *const DfQecDecoder,
    shot_bytes: *const u8,
    len_bytes: usize,
    out_flip: *mut u8,
) -> i32 {
    if dec.is_null() || shot_bytes.is_null() || out_flip.is_null() {
        set_last_error("null pointer passed to df_qec_decoder_decode_shot");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let d = &(*dec).inner;
        let bps = d.dem.bytes_per_shot;
        if len_bytes < bps {
            set_last_error(format!(
                "shot_bytes length {len_bytes} smaller than bytes_per_shot {bps}"
            ));
            return -1;
        }
        let sb = slice::from_raw_parts(shot_bytes, len_bytes);
        let nd = d.dem.num_detectors;
        let syn: Vec<bool> = (0..nd)
            .map(|i| ((sb[i / 8] >> (i % 8)) & 1) != 0)
            .collect();
        let pred = d.decode_shot(&syn, 0);
        *out_flip = if pred { 1 } else { 0 };
        clear_last_error();
        0
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_decode_shot");
        -3
    })
}

/// Decode a single packed `.b8` shot with continuous soft analog IQ readout LLRs.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_decode_shot_soft(
    dec: *const DfQecDecoder,
    shot_bytes: *const u8,
    len_bytes: usize,
    soft_llrs: *const f64,
    n_detectors: usize,
    out_flip: *mut u8,
) -> i32 {
    if dec.is_null() || shot_bytes.is_null() || soft_llrs.is_null() || out_flip.is_null() {
        set_last_error("null pointer passed to df_qec_decoder_decode_shot_soft");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let d = &(*dec).inner;
        let bps = d.dem.bytes_per_shot;
        let nd = d.dem.num_detectors;
        if len_bytes < bps {
            set_last_error(format!(
                "shot_bytes length {len_bytes} smaller than bytes_per_shot {bps}"
            ));
            return -1;
        }
        if n_detectors != nd {
            set_last_error(format!(
                "soft_llrs length {n_detectors} does not match num_detectors {nd}"
            ));
            return -1;
        }
        let sb = slice::from_raw_parts(shot_bytes, len_bytes);
        let llrs = slice::from_raw_parts(soft_llrs, n_detectors);
        let syn: Vec<bool> = (0..nd)
            .map(|i| ((sb[i / 8] >> (i % 8)) & 1) != 0)
            .collect();
        let pred = d.decode_shot_soft(&syn, llrs, 0);
        *out_flip = if pred { 1 } else { 0 };
        clear_last_error();
        0
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_decode_shot_soft");
        -3
    })
}

/// Decode a batch of packed `.b8` shots in parallel (thread-safe, zero-clone),
/// writing `n_shots` bytes (`0` or `1`) to `out_flips`.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_decode_batch_b8(
    dec: *const DfQecDecoder,
    det_bytes: *const u8,
    len_bytes: usize,
    n_shots: usize,
    out_flips: *mut u8,
) -> i32 {
    if dec.is_null() || det_bytes.is_null() || out_flips.is_null() {
        set_last_error("null pointer passed to df_qec_decoder_decode_batch_b8");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let d = &(*dec).inner;
        let bytes = slice::from_raw_parts(det_bytes, len_bytes);
        let out = slice::from_raw_parts_mut(out_flips, n_shots);
        match d.decode_batch_b8_readonly(bytes, n_shots) {
            Ok((preds, _tel)) => {
                for (i, &p) in preds.iter().enumerate() {
                    out[i] = if p { 1 } else { 0 };
                }
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(format!("{e}"));
                -2
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_decode_batch_b8");
        -3
    })
}

/// Save calibrated decoder weights to a JSON file.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_save_weights(
    dec: *const DfQecDecoder,
    path: *const c_char,
) -> i32 {
    if dec.is_null() || path.is_null() {
        set_last_error("null pointer passed to df_qec_decoder_save_weights");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let d = &(*dec).inner;
        let path_str = match CStr::from_ptr(path).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 path: {e}"));
                return -1;
            }
        };
        match d.save_weights(Path::new(path_str)) {
            Ok(()) => {
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(format!("{e}"));
                -2
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_save_weights");
        -3
    })
}

/// Load calibrated decoder weights from a JSON file.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_load_weights(
    dec: *mut DfQecDecoder,
    path: *const c_char,
) -> i32 {
    if dec.is_null() || path.is_null() {
        set_last_error("null pointer passed to df_qec_decoder_load_weights");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let d = &mut (*dec).inner;
        let path_str = match CStr::from_ptr(path).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 path: {e}"));
                return -1;
            }
        };
        match d.load_weights(Path::new(path_str)) {
            Ok(()) => {
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(format!("{e}"));
                -2
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_load_weights");
        -3
    })
}

/// Query the number of detectors expected per shot by the decoder.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_num_detectors(dec: *const DfQecDecoder) -> usize {
    if dec.is_null() {
        return 0;
    }
    (*dec).inner.dem.num_detectors
}

/// Query the number of packed `.b8` bytes expected per shot by the decoder.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_bytes_per_shot(dec: *const DfQecDecoder) -> usize {
    if dec.is_null() {
        return 0;
    }
    (*dec).inner.dem.bytes_per_shot
}

/// Query the number of logical observables tracked by the decoder (1..=64).
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_num_observables(dec: *const DfQecDecoder) -> usize {
    if dec.is_null() {
        return 0;
    }
    (*dec).inner.dem.num_observables
}

/// Query the approximate resident heap memory footprint in bytes.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_memory_bytes(dec: *const DfQecDecoder) -> usize {
    if dec.is_null() {
        return 0;
    }
    (*dec).inner.memory_bytes()
}

/// Decode a single packed `.b8` shot into a 64-bit observable flip bitmask.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_decode_shot_multi(
    dec: *const DfQecDecoder,
    shot_bytes: *const u8,
    len_bytes: usize,
    out_mask: *mut u64,
) -> i32 {
    if dec.is_null() || shot_bytes.is_null() || out_mask.is_null() {
        set_last_error("null pointer passed to df_qec_decoder_decode_shot_multi");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let d = &(*dec).inner;
        let bps = d.dem.bytes_per_shot;
        if len_bytes < bps {
            set_last_error(format!(
                "shot_bytes length {len_bytes} smaller than bytes_per_shot {bps}"
            ));
            return -1;
        }
        let sb = slice::from_raw_parts(shot_bytes, len_bytes);
        let nd = d.dem.num_detectors;
        let syn: Vec<bool> = (0..nd)
            .map(|i| ((sb[i / 8] >> (i % 8)) & 1) != 0)
            .collect();
        *out_mask = d.decode_shot_multi(&syn, 0);
        clear_last_error();
        0
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_decoder_decode_shot_multi");
        -3
    })
}

/// Free a `DfQecDecoder` allocated by `df_qec_decoder_from_*`.
#[no_mangle]
pub unsafe extern "C" fn df_qec_decoder_free(dec: *mut DfQecDecoder) {
    if !dec.is_null() {
        let _ = Box::from_raw(dec);
    }
}

/// Construct a `DfStreamingQecDecoder` seeded from a (possibly calibrated) `DfQecDecoder`.
/// Pass `window_rounds == 0` / `commit_rounds == 0` to use distance defaults.
#[no_mangle]
pub unsafe extern "C" fn df_qec_stream_from_decoder(
    dec: *const DfQecDecoder,
    window_rounds: usize,
    commit_rounds: usize,
) -> *mut DfStreamingQecDecoder {
    if dec.is_null() {
        set_last_error("dec is null in df_qec_stream_from_decoder");
        return std::ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let d = &(*dec).inner;
        let mut cfg = StreamingConfig::for_distance(d.dem.distance);
        if window_rounds > 0 {
            cfg.window_rounds = window_rounds;
        }
        if commit_rounds > 0 {
            cfg.commit_rounds = commit_rounds;
        }
        match StreamingQecDecoder::from_decoder(d, cfg) {
            Ok(inner) => {
                clear_last_error();
                Box::into_raw(Box::new(DfStreamingQecDecoder { inner }))
            }
            Err(e) => {
                set_last_error(format!("{e}"));
                std::ptr::null_mut()
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_stream_from_decoder");
        std::ptr::null_mut()
    })
}

/// Return the number of detector bits expected per streaming round.
#[no_mangle]
pub unsafe extern "C" fn df_qec_stream_dets_per_round(
    stream: *const DfStreamingQecDecoder,
) -> usize {
    if stream.is_null() {
        return 0;
    }
    (*stream).inner.dets_per_round
}

/// Push one round of detector bits (`0` or `1`, length `dets_per_round`).
#[no_mangle]
pub unsafe extern "C" fn df_qec_stream_push_round(
    stream: *mut DfStreamingQecDecoder,
    det_bits: *const u8,
    len: usize,
    out_committed: *mut u8,
    out_chunk: *mut DfStreamChunk,
) -> i32 {
    if stream.is_null() || det_bits.is_null() || out_committed.is_null() {
        set_last_error("null pointer passed to df_qec_stream_push_round");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let s = &mut (*stream).inner;
        let raw = slice::from_raw_parts(det_bits, len);
        let bits: Vec<bool> = raw.iter().map(|&b| b != 0).collect();
        match s.push_round(&bits) {
            Ok(Some(chunk)) => {
                *out_committed = 1;
                if !out_chunk.is_null() {
                    *out_chunk = DfStreamChunk {
                        start_round: chunk.start_round,
                        committed_rounds: chunk.committed_rounds,
                        logical_flip_delta: if chunk.logical_flip_delta { 1 } else { 0 },
                        latency_us: chunk.latency_us,
                        defects_in_window: chunk.defects_in_window,
                    };
                }
                clear_last_error();
                0
            }
            Ok(None) => {
                *out_committed = 0;
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(format!("{e}"));
                -2
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_stream_push_round");
        -3
    })
}

/// Flush all remaining buffered rounds into `*out_chunk` and clear the ring buffer.
#[no_mangle]
pub unsafe extern "C" fn df_qec_stream_flush(
    stream: *mut DfStreamingQecDecoder,
    out_chunk: *mut DfStreamChunk,
) -> i32 {
    if stream.is_null() {
        set_last_error("stream is null in df_qec_stream_flush");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let chunk = (*stream).inner.flush();
        if !out_chunk.is_null() {
            *out_chunk = DfStreamChunk {
                start_round: chunk.start_round,
                committed_rounds: chunk.committed_rounds,
                logical_flip_delta: if chunk.logical_flip_delta { 1 } else { 0 },
                latency_us: chunk.latency_us,
                defects_in_window: chunk.defects_in_window,
            };
        }
        clear_last_error();
        0
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_stream_flush");
        -3
    })
}

/// Reset stream ring buffers and telemetry while preserving calibrated weights.
#[no_mangle]
pub unsafe extern "C" fn df_qec_stream_reset(stream: *mut DfStreamingQecDecoder) -> i32 {
    if stream.is_null() {
        set_last_error("stream is null in df_qec_stream_reset");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        (*stream).inner.reset();
        clear_last_error();
        0
    }));
    res.unwrap_or_else(|_| {
        set_last_error("Rust panic in df_qec_stream_reset");
        -3
    })
}

/// Return the approximate resident heap memory footprint of the streaming decoder in bytes.
#[no_mangle]
pub unsafe extern "C" fn df_qec_stream_memory_bytes(stream: *const DfStreamingQecDecoder) -> usize {
    if stream.is_null() {
        return 0;
    }
    (*stream).inner.memory_bytes()
}

/// Free a `DfStreamingQecDecoder` allocated by `df_qec_stream_from_decoder`.
#[no_mangle]
pub unsafe extern "C" fn df_qec_stream_free(stream: *mut DfStreamingQecDecoder) {
    if !stream.is_null() {
        let _ = Box::from_raw(stream);
    }
}
