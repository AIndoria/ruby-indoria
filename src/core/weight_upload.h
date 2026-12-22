#pragma once
#include "upload.h"
#include "repack.h"
#include <chrono>
#include <memory>

namespace g9 {

// One uploader per Weights::load. Inference buffers keep their own lifetime
// and transfer policy. All allocations are released on a packing exception.
class WeightUpload {
    using Clock = std::chrono::steady_clock;
    struct Slot {
        void * host = nullptr;
        hipEvent_t done = nullptr;
        bool pending = false;
        ~Slot() {
            if (done) (void) hipEventDestroy(done);
            if (host) (void) hipHostFree(host);
        }
    } slots[2];
    hipStream_t stream = nullptr;
    int count = 0, next = 0;
    size_t window = 0, scratch_bytes = 0, copies = 0, bytes = 0, tiled = 0;
    std::unique_ptr<uint8_t[]> scratch;
    const char * mode = "original";
    const bool trace = getenv("G9_LOAD_TIMING") && atoi(getenv("G9_LOAD_TIMING"));
    Clock::time_point t0 = Clock::now(), packed;
    double pin_ms = 0, pack_ms = 0, submit_ms = 0, wait_ms = 0;
    static double ms(Clock::time_point t) {
        return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
    }
    uint8_t * acquire() {
        auto & slot = slots[next];
        if (slot.pending) {
            auto start = Clock::now();
            G9_CK(hipEventSynchronize(slot.done));
            wait_ms += ms(start);
            slot.pending = false;
        }
        packed = Clock::now();
        return static_cast<uint8_t *>(slot.host);
    }
    void send(uint8_t * dst, size_t n) {
        auto start = Clock::now();
        auto & slot = slots[next];
        if (count == 2) {
            G9_CK(hipMemcpyAsync(dst, slot.host, n, hipMemcpyHostToDevice, stream));
            G9_CK(hipEventRecord(slot.done, stream));
            slot.pending = true;
            next ^= 1;
        } else {
            G9_CK(hipMemcpy(dst, slot.host, n, hipMemcpyHostToDevice));
        }
        ++copies;
        bytes += n;
        submit_ms += ms(start);
    }
public:
    explicit WeightUpload(size_t largest) {
        if (const char * s = getenv("G9_WEIGHT_UPLOAD")) if (*s) mode = s;
        const std::string name(mode);
        if (name != "original" && name != "bounded" && name != "pageable" && name != "pipeline")
            throw std::runtime_error("G9_WEIGHT_UPLOAD expects original, bounded, pageable or pipeline");
        if (!largest || name == "pageable") return;
        window = name == "original" ? largest : std::min<size_t>(largest, 8u<<20);
        int want = name == "pipeline" ? 2 : 1;
        for (int i = 0; i < want; ++i) {
            void * p = nullptr;
            hipError_t rc = hipHostMalloc(&p, window);
            if (rc == hipErrorOutOfMemory && name != "original") {
                (void) hipGetLastError();
                fprintf(stderr,"weights: pin of %zu bytes failed, using %s\n",
                        window, count ? "one window" : "pageable transfers");
                if (!count) window = 0;
                break;
            }
            G9_CK(rc);
            slots[i].host = p;
            ++count;
        }
        pin_ms = ms(t0);
        if (count == 2) {
            G9_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
            for (auto & slot : slots) G9_CK(hipEventCreateWithFlags(&slot.done, hipEventDisableTiming));
        }
    }
    ~WeightUpload() {
        if (stream) {
            (void) hipStreamSynchronize(stream);
            (void) hipStreamDestroy(stream);
        }
    }

    // A complete 64-row group is contiguous in both the source and the
    // packed layout. Flatten expert matrices only if no end padding exists.
    bool pack_groups(const V4Layout & l, const uint8_t * src, uint8_t * dst) {
        if (count != 2 || l.bytes <= window || l.row || l.N % 64 || !l.rg_bytes ||
            l.rg_bytes > window || l.mat_bytes != size_t(l.n_rg)*l.rg_bytes ||
            l.bytes != size_t(l.n_mat)*l.mat_bytes) return false;
        const size_t rows = l.n_mat * l.n_rg;
        const size_t step = window/l.rg_bytes;
        const size_t input_stride = 64 * size_t(l.K/l.blck) * l.bs;
        for (size_t j=0; j<rows; j+=step) {
            auto piece = l;
            piece.n_mat = 1;
            piece.n_rg = std::min(step, rows-j);
            piece.N = 64*piece.n_rg;
            piece.bytes = piece.mat_bytes = piece.n_rg*piece.rg_bytes;
            auto p = acquire();
            v4_pack(piece, src+j*input_stride, p);
            pack_ms += ms(packed);
            send(dst+j*l.rg_bytes, piece.bytes);
        }
        tiled += l.bytes;
        return true;
    }
    uint8_t * prepare(size_t n) {
        if (count && n <= window) return acquire();
        if (n > scratch_bytes) {
            scratch.reset();
            scratch.reset(new uint8_t[n]);
            scratch_bytes = n;
        }
        packed = Clock::now();
        return scratch.get();
    }
    void upload(uint8_t * dst, const uint8_t * p, size_t n) {
        pack_ms += ms(packed);
        if (!count) {
            auto start = Clock::now();
            upload_pageable(dst,p,n,nullptr);
            copies += (n+32767)/32768;
            bytes += n;
            submit_ms += ms(start);
        } else if (n <= window) {
            send(dst,n);
        } else {
            for (size_t j=0; j<n; j+=window) {
                const size_t len = std::min(window, n-j);
                auto staging = acquire();
                memcpy(staging,p+j,len);
                submit_ms += ms(packed);
                send(dst+j,len);
            }
        }
    }
    void finish() {
        auto start = Clock::now();
        if (stream) G9_CK(hipStreamSynchronize(stream));
        wait_ms += ms(start);
        for (auto & slot : slots) if (slot.host) {
            G9_CK(hipHostFree(slot.host));
            slot.host = nullptr;
        }
        if (trace) fprintf(stderr,"upload mode=%s pins=%d window=%zu scratch=%zu tiled=%zu bytes=%zu copies=%zu pin_ms=%.3f pack_ms=%.3f submit_ms=%.3f wait_ms=%.3f wall_ms=%.3f\n",
            mode,count,window,scratch_bytes,tiled,bytes,copies,pin_ms,pack_ms,submit_ms,wait_ms,ms(t0));
    }
};
}
