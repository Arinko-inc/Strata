// include/strata/net/stage_link.hpp - a layer split's later stage on another machine, over TCP.
//
// The main process runs layers [0, K) and the head; a worker process (strata --serve --stage-worker PORT
// --stage-begin K, on another PC) runs layers [K, n_layers) without the head.  They exchange exactly what an
// in-process layer split hands from one GPU to the next:
//   - a verify window: T rows of Verifier::handoff_floats (the residual streams, the pending write and the inject)
//     each way, then the accepted count (one way, no reply);
//   - a prompt chunk: T rows of hc * n_embd floats (the residual streams) each way.
// The worker keeps its own session (its layers' K/V, GDN state), expert cache and CPU expert pool; the main process
// sends a reset at every fresh prompt.  With an explicit --prompt-cache on the main process the worker also keeps
// its layers' part of each conversation checkpoint under the main process's id (CkptSave / CkptRestore,
// docs/remote-stage/CHECKPOINTS.md).  More than two stages: a relay worker (--stage-end K2 --stage-next HOST:PORT)
// runs [K, K2) and hands its rows to the next worker as the main process hands them to it; the next worker's reply
// is its reply (main -> A -> B -> A -> main), so the main process sees one worker either way.  Prompt chunks are pipelined: the main process sends chunk c + 1 while the
// worker reads chunk c (the worker receives on its own thread into two buffers), and takes the replies in order on
// another thread.  Images (--vision on both sides): a request with a picture rotates its tokens by M-RoPE positions
// that are not the cell index, so the main process sends its position table before the request (and a reset to the
// identity before the next text request); the worker's layers read their own copy.  POSIX sockets on Linux, Winsock on
// Windows.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::net {

inline constexpr uint32_t kStageMagic = 0x4d525453u;   // "STRM"
inline constexpr uint32_t kStageProtocol = 8;   // 8: the batch slots (SlotRun ... SlotLoadOk, the hello's batch_*)
/// Conversation checkpoints (docs/remote-stage/CHECKPOINTS.md): the most parts a worker keeps; a main process whose
/// hello asks for more is refused
inline constexpr int32_t kStageCkptMax = 64;
/// the start of the worker's CkptRestore error for an id it does not hold - the one restore error the main process
/// recovers from (it reads the prompt from token 0); every other error means the worker's session is lost
inline constexpr char kStageCkptMissing[] = "checkpoint not held: ";
/// Batch slots over the link (protocol 8, `--batch N` on every stage; strata-mesh IMPL-PLAN-remote-batch.md): the most
/// slots a SlotCommit lists, and the bound of a slot number.  A link uses slots [0, n) only, n = the fewer of the two
/// hellos' batch_slots (each side works it out and keeps it for the connection)
inline constexpr int32_t kStageSlotMax = 64;
/// The most prompt-chunk output buffers a worker may give serve_stage (StageBuffers::pf_out).  Two let one chunk's
/// reply go out while the next chunk is read; a relay worker may give more (STRATA_RELAY_REPLY_BUFS), so that the
/// replies of the chunks it has already passed on can wait on its next worker while it reads the next ones (strata-mesh bench/2026-11-21-read-path:
/// with two, a relay waited for each reply - its next worker's round trip and the send back - and that set the pace
/// of a long prompt, about 900 ms a 2048-token chunk against 520-740 ms of work on any one card).
inline constexpr int kStagePfOutMax = 4;
/// The most extra reply buffers of a relay's late batch windows (StageBuffers::slot_out, Arinko-inc
/// STRATA_RELAY_WIN_DEPTH).  With none, one late window's reply is out (it waits on the next worker, then goes back)
/// while the relay runs the next window - two windows deep; each extra buffer lets one more window be out at the next
/// worker before the serving thread waits for the oldest reply (the depth is 2 + the extra buffers, up to 8).
inline constexpr int kStageSlotOutMax = 6;
/// SlotRun's flags (header b), bit 0: keep every row - the worker commits the window right behind it and no SlotCommit
/// follows for it.  Every other bit must be 0 (a side that sends a later bit checks the peer's hello first).
inline constexpr int64_t kStageSlotKeepAll = 1;
/// StageHello::batch_flags: bit 0, this side takes SlotRun's kStageSlotKeepAll (every protocol 8 side with batch slots);
/// bit 1 (stage 2, informational), this side starts the next SlotRun while an earlier one is with its next worker
inline constexpr uint32_t kStageBatchKeepAll = 1u << 0;
inline constexpr uint32_t kStageBatchOverlap = 1u << 1;
/// remote-batch-vision (strata-mesh IMPL-PLAN-remote-batch-vision.md 4.6): this side keeps an image position table per
/// batch slot: a SlotSave copies the session's position table into the slot's with its state, and the slot's windows
/// rotate by it (--vision with --batch; a relay sets it only when its next worker has it)
inline constexpr uint32_t kStageBatchSlotPositions = 1u << 2;
// ---- L1 (Arinko-inc, strata-mesh IMPL-PLAN-2026-11-26-batch-drafts.md 3.2): deferred windows.  Optional bits of
// protocol 8 (its number stays 8): a side sends one only to a peer whose hello has kStageBatchDeferred, so old and new
// sides mix without a refusal, and with none of them sent the bytes on the wire are protocol 8's as before.
/// SlotRun's flags, bit 1: a deferred window.  The worker runs it, saves the rows its commit replays (its saved-rows
/// region: the window's first row's slot) and keeps it uncommitted until a SlotCommit with kStageCommitDeferred names
/// its tag; other deferred windows, on other slots, may run meanwhile.  A relay answers it late, as a kStageSlotKeepAll
/// window (StageHandlers::slot_run_reply).  Never together with kStageSlotKeepAll.
inline constexpr int64_t kStageSlotDeferred = 2;
/// SlotCommit's header b, bit 0: this commit is for the deferred window whose tag is c (b = 0: the last window sent
/// without a flag, as before).  It does not wait for the late replies before it (that window's reply is out: the main
/// process decided from it).
inline constexpr int64_t kStageCommitDeferred = 1;
/// StageHello::batch_flags bit 3: this side takes kStageSlotDeferred windows and their commits by tag
/// (StageHandlers::slot_commit_deferred is set; serve_stage clears the bit when it is not).  A relay sets it only when
/// its next worker's hello has it too.
inline constexpr uint32_t kStageBatchDeferred = 1u << 3;
/// StageHello::batch_flags bits 8..11 (合流 D), with kStageBatchDeferred: the most rows one slot may have in a deferred
/// window there (the worker's saved rows a slot, STRATA_WK_PIPED_MTP_ROWS; a relay: the fewer of its own and its next
/// worker's).  0: not said (a main process then assumes the workers' default).  Cleared with kStageBatchDeferred.
inline constexpr uint32_t kStageBatchDeferredRowsShift = 8;
inline constexpr uint32_t kStageBatchDeferredRowsMask = 0xfu << kStageBatchDeferredRowsShift;
inline constexpr int stage_deferred_rows(uint32_t batch_flags) {
    return (int) ((batch_flags & kStageBatchDeferredRowsMask) >> kStageBatchDeferredRowsShift);
}
inline constexpr uint32_t with_deferred_rows(uint32_t batch_flags, int rows) {
    return (batch_flags & ~kStageBatchDeferredRowsMask) |
           (((uint32_t) (rows < 0 ? 0 : rows > 15 ? 15 : rows) << kStageBatchDeferredRowsShift) & kStageBatchDeferredRowsMask);
}

// (rows[n * w]: n rows of w floats in the link's row format, StageRows)
enum class StageMsg : uint32_t {
    Hello = 1,
    HelloOk = 2,
    Run = 3,        // a = T, b = pos0; payload: int32 tokens[T], rows[T * handoff_floats]
    RunOk = 4,      // a = the worker's time (us); payload: rows[T * handoff_floats]
    Commit = 5,     // a = n_keep; no reply (an error comes back on the next reply)
    Prefill = 6,    // a = T, b = pos0, c = flags (bit 0: the prompt is one chunk) | skip << 8; payload: int64 tokens[T],
                    // rows[T * D]
    PrefillOk = 7,  // a = the worker's time (us); payload: rows[(T - skip) * D], the chunk's rows from row `skip`
                    // (the main process needs no earlier ones: the drafter's window does not reach them)
    Reset = 8,      // a fresh prompt from position 0; payload: int64 keep[] (the checkpoint ids the worker keeps)
    ResetOk = 9,
    Error = 10,     // payload: the message
    Positions = 11, // a = cells, b = 1: the identity (no payload); payload: int32 table[cells * 3], each cell's
                    // M-RoPE (t, h, w), for the next request; no reply (an error comes back on the next reply)
    CkptSave = 12,  // a = id, b = L (the worker must be at L); payload: int64 keep[] (with id when it is kept)
    CkptSaveOk = 13,     // a = 1 stored, 0 not stored (the worker's store is as it was)
    CkptRestore = 14,    // a = id, b = L; payload: int64 keep[]
    CkptRestoreOk = 15,
    // ---- protocol 8: batch slots (--batch on every stage).  The worker keeps a session per slot for its layers; the
    // main process decides what each slot holds.  Replies keep the order of the messages (a SlotRun may be sent before
    // the previous one's reply is read: the replies come back in the order sent, each with its tag).
    SlotRun = 16,     // a = S rows, b = flags (kStageSlotKeepAll or kStageSlotDeferred), c = tag; payload: int32 slot[S] (row t is slot slot[t],
                      // a slot's rows contiguous), int32 tokens[S], int64 pos[S], rows[S * handoff_floats]
    SlotRunOk = 17,   // a = the worker's time (us), c = the SlotRun's tag; payload: rows[S * handoff_floats]
    SlotCommit = 18,  // a = m (1 <= m <= the slots the link agreed; the main process sends that count, a relay passes m
                      // on; slots from m on are not in the window), b = 0 or kStageCommitDeferred, c = the tag of the
                      // window it commits (b = 0: the last SlotRun, sent without a flag; kStageCommitDeferred: the
                      // deferred window with that tag); payload: int32 keep[m] (keep[s]: the rows of slot s
                      // the window keeps, 0: not in it).  No reply: a failure comes back on the next SlotRun's,
                      // SlotSave's or SlotLoad's (a Reset does not drop it)
    SlotSave = 19,    // a = slot, b = L (the worker's session must be at L): the session's running state and its K/V
                      // cells [0, L) into the slot (a batch admission, a read that gave way)
    SlotSaveOk = 20,  // a = the worker's time (us)
    SlotLoad = 21,    // a = slot, b = L, c = checkpoint id (0: the slot's own state, L its length; else that checkpoint
                      // part's state, saved at L, with the slot's K/V cells [0, L)) into the session, which is at L after
    SlotLoadOk = 22,  // a = the worker's time (us)
};

#pragma pack(push, 1)
struct StageHeader {
    uint32_t magic = kStageMagic;
    uint32_t type = 0;
    int64_t a = 0, b = 0, c = 0;
    uint64_t bytes = 0;   // payload bytes after the header
};

/// What both sides must agree on; exchanged once per connection, each side checks the other's.
struct StageHello {
    uint32_t protocol = kStageProtocol;
    int32_t n_embd = 0, hc = 0, n_layers = 0, n_expert = 0;
    int32_t layer_begin = 0;      ///< the worker's first layer (the main process's K)
    int32_t max_t = 0;            ///< the widest verify window
    int32_t kv_type = 0;          ///< the K/V element type id (both sides must store the same)
    int64_t max_context = 0;
    int64_t chunk = 0;            ///< the largest prompt chunk the main process sends
    int64_t handoff_floats = 0;   ///< floats per verify-window row
    uint64_t pack_hash = 0;       ///< the model pack's fingerprint (both sides must load the same model)
    int32_t tail_skip = 0;        ///< the main process's STRATA_ROUTE_TAIL_SKIP rank (0: off); a worker uses it
    int32_t vision = 0;           ///< started with --vision (a main process with it needs a worker with it)
    int32_t ckpt_max = 0;         ///< the main process: the checkpoint parts it may have the worker keep (0: none)
    /// the row formats this side sends and reads (bit 1 << StageRows); the link uses the narrowest both list.  A main
    /// process lists fp32 and the one it asks for (STRATA_REMOTE_ROWS), a worker every one it has
    uint32_t row_formats = 1u << 0;
    char build[40] = {};          ///< engine build id (informational; 48 bytes up to protocol 7)
    /// protocol 8: this side's batch slot capacity (a main process: its --batch after its own carve; a worker: the slot
    /// sessions it carved at its start; a relay: the fewer of its own and its next worker's, linked again before it
    /// answers; 0: none).  No side refuses for it: the link uses the fewer of the two hellos' (strata-mesh
    /// IMPL-PLAN-remote-batch.md section 3.7)
    int32_t batch_slots = 0;
    uint32_t batch_flags = 0;     ///< kStageBatchKeepAll / kStageBatchOverlap / kStageBatchSlotPositions / kStageBatchDeferred
    char token[64] = {};          ///< the shared secret (STRATA_STAGE_TOKEN); the worker refuses a wrong one
};
#pragma pack(pop)
// one size across protocols: an older peer's hello is read whole and refused for its protocol, not as malformed
static_assert(sizeof(StageHello) == 192, "the hello's size");
// protocol 8 took its two fields out of the end of `build`: the token stays where every protocol has it
static_assert(offsetof(StageHello, build) == 80 && offsetof(StageHello, batch_slots) == 120 &&
                  offsetof(StageHello, batch_flags) == 124 && offsetof(StageHello, token) == 128,
              "the hello's layout");

/// How a message's rows (a window's, a prompt chunk's, both ways) travel.  fp32 is the engine's own and the default;
/// bf16 halves the bytes and rounds each value to 8 significant bits (round to nearest even, as the GPU kernels do).
/// The engine's buffers stay fp32 on both sides: the link converts as it sends and reads.  A format that loses
/// precision is the main process's choice (STRATA_REMOTE_ROWS); a worker lists every one it has.
/// fp8 (strata-mesh 2026-11-23): each row as blocks of kStageFp8Block values, each block one fp32 scale (its largest
/// magnitude / 448) and one OCP E4M3 byte a value (round to nearest even, 3 significant bits; the block's largest
/// value is exact up to the scale's rounding).  A row's bytes: its scales first, then its values.  A block with a NaN or
/// an infinity reads back as NaNs.  About 52 % of bf16's bytes.
enum class StageRows : uint32_t { F32 = 0, BF16 = 1, FP8 = 2 };
inline constexpr uint32_t kStageRowsAll =
    (1u << (uint32_t) StageRows::F32) | (1u << (uint32_t) StageRows::BF16) | (1u << (uint32_t) StageRows::FP8);
inline constexpr size_t kStageFp8Block = 128;   ///< values a scale (fp8 rows)
/// The format of a link whose two hellos list `a` and `b`: the narrowest in both (fp32 when no other is).
StageRows stage_rows_agreed(uint32_t a, uint32_t b);
const char* stage_rows_name(StageRows f);
/// "fp32" / "bf16" / "fp8" (as STRATA_REMOTE_ROWS names them); false for another name
bool stage_rows_parse(const std::string& name, StageRows& f);
/// Bytes of `rows` rows of `width` floats each in format `f`.
size_t stage_rows_bytes(StageRows f, size_t rows, size_t width);
/// `rows` x `width` floats to format `f` (stage_rows_bytes of them at dst), and back.
/// bf16 runs on SSE2 (every x86-64 CPU) or AVX2 (when the CPU has it), elsewhere value by value.
void stage_rows_encode(StageRows f, const float* src, size_t rows, size_t width, void* dst);
void stage_rows_decode(StageRows f, const void* src, size_t rows, size_t width, float* dst);
namespace detail {
/// (tests, benchmarks) the bf16 conversion of n values with one instruction set: 0 value by value, 1 SSE2, 2 AVX2;
/// false (nothing written) when this build or CPU lacks it
bool stage_bf16_encode_isa(int isa, const float* src, size_t n, void* dst);
bool stage_bf16_decode_isa(int isa, const void* src, size_t n, float* dst);
/// (tests, benchmarks) the fp8 conversion of `rows` rows of `width` values (stage_rows_bytes(FP8, rows, width) bytes),
/// with one instruction set: 0 value by value, 2 AVX2 (1 is value by value too); false when this build or CPU lacks it
bool stage_fp8_encode_isa(int isa, const float* src, size_t rows, size_t width, void* dst);
bool stage_fp8_decode_isa(int isa, const void* src, size_t rows, size_t width, float* dst);
/// the one stage_rows_encode / _decode use
int stage_rows_isa();
}  // namespace detail

/// Seconds a send or receive on a link may block before the link counts as dead (STRATA_REMOTE_TIMEOUT_S, default 300).
int io_timeout_s();

/// Whether a StageClient's error says the link itself failed - nothing listened or the network did not reach it, the
/// connection closed, was reset or timed out, a send or a receive failed, the name did not resolve (yet: a name
/// service after a reboot) - so connecting again may mend it; false for a refusal (token, model, layers, chunk,
/// protocol: "refused", "differ"), an address that does not parse, and an error the worker reported
/// ("remote stage (worker): ...").
bool stage_link_lost(const std::string& err);

/// Whether a StageClient's error is the end of a wait its stop flag cancelled (StageClient::connect).
bool stage_wait_cancelled(const std::string& err);

/// Running totals of one side's traffic (STRATA_REMOTE_TIMING=1 prints them).
struct StageStats {
    uint64_t runs = 0, commits = 0, prefills = 0, resets = 0;
    uint64_t bytes_out = 0, bytes_in = 0;
    double ms_run = 0, ms_prefill = 0;   ///< wall time of the round trips (main side) / of the work (worker side)
    double ms_run_worker = 0;            ///< main side: the worker's own share of ms_run
    double ms_encode = 0, ms_decode = 0; ///< the rows' conversion to and from the link's format (fp32: none); a
                                         ///< worker's chunk replies are added as each one is out
    uint64_t slot_runs = 0, slot_commits = 0, slot_saves = 0, slot_loads = 0;   ///< protocol 8's batch slot messages
    double ms_slot_run = 0;              ///< the SlotRuns' round trips (main side) / their work (worker side)
};

/// The main process's end: one connection.  Windows, commits and resets are whole round trips (one thread at a
/// time); prompt chunks are a send (prefill_send) and, on another thread, a receive (prefill_recv) in the same order.
class StageClient {
public:
    StageClient() = default;
    ~StageClient();
    StageClient(const StageClient&) = delete;
    StageClient& operator=(const StageClient&) = delete;

    /// "host:port".  Sends `mine`, receives the worker's hello into `peer` and checks it against `mine`.
    /// `timeout_s` > 0: the connection and the hello's reply take that long at most, together; an address that does
    /// not answer leaves the next one of the name's addresses the rest (each but the last gets 10 s at most).  0: the
    /// system's connect time-out, then STRATA_REMOTE_TIMEOUT_S for the reply.  `stop`, set by another thread, ends the
    /// wait for either: "remote stage: the wait was cancelled" (stage_wait_cancelled), which stage_link_lost does not
    /// count.  The name's lookup is not cut short by either.
    bool connect(const std::string& host_port, const StageHello& mine, StageHello& peer, std::string& err,
                 int timeout_s = 0, const std::atomic<bool>* stop = nullptr);
    bool connected() const { return fd_ >= 0 && !broken_; }
    void close();
    /// Between requests (no reply outstanding): whether the link still stands, without sending anything and without
    /// blocking.  The worker sends nothing unasked, so a readable socket means its end closed or failed, or bytes
    /// came that no message asked for (the link is out of step): false, with an error stage_link_lost counts, and
    /// the link is marked failed.
    bool alive(std::string& err);
    /// From another thread: the socket shut down, so a run() waiting for its reply fails (and then breaks the link).
    /// Linux wakes a blocked read at once; on Windows (not tested) the read may wait for the link's own timeout.
    void abort();

    /// One verify window: send T tokens and T rows (in_floats floats), receive T rows (out_floats floats).
    bool run(int T, const int32_t* tokens, int64_t pos0, const float* rows_in, size_t in_floats, float* rows_out,
             size_t out_floats, std::string& err);
    /// The accepted count of the last window (one way).
    bool commit(int n_keep, std::string& err);
    /// One prompt chunk out: T tokens and T rows of `row_floats`; its reply is the next prefill_recv's.
    bool prefill_send(const int64_t* tokens, int64_t T, int64_t pos0, int64_t flags, const float* rows_in,
                      size_t row_floats, int64_t skip, std::string& err);
    /// The oldest outstanding chunk's reply: rows [skip, T) into rows_out + skip rows.
    bool prefill_recv(float* rows_out, size_t row_floats, int64_t T, int64_t skip, std::string& err);
    /// A fresh prompt: the worker zeroes its session and keeps only the checkpoint parts in `keep`.
    bool reset(const std::vector<int64_t>& keep, std::string& err);
    /// The positions of the next request's cells [0, cells): `table` is (t, h, w) per cell; nullptr: the identity
    /// (every cell its own index, as a text request has).  One way.
    bool positions(const int32_t* table, int64_t cells, std::string& err);
    /// Conversation checkpoints: the worker saves its layers' running state at position L under `id` and keeps only
    /// `keep`; `stored` false: it could not store it (its store is as it was).  An error: the worker's session is lost.
    bool ckpt_save(int64_t id, int64_t L, const std::vector<int64_t>& keep, bool& stored, std::string& err);
    /// The worker puts checkpoint `id` (saved at L) back and keeps only `keep`; `missing` (with false): it does not
    /// hold `id` and nothing changed there.  Any other error: the worker's session is lost.
    bool ckpt_restore(int64_t id, int64_t L, const std::vector<int64_t>& keep, bool& missing, std::string& err);

    // ---- protocol 8: batch slots (strata-mesh IMPL-PLAN-remote-batch.md section 3)
    /// One batch window over S rows (row t: slot slots[t], token tokens[t] at pos[t]): send S rows of in_floats / S
    /// floats each, receive S rows back - slot_run_send and slot_run_recv in one.  `flags`: kStageSlotKeepAll,
    /// kStageSlotDeferred (only to a worker whose hello has kStageBatchDeferred: the caller checks it) or 0.
    bool slot_run(int S, const int32_t* slots, const int32_t* tokens, const int64_t* pos, int64_t flags, int64_t tag,
                  const float* rows_in, size_t in_floats, float* rows_out, size_t out_floats, std::string& err);
    /// The window out, its reply not read: the replies come back in the order the windows were sent (stage 2 sends the
    /// next group's window before this one's reply is read).
    bool slot_run_send(int S, const int32_t* slots, const int32_t* tokens, const int64_t* pos, int64_t flags,
                       int64_t tag, const float* rows_in, size_t in_floats, std::string& err);
    /// The oldest window's reply: S rows into rows_out.  Its tag must be `tag` (else the link is out of step: failed).
    bool slot_run_recv(int64_t tag, int S, float* rows_out, size_t out_floats, std::string& err);
    /// The rows each slot keeps of window `tag` (keep[s], s < n; 0: not in it); n: the slots the link agreed.  One way.
    /// `deferred` (L1): the window was sent with kStageSlotDeferred - the SlotCommit carries kStageCommitDeferred and the
    /// worker commits the window `tag` names (else the last window sent without a flag, as before).
    bool slot_commit(const int32_t* keep, int n, int64_t tag, std::string& err, bool deferred = false);
    /// The worker's session (at L) into slot `slot`: its running state and its K/V cells [0, L).
    bool slot_save(int slot, int64_t L, std::string& err);
    /// Slot `slot`'s cells [0, L) back into the worker's session, with the slot's own running state (ckpt_id 0) or that
    /// checkpoint part's (saved at L).  `missing` (with false): the worker does not hold ckpt_id, nothing changed there.
    bool slot_load(int slot, int64_t L, int64_t ckpt_id, bool& missing, std::string& err);

    const StageStats& stats() const { return stats_; }
    std::string peer_name() const { return peer_; }
    /// the row format the connection agreed on (connect)
    StageRows rows() const { return rows_; }

private:
    /// `rows` > 0: the payload is that many rows of `width` floats in the link's format, read into `reply` (floats),
    /// their conversion's time added to *conv_ms
    bool read_reply_(StageMsg want, void* reply, size_t reply_bytes, int64_t& worker_us, std::string& err,
                     size_t rows = 0, size_t width = 0, double* conv_ms = nullptr, int64_t* reply_c = nullptr);
    /// slot_run_send / slot_run_recv with send_mu_ (recv_mu_) already held (slot_run holds both, as run does)
    bool slot_send_(int S, const int32_t* slots, const int32_t* tokens, const int64_t* pos, int64_t flags, int64_t tag,
                    const float* rows_in, size_t in_floats, std::string& err);
    bool slot_recv_(int64_t tag, int S, float* rows_out, size_t out_floats, std::string& err);
    /// SlotSave / SlotLoad: header only, a reply without payload; `want` its type
    bool slot_call_(StageMsg type, StageMsg want, int64_t a, int64_t b, int64_t c, int64_t& worker_us,
                    std::string& err);
    /// a synchronous message with a keep[] payload (Reset, CkptSave, CkptRestore); `reply_a`: the reply's `a`
    bool keep_call_(StageMsg type, StageMsg want, int64_t a, int64_t b, const std::vector<int64_t>& keep,
                    int64_t& reply_a, std::string& err);
    /// a failed link: shut down (both directions fail from now on) - the descriptor is closed only by close(), so
    /// the other thread never reads or writes a number the process may have reused
    void break_();
    std::intptr_t fd_ = -1;   ///< the socket (a Winsock SOCKET fits; -1: none)
    std::atomic<bool> broken_{false};   ///< (the sending side sets it, the receiving side reads it)
    std::string peer_;
    StageRows rows_ = StageRows::F32;
    std::mutex send_mu_, recv_mu_, q_mu_;
    struct Sent {
        std::chrono::steady_clock::time_point at;   ///< the send's start
        uint64_t seq = 0;
        double encode_ms = 0;                        ///< its rows' conversion (known when the send is out)
    };
    std::deque<Sent> sent_at_;   ///< outstanding chunks (timing)
    uint64_t sent_seq_ = 0;
    /// protocol 8: the batch windows sent whose replies are not read yet, oldest first (q_mu_'s)
    struct SlotSent {
        std::chrono::steady_clock::time_point at;   ///< the send's start
        int64_t tag = 0;
        int S = 0;
    };
    std::deque<SlotSent> slot_sent_;
    int64_t hf_ = 0;                 ///< this side's hello's handoff_floats: a batch window row's width (connect)
    double slot_worker_ms_ = 0;      ///< the worker's own share of stats_.ms_slot_run (STRATA_REMOTE_TIMING)
    std::vector<unsigned char> tx_, rx_;   ///< a slice of rows in the link's format (not fp32): send_mu_'s, recv_mu_'s
    StageStats stats_;
};

/// A relay worker's forwarding of prompt chunks to the next worker: one send in flight, in order.  `rows` must stay
/// untouched until the next send() or wait() returns (the prompt path's two hand-off buffers alternate, so the one a
/// chunk writes was sent two chunks ago - and send() waited for that).
class StageRelay {
public:
    explicit StageRelay(StageClient& next) : next_(next) {}
    ~StageRelay();
    StageRelay(const StageRelay&) = delete;
    StageRelay& operator=(const StageRelay&) = delete;
    /// waits for the previous send, then sends this chunk on a thread
    bool send(const int64_t* tokens, int64_t T, int64_t pos0, int64_t flags, const float* rows, size_t row_floats,
              int64_t skip, std::string& err);
    /// the send in flight is out (or failed: its error)
    bool wait(std::string& err);

private:
    StageClient& next_;
    std::future<bool> out_;
    std::string err_;
    std::vector<int64_t> tokens_;
};

/// protocol 8, the main side's pipelined batch windows (stage 2, strata-mesh IMPL-PLAN-remote-batch-stage2.md 2.2.5):
/// SlotRuns go out from the caller's thread (slot_run_send); a thread of its own reads their replies in the order they
/// went out (slot_run_recv), each into the rows its send named, and marks it in.  The caller never waits on the link.
/// The reader holds the link's receive lock only while a window is out.  Not copyable.  send from one thread (the
/// order of the sends is the order of the replies); poll and outstanding from any.  The first error (a send's, a
/// reply's, or the worker's Error for a window) fails the pipe and ends the reader.  stop() with a window out cuts
/// the link (its reply is lost: the link is out of step and must be made again); with none out it leaves the link
/// as it was, so the caller goes on with its other messages.
class StageSlotPipe {
public:
    explicit StageSlotPipe(StageClient& link);
    ~StageSlotPipe();   ///< stop()
    StageSlotPipe(const StageSlotPipe&) = delete;
    StageSlotPipe& operator=(const StageSlotPipe&) = delete;
    /// Window `id` (0..kStageSlotMax-1, not out already): the SlotRun now, its reply later into rows_out (S rows of
    /// out_floats / S floats; valid until poll returned 1 or the pipe stopped).  False: err (the link breaks as
    /// slot_run_send breaks it; the pipe has failed then).
    bool send(int id, int S, const int32_t* slots, const int32_t* tokens, const int64_t* pos, int64_t flags, int64_t tag,
              const float* rows_in, size_t in_floats, float* rows_out, size_t out_floats, std::string& err);
    /// 1: window id's rows are in (and it is no longer out); 0: still out (or never sent); -1: the pipe failed (err: the
    /// first error, every later call returns -1)
    int poll(int id, std::string& err);
    /// windows sent and not yet taken by poll
    int outstanding() const;
    /// ends the reader: a read in progress is cut (link.abort()), then joined.  Idempotent.
    void stop();

private:
    /// a window out: its reply is read into rows_out (out_floats floats)
    struct Out {
        int id = 0;
        int64_t tag = 0;
        int S = 0;
        float* rows_out = nullptr;
        size_t out_floats = 0;
    };
    enum : uint8_t { kIdle = 0, kOut = 1, kIn = 2 };   ///< a window number's state
    void read_();          ///< the reader thread: the replies in the order sent, until stop() or the first error
    void fail_(const std::string& e);   ///< mu_ held: the first error (the pipe has failed)
    StageClient& link_;
    std::mutex send_mu_;   ///< the send and its entry in q_ together (the link's order is q_'s order)
    mutable std::mutex mu_;
    std::condition_variable cv_;   ///< (mu_'s) the reader waits for a window to read, or stop()
    std::deque<Out> q_;            ///< sent, its reply not read yet; oldest first (mu_'s)
    uint8_t st_[kStageSlotMax] = {};   ///< per window number (mu_'s)
    int outstanding_ = 0;              ///< numbers out or in, not taken by poll (mu_'s)
    bool reading_ = false;             ///< the reader is in slot_run_recv (mu_'s)
    bool stopping_ = false, failed_ = false;   ///< (mu_'s)
    std::string err_;                  ///< the first error (mu_'s)
    std::thread th_;                   ///< started by the first send
};

/// The worker's end.  Every handler runs on the serving thread, one message at a time in arrival order.
struct StageHandlers {
    std::function<bool(const StageHello& main_hello, StageHello& mine, std::string& err)> hello;
    /// rows in: StageBuffers::run_in; rows out: run_out
    std::function<bool(int T, const int32_t* tokens, int64_t pos0, std::string& err)> run;
    std::function<bool(int n_keep, std::string& err)> commit;
    /// rows in: `rows_in` (one of StageBuffers::pf_in[2]); rows out: `rows_out` (one of pf_out[], all T rows).
    /// `skip`: the rows the reply leaves out (the main process does not read them)
    std::function<bool(const int64_t* tokens, int64_t T, int64_t pos0, int64_t flags, int64_t skip, const float* rows_in,
                       float* rows_out, std::string& err)> prefill;
    /// optional (a relay worker): fills a chunk's rows_out [skip, T) just before its reply goes out, on the replying
    /// thread, in chunk order - the serving thread reads the next chunks meanwhile (as many as StageBuffers::pf_out
    /// has buffers, less one).  A failure sends an error instead.
    std::function<bool(float* rows_out, int64_t T, int64_t skip, std::string& err)> prefill_reply;
    /// `keep`: the checkpoint ids the main process holds (prune the rest once the reset succeeded)
    std::function<bool(const std::vector<int64_t>& keep, std::string& err)> reset;
    /// optional (--vision): the next request's positions, as StageClient::positions sends them (table nullptr: the
    /// identity).  Unset: a Positions message is an error.
    std::function<bool(const int32_t* table, int64_t cells, std::string& err)> positions;
    /// Conversation checkpoints (optional; without them a CkptSave / CkptRestore gets an error).  serve_stage has
    /// already checked the position and reported a failed Commit.  ckpt_save: 1 stored, 0 not stored (the store as
    /// it was), -1 an error.  ckpt_restore: an id it does not hold is an error starting with kStageCkptMissing.
    std::function<int(int64_t id, int64_t L, const std::vector<int64_t>& keep, std::string& err)> ckpt_save;
    std::function<bool(int64_t id, int64_t L, const std::vector<int64_t>& keep, std::string& err)> ckpt_restore;
    std::function<void()> disconnected;   ///< the main process went away (the session is stale)
    // ---- protocol 8: batch slots (optional: a worker started without --batch leaves them unset, and a slot message
    // gets "this worker has no batch slots (start it with --batch N)").  strata-mesh IMPL-PLAN-remote-batch.md section 3.
    /// One batch window: rows in StageBuffers::run_in (S of them), rows out run_out.  Row t is slot slots[t] (the
    /// handler checks the slot numbers), token tokens[t] at pos[t].  `flags` & kStageSlotKeepAll: commit every row
    /// right behind the window (no SlotCommit follows).
    std::function<bool(int S, const int32_t* slots, const int32_t* tokens, const int64_t* pos, int64_t flags,
                       std::string& err)> slot_run;
    /// The last window's rows to keep per slot (keep[s], s < n; serve_stage checks 1 <= n <= kStageSlotMax, the handler
    /// n <= the slots it agreed, and pads keep[] with zeros to its own capacity).  A failure is reported on the next slot
    /// message's reply.
    std::function<bool(const int32_t* keep, int n, std::string& err)> slot_commit;
    /// optional (L1, strata-mesh IMPL-PLAN-2026-11-26-batch-drafts.md 3.2): the commit of the deferred window `tag`
    /// (a SlotCommit with kStageCommitDeferred; keep[] as slot_commit's).  Set: this worker takes kStageSlotDeferred
    /// windows (slot_run gets the flag, and a relay answers them late as kStageSlotKeepAll ones); unset: such a window is
    /// "bad slot window", such a commit "bad slot commit", and serve_stage clears kStageBatchDeferred from the hello.
    /// Called without waiting for the late replies (the window's own reply is out); a failure is reported as
    /// slot_commit's is.
    std::function<bool(const int32_t* keep, int n, int64_t tag, std::string& err)> slot_commit_deferred;
    /// optional (L1, 合流 D): told each SlotRun's tag (its header c) right before slot_run is called for it, on the same
    /// thread (a deferred window is kept by that tag, and its SlotCommit names it).  Unset: nothing changes
    std::function<void(int64_t tag)> slot_run_tag;
    /// The session (serve_stage has checked it is at L) into `slot`.
    std::function<bool(int slot, int64_t L, std::string& err)> slot_save;
    /// `slot` (and checkpoint part `ckpt_id`, 0: none) into the session; a part not held: an error starting with
    /// kStageCkptMissing.
    std::function<bool(int slot, int64_t L, int64_t ckpt_id, std::string& err)> slot_load;
    /// optional (a relay worker, protocol 8 stage 2): with it, a SlotRun with kStageSlotKeepAll (or, L1, with
    /// kStageSlotDeferred, which keeps its rows uncommitted until its commit instead) is answered late - slot_run
    /// runs this worker's layers, sends the window on (slot_run_send) and keeps its rows, and returns without the next
    /// worker's rows; serve_stage lets the reply before it go out, then sends this window's reply on the replying thread,
    /// where slot_run_reply fills rows_out (S rows) from the next worker.  Replies go out in the order the windows came;
    /// the serving thread reads the next message meanwhile.  The next worker's replies are read on the replying thread
    /// only, one window after another: slot_run returns false only when it sent nothing on (serve_stage then answers
    /// the error at once, after the reply before it); a failure after the send is kept with that window, and its
    /// slot_run_reply reads the next worker's reply first (so the link stays in step), then returns false with the kept
    /// error - that window's reply is an error.  A SlotRun without kStageSlotKeepAll is answered as before (slot_run
    /// fills run_out and the reply goes out at once).  Any other message waits for the late replies to be out first.
    std::function<bool(int S, float* rows_out, std::string& err)> slot_run_reply;
    /// optional (a relay worker): about once a second while the served main process is idle (no message read or being
    /// read, no reply going out), on the serving thread.  False ends that connection with `err`, as a closed one ends:
    /// its main process finds the link lost at its next request and connects again.
    std::function<bool(std::string& err)> idle;
};

struct StageBuffers {
    float* run_in = nullptr;    ///< max_t * handoff_floats (device-visible: the verifier reads it)
    float* run_out = nullptr;
    size_t run_floats = 0;      ///< capacity of each, floats
    /// run_floats each, optional (set in order): a relay's late windows' replies are read from the next worker into
    /// run_out and these in turn, so that as many replies as 1 + the ones set are out at once.  None: run_out alone
    float* slot_out[kStageSlotOutMax] = {};
    float* pf_in[2] = {};       ///< chunk * D each: the receiving thread fills one while the other is read
    /// chunk * D each: the chunks' replies go out from these while the next chunk's rows are written into another.
    /// pf_out[0] and pf_out[1] are required; more (up to kStagePfOutMax, set in order) let more replies be out at
    /// once - serve_stage uses the leading ones that are set
    float* pf_out[kStagePfOutMax] = {};
    size_t pf_floats = 0;
    int64_t handoff_floats = 0; ///< floats per verify row
    int64_t pf_row_floats = 0;  ///< floats per prompt row (D)
};

/// A worker's position table (`cells` x (t, h, w)) from a Positions message: cells [0, cells_in) from `table`, the
/// rest continuing from the last one sent, as the main process's own table continues past its prompt; `table` nullptr:
/// the identity (every cell its own index).
inline void stage_positions_fill(int32_t* out, int64_t cells, const int32_t* table, int64_t cells_in) {
    for (int64_t c = 0; c < cells; ++c) {
        int32_t* p = out + c * 3;
        if (table == nullptr) {
            p[0] = p[1] = p[2] = (int32_t) c;
        } else if (c < cells_in) {
            p[0] = table[c * 3];
            p[1] = table[c * 3 + 1];
            p[2] = table[c * 3 + 2];
        } else {
            p[0] = p[1] = p[2] = (int32_t) ((int64_t) table[(cells_in - 1) * 3] + (c - cells_in + 1));
        }
    }
}

/// Listens on `bind_addr`:`port` (empty: every interface) and serves one main process at a time until `stop` is set
/// or listening fails.  A new connection waits in the listen backlog until the served one has had no message read,
/// being read, or a reply going out for STRATA_REMOTE_TAKEOVER_S seconds (default 30; 0: until it closes); then a
/// valid hello takes the worker over: the old one ends as a closed one does (`disconnected`).  An invalid one is
/// refused and the old one stays; one accepted while the served one sends again is closed (its main process connects
/// again).  `token`: the secret a main process's hello must carry (empty: none - any host that reaches the port can
/// drive the worker).  Returns 0 when stopped, nonzero on a listen error (the reason on stderr).
int serve_stage(const std::string& bind_addr, int port, const std::string& token, const StageHandlers& h,
                const StageBuffers& buf, StageStats& stats, const std::atomic<bool>* stop);

}  // namespace strata::net
