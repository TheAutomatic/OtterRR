// SPDX-License-Identifier: MIT
// One rr2 frame on the GPU: the 26 launches of preset F (pooled_history2, auto exposure, enc0..enc5, dec4..dec0,
// post, downsample) with every recurrent state kept here (ping-pong by frame parity) and every launch parameter
// derived from the frame's inputs (FASE4.md section 3). Records into the Device's current command buffer.
#pragma once
#include "opennr_rr/kernels.hpp"
#include "opennr_rr/weights.hpp"

#include <array>
#include <memory>
#include <vector>

namespace onr {

namespace w64 {
struct W64Config;
}

struct EngineFrame {
    I2 render{}, output{};
    float jitter[2] = {};       // render pixels
    float mv_scale[2] = {1, 1}; // raw motion vector -> render pixels
    float world_to_view[16] = {};
    float view_to_clip[16] = {};
    float depth_sign = 1;       // the depth guide holds view z * depth_sign (linear, positive ahead)
    bool reset = false;
    bool mv_jittered = false;  // ONR_RR_FRAME_MV_JITTERED: the motion vectors include the jitter difference
    uint64_t transparency = 0;   // the transparency layer, rgba16f at the render size; 0 = none
    // or, D3D12 with the output written in place, read from the game's texture: descriptor transparency_view - 1, origin x | y << 16
    uint32_t transparency_view = 0, transparency_origin = 0;
    // DLSS.DisocclusionMask and the SSS guide (or ColorBeforeFog), r32f at the render size; 0 = none (rr2_enc0 slots 336 / 288)
    uint64_t disocclusion = 0, sss = 0;
    // more of rr2_enc0's optional guides, at the render size; 0 = none (docs/NOTA-ENTRADAS.md): DLSSD.ResponsivityMask
    // (r32f, slot 352), DLSSD.ColorBeforeTransparency (rgba16f, slot 320), DLSSD.DepthOfFieldGuide (r32f, slot 304),
    // GBuffer.SpecularMvec (rg16f raw, slot 208); no_hit: no specular hit distance (slot 272 null)
    uint64_t responsivity = 0, color_before_transparency = 0, depth_of_field = 0, specular_motion = 0;
    bool no_hit = false;
    // the downsample's: DLSS.TransparencyLayerOpacity (rgba16f, render size) and DLSS.TransparencyLayerMvecs (rg16f raw,
    // read at the output pixel: rows of transparency_motion_size.x, at most the output size)
    uint64_t transparency_opacity = 0, transparency_motion = 0;
    I2 transparency_motion_size{};
};

// device addresses of the frame's guides at the render size, tightly packed in the kernels' formats
struct Guides {
    uint64_t color = 0;     // rgba16f
    uint64_t albedo = 0;    // rgba8 unorm
    uint64_t spec = 0;      // rgba8 unorm
    uint64_t normals = 0;   // rgba16f
    uint64_t rough = 0;     // r16f
    uint64_t depth = 0;     // r32f, linear
    uint64_t mv = 0;        // rg16f, raw (mv_scale applies)
    uint64_t hit = 0;       // r16f
    // D3D12 (fast, d3d_enc0_attr_f / d3d_ae loaded): the guides read where the game left them through this table, with
    // the ingest's conversions (onr_guides.glsl); the addresses above are then unused
    const struct GuideTable* direct = nullptr;
};

// ingest.comp's words per guide (view, pitch, format | kind << 8 | flags << 16 | channel << 24, origin), the projection
// of the hardware depth and its sign, the guide buffers (read for the guides that are not views: copied ones, ingested)
struct GuideTable {
    uint32_t g[8][4];
    float proj[4];
    float depth_sign;
    uint32_t pad;
    uint64_t buf[8];
};

// The 1088-byte rr2_enc0 parameter block, the fields the kernels read (FASE4.md section 3).
struct Enc0BlockInput {
    I2 render, internal, ds;
    float jitter[2], prev_jitter[2], mv_scale[2];
    float mv_offset[2];     // raw units, added to every motion vector before mv_scale (0x328 / 0x32c)
    const float* w2v;
    const float* v2c;
    const float* prev_w2v;
    const float* prev_v2c;
    const float* scalars;   // Weights::enc0_scalars
    float depth_sign = 1;
};
std::array<uint32_t, 272> enc0_block(const Enc0BlockInput& in);

// What the post sees of an image edited between dec0_1 and the post (FASE5-NR.md).
enum class DfnEdit {
    none,      // the network's image
    loop,      // the edited image replaces it: history and display take the edit
    display,   // the network keeps its own image; the display adds the edit as a log delta with a history of its own
};

// The edited image the host hands back: tf_read format code (onr_texel.glsl), rows of pitch bytes, DFN / exposure.
struct DfnImport {
    uint64_t src = 0;
    uint32_t pitch = 0, fmt = 0;
};

// fp16 Q/V weights followed by their OCP e4m3 codes (the in_a / in_b buffers of the network kernels)
std::vector<uint8_t> qv_bytes(const uint16_t* v, size_t n);
// row-major [n / K][K] weights followed by the same values in 16x16 tiles (wout, fc1, fc2 of the network kernels)
std::vector<uint16_t> with_tiles(const std::vector<uint16_t>& v, size_t K);
// fp16 bits -> OCP e4m3 code, round-to-nearest-even, satfinite (never emits the NaN codes 0x7f/0xff)
uint8_t e4m3_rne(uint16_t h);

// Optional offline diagnostic frame capture ([Debug] in openrr-amd.ini or ONR_RR_CAPTURE_DIR env).
// Disabled by default (zero overhead, zero memory, zero keyboard polling when disabled).
constexpr int kCaptureMinFrames = 1;
constexpr int kCaptureDefaultFrames = 16;
constexpr int kCaptureMaxFrames = 60;
constexpr size_t kCaptureMaxHotkeyKeys = 4;
constexpr const char* kCaptureDefaultHotkey = "Ctrl+Shift+F9";
constexpr uint64_t kCaptureDefaultMinFreeBytes = 5ull * 1024ull * 1024ull * 1024ull;

struct CaptureConfig {
    bool enabled = false;
    std::string dir;          // UTF-8 path; empty or "auto" -> %LOCALAPPDATA%\OpenRR\captures\<ExeStem>
    int frames = kCaptureDefaultFrames;
    int ref_mode = 1;         // 0 = inputs only, 1 = first+last ref, 2 = all frames ref
    int start_frame = -1;     // -1 = interactive hotkey (default Ctrl+Shift+F9), >=0 = auto-trigger once at frame N
    std::string hotkey;       // empty = default "Ctrl+Shift+F9"; single key (e.g. "Pause", "F11") or chord ("Alt+F10")
    uint64_t min_free_bytes = kCaptureDefaultMinFreeBytes;
};

struct ParsedCaptureHotkey {
    std::vector<uint8_t> vks;
    std::string canonical;
    bool used_fallback = false;
};

// Packed runtime mode/preset metadata stored in CapHeader::capture_meta (offset 120, previously reserved0[0]).
// Bit 8 (kCapMetaValidBit) distinguishes v0.1.8plus2+ captures from legacy ONRCAP01 files where reserved0[0] == 0.
constexpr uint32_t kCapMetaPresetMask     = 0xFFu;
constexpr uint32_t kCapMetaValidBit       = 1u << 8;
constexpr uint32_t kCapMetaPatchBit       = 1u << 9;
constexpr uint32_t kCapMetaHeadFaBit      = 1u << 10;
constexpr uint32_t kCapMetaDeepModeShift  = 11u;   // 4 bits (0..15)
constexpr uint32_t kCapMetaDeepLevelShift = 15u;   // 4 bits (0..15)
constexpr uint32_t kCapMetaStandardBit      = 1u << 19; // 1 = Standard (_lt active), 0 = Legacy
constexpr uint32_t kCapMetaLxBit            = 1u << 20; // 1 = Experimental _lx active
constexpr uint32_t kCapMetaCustomWeightsBit = 1u << 21; // 1 = External custom weights (ONR_WEIGHTS_PATH / direct ONRW01)

inline uint32_t pack_capture_meta(uint32_t active_preset, bool patch_applied, bool headfa_active,
                                  uint32_t deep_mode, uint32_t deep_level, bool standard_mode, bool lx_mode,
                                  bool custom_weights = false) {
    return (active_preset & kCapMetaPresetMask) | kCapMetaValidBit |
           (patch_applied ? kCapMetaPatchBit : 0u) |
           (headfa_active ? kCapMetaHeadFaBit : 0u) |
           ((deep_mode & 0xFu) << kCapMetaDeepModeShift) |
           ((deep_level & 0xFu) << kCapMetaDeepLevelShift) |
           (standard_mode ? kCapMetaStandardBit : 0u) |
           (lx_mode ? kCapMetaLxBit : 0u) |
           (custom_weights ? kCapMetaCustomWeightsBit : 0u);
}

inline bool capture_meta_is_clean_training(uint32_t meta) {
    if ((meta & kCapMetaValidBit) == 0u) return false;
    const uint32_t preset = meta & kCapMetaPresetMask;
    const uint32_t dmode = (meta >> kCapMetaDeepModeShift) & 0xFu;
    return (meta & kCapMetaStandardBit) != 0u &&
           (meta & kCapMetaLxBit) == 0u &&
           (meta & kCapMetaCustomWeightsBit) == 0u &&
           preset == 0u &&
           (meta & kCapMetaPatchBit) == 0u &&
           (meta & kCapMetaHeadFaBit) == 0u &&
           dmode == 0u;
}

inline const char* capture_preset_name(uint32_t preset) {
    switch (preset) {
    case 0u: return "full";
    case 1u: return "quality";
    case 2u: return "balanced";
    case 3u: return "performance";
    case 4u: return "ultra_performance";
    case 5u: return "v2_experimental";
    default: return "unknown";
    }
}

void set_capture_config(const CaptureConfig& cfg);
CaptureConfig get_capture_config();
void set_capture_log_cb(void (*cb)(const char*));
// Parses a single key or '+'-separated key chord (up to 4 Win32 VK codes). Empty -> default Ctrl+Shift+F9; invalid -> default with used_fallback=true.
ParsedCaptureHotkey parse_capture_hotkey(const std::string& spec);
// Resolves "" or "auto" (case-insensitive) to %LOCALAPPDATA%\OpenRR\captures\<ExeStem> (UTF-8).
std::string resolve_capture_dir(const std::string& configured_dir);
// Estimates total disk bytes required for one capture clip (used for pre-flight free-space guard).
uint64_t estimate_capture_clip_bytes(I2 render, I2 pad, I2 internal, uint32_t frames, int ref_mode, bool fast, bool pair_e8, bool wide);
// Atomically reserves the next unused clip_XXXX directory under base_dir; returns false on failure.
bool reserve_exclusive_clip_dir(const std::string& base_dir, uint32_t& next_clip_id, uint32_t& out_clip_id, std::string& out_dir_u8);

// Exact 3:2 internal dimension for output width/height: ceil_even(out) * 3 / 2.
// Bit-identical to out * 3 / 2 for all even outputs; guarantees render * 3 <= internal * 2 for odd DLAA.
inline constexpr int32_t internal_dim(int32_t out) {
    return (out <= 0) ? 0 : static_cast<int32_t>((((int64_t(out) + 1ll) & ~1ll) * 3ll) / 2ll);
}

class Engine {
public:
    Engine();
    ~Engine();
    bool init(Gpu& dev, const Kernels& k, const Weights& w, bool pack_fp8 = true, bool skip_w32_trunk = false);
    // Lazily upload Wave32 trunk + embed weights if init() skipped them (e.g. switching to Fidelity/Capture).
    bool ensure_w32_trunk(bool pack_fp8);
    bool w32_trunk_uploaded() const { return w32_trunk_uploaded_; }
    const std::string& last_init_error() const { return last_init_error_; }
    struct FrameRuntimeDiag {
        bool w64_ran = false;
        bool w64_fidelity = false;
        bool w64_flow = false;
        uint32_t chain_mask = 0u;
        bool dec0_2win = false;
        bool post_turns = false;
        bool sampler = false;
        bool hist_opt = false;
        bool hist_rw_opt = false;
        bool tl_active = false;
        bool tl_view = false;
        bool tl_hist_opt = false;
        DfnEdit edit = DfnEdit::none;
        const char* enc0_stem = "";
        const char* dec0_1_stem = "";
        const char* degrade_reason = "";
    };
    const FrameRuntimeDiag& last_frame_diag() const { return last_frame_diag_; }
    void destroy();
    void stop_capture_writer(bool discard = false);
    bool cap_busy() const;
    void set_fast(bool fast) {
        if (fast_ != fast) w64_frame_demoted_ = false;
        fast_ = fast;
    }
    void set_kernels(const Kernels* k, bool fast) {
        if (fast_ != fast) w64_frame_demoted_ = false;
        k_ = k, fast_ = fast;
        flow_k_cached_ = nullptr;
        flow_k_cached_gen_ = 0;
        flow_k_cached_ok_ = false;
    }
    const Kernels* kernels() const { return k_; }
    bool fast() const { return fast_; }
    bool capture_enabled() const { return cap_.enabled; }
    // Opt-in RDNA 4 Wave64 / row-strip turns setup (default OFF: zero allocations/loads when env vars are 0).
    bool init_w64(Gpu& dev, const std::string& shader_dir, bool is_gfx12, bool allow_d3d_enc0,
                  const w64::W64Config* cfg_override = nullptr);
    bool w64_initialized() const;
    bool w64_active() const;
    bool w64_fidelity_enabled() const;
    bool w64_fidelity_post_ready() const;
    bool w64_mode_enabled() const;
    bool w64_mode5_l45_active() const;
    bool post_turns_active() const;
    // Populate Vulkan views_ slots 17..22 + hist_smp_ BEFORE the first k.views dispatch (e.g. d3d_ingest) seals views_.
    void bind_vk_views_hist(Device& vk, bool want_tl = false);
    // Single-source eligibility predicate for OPTIMAL RGBA16F TL history (shared by RecordVk and record_net).
    bool wants_tl_hist_opt(I2 render, bool img_out, bool has_tl, bool has_tlmv, bool has_tlo,
                           DfnEdit edit = DfnEdit::none) const;
    struct FrameModePlan {
        bool want_hist_opt = false;
        bool want_hist_rw = false;
        bool want_w64_compact = false;
        bool want_dec0 = false;
        bool want_l2 = false;
        bool want_k32 = false;
    };
    bool is_w64_demoted_for(I2 render, I2 output, DfnEdit edit) const {
        return w64_frame_demoted_ &&
               w64_demoted_render_.x == render.x && w64_demoted_render_.y == render.y &&
               w64_demoted_output_.x == output.x && w64_demoted_output_.y == output.y &&
               w64_demoted_fast_ == fast_ &&
               w64_demoted_cap_ == cap_.enabled &&
               w64_demoted_edit_ == edit;
    }
    // resize() sizes some buffers for the mode (the fast record, the faithful post's fixup list).
    // Standard presets (Full/Quality, lite_on_=true) use R9G9B9E5 RW history; Fidelity (!lite_on_) uses RGBA16F.
    bool want_hist_opt() const {
        return fast_ && lite_on_ && !cap_.enabled && sampler_ && dev_ &&
               dev_->supports_rw_image(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
    }
    FrameModePlan plan_mode_for(I2 render, I2 output, DfnEdit edit) const {
        FrameModePlan p{};
        const I2 in_sz = {internal_dim(output.x), internal_dim(output.y)};
        const bool post_scale_ok = (render.x <= 0 || output.x <= 0) ||
                                   (int64_t(render.x) * 3 <= int64_t(in_sz.x) * 2 &&
                                    int64_t(render.y) * 3 <= int64_t(in_sz.y) * 2);
        const bool want_w64 = fast_ && !cap_.enabled && w64_mode_enabled() &&
                              !is_w64_demoted_for(render, output, edit);
        const bool post_tile16_ok = (lite_on_ && lk_ != nullptr && lk_->has("post_f")) ||
                                    (!lite_on_ && w64_fidelity_enabled() && w64_fidelity_post_ready());
        p.want_hist_opt = want_hist_opt();
        p.want_hist_rw = want_w64 && sampler_ && edit == DfnEdit::none && !display_history() &&
                         hist_smp_ != VK_NULL_HANDLE && dev_ &&
                         dev_->supports_rw_image(VK_FORMAT_R16G16B16A16_SFLOAT) &&
                         dev_->supports_rw_image(VK_FORMAT_R8G8B8A8_SNORM) &&
                         dev_->supports_rw_image(VK_FORMAT_A2B10G10R10_UNORM_PACK32);
        p.want_w64_compact = want_w64 && edit == DfnEdit::none && !display_history() &&
                             post_tile16_ok &&
                             sampler_ && post_scale_ok &&
                             (!history_sized() || (hist_img_[0].img && hist_img_[1].img));
        p.want_dec0 = want_dec0_half_layout_for(render, output, edit);
        p.want_l2 = want_v2_l2_layout();
        p.want_k32 = want_k32_attr_layout();
        return p;
    }
    bool want_hist_rw_opt() const {
        return plan_mode_for(render_, output_, planned_edit_).want_hist_rw;
    }
    const char* v2_l2_enc_kernel() const { return (v2_l2_mode_ == 2) ? "enc_l2_1p_2w" : "enc_l2_1p_1w"; }
    const char* v2_l2_dec_kernel() const { return (v2_l2_mode_ == 2) ? "dec_l2_1p_2w" : "dec_l2_1p_1w"; }
    const char* v2_dec0_kernel() const { return (v2_dec0_hid_ == 64u) ? "dec0_half_1p_4w_h64" : "dec0_half_1p_4w_h96"; }
    bool want_v2_l2_layout() const {
        return v2_l2_mode_ != 0 && fast_ && lite_on_ && lk_ != nullptr &&
               v2_l2_wb_.addr != 0 && lk_->has(v2_l2_enc_kernel()) && lk_->has(v2_l2_dec_kernel());
    }
    bool want_v2_l3_active() const {
        return v2_l3_mode_ != 0 && fast_ && lite_on_ && lk_ != nullptr &&
               v2_l3_wb_.addr != 0 && lk_->has("enc_l3_1p_1w") && lk_->has("dec_l3_1p_1w");
    }
    bool want_k32_attr_layout() const {
        if (!v2_k32_steady_ || v2_wide_attr_seen_ || cap_.enabled || !fast_ || !fp8_ok_ ||
            !lite_on_ || lk_ == nullptr || embed_w_k32steady_.addr == 0 ||
            !lk_->has("enc0_stage_32_64_k32_f")) {
            return false;
        }
        return v2_k32_sss_
            ? (lk_->has("enc0_attr_f_k32sss") || lk_->has("d3d_enc0_attr_f_k32sss"))
            : (lk_->has("enc0_attr_f_k32steady") || lk_->has("d3d_enc0_attr_f_k32steady"));
    }
    bool v2_k32_sss() const { return v2_k32_sss_; }
    bool want_dec0_half_layout_for(I2 render, I2 output, DfnEdit edit) const {
        const I2 in_sz = {internal_dim(output.x), internal_dim(output.y)};
        const bool post_scale_ok = (render.x <= 0 || output.x <= 0) ||
                                   (int64_t(render.x) * 3 <= int64_t(in_sz.x) * 2 &&
                                    int64_t(render.y) * 3 <= int64_t(in_sz.y) * 2);
        return v2_dec0_half_ && fast_ && lite_on_ && lk_ != nullptr &&
               v2_dec0_wb_.addr != 0 &&
               lk_->has(v2_dec0_kernel()) && lk_->has("post_f") &&
               !cap_.enabled && sampler_ &&
               edit == DfnEdit::none && !display_history() &&
               post_scale_ok &&
               (!history_sized() || (hist_img_[0].img && hist_img_[1].img));
    }
    bool want_dec0_half_layout() const {
        return want_dec0_half_layout_for(render_, output_, planned_edit_);
    }
    void note_wide_attr(bool is_sss = false) {
        if (v2_k32_steady_ && !(is_sss && v2_k32_sss_)) v2_wide_attr_seen_ = true;
    }
#ifdef OPENRR_TEST_HOOKS
    void init_for_test_resize(Gpu* dev, const Weights* w, bool v2_k32_steady = false, bool v2_k32_sss = false) {
        dev_ = dev;
        w_ = w;
        v2_k32_steady_ = v2_k32_steady;
        v2_k32_sss_ = v2_k32_steady && v2_k32_sss;
    }
    void setup_k32_steady_for_test(const Kernels* lk, bool k32_sss = false) {
        v2_k32_steady_ = true;
        v2_k32_sss_ = k32_sss;
        fp8_ok_ = true;
        lite_on_ = true;
        lk_ = lk;
        embed_w_k32steady_.addr = 0xDEADBEEFull;
    }
    bool sized_k32_attr_for_test() const { return sized_k32_attr_; }
#endif
    void set_planned_edit(DfnEdit edit) {
        if (planned_edit_ != edit) w64_frame_demoted_ = false;
        planned_edit_ = edit;
    }
    bool sized_for_mode() const {
        const FrameModePlan plan = plan_mode_for(render_, output_, planned_edit_);
        return sized_fast_ == fast_ &&
               sized_hist_opt_ == plan.want_hist_opt &&
               sized_hist_rw_opt_ == plan.want_hist_rw &&
               sized_w64_compact_ == plan.want_w64_compact &&
               sized_dec0_half_ == plan.want_dec0 &&
               sized_v2_l2_ == plan.want_l2 &&
               sized_k32_attr_ == plan.want_k32 &&
               sized_wide_attr_ == v2_wide_attr_seen_ &&
               !v2_arena_deferred_reclaim_;
    }
    bool hist_opt_active() const { return hist_opt_; }
    bool hist_rw_opt_active() const { return hist_rw_opt_; }
    // (re)allocates everything sized by the frame (outside a recording: it uploads); the history starts over
    void resize(I2 render, I2 output, I2 max_render = {});
    bool last_resize_allocated() const { return last_resize_allocated_; }
    I2 render() const { return render_; }
    I2 output() const { return output_; }
    // out: rgba16f, output.x * output.y
    // D3D12: the downsample writes the output texture (descriptor 16 of set 0) through the d3d_ variants when they
    // are loaded; out is then the origin x | y << 16
    void set_output_image(bool on) { out_image_ = on; }
    bool output_image_ok() const { return k_ && k_->has("d3d_downsample") && k_->has("d3d_downsample_tl"); }
    // D3D12/Vulkan: the exposure and enc0 read the guides from the game's textures (Guides::direct).
    // When Wave64 is active (and not capturing), queries W64's own d3d_enc0 readiness instead of legacy Wave32 kernels.
    bool direct_guides_ok() const;
    bool direct_wide_guides_ok() const;
    // the 64-byte record kernels, for attributes 32 / 33 (a depth of field guide, a responsivity mask);
    // natively supported by Wave64 enc0 when active.
    bool wide_attr_ok() const;
    void record(const EngineFrame& f, const Guides& g, uint64_t out);
    // record() in two halves, for an edit of the denoised image in between. record_net stops after dec0_1 and, with
    // dfn_out, writes DFN / exposure there as rgba32f (dfn_half: rgba16f) rows of dfn_pitch bytes; record_post takes the
    // same frame. edit: the one planned for record_post (a loop edit moves the post tile out of the dec0_1 head into
    // record_post).
    void record_net(const EngineFrame& f, const Guides& g, uint64_t dfn_out = 0, uint32_t dfn_pitch = 0, DfnEdit edit = DfnEdit::none,
                    bool dfn_half = false);
    void record_post(const EngineFrame& f, uint64_t out, DfnEdit edit = DfnEdit::none, const DfnImport& in = {});
    // the InternalHistory and DownsampledHistory the last recorded frame wrote (tests)
    const Buffer& history() const { return hist_[(frame_ + 1) & 1]; }
    const Buffer& downsampled_history() const { return down_[(frame_ + 1) & 1]; }
    // the display's delta history (DfnEdit::display) is created on the first display frame and kept while there is one;
    // drop it while nothing recorded is in flight. After a gap it starts from that frame's delta.
    bool display_history() const { return dh_[0].addr != 0; }
    void drop_display_history();
    // the transparency layer's history: made on the layer's first frame, started over after a frame without it
    void drop_transparency_history();
    const Buffer& display_history_buf() const { return dh_[(frame_ + 1) & 1]; }
    // how fast the delta history follows this frame's delta (at least; the display gate a2 where it is larger)
    void set_delta_alpha(float a) { dh_alpha_ = a; }
    // the fast post's history taps on the sampler where the device has it (default); off: its hand blend, as on D3D12
    void set_history_sampler(bool on) { sampler_ = on; }
    I2 internal() const { return internal_; }
    bool history_sized() const { return (hist_[0].addr != 0 && hist_[1].addr != 0) || (hist_opt_ && hist_img_[0].img && hist_img_[1].img); }
    bool history_sampler_active() const { return sampler_ && hist_img_[0].img && hist_img_[1].img; }
    // the kernel names one mode needs
    static std::vector<std::string> kernel_names(const Weights& w, bool fast);
    // the small levels without barriers between them (optional: without them every level keeps its barrier)
    static std::vector<std::string> flow_kernel_names();
    bool has_flow_kernels() const;
    // off: the small levels keep their barriers even with the flow kernels loaded (their row flags spin-wait)
    void set_flow(bool on) { flow_on_ = on; }
    uint64_t frames() const { return frame_; }
    // the optional cheaper kernels (docs/FASE24-FASTMODE.md; "fast" alone means the _f kernels here): same buffers and
    // layouts as the _f ones, so the switch takes effect on the next record_net with every history kept. k: built
    // beforehand, kernels under their _f names, those missing there stay on the _f ones
    void set_lite(const Kernels* k) { lk_ = k; }
    void set_lite_on(bool on) {
        if (lite_on_ != on) w64_frame_demoted_ = false;
        lite_on_ = on;
    }
    bool lite_on() const { return lite_on_; }
    bool lite_active() const { return frame_lite_; }
    void set_fp8_ok(bool on) { fp8_ok_ = on; }
    bool fp8_ok() const { return fp8_ok_; }
    // the fast mode's deep levels from an earlier frame. mode 0: off; 1: the levels from `level` down
    // run once every `period` frames and the decoder above reads their last output in between; 2: they run every frame,
    // beside the decoder levels above, which read the previous frame's output; 3: they run two frames in four, the other
    // two read the output of two frames before. guard: frames after a reset that run as usual
    void set_deep(int mode, int level, int period, int guard) { deep_mode_ = mode, deep_level_ = level, deep_period_ = period, deep_guard_ = guard; }
    // LT_ENGINE_DEEP belongs to the experimental level: off until the runtime asks (ONR_RR_DEEP turns it on by itself)
    void set_deep_on(bool on) { deep_on_ = on; }
    void set_headfa_4dec(bool on) { headfa_4dec_ = on; }
    void set_capture_runtime_meta(uint32_t active_preset, bool patch_applied, bool lx_active, bool custom_weights = false) {
        cap_.meta_preset = active_preset;
        cap_.meta_patch = patch_applied;
        cap_.meta_lx = lx_active;
        cap_.meta_custom_weights = custom_weights;
    }
    int deep_mode() const { return deep_mode_; }
    int deep_level() const { return deep_level_; }
    int deep_period() const { return deep_period_; }
    int deep_guard() const { return deep_guard_; }
    bool deep_on() const { return deep_on_; }
    bool deep_pair() const { return deep_pair_; }
    bool headfa_4dec() const { return headfa_4dec_; }

    // Exact VRAM accounting & L1 slim L1 Slim (ONRSLIM1 v1.1) production hooks
    uint64_t arena_bytes() const { return arena_.addr ? uint64_t(arena_.size) : 0ull; }
    uint64_t slim_weights_bytes() const { return slim_wb_.addr ? uint64_t(slim_wb_.size) : 0ull; }
    uint64_t v2_weights_bytes() const {
        return (v2_l2_wb_.addr ? uint64_t(v2_l2_wb_.size) : 0ull) +
               (v2_l3_wb_.addr ? uint64_t(v2_l3_wb_.size) : 0ull) +
               (v2_dec0_wb_.addr ? uint64_t(v2_dec0_wb_.size) : 0ull) +
               (embed_w_k32steady_.addr ? uint64_t(embed_w_k32steady_.size) : 0ull) +
               (embed_b_k32steady_.addr ? uint64_t(embed_b_k32steady_.size) : 0ull);
    }
    void set_slim_weights_path(const std::wstring& path) { slim_weights_override_path_ = path; }
    void set_v2_weights_path(const std::wstring& path) { v2_weights_override_path_ = path; }
    void set_v2_bundled_a_pp(bool on) { v2_bundled_a_pp_ = on; }
    bool slim_active() const { return slim_.enabled; }
    bool v2_active() const {
        return v2_loaded_ || v2_l2_mode_ != 0 || v2_l3_mode_ != 0 || v2_deep_relu_ ||
               v2_dec0_half_ || v2_k32_steady_ || v2_l1_qk_;
    }
    static bool slim_env_enabled();
    static bool v2_weights_env_enabled();
    static std::vector<std::string> slim_required_stems();
    // Opt-in v2 feature flags (all default OFF = 0)
    static bool v2_dec0_half_env_enabled();
    static uint32_t v2_dec0_hid_env();
    static bool v2_k32_steady_env_enabled();
    static bool v2_l1_qk_env_enabled();
    static std::vector<std::string> v2_required_stems(bool direct_guides = false, const std::wstring& bundled_v2_path = L"", bool bundled_a_pp = false, bool gfx11 = false);
    // Validate and expand a W2 HeadFA probability bias table (8192 halfs: head 0 stores 4096 OCP E4M3FN(256*P) bytes) to FP16 for gfx11.
    static bool expand_gfx11_headfa_prob_table(const H16& bias, H16& out, float* out_min_sum = nullptr, float* out_max_sum = nullptr);
    void set_diag_log_cb(std::function<void(const char*)> cb) { diag_log_cb_ = std::move(cb); }

private:
    friend struct EngineTestAccess;
    friend struct EngineRuntimeTraceAccess;
    struct StageBufs { Buffer in_a, in_b, out, out_b, fc1, fc1_b, fc2, fc2_b, bias, dfn_w, dfn_b, mrg_w, mrg_b, up_w, up_b; };
    Buffer make(size_t bytes);
    bool out_image_ = false;
    Buffer upload(const H16& v);
    Buffer upload_qv(const H16& v, const H16& lr, bool pack_fp8 = true);
    void upload_stage(const StageWeights& s, StageBufs& b, bool pack_fp8);
    bool upload_w32_trunk(const Weights& w, bool pack_fp8);
    EncBlockPC block_pc(const StageWeights& s, const StageBufs& b, uint64_t x, uint64_t y, I2 size, I2 shift) const;
    std::string sfx() const { return fast_ ? "_f" : ""; }
    void run(Gpu& d, const std::string& n, const void* pc, uint32_t size, I2 groups) const {
        (frame_lite_ && lk_->has(n) ? *lk_ : *k_).run(d, n, pc, size, uint32_t(groups.x), uint32_t(groups.y));
    }

    Gpu* dev_ = nullptr;
    const Kernels* k_ = nullptr;
    const Kernels* lk_ = nullptr;
    mutable const Kernels* flow_k_cached_ = nullptr;
    mutable uint64_t flow_k_cached_gen_ = 0;
    mutable bool flow_k_cached_ok_ = false;
    bool lite_on_ = false, frame_lite_ = false;   // frame_lite_: this frame's, taken in record_net
    const Weights* w_ = nullptr;
    bool fast_ = true, sized_fast_ = true, flow_on_ = true, fp8_ok_ = false;
    bool hist_opt_ = false, sized_hist_opt_ = false;
    bool hist_rw_opt_ = false, sized_hist_rw_opt_ = false;
    bool hist_rw_used_this_frame_ = false;
    bool sized_dec0_half_ = false;
    bool sized_v2_l2_ = false;
    bool sized_k32_attr_ = false;
    bool sized_wide_attr_ = false;
    DfnEdit planned_edit_ = DfnEdit::none;
    bool last_resize_allocated_ = false;
    bool last_ds2_ran_ = false;   // whether the last record_net() dispatched pooled_history2 (tests)
    std::vector<Buffer> fixed_, sized_;
    StageBufs enc_[6], dec0_[5], dec1_[5];
    Buffer embed_w_, embed_b_, lut_, masks_, tab_, bicubic_;
    Buffer flow_;   // row flags of the _fl kernels (onr_flow.glsl): 10 slots x 512 words
    I2 render_{}, output_{}, alloc_render_{}, alloc_output_{}, internal_{}, ds_{}, ds2_{}, pad_{};
    uint64_t frame_ = 0;
    uint64_t nr_frame_ = ~0ull;   // frame_ of the last post that wrote the delta history
    float dh_alpha_ = 0.05f;
    bool fresh_net_ = true;    // enc0_attr render-space history (pmv2_/hidden_) and pooled_history2
    bool fresh_post_ = true;   // output/internal-space temporal history (hist_/expo_/dh_/tlh_/toh_, prev matrices)
    bool tile_late_ = false;   // record_post builds the post tile (post_tile) instead of the dec0_1 head
    bool tile16_ = false;      // dec0_1 (_lt) wrote compact 16 B/px tile for post_f_lt (PostPC::reset bit 6)
    bool sampler_ = true;
    float prev_jitter_[2] = {};
    I2 prev_render_{};
    float prev_w2v_[16] = {}, prev_v2c_[16] = {};

    // per-size buffers
    struct Level { Buffer tensor, dfn, pooled, dfn_pool; };
    Level enc_l_[6], dec0_l_[5], dec1_l_[5];
    Buffer dh_[2];
    Buffer tlh_[2];          // the transparency layer's history (output size, rgba16f), made on its first frame
    Image tlh_opt_[2];       // OPTIMAL 2D tiled RGBA16F TL history (lazily allocated for turns-TL; zero dual alloc with tlh_)
    Buffer tlh_zero_[2];     // per-physical-buffer known_zero 16x16 tile epoch flags (uint32 per tile)
    uint32_t tlh_zero_epoch_[2] = {1u, 1u};  // valid known_zero epoch per physical tlh_ buffer (never 0)
    uint32_t tlh_zero_tiles_x_ = 0u;
    size_t tlh_zero_bytes_ = 0;
    void bump_tlh_zero_epoch(Gpu& d, int idx);
    bool ensure_tlh_opt(Gpu& d, I2 out_size);
    static bool tl_hist_opt_env_enabled();
    bool tl_last_ = false;   // the previous frame had the layer
    bool tl_opt_last_ = false;          // previous TL frame used tlh_opt_ (vs BDA tlh_); switching forces tl_reset
    bool tl_opt_bound_this_frame_ = false;  // set in record_net when tlh_opt_ was bound & transitioned for this recording
    Buffer toh_[2];          // the layer opacity's history (output size, rgba16f), made on its first frame
    bool to_last_ = false;   // the previous frame had the layer and its opacity
    // InternalHistory as linear images over hist_ (texture slots 0 and 1) for the fast post's sampler taps; empty when the
    // driver lays them out otherwise
    Image hist_img_[2];
    // Knife 3 OPTIMAL RW-image history surfaces (permanent sampled slots 2..6 when hist_rw_opt_ is active):
    //   [2..3] = pmv2_img_[0..1] (R16G16B16A16_SFLOAT), [4] = hidden_img_ (R8G8B8A8_SNORM),
    //   [5]    = down_img_ (A2B10G10R10_UNORM),         [6] = pdst_img_   (A2B10G10R10_UNORM)
    Image pmv2_img_[2], hidden_img_, down_img_, pdst_img_;
    VkSampler hist_smp_ = VK_NULL_HANDLE;
    size_t fast_layout(I2 pad, size_t rp, size_t ip, uint64_t base);
    size_t fast_layout_for(I2 pad, size_t rp, size_t ip, uint64_t base,
                           bool dec0_lay, bool l2_lay, bool k32_lay);
    size_t w64_compact_layout_for(size_t rp, size_t ip, uint64_t base,
                                  uint64_t w64_arena_addr, uint64_t w64_arena_size,
                                  bool allow_frg_alias,
                                  uint64_t alias_frg_off = 0, uint64_t alias_fb_off = 0,
                                  bool allow_tile_alias = false,
                                  uint64_t alias_tile_off = 0, uint64_t alias_mvf_off = 0);
    Buffer arena_;   // fast mode: the frame-scoped buffers (fast_layout)
    Buffer attr_, img_, ero_, nond_, pmv2_[2], hidden_[2], down_[2], hist_[2], expo_[2];
    Buffer pdst_, acc_, blk_, tile_, fix_, frg_, fb_, ajab_, mvf_, aniso_, prm_;
    Buffer attr_wide_;   // the 64-byte record (enc0_attr_f_w), made on the first frame that needs it
    int deep_mode_ = 0, deep_level_ = 4, deep_period_ = 2, deep_guard_ = 0;
    bool deep_on_ = false;
    int deep_part_ = 0;
    bool deep_pair_ = true;          // mode 2: the deep kernels launched beside the decoder levels above (off: one after the other)
    bool headfa_4dec_ = false;       // 4-Dec per-head Fixed Attention (_f_hfa_lt) on dec0.0/1.0/0.1/1.1
    Buffer deep_t_[2], deep_d_[2];   // the deep levels' last tensor and DFN image (set_deep), made on the first frame that needs them
    Level p_enc_[6]{}, p_dec0_[5]{}, p_dec1_[5]{}; // Mode 5 Half-Band persistent buffers (lazily allocated on demand)
    uint64_t deep_wrote_ = ~0ull;    // frame_ of the last frame that wrote them
    uint64_t deep_wb_[2] = {~0ull, ~0ull};   // mode 3: per buffer
    uint64_t deep_since_ = 0;        // fast mode frames since the last reset

    // Production L1 slim (C=64, HID=96, LF-off, single-pass 4-wave) runtime state (zero overhead when !slim_.enabled)
    struct SlimConfig {
        bool enabled = false;
        uint32_t hid = 96;
        uint8_t shift_enc_even = 2;
        uint8_t shift_enc_odd = 2;
        uint8_t shift_dec_even = 0;
        uint8_t shift_dec_odd = 0;
        std::string profile_tag;
    } slim_;
    struct SlimWeightViews {
        uint64_t enc_w_mrg_in = 0, enc_b_mrg_in = 0;
        uint64_t enc_w_qkv = 0, enc_b_qkv = 0, enc_rpb = 0, enc_w_proj = 0, enc_b_proj = 0;
        uint64_t enc_w_fc1 = 0, enc_b_fc1 = 0, enc_w_fc2 = 0, enc_b_fc2 = 0;
        uint64_t enc_w_dfn = 0, enc_b_dfn = 0, enc_w_mrg_out = 0, enc_b_mrg_out = 0;
        uint64_t dec_w_up = 0, dec_b_up = 0;
        uint64_t dec_w_qkv = 0, dec_b_qkv = 0, dec_rpb = 0, dec_w_proj = 0, dec_b_proj = 0;
        uint64_t dec_w_fc1 = 0, dec_b_fc1 = 0, dec_w_fc2 = 0, dec_b_fc2 = 0;
        uint64_t dec_w_dfn = 0, dec_b_dfn = 0;
    } slim_w_;
    std::wstring slim_weights_override_path_;
    Buffer slim_wb_;
    std::function<void(const char*)> diag_log_cb_;
    std::string last_init_error_;
    void diag_log(const char* fmt, ...) const;
    bool slim_init_weights(bool pack_fp8);
    void record_slim_enc1(Gpu& d, bool odd);
    void record_slim_dec1(Gpu& d, bool odd, uint64_t bt, uint64_t bd);

    // Opt-in v2 unified state (Deep 1-Pass L2/L3/DeepReLU + Shallow Dec0-Half-1P/K32_STEADY/L1 Q=K; all default 0 = off)
    bool v2_loaded_ = false;
    std::wstring v2_weights_override_path_;
    std::string v2_profile_tag_;
    int v2_l2_mode_ = 0;       // 0=off, 1=1-win/wave (ls=128), 2=2-win/wave (ls=64)
    bool v2_l2_inplace_ = false; // 0=disjoint dec1_l_[2].tensor, 1=in-place over enc_l_[2].tensor (shift_dec=0)
    int v2_l3_mode_ = 0;       // 0=off, 1=L3-1P (Mode 5 half-band compatible), 2=L3-1P full-frame
    bool v2_deep_relu_ = false;  // 0=off, 1=L4..L5 LT_RELU kernels
    Buffer v2_l2_wb_, v2_l3_wb_;
    uint64_t v2_l2e_addr_ = 0, v2_l2d_addr_ = 0;
    uint64_t v2_l3e_addr_ = 0, v2_l3d_addr_ = 0;
    size_t last_b1p_bytes_ = 0;
    bool v2_dec0_half_ = false;
    uint32_t v2_dec0_hid_ = 96;
    bool v2_k32_steady_ = false;
    bool v2_k32_sss_ = false;
    bool v2_l1_qk_ = false;
    bool v2_stock_enc2_ = false;
    bool v2_stock_enc3_ = false;
    bool v2_stock_dec0_ = false;
    bool v2_hfa_dec0_ = false;
    bool v2_hfa_dec1_only_ = false;
    bool v2_bundled_a_pp_ = false;
    bool v2_enc2_relu_ = false;
    bool v2_l0_mlp_relu_ = false;
    std::unique_ptr<Weights> v2_st_weights_;
    bool v2_dec0_layout_active_ = false;
    bool v2_l2_layout_active_ = false;
    bool v2_wide_attr_seen_ = false;
    bool v2_arena_used_ = false;
    bool v2_arena_deferred_reclaim_ = false;
    struct V2Scales {
        uint16_t s_dfn_enc1 = 0x409Eu;
        uint16_t s_dfn_dec1 = 0x4026u;
        uint16_t s_skip_dec1 = 0xB77Eu;
        uint16_t s_dfn_enc2 = 0;
        uint16_t s_dfn_dec2 = 0;
        uint16_t s_skip_dec2 = 0;
        uint16_t s_dfn_enc3 = 0;
        uint16_t s_dfn_dec3 = 0;
        uint16_t s_skip_dec3 = 0;
        uint16_t s_dfn_dec0 = 0;
        uint16_t s_skip_dec0 = 0;
        float head_k_scale = 8.0f;
        float head_k_tanh = 0.0f;
    } v2_scales_;
    Buffer v2_dec0_wb_;
    Buffer embed_w_k32steady_;
    Buffer embed_b_k32steady_;
    bool v2_init_weights(const Weights& w, bool pack_fp8);
    void record_v2_enc2(Gpu& d, bool odd);
    void record_v2_dec2(Gpu& d, uint64_t bt, uint64_t bd);
    void record_v2_enc3(Gpu& d, bool odd, const Level& l2_src, bool use_p, bool half_active);
    void record_v2_dec3(Gpu& d, uint64_t bt, uint64_t bd, bool use_p, bool half_active,
                        uint64_t dst_t_override = 0, uint64_t dst_d_override = 0);
    void record_v2_dec0_half(Gpu& d, uint64_t bt, uint64_t bd, uint64_t dfn_out_addr, int cur);

    // Optional offline diagnostic capture (disabled by default; zero overhead when !cap_.enabled)
    static constexpr uint32_t kCapRing = 8;
    static constexpr uint32_t kCapDoneMagic = 0x4F4E5243u;   // "ONRC" GPU-written completion sentinel
    enum class CapSlotState : uint8_t {
        Free = 0,
        GpuPending = 1,
        IoQueued = 2,
    };
    struct CapBlobDesc {
        uint32_t id = 0;
        uint32_t bytes = 0;
        uint64_t offset = 0;
    };
    struct CapHeader {
        char magic[8];
        uint32_t version;
        uint32_t clip_id;
        uint32_t clip_frame;
        uint32_t flags;
        uint64_t engine_frame;
        int32_t render_w, render_h;
        int32_t output_w, output_h;
        int32_t pad_w, pad_h;
        int32_t internal_w, internal_h;
        int32_t ds_w, ds_h;
        float jitter[2];
        float prev_jitter[2];
        float mv_scale[2];
        float post_gate;
        float head_k_scale;
        float head_k_tanh;
        float depth_sign;
        uint32_t attr_stride_bytes;
        uint32_t blob_count;
        uint32_t capture_meta;
        uint32_t reserved0;
        CapBlobDesc blobs[12];
        uint8_t reserved1[192];
    };
    static_assert(sizeof(CapBlobDesc) == 16);
    static_assert(sizeof(CapHeader) == 512);

    struct CapSlot {
        Buffer buf;
        void* map = nullptr;
        CapHeader hdr{};
        std::string clip_dir;
        uint64_t rb_off[12] = {};
        uint64_t serial = 0;
        uint64_t total_rb_bytes = 0;
        CapSlotState state = CapSlotState::Free;
        bool tracked = false;
        bool post_recorded = false;
        bool sentinel_written = false;
        bool deferred_tile = false;
    };
    struct CapIo;
    struct CaptureState {
        bool enabled = false;
        std::string dir;
        std::string active_clip_dir;
        std::string clip_report_dir;
        Buffer done_buf;             // 16 B device buffer holding kCapDoneMagic for post-barrier completion sentinel
        uint32_t clip_frames = kCaptureDefaultFrames;
        int64_t start_frame = -1;
        int ref_mode = 1;
        uint64_t min_free_bytes = kCaptureDefaultMinFreeBytes;
        bool clip_report_pending = false;
        bool auto_triggered = false;
        bool hotkey_prev = false;
        std::vector<uint8_t> hotkey_vks;
        std::string hotkey_label;
        uint32_t next_clip_id = 0;
        uint32_t clip_id = 0;
        uint32_t clip_frame = 0;
        uint32_t ring_cursor = 0;
        uint32_t wait_timeout_ms = 5000;
        uint32_t reported_clips = 0;
        uint32_t last_reported_clip_id = 0;
        uint32_t last_reported_written = 0;
        uint32_t meta_preset = 0;
        bool meta_patch = false;
        bool meta_lx = false;
        bool meta_custom_weights = false;
        int active_slot = -1;
        CapSlot ring[kCapRing];
        std::unique_ptr<CapIo> io;
    } cap_;

    void cap_init();
    void cap_destroy();
    void cap_writer_loop();
    void cap_maybe_report_clip();
    void cap_drain_ready(bool at_destroy);
    bool cap_write_slot(CapSlot& s, std::vector<uint8_t>& io_buf);
    bool cap_has_writer_thread() const;
    void cap_test_access_io(int gpu_delta, int io_delta, int set_recording, bool* out_recording, bool* out_io_error);
    bool cap_resolve_buf(const Buffer& b, const Buffer*& out_buf, VkDeviceSize& out_off, VkDeviceSize copy_bytes) const;
    void cap_copy_blob(CapSlot& s, uint32_t blob_id, const Buffer& src, uint32_t bytes);
    void cap_begin_frame(const EngineFrame& f, bool reset, bool pair_e8, bool wide, bool reset_k32,
                         const Buffer& attr_src, uint32_t attr_stride, uint32_t attr_bytes, int cur, int old);
    void cap_after_head(int cur);
    void cap_after_post_tile();
    void cap_after_post();

    struct W64State;
    std::unique_ptr<W64State> w64_;
    bool in_combined_record_ = false;
    bool w32_trunk_uploaded_ = false;
    bool init_pack_fp8_ = true;
    bool hist_transitioned_ = false;
    bool sized_w64_compact_ = false;
    bool sized_w64_frg_aliased_ = false;
    bool sized_w64_tile_aliased_ = false;
    bool w64_frame_demoted_ = false;
    I2 w64_demoted_render_{};
    I2 w64_demoted_output_{};
    bool w64_demoted_fast_ = false;
    bool w64_demoted_cap_ = false;
    DfnEdit w64_demoted_edit_ = DfnEdit::none;
    FrameRuntimeDiag last_frame_diag_{};
};

}  // namespace onr
