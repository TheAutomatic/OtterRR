// SPDX-License-Identifier: MIT
// rr2 (preset F) weights rebuilt from the player's nvngx_dlssd.dll, in the logical order the kernels read
// (FASE3A section 2, ref-impl/weights.py). All matrices and vectors are fp16 bit patterns.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace onr {

using H16 = std::vector<uint16_t>;

struct BlockWeights {
    int C = 0, X = 0;
    H16 in_a, in_b, out, out_b, fc1, fc1_b, fc2, fc2_b, bias;   // bias: [H][64][64] as the kernels read it
    uint32_t ls = 0;                                            // ls1 | ls2 << 16 (fp16 bits)
};

struct StageWeights {
    BlockWeights b;
    H16 dfn_w, dfn_b;        // [16][C] / [16], rows past the DFN outputs zero (empty for dec0_1)
    H16 mrg_w, mrg_b;        // encoders: merge_out [Co][4C] (16 zeros without one), enc1 followed by merge_in
    H16 up_w, up_b;          // decN_0: [4][C][Cp], [4][C]
    int Co = 0, Cp = 0;
    uint16_t s_dfn = 0;      // param offset 92
    uint16_t s98 = 0;        // decN_0: param offset 98 (skip scale)
};

struct Weights {
    StageWeights enc[6];     // enc0 .. enc5 (enc0: block, DFN head)
    StageWeights dec0[5];    // decN_0 by level N
    StageWeights dec1[5];    // decN_1 by level N (dec1[0] = dec0_1, the output head)
    H16 embed_w, embed_b;    // enc0 embed MLP: fc1 [64][64] (K 43 -> 64) then fc2 [32][64]; fc1_b [64] then fc2_b [32]
    H16 lut;                 // 2048 noise codes
    float enc0_scalars[4] = {};   // enc0 parameter offsets 572, 576, 580, 584
    float head_k_scale = 8.0f, head_k_tanh = 0;   // dec0_1 offsets 208, 212
    float post_gate = 0;     // post offset 128
    std::string version;     // DLL file version
    std::string canonical_base_version;  // canonical layout version for ONRW01/ONRWDIFF1 base header hashing
    bool from_onrw = false;
    uint32_t onrw_flags = 0;
    std::string onrw_path;
    std::string onrw_sha256_hex;
    std::string diff_profile_tag;
    std::string diff_file_sha256_hex;
    uint8_t base_payload_sha256[32] = {};
    bool has_base_payload_sha256 = false;
};

constexpr uint32_t kSlimFlagLfOn                  = 1u << 0;
constexpr uint32_t kSlimFlagOnePass               = 1u << 1;
constexpr uint32_t kSlimFlagHasEmbeddedDiff       = 1u << 2;
constexpr uint32_t kSlimFlagRequiresCompanionDiff = 1u << 3;
constexpr uint32_t kSlimKnownFlags                = 0x0Fu;

constexpr uint16_t kSlimDtypeE4M3FN = 1u;
constexpr uint16_t kSlimDtypeFP16   = 2u;

#pragma pack(push, 1)
struct OnrSlimHeader {
    char     magic[8];
    uint32_t format_ver;
    uint32_t flags;
    uint16_t c_dim;
    uint16_t num_heads;
    uint16_t mlp_hid;
    uint16_t tensor_count;
    uint8_t  shift_enc_even;
    uint8_t  shift_enc_odd;
    uint8_t  shift_dec_even;
    uint8_t  shift_dec_odd;
    uint16_t ls_f16;
    uint16_t s_dfn_enc1_f16;
    uint16_t s_dfn_dec1_f16;
    uint16_t s_skip_dec1_f16;
    uint32_t dir_offset;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    uint64_t diff_offset;
    uint64_t diff_bytes;
    uint8_t  payload_sha256[32];
    uint8_t  companion_diff_sha256[32];
    char     profile_tag[32];
    uint8_t  base_payload_sha256[32];
    uint8_t  reserved[56];
};

struct OnrSlimDirEntry {
    char     name[24];
    uint16_t dtype;
    uint16_t rank;
    uint32_t dims[3];
    uint64_t offset_rel;
    uint64_t byte_size;
    uint64_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(OnrSlimHeader) == 256, "OnrSlimHeader must be 256 bytes");
static_assert(sizeof(OnrSlimDirEntry) == 64, "OnrSlimDirEntry must be 64 bytes");

struct OnrSlimTensorSpec {
    const char* name;
    uint16_t dtype;
    uint16_t rank;
    uint32_t dims[3];
    uint64_t offset_rel;
    uint64_t byte_size;
    uint32_t active_rows;   // non-zero only for zero-padded DFN tensors (enc: 3, dec: 4)
    uint32_t row_bytes;     // bytes per logical row for DFN pad check (w_dfn: 64, b_dfn: 2)
};

struct OnrSlimWeights {
    OnrSlimHeader header{};
    std::vector<OnrSlimDirEntry> entries;
    std::vector<uint8_t> payload;
    std::string profile_tag;
    std::string payload_sha256_hex;
    std::string file_sha256_hex;
    uint8_t file_sha256[32] = {};
    bool lf_on = false;
    bool base_sha_checked = false;

    const OnrSlimDirEntry* find(const char* key) const;
};

// Returns the canonical L1 slim tensor directory layout for (mlp_hid in {96,128}, lf_on).
// Sets out_payload_bytes to the exact byte length of the packed payload (excluding the 64 B GPU guard).
std::vector<OnrSlimTensorSpec> onrslim1_canonical_layout(uint16_t mlp_hid, bool lf_on, uint64_t* out_payload_bytes = nullptr);

// Fail-closed parser for ONRSLIM1 v1.1 in-memory buffer and file paths.
// On failure, leaves `out` untouched and populates `err`.
bool parse_onrslim1(const uint8_t* raw_data,
                    size_t raw_size,
                    OnrSlimWeights& out,
                    std::string& err,
                    const uint8_t* expected_base_payload_sha256 = nullptr);

bool load_onrslim1(const std::wstring& path,
                   OnrSlimWeights& out,
                   std::string& err,
                   const uint8_t* expected_base_payload_sha256 = nullptr);

// ============================================================================
// ONRV2C1 (OtterRR v2 No-ReLU unified 5-stage fail-closed binary container)
// ============================================================================
constexpr uint32_t kV2FlagL1Shqk       = 1u << 0;
constexpr uint32_t kV2FlagL21p2w       = 1u << 1;
constexpr uint32_t kV2FlagL2InplaceOk  = 1u << 2;
constexpr uint32_t kV2FlagL31pM5       = 1u << 3;
constexpr uint32_t kV2FlagDeepReluL45  = 1u << 4;
constexpr uint32_t kV2FlagK32Steady    = 1u << 5;
constexpr uint32_t kV2FlagDec0Half     = 1u << 6;
constexpr uint32_t kV2FlagK32Sss       = 1u << 7;
constexpr uint32_t kV2KnownFlags       = 0xFFu;
constexpr uint32_t kV2RequiredFlags    = kV2FlagL1Shqk | kV2FlagL21p2w | kV2FlagL31pM5 |
                                         kV2FlagDeepReluL45 | kV2FlagK32Steady | kV2FlagDec0Half;

constexpr uint64_t kV2SecOffK32Embed    = 0ull;
constexpr uint64_t kV2SecBytesK32Embed  = 18432ull;
constexpr uint64_t kV2SecOffK32EmbedB   = 18432ull;
constexpr uint64_t kV2SecBytesK32EmbedB = 192ull;
constexpr uint64_t kV2SecOffL1Slim      = 18688ull;
constexpr uint64_t kV2SecBytesL1Slim    = 135456ull;
constexpr uint64_t kV2SecOffL21p        = 154368ull;
constexpr uint64_t kV2SecBytesL21p      = 266752ull;
constexpr uint64_t kV2SecOffL31p        = 421120ull;
constexpr uint64_t kV2SecBytesL31p      = 456704ull;
constexpr uint64_t kV2SecOffDec0Half    = 877824ull;
constexpr uint64_t kV2SecBytesDec0H96   = 51456ull;
constexpr uint64_t kV2SecBytesDec0H64   = 45056ull;
constexpr uint64_t kV2PayloadBytesH96   = 929280ull;
constexpr uint64_t kV2PayloadBytesH64   = 922880ull;
constexpr uint16_t kV2CanonicalTensorCount = 99u;

#pragma pack(push, 1)
struct OnrV2C1Header {
    char     magic[8];
    uint32_t format_ver;
    uint32_t flags;
    uint16_t l1_hid;
    uint16_t l2_hid;
    uint16_t l3_hid;
    uint16_t dec0_hid;
    uint16_t tensor_count;
    uint16_t s_dfn_enc1_f16;
    uint16_t s_dfn_dec1_f16;
    uint16_t s_skip_dec1_f16;
    uint16_t s_dfn_enc2_f16;
    uint16_t s_dfn_dec2_f16;
    uint16_t s_skip_dec2_f16;
    uint16_t s_dfn_enc3_f16;
    uint16_t s_dfn_dec3_f16;
    uint16_t s_skip_dec3_f16;
    uint16_t s_dfn_dec0_f16;
    uint16_t s_skip_dec0_f16;
    float    head_k_scale;
    float    head_k_tanh;
    uint32_t dir_offset;
    uint32_t reserved0;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    uint64_t diff_offset;
    uint64_t diff_bytes;
    uint8_t  payload_sha256[32];
    uint8_t  base_payload_sha256[32];
    char     profile_tag[32];
    uint8_t  reserved[64];
};
#pragma pack(pop)

static_assert(sizeof(OnrV2C1Header) == 256, "OnrV2C1Header must be 256 bytes");

struct OnrV2C1TensorSpec {
    const char* name;
    uint16_t dtype;
    uint16_t rank;
    uint32_t dims[3];
    uint64_t offset_rel;
    uint64_t byte_size;
    uint32_t active_rows;
    uint32_t row_bytes;
    uint32_t zero_col_begin;
    uint32_t zero_col_end;
    uint32_t zero_row_begin;
    uint32_t zero_row_end;
};

struct OnrV2C1Weights {
    OnrV2C1Header header{};
    std::vector<OnrSlimDirEntry> entries;
    std::vector<uint8_t> payload;
    std::string profile_tag;
    std::string payload_sha256_hex;
    std::string file_sha256_hex;
    uint8_t file_sha256[32] = {};
    bool base_sha_checked = false;

    const OnrSlimDirEntry* find(const char* key) const;
};

// Returns the canonical 99-tensor ONRV2C1 directory layout for dec0_hid in {96, 64}.
std::vector<OnrV2C1TensorSpec> onrv2c1_canonical_layout(uint16_t dec0_hid,
                                                        uint64_t* out_payload_bytes = nullptr);

// Fail-closed parser for ONRV2C1 v1 in-memory buffer and file paths.
// On failure, leaves `out` untouched and populates `err`.
bool parse_onrv2c1(const uint8_t* raw_data,
                   size_t raw_size,
                   OnrV2C1Weights& out,
                   std::string& err,
                   const uint8_t* expected_base_payload_sha256 = nullptr);

bool load_onrv2c1(const std::wstring& path,
                  OnrV2C1Weights& out,
                  std::string& err,
                  const uint8_t* expected_base_payload_sha256 = nullptr);

// Lightweight header probe for kernel stem selection (reads dec0_hid and optional flags from ONRV2C1 header).
bool probe_onrv2c1_dec0_hid(const std::wstring& path, uint16_t& out_dec0_hid, uint32_t* out_flags = nullptr);

struct OnrwDiffProbe {
    bool valid = false;
    uint32_t codec = 0;
    uint32_t changed_tensors = 0;
    std::string profile_tag;
    std::string base_onrw_sha256;
    std::string base_payload_sha256;
    std::string target_onrw_sha256;
    std::string error;
};

// Reads the DLL (never loads it) and rebuilds every tensor. False with err when the file is not a build whose
// layout is known or its bytes there do not match.
bool build_weights(const std::wstring& dll_path, Weights& w, std::string& err);
bool build_weights_onrw(const std::wstring& onrw_path, Weights& w, std::string& err);

// Fast (<0.2 ms) header-only probe for UI grey-out checks (no decompression, no DLL weight rebuild).
OnrwDiffProbe probe_onrwdiff_header(const std::wstring& diff_path);

// Fast cached DLL base fingerprint probe (layout blob SHA-256 -> canonical base_payload_sha256).
bool probe_dll_base_fingerprint(const std::wstring& dll_path,
                                std::string& out_base_payload_sha256,
                                std::string& out_pe_version,
                                std::string& err);

// Returns the authoritative canonical ONRW01 base_version string for a known base_payload_sha256 hex digest
// (distinct from DllLayout::version display labels), or nullptr if unknown.
const char* canonical_base_version_for_payload_sha256(const char* payload_sha256_hex);

// Full fail-closed in-memory reconstruction: DLL -> canonical ONRW01 -> apply ONRWDIFF1 -> SHA-256 verify -> Weights.
// Never writes reconstructed weights to disk. On failure, leaves `w` untouched and populates `err`.
bool build_weights_with_diff(const std::wstring& dll_path,
                             const std::wstring& diff_path,
                             Weights& w,
                             std::string& err);

// Applies an ONRWDIFF1 patch onto an already-built canonical base Weights in memory (same fail-closed SHA-256 checks).
bool apply_weights_diff(const Weights& base_w,
                        const std::wstring& diff_path,
                        Weights& w,
                        std::string& err);

// fp16 helpers (round to nearest even)
float h2f(uint16_t h);
uint16_t f2h(float f);

}  // namespace onr
