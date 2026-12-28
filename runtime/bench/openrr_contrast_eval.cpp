// OpenRR vs RR_Contrast offline parity evaluator (anchor #2: RTX 5090 nvngx_dlssd 310.9.1.0).
//
// Synthesizes the exact rr_contrast_v1 / rr_contrast_v2_motion fixture frames on the CPU
// (rr_ref_scenes.hpp, included read-only from the RR_Contrast checkout), gates every hashed
// frame input against cases.json, drives openrr-amd.asi through OnrRrApi4 on the D3D12
// Direct path (polling ONR_RR_STATE_READY before the case's frame 0), and compares the
// saved key frames in memory against the archived RTX 5090 outputs. No GB-scale dumps.
//
// The JSON parsing is a small purpose-built reader; the D3D12 plumbing mirrors openrr_bench.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
using Microsoft::WRL::ComPtr;

#include "opennr_rr_api.h"
#include "rr_ref_scenes.hpp"   // -I <RR_Contrast>/include (read-only checkout)

namespace fs = std::filesystem;

static void Fail(const std::string& what) { throw std::runtime_error(what); }
static void Require(bool ok, const std::string& what) { if (!ok) Fail(what); }
static void Check(HRESULT hr, const char* what) { if (FAILED(hr)) Fail(std::string(what) + " failed"); }

// ---------------------------------------------------------------- minimal JSON
struct JsonValue;
using JsonObject = std::map<std::string, JsonValue>;
struct JsonValue
{
    enum class Kind { Null, Bool, Num, Str, Arr, Obj } kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    JsonObject obj;

    const JsonValue* Find(const char* key) const
    {
        if (kind != Kind::Obj) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    double GetNum(const char* key, double dflt) const { const JsonValue* v = Find(key); return v && v->kind == Kind::Num ? v->num : dflt; }
    std::string GetStr(const char* key, const std::string& dflt = "") const { const JsonValue* v = Find(key); return v && v->kind == Kind::Str ? v->str : dflt; }
    bool GetBool(const char* key, bool dflt) const { const JsonValue* v = Find(key); return v && v->kind == Kind::Bool ? v->b : dflt; }
};

struct JsonParser
{
    std::string text;
    const char* p = nullptr;
    explicit JsonParser(const std::string& t) : text(t), p(text.c_str()) {}
    void SkipWs() { while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p; }
    JsonValue Parse()
    {
        SkipWs();
        JsonValue v;
        if (*p == '{')
        {
            ++p; v.kind = JsonValue::Kind::Obj;
            SkipWs();
            if (*p == '}') { ++p; return v; }
            while (true)
            {
                SkipWs();
                std::string key = ParseString();
                SkipWs(); Require(*p == ':', "json ':' expected"); ++p;
                v.obj[key] = Parse();
                SkipWs();
                if (*p == ',') { ++p; continue; }
                Require(*p == '}', "json '}' expected"); ++p; break;
            }
        }
        else if (*p == '[')
        {
            ++p; v.kind = JsonValue::Kind::Arr;
            SkipWs();
            if (*p == ']') { ++p; return v; }
            while (true)
            {
                v.arr.push_back(Parse());
                SkipWs();
                if (*p == ',') { ++p; continue; }
                Require(*p == ']', "json ']' expected"); ++p; break;
            }
        }
        else if (*p == '"') v.str = ParseString(), v.kind = JsonValue::Kind::Str;
        else if (std::strncmp(p, "true", 4) == 0) { p += 4; v.kind = JsonValue::Kind::Bool; v.b = true; }
        else if (std::strncmp(p, "false", 5) == 0) { p += 5; v.kind = JsonValue::Kind::Bool; v.b = false; }
        else if (std::strncmp(p, "null", 4) == 0) { p += 4; }
        else
        {
            v.kind = JsonValue::Kind::Num;
            char* end = nullptr;
            v.num = std::strtod(p, &end);
            Require(end != p, std::string("json number expected near: ") + std::string(p, std::min<size_t>(48, std::strlen(p))));
            p = end;
        }
        return v;
    }
    std::string ParseString()
    {
        Require(*p == '"', "json string expected");
        ++p;
        std::string out;
        while (*p && *p != '"')
        {
            if (*p == '\\' && p[1])
            {
                ++p;
                switch (*p)
                {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'u':
                {
                    unsigned cp = 0;
                    for (int i = 0; i < 4; ++i) { ++p; Require(*p, "json \\u cut"); cp = cp * 16u + unsigned(std::isxdigit(static_cast<unsigned char>(*p)) ? (*p <= '9' ? *p - '0' : (*p | 32) - 'a' + 10) : 0); }
                    if (cp < 0x80) out += char(cp);
                    else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 63)); }
                    else { out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 63)); out += char(0x80 | (cp & 63)); }
                    break;
                }
                default: out += *p; break;
                }
                ++p;
            }
            else out += *p++;
        }
        Require(*p == '"', "json string unterminated");
        ++p;
        return out;
    }
};

static JsonValue LoadJson(const fs::path& path)
{
    std::ifstream f(path, std::ios::binary);
    Require(bool(f), "cannot open " + path.string());
    std::ostringstream ss; ss << f.rdbuf();
    JsonParser parser(ss.str());
    JsonValue v = parser.Parse();
    return v;
}

// ---------------------------------------------------------------- suite cases
struct SuiteCase
{
    std::string id, pass;
    rr_ref::SceneId scene = rr_ref::SceneId::S0_BenchParity;
    uint32_t guide_mask = 0;
    uint32_t alloc_w = 0, alloc_h = 0, steady_w = 0, steady_h = 0, drs_w = 0, drs_h = 0;
    uint32_t out_w = 0, out_h = 0;
    int32_t perf_quality = 2;
    uint32_t preset_hint = 6;
    uint32_t warmup = 0, steady_frames = 0, drs_frames = 0;
    std::vector<uint32_t> save_frames;
    std::map<std::string, std::string> expected_input_sha256;   // key -> hash (f000_input_sha256, ...)
    // v2_motion modifiers
    int32_t create_flags = 0x4B;
    uint32_t in_base_x = 0, in_base_y = 0;
    float mv_scale_x = 1.0f, mv_scale_y = 1.0f;
    int64_t mv_tex_scale_num = 1;
    int32_t mv_jitter_delta_sign = 0;
    bool manual_exposure_step = false, manual_exposure_tex_step = false;
    bool abi_not_exposed_yet = false;   // inputs the OnrRrFrame ABI cannot express (exposure probes)
    std::string abi_note;
};

static SuiteCase CaseFromJson(const JsonValue& j)
{
    SuiteCase c;
    c.id = j.GetStr("id");
    c.pass = j.GetStr("pass");
    c.scene = rr_ref::ParseSceneId(j.GetStr("scene"));
    c.guide_mask = uint32_t(j.GetNum("guide_mask", 0));
    const JsonValue* a = j.Find("alloc_render"); c.alloc_w = uint32_t(a->arr[0].num); c.alloc_h = uint32_t(a->arr[1].num);
    const JsonValue* s = j.Find("steady_render"); c.steady_w = uint32_t(s->arr[0].num); c.steady_h = uint32_t(s->arr[1].num);
    const JsonValue* d = j.Find("drs_render");
    if (d && d->kind == JsonValue::Kind::Arr && d->arr.size() == 2) { c.drs_w = uint32_t(d->arr[0].num); c.drs_h = uint32_t(d->arr[1].num); }
    const JsonValue* o = j.Find("output"); c.out_w = uint32_t(o->arr[0].num); c.out_h = uint32_t(o->arr[1].num);
    c.perf_quality = int32_t(j.GetNum("perf_quality", 2));
    c.preset_hint = uint32_t(j.GetNum("preset_hint", 6));
    c.warmup = uint32_t(j.GetNum("warmup_frames", 0));
    c.steady_frames = uint32_t(j.GetNum("steady_frames", 0));
    c.drs_frames = uint32_t(j.GetNum("drs_frames", 0));
    const JsonValue* sf = j.Find("save_frames");
    if (sf) for (const auto& v : sf->arr) c.save_frames.push_back(uint32_t(v.num));
    for (const auto& [k, v] : j.obj)
        if (k.size() > 13 && k.compare(k.size() - 13, 13, "_input_sha256") == 0 && v.kind == JsonValue::Kind::Str)
            c.expected_input_sha256[k] = v.str;
    c.create_flags = int32_t(j.GetNum("create_flags", 0x4B));
    const JsonValue* ib = j.Find("in_subrect_base");
    if (ib && ib->kind == JsonValue::Kind::Arr) { c.in_base_x = uint32_t(ib->arr[0].num); c.in_base_y = uint32_t(ib->arr[1].num); }
    const JsonValue* ms = j.Find("mv_scale");
    if (ms && ms->kind == JsonValue::Kind::Arr) { c.mv_scale_x = float(ms->arr[0].num); c.mv_scale_y = float(ms->arr[1].num); }
    c.mv_tex_scale_num = int64_t(j.GetNum("mv_tex_scale_num", 1));
    c.mv_jitter_delta_sign = int32_t(j.GetNum("mv_jitter_delta_sign", 0));
    c.manual_exposure_step = j.GetBool("manual_exposure_step", false);
    // cases_v2_motion.json serializes only manual_exposure_step; the tex variant is implied by
    // kGuideExposureTex in the mask (the runner's writer omits the field, its cases set it).
    c.manual_exposure_tex_step = j.GetBool("manual_exposure_tex_step", (c.guide_mask & (1u << 11)) != 0u);
    if (c.manual_exposure_step)
    {
        c.abi_not_exposed_yet = true;
        c.abi_note = "Pre.Exposure / Exposure.Scale scalars have no OnrRrFrame field";
    }
    if (c.manual_exposure_tex_step)
    {
        c.abi_not_exposed_yet = true;
        c.abi_note = "1x1 ExposureTexture has no OnrRrFrame field";
    }
    return c;
}

// ---------------------------------------------------------------- D3D12 plumbing
struct GpuTex
{
    ComPtr<ID3D12Resource> res;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    uint32_t w = 0, h = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;

    void Create(ID3D12Device* dev, uint32_t width, uint32_t height, DXGI_FORMAT format, bool uav, D3D12_RESOURCE_STATES init)
    {
        w = width; h = height; fmt = format; state = init;
        D3D12_HEAP_PROPERTIES hp { D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC rd {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; rd.Width = width; rd.Height = height;
        rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.Format = fmt; rd.SampleDesc.Count = 1;
        rd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        Check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, init, nullptr, IID_PPV_ARGS(&res)), "CreateCommittedResource");
    }
};

// host command-list lifecycle notifications (slot retirement), resolved once at module load
static void (*g_notifyListReset)(void*, void*) = nullptr;
static void (*g_notifyAllocReset)(void*) = nullptr;

constexpr D3D12_RESOURCE_STATES kReadState = static_cast<D3D12_RESOURCE_STATES>(
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

struct Dev
{
    ComPtr<IDXGIAdapter3> adapter;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    UINT64 fenceValue = 0;

    void Init()
    {
        ComPtr<IDXGIFactory6> fac;
        Check(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)), "CreateDXGIFactory2");
        ComPtr<IDXGIAdapter1> ad1;
        for (UINT i = 0; fac->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad1)) != DXGI_ERROR_NOT_FOUND; ++i)
        {
            DXGI_ADAPTER_DESC1 desc {};
            ad1->GetDesc1(&desc);
            if (desc.VendorId == 0x1002 && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) { ad1.As(&adapter); break; }
        }
        Require(adapter != nullptr, "no AMD adapter");
        Check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
        D3D12_COMMAND_QUEUE_DESC qd { D3D12_COMMAND_LIST_TYPE_DIRECT };
        Check(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        Check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)), "CreateCommandAllocator");
        Check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list)), "CreateCommandList");
        Check(list->Close(), "close initial");
        Check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    }
    void Flush(const char* what)
    {
        ID3D12CommandList* lists[] = { list.Get() };
        queue->ExecuteCommandLists(1, lists);
        Check(queue->Signal(fence.Get(), ++fenceValue), "signal");
        WaitFor(what);
    }
    void WaitFor(const char* what)
    {
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        Check(fence->SetEventOnCompletion(fenceValue, ev), "SetEventOnCompletion");
        Require(WaitForSingleObject(ev, 120000) == WAIT_OBJECT_0, std::string("fence timeout: ") + what);
        CloseHandle(ev);
    }
};

// Upload a batch of (texture, bytes) in one command list execution. bpp is the texel size of every
// texture in the batch (mixed batches are split by the caller).
static void UploadTextures(Dev& dev, const std::vector<std::pair<GpuTex*, const void*>>& items, uint32_t bpp)
{
    if (items.empty()) return;
    ID3D12Device* d = dev.device.Get();
    struct Foot { GpuTex* t; const void* data; D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; UINT64 off; };
    std::vector<Foot> foots;
    UINT64 total = 0;
    for (auto& [t, data] : items)
    {
        D3D12_RESOURCE_DESC desc = t->res->GetDesc();
        desc.Alignment = 0;
        Foot f { t, data, {}, 0 };
        UINT64 thisTotal = 0;
        d->GetCopyableFootprints(&desc, 0, 1, 0, &f.fp, nullptr, nullptr, &thisTotal);
        f.off = total;
        total += thisTotal;
        foots.push_back(f);
    }
    D3D12_HEAP_PROPERTIES hp { D3D12_HEAP_TYPE_UPLOAD };
    D3D12_RESOURCE_DESC bd {};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = total; bd.Height = 1;
    bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> up;
    Check(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up)), "upload buffer");
    uint8_t* m = nullptr;
    Check(up->Map(0, nullptr, reinterpret_cast<void**>(&m)), "map upload");
    for (const auto& f : foots)
    {
        const uint8_t* src = static_cast<const uint8_t*>(f.data);
        const uint32_t rowBytes = f.t->w * bpp;
        for (uint32_t y = 0; y < f.t->h; ++y)
            std::memcpy(m + f.off + size_t(y) * f.fp.Footprint.RowPitch, src + size_t(y) * rowBytes, rowBytes);
    }
    up->Unmap(0, nullptr);

    Check(dev.alloc->Reset(), "reset alloc");
    if (g_notifyAllocReset) g_notifyAllocReset(dev.alloc.Get());
    Check(dev.list->Reset(dev.alloc.Get(), nullptr), "reset list");
    if (g_notifyListReset) g_notifyListReset(dev.list.Get(), dev.alloc.Get());
    for (const auto& f : foots)
    {
        if (f.t->state != D3D12_RESOURCE_STATE_COPY_DEST)
        {
            D3D12_RESOURCE_BARRIER b {};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = { f.t->res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, f.t->state, D3D12_RESOURCE_STATE_COPY_DEST };
            dev.list->ResourceBarrier(1, &b);
        }
        D3D12_TEXTURE_COPY_LOCATION dst { f.t->res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {} };
        D3D12_TEXTURE_COPY_LOCATION src { up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
        src.PlacedFootprint = f.fp;
        src.PlacedFootprint.Offset = f.off;
        dev.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        D3D12_RESOURCE_BARRIER b {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = { f.t->res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, kReadState };
        dev.list->ResourceBarrier(1, &b);
        f.t->state = kReadState;
    }
    Check(dev.list->Close(), "close upload");
    dev.Flush("upload");
}

static std::vector<uint16_t> ReadbackOutput(Dev& dev, GpuTex& tex)
{
    ID3D12Device* d = dev.device.Get();
    D3D12_RESOURCE_DESC desc = tex.res->GetDesc();
    desc.Alignment = 0;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp {};
    UINT64 total = 0;
    d->GetCopyableFootprints(&desc, 0, 1, 0, &fp, nullptr, nullptr, &total);
    D3D12_HEAP_PROPERTIES hp { D3D12_HEAP_TYPE_READBACK };
    D3D12_RESOURCE_DESC bd {};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = total; bd.Height = 1;
    bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb;
    Check(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)), "readback buffer");
    Check(dev.alloc->Reset(), "reset alloc");
    if (g_notifyAllocReset) g_notifyAllocReset(dev.alloc.Get());
    Check(dev.list->Reset(dev.alloc.Get(), nullptr), "reset list");
    if (g_notifyListReset) g_notifyListReset(dev.list.Get(), dev.alloc.Get());
    D3D12_RESOURCE_BARRIER b {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = { tex.res.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, tex.state, D3D12_RESOURCE_STATE_COPY_SOURCE };
    dev.list->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION dst { rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
    dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src { tex.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {} };
    dev.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    dev.list->ResourceBarrier(1, &b);
    Check(dev.list->Close(), "close readback");
    dev.Flush("readback");
    uint8_t* mapped = nullptr;
    Check(rb->Map(0, nullptr, reinterpret_cast<void**>(&mapped)), "map readback");
    std::vector<uint16_t> out(size_t(tex.w) * tex.h * 4);
    for (uint32_t y = 0; y < tex.h; ++y)
        std::memcpy(out.data() + size_t(y) * tex.w * 4, mapped + fp.Offset + size_t(y) * fp.Footprint.RowPitch, size_t(tex.w) * 8);
    D3D12_RANGE empty {};
    rb->Unmap(0, &empty);
    return out;
}

// ---------------------------------------------------------------- metrics
struct FrameMetrics
{
    size_t diff_halfs = 0;
    uint32_t max_ulp = 0;
    double psnr01_db = 999.0;
    double psnr_reinhard_db = 999.0;
    double max_abs = 0.0, mean_abs = 0.0;
    double rgb_rmse = 0.0;   // unclipped linear HDR RMSE (5090-report compatible)
    double exact_half_pct = 100.0;
    size_t non_finite = 0;
};

static FrameMetrics CompareRgba16f(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& cur)
{
    FrameMetrics m {};
    if (ref.size() != cur.size() || ref.empty())
    {
        m.psnr01_db = m.psnr_reinhard_db = -1.0;
        return m;
    }
    double se01 = 0.0, seR = 0.0, seLinear = 0.0, sumAbs = 0.0;
    size_t rgb_n = 0;
    for (size_t i = 0; i < cur.size(); ++i)
    {
        const uint16_t a = ref[i], b = cur[i];
        if (!rr_ref::IsFiniteHalf(a) || !rr_ref::IsFiniteHalf(b)) ++m.non_finite;
        if (a != b)
        {
            ++m.diff_halfs;
            m.max_ulp = std::max(m.max_ulp, uint32_t(a > b ? a - b : b - a));
        }
        if ((i & 3u) != 3u && rr_ref::IsFiniteHalf(a) && rr_ref::IsFiniteHalf(b))
        {
            const double da = rr_ref::HalfToDouble(a), db = rr_ref::HalfToDouble(b);
            const double c01a = std::clamp(da, 0.0, 1.0), c01b = std::clamp(db, 0.0, 1.0);
            se01 += (c01a - c01b) * (c01a - c01b);
            const double ra = da / (1.0 + std::abs(da)), rb = db / (1.0 + std::abs(db));
            seR += (ra - rb) * (ra - rb);
            const double ad = std::abs(da - db);
            seLinear += ad * ad;
            m.max_abs = std::max(m.max_abs, ad);
            sumAbs += ad;
            ++rgb_n;
        }
    }
    if (rgb_n)
    {
        if (se01 > 0.0) m.psnr01_db = 10.0 * std::log10(1.0 / (se01 / double(rgb_n)));
        if (seR > 0.0) m.psnr_reinhard_db = 10.0 * std::log10(1.0 / (seR / double(rgb_n)));
        m.mean_abs = sumAbs / double(rgb_n);
        m.rgb_rmse = std::sqrt(seLinear / double(rgb_n));
    }
    m.exact_half_pct = 100.0 * double(cur.size() - m.diff_halfs) / double(cur.size());
    return m;
}

static bool TryLoadRawRgba16f(const fs::path& p, size_t halfs, std::vector<uint16_t>& out)
{
    std::error_code ec;
    if (!fs::exists(p, ec) || fs::file_size(p, ec) != halfs * sizeof(uint16_t)) return false;
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.resize(halfs);
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(halfs * sizeof(uint16_t)));
    return bool(f);
}

// ---------------------------------------------------------------- the evaluator
struct Config
{
    std::string name;
    int32_t fastMode = 0;
    uint32_t compiler = 0;
};

struct Args
{
    fs::path asi, dataDir, dlssd, refDir, outDir, casesJson, dumpFramesDir, compareFramesDir;
    std::string suite = "v1", config = "fast-aco", preset = "full";
    std::vector<std::string> onlyPasses, onlyCases;
    bool noGpu = false;
};

static uint32_t ParsePresetArg(const std::string& p)
{
    if (p == "full" || p == "0") return ONR_RR_PRESET_FULL;
    if (p == "quality" || p == "1") return ONR_RR_PRESET_QUALITY;
    if (p == "balanced" || p == "2") return ONR_RR_PRESET_BALANCED;
    if (p == "performance" || p == "3") return ONR_RR_PRESET_PERFORMANCE;
    if (p == "ultra_performance" || p == "ultra" || p == "4") return ONR_RR_PRESET_ULTRA_PERFORMANCE;
    if (p == "v2" || p == "v2_experimental" || p == "5") return ONR_RR_PRESET_V2_EXPERIMENTAL;
    Fail("unknown --preset " + p + " (expected full, quality, balanced, performance, ultra_performance, or v2)");
    return ONR_RR_PRESET_FULL;
}

static const char* PresetNameStr(uint32_t p)
{
    switch (p)
    {
    case ONR_RR_PRESET_FULL: return "full";
    case ONR_RR_PRESET_QUALITY: return "quality";
    case ONR_RR_PRESET_BALANCED: return "balanced";
    case ONR_RR_PRESET_PERFORMANCE: return "performance";
    case ONR_RR_PRESET_ULTRA_PERFORMANCE: return "ultra_performance";
    case ONR_RR_PRESET_V2_EXPERIMENTAL: return "v2_experimental";
    default: return "unknown";
    }
}

struct HashGateRow
{
    std::string caseId, key;
    std::string expected, computed;
    bool pass = false;
};

// Map the hash key to the frame it pins: f000 / f015 / drs_f064_reset0 / drs_f072_reset1 / v2 probe keys.
static uint32_t FrameForHashKey(const std::string& key)
{
    if (key.rfind("f", 0) == 0 && key.find("_input_sha256") != std::string::npos)
    {
        const std::string num = key.substr(1, key.size() - 1 - strlen("_input_sha256"));
        if (!num.empty() && std::all_of(num.begin(), num.end(), ::isdigit)) return uint32_t(std::stoul(num));
    }
    if (key == "drs_f064_reset0_input_sha256") return 64u;
    if (key == "drs_f072_reset1_input_sha256") return 72u;
    return UINT32_MAX;
}

static std::string JsonStrOrNull(const char* v)
{
    if (!v) return "null";
    std::string out = "\"";
    for (const unsigned char ch : std::string(v))
    {
        if (ch == '"' || ch == '\\') { out += '\\'; out += char(ch); }
        else if (ch == '\n') out += "\\n";
        else if (ch == '\r') out += "\\r";
        else if (ch == '\t') out += "\\t";
        else if (ch < 0x20)
        {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(ch));
            out += buf;
        }
        else out += char(ch);
    }
    out += '"';
    return out;
}

static std::vector<uint8_t> ReadFileBytes(const fs::path& p)
{
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

static std::string Sha256FileHex(const fs::path& p)
{
    const auto bytes = ReadFileBytes(p);
    if (bytes.empty()) return {};
    return rr_ref::Sha256BytesHex(bytes.data(), bytes.size());
}

static std::string ExtractBinaryLtDeepDefault(const std::vector<uint8_t>& bin)
{
    static constexpr char kNeedle[] = "ONR_RR_DEEP";
    for (size_t i = 0; i + sizeof(kNeedle) <= bin.size(); ++i)
    {
        if (std::memcmp(bin.data() + i, kNeedle, sizeof(kNeedle)) != 0) continue;
        const size_t lo = i > 192 ? i - 192 : 0;
        const size_t hi = std::min(bin.size(), i + 192);
        for (size_t pos = lo; pos < hi; ++pos)
        {
            if (pos > 0 && bin[pos - 1] != 0) continue;
            const size_t rem = hi - pos;
            const char* s = reinterpret_cast<const char*>(bin.data() + pos);
            const size_t len = ::strnlen(s, rem);
            if (len < 7 || len >= 32 || len == rem) continue;
            int m = -1, l = -1, p = -1, g = -1;
            char tail = 0;
            if (std::sscanf(s, "%d,%d,%d,%d%c", &m, &l, &p, &g, &tail) != 4) continue;
            if (m < 0 || m > 3 || l < 3 || l > 5 || p < 1 || g < 0) continue;
            char norm[32];
            std::snprintf(norm, sizeof(norm), "%d,%d,%d,%d", m, l, p, g);
            if (std::strcmp(s, norm) == 0) return std::string(norm);
        }
    }
    return {};
}

struct DeepConfigInfo
{
    std::string effective = "off";
    bool active = false;
    std::string source;
};

static DeepConfigInfo ResolveConfiguredDeep(const Config& cfg, const std::string& binDefault)
{
    DeepConfigInfo r {};
    const char* envDeep = std::getenv("ONR_RR_DEEP");
    if (cfg.fastMode < 2)
    {
        r.source = "mode_off";
        return r;
    }
    const std::string spec = envDeep ? std::string(envDeep) : binDefault;
    if (spec.empty())
    {
        r.source = envDeep ? "env:ONR_RR_DEEP_off" : "binary_none";
        return r;
    }
    int m = 0, l = 4, p = 2, g = 0;
    const int parsed = std::sscanf(spec.c_str(), "%d,%d,%d,%d", &m, &l, &p, &g);
    if (parsed >= 1 && m >= 1 && m <= 3 && l >= 3 && l <= 5 && p >= 1)
    {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%d,%d,%d,%d", m, l, p, g);
        r.effective = buf;
        r.active = true;
        r.source = envDeep ? "env:ONR_RR_DEEP" : "binary_default";
    }
    else
    {
        r.source = envDeep ? "env:ONR_RR_DEEP_off" : "binary_off";
    }
    return r;
}

static bool GetEnvUtf8(const wchar_t* name, std::string& out)
{
    const wchar_t* w = _wgetenv(name);
    if (!w) { out.clear(); return false; }
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) { out.clear(); return true; }
    out.assign(size_t(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), n, nullptr, nullptr);
    return true;
}

static std::string JsonEnvWideOrNull(const wchar_t* name)
{
    std::string s;
    return GetEnvUtf8(name, s) ? JsonStrOrNull(s.c_str()) : std::string("null");
}

struct LoadedWeightsMeta
{
    bool slimLoaded = false;
    std::string slimProfileTag;
    std::string slimPayloadSha256;
    std::string slimFileSha256;
    int slimBaseShaOk = -1;
    bool diffLoaded = false;
    std::string diffPath;
    std::string diffSha256;
    std::string diffProfileTag;
};

static LoadedWeightsMeta ParseLogLoadedWeightsMeta(const fs::path& logPath)
{
    LoadedWeightsMeta out {};
    if (logPath.empty()) return out;
    std::ifstream f(logPath);
    if (!f) return out;
    auto extractTok = [](const std::string& s, const char* key) -> std::string {
        const size_t klen = std::strlen(key);
        const size_t p = s.find(key);
        if (p == std::string::npos) return {};
        const size_t v0 = p + klen;
        const size_t v1 = s.find(' ', v0);
        return (v1 == std::string::npos) ? s.substr(v0) : s.substr(v0, v1 - v0);
    };
    std::string line;
    while (std::getline(f, line))
    {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find("[openrr slim] loaded ONRSLIM1 ") != std::string::npos)
        {
            out.slimLoaded = true;
            const size_t pProf = line.find("profile=");
            const size_t pHid = (pProf != std::string::npos) ? line.find(" hid=", pProf) : std::string::npos;
            if (pProf != std::string::npos && pHid != std::string::npos && pHid > pProf + 8)
                out.slimProfileTag = line.substr(pProf + 8, pHid - (pProf + 8));
            else
                out.slimProfileTag = extractTok(line, "profile=");
            out.slimPayloadSha256 = extractTok(line, "payload_sha256=");
            out.slimFileSha256 = extractTok(line, "file_sha256=");
            const std::string bok = extractTok(line, "base_sha_ok=");
            if (bok == "0") out.slimBaseShaOk = 0;
            else if (bok == "1") out.slimBaseShaOk = 1;
        }
        static constexpr const char* kDiffPfx = "[openrr diff] override loaded path=";
        const size_t pDiff = line.find(kDiffPfx);
        if (pDiff != std::string::npos)
        {
            const size_t v0 = pDiff + std::strlen(kDiffPfx);
            const size_t pSha = line.rfind(" sha256=");
            if (pSha != std::string::npos && pSha >= v0)
            {
                out.diffLoaded = true;
                out.diffPath = line.substr(v0, pSha - v0);
                const size_t s0 = pSha + 8;
                const size_t pProf = line.rfind(" profile=");
                if (pProf != std::string::npos && pProf >= s0)
                {
                    out.diffSha256 = line.substr(s0, pProf - s0);
                    out.diffProfileTag = line.substr(pProf + 9);
                }
                else
                {
                    out.diffSha256 = line.substr(s0);
                    out.diffProfileTag.clear();
                }
            }
        }
    }
    return out;
}

static int ParseLogEffectiveFlow(const fs::path& logPath)
{
    if (logPath.empty()) return -1;
    std::ifstream f(logPath);
    if (!f) return -1;
    int flow = -1;
    std::string line;
    while (std::getline(f, line))
    {
        if (line.find("runtime paths:") == std::string::npos) continue;
        const size_t pos = line.find("flow=");
        if (pos != std::string::npos && pos + 5 < line.size())
        {
            if (line[pos + 5] == '0') flow = 0;
            else if (line[pos + 5] == '1') flow = 1;
        }
    }
    return flow;
}

int RunMain(const Args& args)
{
    const rr_ref::FixtureSuite suite = args.suite == "v2_motion" ? rr_ref::FixtureSuite::V2_Motion : rr_ref::FixtureSuite::V1;
    rr_ref::RunSelfTests();
    const JsonValue casesRoot = LoadJson(args.casesJson);
    Require(casesRoot.GetStr("fixture_version") == rr_ref::FixtureVersionForSuite(suite),
            "cases file fixture_version mismatch: " + casesRoot.GetStr("fixture_version"));
    std::vector<SuiteCase> cases;
    for (const auto& cj : casesRoot.Find("cases")->arr) cases.push_back(CaseFromJson(cj));
    if (!args.onlyCases.empty())
    {
        std::vector<SuiteCase> keep;
        for (const auto& c : cases)
            if (std::find(args.onlyCases.begin(), args.onlyCases.end(), c.id) != args.onlyCases.end()) keep.push_back(c);
        cases = keep;
    }
    else if (!args.onlyPasses.empty())
    {
        std::vector<SuiteCase> keep;
        for (const auto& c : cases)
            if (std::find(args.onlyPasses.begin(), args.onlyPasses.end(), c.pass) != args.onlyPasses.end()) keep.push_back(c);
        cases = keep;
    }
    Require(!cases.empty(), "no cases selected");

    Config cfg { "legacy", 0, 0 };
    if (args.config == "legacy") cfg = { "legacy", 0, 0 };
    else if (args.config == "fast-aco") cfg = { "fast-aco", 1, 0 };
    else if (args.config == "exp-aco") cfg = { "exp-aco", 2, 0 };
    else if (args.config == "fast-llpc" || args.config == "exp-llpc")
        Fail("LLPC compiler override removed in Stage 10 release builds: " + args.config);
    else Fail("unknown --config " + args.config);
    const uint32_t requestedPreset = ParsePresetArg(args.preset);
    if (requestedPreset != ONR_RR_PRESET_FULL && cfg.fastMode != 1)
        Fail("--preset " + args.preset + " requires --config fast-aco");

    if (!args.dumpFramesDir.empty() && !args.compareFramesDir.empty())
    {
        const fs::path dumpRoot = fs::weakly_canonical(args.dumpFramesDir);
        const fs::path cmpRoot = fs::weakly_canonical(args.compareFramesDir);
        const fs::path dumpSuite = fs::weakly_canonical(args.dumpFramesDir / args.suite);
        const fs::path cmpSuite = fs::weakly_canonical(args.compareFramesDir / args.suite);
        Require(dumpRoot != cmpRoot && dumpSuite != cmpSuite,
                "--dump-frames and --compare-frames must not resolve to the same directory");
    }

    fs::create_directories(args.outDir);
    std::ofstream csv(args.outDir / "per_frame.csv", std::ios::binary);
    csv << "case_id,frame,phase,rw,rh,reset,hash_gate,ref_file,psnr01_db,psnr_reinhard_db,rgb_rmse,max_abs,mean_abs,max_ulp,exact_half_pct,non_finite,diff_halfs,output_sha256\n";
    std::ofstream gatesCsv(args.outDir / "hash_gates.csv", std::ios::binary);
    gatesCsv << "case_id,key,expected,computed,pass\n";
    std::ofstream cmpCsv;
    if (!args.compareFramesDir.empty())
    {
        cmpCsv.open(args.outDir / "frame_compare.csv", std::ios::binary);
        cmpCsv << "case_id,frame,phase,rw,rh,reset,non_finite_other,non_finite_cur,diff_halfs,max_ulp,exact_half_pct,psnr01_db,psnr_reinhard_db,rgb_rmse,max_abs,mean_abs\n";
    }
    if (!args.dumpFramesDir.empty()) fs::create_directories(args.dumpFramesDir / args.suite);
    std::ostringstream casesStream;
    fs::path firstGpuLogPath;

    Dev dev;
    if (!args.noGpu) dev.Init();

    HMODULE mod = nullptr;
    PFN_OnrRrGetApi getApi = nullptr;
    decltype(&OnrRrSetFastMode) setFastMode = nullptr;
    decltype(&OnrRrGetFastMode) getFastMode = nullptr;
    decltype(&OnrRrGetActivePreset) getActivePreset = nullptr;
    if (!args.noGpu)
    {
        mod = LoadLibraryExW(fs::absolute(args.asi).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        Require(mod, "cannot load " + args.asi.string());
        if (auto vkLoad = reinterpret_cast<void(*)()>(GetProcAddress(mod, "rr_vk_load"))) vkLoad();
        getApi = reinterpret_cast<PFN_OnrRrGetApi>(GetProcAddress(mod, "OnrRrGetApi"));
        Require(getApi, "missing OnrRrGetApi");
        setFastMode = reinterpret_cast<decltype(&OnrRrSetFastMode)>(GetProcAddress(mod, "OnrRrSetFastMode"));
        getFastMode = reinterpret_cast<decltype(&OnrRrGetFastMode)>(GetProcAddress(mod, "OnrRrGetFastMode"));
        getActivePreset = reinterpret_cast<decltype(&OnrRrGetActivePreset)>(reinterpret_cast<void*>(GetProcAddress(mod, "OnrRrGetActivePreset")));
        g_notifyListReset = reinterpret_cast<void(*)(void*, void*)>(GetProcAddress(mod, "OnrRrNotifyD3d12ListReset"));
        g_notifyAllocReset = reinterpret_cast<void(*)(void*)>(GetProcAddress(mod, "OnrRrNotifyD3d12AllocatorReset"));
    }
    uint32_t obsActivePreset = requestedPreset, obsPatchApplied = 0, obsHeadfaActive = 0;
    std::string obsPresetNote;
    bool haveObsPreset = false;

    size_t written = 0;
    size_t totalRefFrames = 0, totalMissingRefFrames = 0, totalNonFinite = 0;
    size_t cmpFrames = 0, cmpDiffFrames = 0, cmpTotalDiffHalfs = 0;
    uint32_t cmpMaxUlp = 0;
    double cmpMinPsnr01 = 999.0;
    std::map<std::string, FrameMetrics> probeF015;             // OpenRR self f015 metrics vs P00 / pair
    std::map<std::string, std::vector<uint16_t>> probeF015Px;  // own pixels for pair comparisons
    std::string p00F015Sha;

    for (const SuiteCase& c : cases)
    {
        std::printf("[%s] %s ... %s\n", cfg.name.c_str(), c.id.c_str(), c.abi_not_exposed_yet ? c.abi_note.c_str() : "");
        const bool gpuRun = !args.noGpu && !c.abi_not_exposed_yet;

        // CPU side: buffers + hash gate over every pinned frame.
        rr_ref::CpuFrameBuffers bufs;
        bufs.Allocate(c.alloc_w, c.alloc_h, c.out_w, c.out_h, c.guide_mask | 0xFFFu); // allocate every guide slot the mask may use
        if (c.scene == rr_ref::SceneId::S0_BenchParity) rr_ref::PopulateStaticS0(bufs);
        std::map<uint32_t, rr_ref::FrameScalarParams> pinned;
        for (const auto& [key, expected] : c.expected_input_sha256)
        {
            const bool isDrsKey = key.rfind("drs_f", 0) == 0;
            const uint32_t f = isDrsKey
                ? uint32_t(std::stoul(key.substr(5, 3)))
                : FrameForHashKey(key);
            Require(f != UINT32_MAX, "unknown hash key " + key + " in " + c.id);
            uint32_t rw = c.steady_w, rh = c.steady_h;
            int32_t reset = 0;
            if (isDrsKey)
            {
                // fixture semantics: the drs keys pin content at a fixed frame index with the DRS
                // size, independent of this case's steady length (T-cases keep the same key)
                rw = c.drs_w; rh = c.drs_h;
                reset = (key.find("_reset1_") != std::string::npos) ? 1 : 0;
            }
            else if (c.drs_frames && f >= c.steady_frames)
            {
                const uint32_t di = f - c.steady_frames;
                const bool lower = ((di / 4u) % 2u) == 0u;
                rw = lower ? c.drs_w : c.steady_w;
                rh = lower ? c.drs_h : c.steady_h;
                reset = (di >= 8u && (di % 4u) == 0u) ? 1 : 0;
            }
            if (f == 0 && !isDrsKey) reset = 1;
            rr_ref::V2FrameModifiers v2 {};
            v2.create_flags = c.create_flags; v2.in_base_x = c.in_base_x; v2.in_base_y = c.in_base_y;
            v2.mv_scale_x = c.mv_scale_x; v2.mv_scale_y = c.mv_scale_y;
            v2.mv_tex_scale_num = c.mv_tex_scale_num; v2.mv_jitter_delta_sign = c.mv_jitter_delta_sign;
            v2.manual_exposure_step = c.manual_exposure_step; v2.manual_exposure_tex_step = c.manual_exposure_tex_step;
            rr_ref::FrameScalarParams p;
            rr_ref::PrepareFrame(c.scene, c.guide_mask, f, rw, rh, c.out_w, c.out_h, reset, c.preset_hint, c.perf_quality, p, bufs, suite, v2);
            const std::string got = rr_ref::ComputeCanonicalFrameInputSha256(p, c.guide_mask, bufs, suite);
            gatesCsv << c.id << ',' << key << ',' << expected << ',' << got << ',' << (got == expected ? 1 : 0) << '\n';
            if (got != expected)
                Fail("input hash mismatch " + c.id + " " + key + ": expected " + expected + " got " + got);
            pinned[f] = p;
        }

        FrameMetrics f000VsP00, f015VsP00, f015VsPair, f015Vs5090;
        std::map<uint32_t, FrameMetrics> frameMetrics;   // vs 5090 ref (referenced frames only)
        size_t caseRefFrames = 0, caseMissingRefFrames = 0, caseNonFinite = 0;
        bool haveF015Vs5090 = false;
        std::vector<uint16_t> ownF015;
        std::string status = "ok";

        if (gpuRun)
        {
            OnrRrApi4 api {};
            Require(getApi(ONR_RR_ABI_VERSION_4, &api.v3.v2.v1) == ONR_RR_OK, "OnrRrGetApi(v4) failed");
            OnrRrCreateInfo ci {};
            ci.size = sizeof(ci);
            ci.mode = ONR_RR_MODE_FAST;
            ci.compiler = cfg.compiler;
            ci.d3d12_device = dev.device.Get();
            ci.max_render_width = c.alloc_w;
            ci.max_render_height = c.alloc_h;
            ci.output_width = c.out_w;
            ci.output_height = c.out_h;
            const std::wstring dlssdW = fs::absolute(args.dlssd).wstring();
            const std::wstring dataW = fs::absolute(args.dataDir).wstring();
            const std::wstring cacheW = fs::absolute(args.outDir / "cache").wstring();
            const fs::path logPath = fs::absolute(args.outDir / ("openrr_" + c.id + ".log"));
            if (firstGpuLogPath.empty()) firstGpuLogPath = logPath;
            const std::wstring logW = logPath.wstring();
            ci.dlssd_path = dlssdW.c_str();
            ci.data_dir = dataW.c_str();
            ci.cache_dir = cacheW.c_str();
            ci.log_path = logW.c_str();
            ci.backend = ONR_RR_BACKEND_CHOICE_D3D12;
            ci.preset = requestedPreset;
            void* ctx = nullptr;
            Require(api.v3.v2.v1.Create(&ci, &ctx) == ONR_RR_OK && ctx, "Create failed for " + c.id);
            if (setFastMode) Require(setFastMode(ctx, cfg.fastMode) == ONR_RR_OK, "SetFastMode failed");

            // Textures at the alloc extent; the active subrect moves with in_base (P14).
            GpuTex color, diff, spec, norm, rough, depth, mv, hit, output;
            GpuTex disocc, tlayer, topacity, tlmv, sss, cbt, specmv, resp, dof;
            color.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16G16B16A16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            norm.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16G16B16A16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            mv.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16G16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            diff.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R8G8B8A8_UNORM, false, D3D12_RESOURCE_STATE_COPY_DEST);
            spec.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R8G8B8A8_UNORM, false, D3D12_RESOURCE_STATE_COPY_DEST);
            depth.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R32_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            hit.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R32_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            output.Create(dev.device.Get(), c.out_w, c.out_h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            const uint32_t gm = c.guide_mask;
            if (gm & (1u << 0)) disocc.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            if (gm & (1u << 1)) { tlayer.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16G16B16A16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST); topacity.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16G16B16A16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST); }
            if (gm & (1u << 2)) tlmv.Create(dev.device.Get(), c.out_w, c.out_h, DXGI_FORMAT_R16G16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            if (gm & ((1u << 3) | (1u << 8))) sss.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            if (gm & ((1u << 3) | (1u << 9))) cbt.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16G16B16A16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            if (gm & (1u << 4)) specmv.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16G16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            if (gm & (1u << 5)) resp.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            if (gm & (1u << 6)) dof.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            if (gm & (1u << 10)) rough.Create(dev.device.Get(), c.alloc_w, c.alloc_h, DXGI_FORMAT_R16_FLOAT, false, D3D12_RESOURCE_STATE_COPY_DEST);
            const uint32_t inBx = c.in_base_x, inBy = c.in_base_y;
            const bool omitHit = (gm & (1u << 7)) != 0u;
            const bool unpackedRough = (gm & (1u << 10)) != 0u;

            // one frame into the command list; the caller has uploaded matching texture content
            auto submitFrame = [&](const rr_ref::FrameScalarParams& p) {
                OnrRrFrame fr {};
                fr.size = sizeof(fr);
                fr.flags = ONR_RR_FRAME_HW_DEPTH | ONR_RR_FRAME_ROUGHNESS_PACKED
                         | ((c.create_flags & 0x08) ? ONR_RR_FRAME_DEPTH_INVERTED : 0u)
                         | ((c.create_flags & 0x04) ? ONR_RR_FRAME_MV_JITTERED : 0u)
                         | (p.reset ? ONR_RR_FRAME_RESET : 0u);
                if (unpackedRough) fr.flags &= ~ONR_RR_FRAME_ROUGHNESS_PACKED;
                fr.render_width = p.rw;
                fr.render_height = p.rh;
                fr.jitter_x = p.jitter_x; fr.jitter_y = p.jitter_y;
                fr.mv_scale_x = p.mv_scale_x; fr.mv_scale_y = p.mv_scale_y;
                std::memcpy(fr.world_to_view, p.world_to_view, sizeof(fr.world_to_view));
                std::memcpy(fr.view_to_clip, p.view_to_clip, sizeof(fr.view_to_clip));
                fr.color = { color.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                fr.diffuse_albedo = { diff.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                fr.specular_albedo = { spec.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                fr.normals = { norm.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                fr.depth = { depth.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                fr.motion = { mv.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                if (!omitHit) fr.specular_hit_distance = { hit.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                fr.output = { output.res.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 0, 0 };
                if (gm & (1u << 0)) fr.disocclusion_mask = { disocc.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                if (gm & (1u << 1))
                {
                    fr.transparency_layer = { tlayer.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                    fr.transparency_opacity = { topacity.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                }
                if (gm & (1u << 2)) fr.transparency_motion = { tlmv.res.Get(), kReadState, 0, 0 };
                if (gm & ((1u << 3) | (1u << 8))) fr.sss_guide = { sss.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                if (gm & ((1u << 3) | (1u << 9))) fr.color_before_transparency = { cbt.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                if (gm & (1u << 4)) fr.specular_motion = { specmv.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                if (gm & (1u << 5)) fr.responsivity_mask = { resp.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                if (gm & (1u << 6)) fr.depth_of_field_guide = { dof.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                if (unpackedRough) fr.roughness = { rough.res.Get(), kReadState, p.in_base_x, p.in_base_y };
                Check(dev.alloc->Reset(), "reset alloc");
                if (g_notifyAllocReset) g_notifyAllocReset(dev.alloc.Get());
                Check(dev.list->Reset(dev.alloc.Get(), nullptr), "reset list");
                if (g_notifyListReset) g_notifyListReset(dev.list.Get(), dev.alloc.Get());
                void* job = nullptr;
                Require(api.Record(ctx, &fr, dev.list.Get(), ONR_RR_EDIT_OFF, nullptr, &job) == ONR_RR_OK, "Record failed");
                Check(dev.list->Close(), "close record");
                dev.Flush("record frame");
            };
            auto uploadFrame = [&](const rr_ref::CpuFrameBuffers& b) {
                std::vector<std::pair<GpuTex*, const void*>> items8, items4, items2;
                items8.push_back({ &color, b.color_rgba16f.data() });
                items8.push_back({ &norm, b.normals_rgba16f.data() });
                items4.push_back({ &mv, b.mvec_rg16f.data() });
                items4.push_back({ &diff, b.diffuse_rgba8.data() });
                items4.push_back({ &spec, b.specular_rgba8.data() });
                items4.push_back({ &depth, b.depth_r32f.data() });
                if (!omitHit) items4.push_back({ &hit, b.hit_dist_r32f.data() });
                if (gm & (1u << 0)) items2.push_back({ &disocc, b.disocc_r16f.data() });
                if (gm & (1u << 1)) { items8.push_back({ &tlayer, b.transp_rgba16f.data() }); items8.push_back({ &topacity, b.transp_op_rgba16f.data() }); }
                if (gm & (1u << 2)) items4.push_back({ &tlmv, b.transp_mvec_rg16f.data() });
                if (gm & ((1u << 3) | (1u << 8))) items2.push_back({ &sss, b.sss_r16f.data() });
                if (gm & ((1u << 3) | (1u << 9))) items8.push_back({ &cbt, b.cbt_rgba16f.data() });
                if (gm & (1u << 4)) items4.push_back({ &specmv, b.spec_mvec_rg16f.data() });
                if (gm & (1u << 5)) items2.push_back({ &resp, b.resp_r16f.data() });
                if (gm & (1u << 6)) items2.push_back({ &dof, b.dof_r16f.data() });
                if (unpackedRough) items2.push_back({ &rough, b.rough_r16f.data() });
                UploadTextures(dev, items8, 8);
                UploadTextures(dev, items4, 4);
                UploadTextures(dev, items2, 2);
            };

            // Anchor-2 rule: the case's frame 0 must never fall into the BUILDING bilinear fallback.
            // The network (and, in fast mode, the fast kernels, which build on the first frame that asks)
            // needs priming frames, so submit reset frames at the steady size until READY + fast built;
            // the case's own f000 carries RESET and discards anything the priming left in the history.
            rr_ref::FrameScalarParams priming {};
            {
                rr_ref::V2FrameModifiers v2 {};
                v2.create_flags = c.create_flags; v2.in_base_x = c.in_base_x; v2.in_base_y = c.in_base_y;
                v2.mv_scale_x = c.mv_scale_x; v2.mv_scale_y = c.mv_scale_y;
                v2.mv_tex_scale_num = c.mv_tex_scale_num; v2.mv_jitter_delta_sign = c.mv_jitter_delta_sign;
                v2.manual_exposure_step = c.manual_exposure_step; v2.manual_exposure_tex_step = c.manual_exposure_tex_step;
                rr_ref::PrepareFrame(c.scene, c.guide_mask, 0u, c.steady_w, c.steady_h, c.out_w, c.out_h, 1, c.preset_hint, c.perf_quality, priming, bufs, suite, v2);
            }
            uploadFrame(bufs);
            const ULONGLONG deadline = GetTickCount64() + 240000;
            bool ready = false;
            while (GetTickCount64() < deadline && !ready)
            {
                OnrRrInfo info {};
                info.size = sizeof(info);
                Require(api.v3.v2.v1.GetInfo(ctx, &info) == ONR_RR_OK, "GetInfo");
                Require(info.state != ONR_RR_STATE_FAILED, std::string("runtime failed: ") + info.message);
                submitFrame(priming);
                const bool fastReady = !cfg.fastMode || (getFastMode && getFastMode(ctx) == (cfg.fastMode == 2 ? 4 : 1));
                if (info.state == ONR_RR_STATE_READY && info.frames >= 1 && fastReady) ready = true;
                else Sleep(10);
            }
            Require(ready, "runtime did not reach READY (+fast built) for " + c.id);
            if (getActivePreset && !haveObsPreset)
            {
                char noteBuf[256] = {};
                if (getActivePreset(ctx, &obsActivePreset, &obsPatchApplied, &obsHeadfaActive, noteBuf, sizeof(noteBuf)) == ONR_RR_OK)
                {
                    obsPresetNote = noteBuf;
                    haveObsPreset = true;
                }
            }

            // Phase alignment: Engine::frame_ drives the 8-slice blue-noise dither
            // LUT (frame_ % 8, enc0_embed) and the Swin window shift parity
            // (frame_ & 1, {2,6} vs {6,2}); ONR_RR_FRAME_RESET does not reset it.
            // The RTX 5090 references start at frame_ == 0, so keep submitting
            // priming frames until the engine's frame count is 0 mod 8 (which
            // also pins frame_ & 1 == 0) before the case's own f000 begins.
            {
                const ULONGLONG phaseDeadline = GetTickCount64() + 120000;
                OnrRrInfo info {};
                info.size = sizeof(info);
                for (;;)
                {
                    Require(api.v3.v2.v1.GetInfo(ctx, &info) == ONR_RR_OK, "GetInfo");
                    if ((info.frames % 8u) == 0u) break;
                    Require(GetTickCount64() < phaseDeadline,
                            "phase alignment (frame % 8 == 0) timed out for " + c.id);
                    submitFrame(priming);
                    Sleep(10);
                }
            }

            const bool staticScene = c.scene == rr_ref::SceneId::S0_BenchParity;
            const uint32_t totalFrames = c.steady_frames + c.drs_frames;
            for (uint32_t f = 0; f < totalFrames; ++f)
            {
                uint32_t rw = c.steady_w, rh = c.steady_h;
                int32_t reset = (f == 0) ? 1 : 0;
                if (c.drs_frames && f >= c.steady_frames)
                {
                    const uint32_t di = f - c.steady_frames;
                    const bool lower = ((di / 4u) % 2u) == 0u;
                    rw = lower ? c.drs_w : c.steady_w;
                    rh = lower ? c.drs_h : c.steady_h;
                    reset = (di >= 8u && (di % 4u) == 0u) ? 1 : 0;
                }
                rr_ref::V2FrameModifiers v2 {};
                v2.create_flags = c.create_flags; v2.in_base_x = c.in_base_x; v2.in_base_y = c.in_base_y;
                v2.mv_scale_x = c.mv_scale_x; v2.mv_scale_y = c.mv_scale_y;
                v2.mv_tex_scale_num = c.mv_tex_scale_num; v2.mv_jitter_delta_sign = c.mv_jitter_delta_sign;
                v2.manual_exposure_step = c.manual_exposure_step; v2.manual_exposure_tex_step = c.manual_exposure_tex_step;
                rr_ref::FrameScalarParams p;
                rr_ref::PrepareFrame(c.scene, c.guide_mask, f, rw, rh, c.out_w, c.out_h, reset, c.preset_hint, c.perf_quality, p, bufs, suite, v2);
                if (pinned.count(f)) Require(pinned[f].frame_index == p.frame_index, "pinned frame regen mismatch");

                if (!staticScene || f == 0) uploadFrame(bufs);
                submitFrame(p);

                const bool save = std::find(c.save_frames.begin(), c.save_frames.end(), f) != c.save_frames.end();
                if (save)
                {
                    auto px = ReadbackOutput(dev, output);
                    size_t curNonFinite = 0;
                    for (uint16_t h : px) if (!rr_ref::IsFiniteHalf(h)) ++curNonFinite;
                    caseNonFinite += curNonFinite;
                    totalNonFinite += curNonFinite;
                    const std::string outSha = rr_ref::Sha256BytesHex(px.data(), px.size() * sizeof(uint16_t));

                    const char* phase = f < c.steady_frames ? "steady" : "drs";
                    if (!args.compareFramesDir.empty())
                    {
                        char fn[256];
                        std::snprintf(fn, sizeof(fn), "%s_f%03u.rgba16f", c.id.c_str(), f);
                        const fs::path otherPath = args.compareFramesDir / args.suite / fn;
                        std::vector<uint16_t> otherPx;
                        Require(TryLoadRawRgba16f(otherPath, px.size(), otherPx), "missing compare frame " + otherPath.string());
                        size_t otherNonFinite = 0;
                        for (uint16_t h : otherPx) if (!rr_ref::IsFiniteHalf(h)) ++otherNonFinite;
                        FrameMetrics cm = CompareRgba16f(otherPx, px);
                        ++cmpFrames;
                        if (cm.diff_halfs > 0) ++cmpDiffFrames;
                        cmpTotalDiffHalfs += cm.diff_halfs;
                        cmpMaxUlp = std::max(cmpMaxUlp, cm.max_ulp);
                        cmpMinPsnr01 = std::min(cmpMinPsnr01, cm.psnr01_db);
                        cmpCsv << c.id << ',' << f << ',' << phase << ',' << rw << ',' << rh << ',' << reset << ','
                               << otherNonFinite << ',' << curNonFinite << ','
                               << cm.diff_halfs << ',' << cm.max_ulp << ',' << cm.exact_half_pct << ','
                               << cm.psnr01_db << ',' << cm.psnr_reinhard_db << ',' << cm.rgb_rmse << ','
                               << cm.max_abs << ',' << cm.mean_abs << '\n';
                    }

                    if (!args.dumpFramesDir.empty())
                    {
                        char fn[256];
                        std::snprintf(fn, sizeof(fn), "%s_f%03u.rgba16f", c.id.c_str(), f);
                        std::ofstream df(args.dumpFramesDir / args.suite / fn, std::ios::binary);
                        Require(bool(df), "cannot write dump frame " + std::string(fn));
                        df.write(reinterpret_cast<const char*>(px.data()), std::streamsize(px.size() * sizeof(uint16_t)));
                    }

                    char refn[64];
                    if (c.pass == "probes") std::snprintf(refn, sizeof(refn), "f%03u.rgba16f", f);
                    else std::snprintf(refn, sizeof(refn), "f%03u_%ux%u_to_%ux%u.rgba16f", f, rw, rh, c.out_w, c.out_h);
                    const fs::path refFile = args.refDir.empty() ? fs::path()
                        : args.refDir / (c.pass == "probes" ? "05_probes" : (c.pass == "quality-ext" ? "04_quality_ext" : "02_quality_core")) / c.id / refn;
                    std::vector<uint16_t> ref;
                    const bool haveRef = !args.refDir.empty() && TryLoadRawRgba16f(refFile, px.size(), ref);
                    if (haveRef)
                    {
                        FrameMetrics m = CompareRgba16f(ref, px);
                        m.non_finite = curNonFinite;
                        frameMetrics[f] = m;
                        ++caseRefFrames;
                        ++totalRefFrames;
                        csv << c.id << ',' << f << ',' << phase << ',' << rw << ',' << rh << ',' << reset << ','
                            << "ref" << ',' << refFile.filename().string() << ','
                            << m.psnr01_db << ',' << m.psnr_reinhard_db << ',' << m.rgb_rmse << ',' << m.max_abs << ',' << m.mean_abs << ','
                            << m.max_ulp << ',' << m.exact_half_pct << ',' << curNonFinite << ',' << m.diff_halfs << ',' << outSha << '\n';
                    }
                    else
                    {
                        ++caseMissingRefFrames;
                        ++totalMissingRefFrames;
                        csv << c.id << ',' << f << ',' << phase << ',' << rw << ',' << rh << ',' << reset << ','
                            << "missing_ref" << ",,,,,,,,," << curNonFinite << ",," << outSha << '\n';
                    }
                    if (c.pass == "probes" && f == 15)
                    {
                        ownF015 = px;
                        if (haveRef)
                        {
                            f015Vs5090 = frameMetrics[f];
                            haveF015Vs5090 = true;
                        }
                    }
                }
            }
            Require(api.v3.v2.v1.Destroy(ctx) == ONR_RR_OK, "Destroy failed");
        }
        else status = c.abi_not_exposed_yet ? std::string("abi_not_exposed_yet: ") + c.abi_note : "no-gpu";

        // Probes: self-equivalence columns (vs P00 and the pair ref) once P00 has run.
        if (c.pass == "probes")
        {
            probeF015Px[c.id] = ownF015;
            if (c.id == "P00_baseline_s1_g0") p00F015Sha = "saved";
        }

        // Summary row
        casesStream << (written++ ? ",\n" : "") << "    {\n"
                << "      \"id\": \"" << c.id << "\",\n"
                << "      \"status\": \"" << status << "\",\n"
                << "      \"ref_frames\": " << caseRefFrames << ",\n"
                << "      \"missing_ref_frames\": " << caseMissingRefFrames << ",\n"
                << "      \"non_finite\": " << caseNonFinite << ",\n";
        if (!frameMetrics.empty())
        {
            double worst = 999.0, worstRmse = 0.0;
            for (auto& [f, m] : frameMetrics) { worst = std::min(worst, m.psnr01_db); worstRmse = std::max(worstRmse, m.rgb_rmse); }
            auto at = [&](uint32_t f) { auto it = frameMetrics.find(f); return it == frameMetrics.end() ? -1.0 : it->second.psnr01_db; };
            casesStream << "      \"min_psnr01_db\": " << worst << ",\n"
                    << "      \"worst_rgb_rmse\": " << worstRmse << ",\n"
                    << "      \"f000_psnr01_db\": " << at(0) << ",\n"
                    << "      \"f063_psnr01_db\": " << at(63) << ",\n"
                    << "      \"drs_f067_psnr01_db\": " << at(67) << ",\n"
                    << "      \"drs_f075_psnr01_db\": " << at(75) << ",\n";
        }
        else
        {
            casesStream << "      \"min_psnr01_db\": null,\n";
        }
        if (haveF015Vs5090)
        {
            casesStream << "      \"f015_vs_5090_psnr01_db\": " << f015Vs5090.psnr01_db << ",\n"
                    << "      \"f015_vs_5090_max_ulp\": " << f015Vs5090.max_ulp << ",\n"
                    << "      \"f015_vs_5090_rgb_rmse\": " << f015Vs5090.rgb_rmse << ",\n"
                    << "      \"f015_vs_5090_diff_halfs\": " << f015Vs5090.diff_halfs << ",\n";
        }
        casesStream << "      \"hash_gates\": " << c.expected_input_sha256.size() << "\n    }";
    }

    // Probe self columns (second pass over saved pixels). Pair mapping aligned with
    // ngx_rr_bench's pair_ref convention (plus P08->P07): a probe compares against its
    // designated neighbour so a shared-cause delta reads as 999 dB, an isolated cause as low.
    if (probeF015Px.count("P00_baseline_s1_g0"))
    {
        auto pairOf = [](const std::string& id) -> std::string {
            if (id == "P03_guide_transp_tlmv") return "P02_guide_transp_rgba";
            if (id == "P08_guide_dof_presetE") return "P07_guide_dof_presetF";
            if (id == "P09_no_hit_with_spec_mv") return "P05_guide_spec_mvec";
            if (id == "P13b_exposure_tex_1x1") return "P13a_exposure_no_auto";
            if (id == "P16b_mv_jittered_prev_minus_curr" || id == "P16c_mv_jittered_curr_minus_prev")
                return "P16a_mv_jittered_raw";
            if (id == "PX_combo_jitter_negscale") return "P16b_mv_jittered_prev_minus_curr";
            return {};
        };
        const auto& p00 = probeF015Px["P00_baseline_s1_g0"];
        std::ofstream pcsv(args.outDir / "probes_self.csv", std::ios::binary);
        pcsv << "case_id,f015_vs_p00_psnr01_db,f015_vs_p00_rgb_rmse,f015_vs_p00_max_ulp,f015_vs_p00_diff_halfs"
             << ",pair_ref_id,f015_vs_pair_psnr01_db,f015_vs_pair_rgb_rmse,f015_vs_pair_diff_halfs\n";
        for (const auto& [id, px] : probeF015Px)
        {
            if (id == "P00_baseline_s1_g0" || px.empty()) continue;   // skipped cases keep no row
            FrameMetrics m = CompareRgba16f(p00, px);
            pcsv << id << ',' << m.psnr01_db << ',' << m.rgb_rmse << ',' << m.max_ulp << ',' << m.diff_halfs;
            const std::string pair = pairOf(id);
            if (!pair.empty() && probeF015Px.count(pair) && !probeF015Px[pair].empty())
            {
                FrameMetrics mp = CompareRgba16f(probeF015Px[pair], px);
                pcsv << ',' << pair << ',' << mp.psnr01_db << ',' << mp.rgb_rmse << ',' << mp.diff_halfs;
            }
            else pcsv << ",,,,";   // fixed column count
            pcsv << '\n';
        }
    }

    const fs::path asiAbs = args.asi.empty() ? fs::path() : fs::weakly_canonical(args.asi);
    const fs::path dataAbs = args.dataDir.empty() ? fs::path() : fs::weakly_canonical(args.dataDir);
    fs::path acoRoot = dataAbs.empty() ? fs::path() : (dataAbs / "aco" / "gfx1201" / "openrr-d3d12-v1");
    if (const char* envAco = std::getenv("ONR_ACO_DIR"); envAco && *envAco) acoRoot = fs::weakly_canonical(envAco);
    const std::string asiPathStr = asiAbs.empty() ? std::string() : asiAbs.generic_string();
    const std::string dataDirStr = dataAbs.empty() ? std::string() : dataAbs.generic_string();
    const std::string asiSha = asiAbs.empty() ? std::string() : Sha256FileHex(asiAbs);
    const std::string manSha = acoRoot.empty() ? std::string() : Sha256FileHex(acoRoot / "manifest.json");
    const std::string binDeep = asiAbs.empty() ? std::string() : ExtractBinaryLtDeepDefault(ReadFileBytes(asiAbs));
    const DeepConfigInfo deepInfo = ResolveConfiguredDeep(cfg, binDeep);
    const int effectiveFlow = ParseLogEffectiveFlow(firstGpuLogPath);
    const LoadedWeightsMeta loadedMeta = ParseLogLoadedWeightsMeta(firstGpuLogPath);
    const bool gpuExecuted = !args.noGpu && !firstGpuLogPath.empty();

    std::ostringstream summary;
    summary << "{\n  \"suite\": \"" << rr_ref::FixtureVersionForSuite(suite) << "\",\n  \"config\": \"" << cfg.name << "\",\n"
            << "  \"preset_requested\": \"" << PresetNameStr(requestedPreset) << "\",\n"
            << "  \"env\": {\n"
            << "    \"ONR_RR_FLOW\": " << JsonStrOrNull(std::getenv("ONR_RR_FLOW")) << ",\n"
            << "    \"ONR_RR_DEEP\": " << JsonStrOrNull(std::getenv("ONR_RR_DEEP")) << ",\n"
            << "    \"ONR_RR_DEEP_SERIAL\": " << JsonStrOrNull(std::getenv("ONR_RR_DEEP_SERIAL")) << ",\n"
            << "    \"ONR_RR_DEEP_PART\": " << JsonStrOrNull(std::getenv("ONR_RR_DEEP_PART")) << ",\n"
            << "    \"ONR_RR_NO_SAMPLER\": " << JsonStrOrNull(std::getenv("ONR_RR_NO_SAMPLER")) << ",\n"
            << "    \"ONR_RR_L1_SLIM_WEIGHTS\": " << JsonEnvWideOrNull(L"ONR_RR_L1_SLIM_WEIGHTS") << ",\n"
            << "    \"ONR_RR_DIFF_PATH\": " << JsonEnvWideOrNull(L"ONR_RR_DIFF_PATH") << "\n  },\n"
            << "  \"runtime\": {\n"
            << "    \"gpu_executed\": " << (gpuExecuted ? "true" : "false") << ",\n"
            << "    \"active_preset\": " << (haveObsPreset ? JsonStrOrNull(PresetNameStr(obsActivePreset)) : std::string("null")) << ",\n"
            << "    \"patch_applied\": " << (haveObsPreset ? std::to_string(obsPatchApplied) : std::string("null")) << ",\n"
            << "    \"headfa_active\": " << (haveObsPreset ? std::to_string(obsHeadfaActive) : std::string("null")) << ",\n"
            << "    \"preset_note\": " << (haveObsPreset ? JsonStrOrNull(obsPresetNote.empty() ? nullptr : obsPresetNote.c_str()) : std::string("null")) << ",\n"
            << "    \"slim_loaded\": " << (loadedMeta.slimLoaded ? "true" : "false") << ",\n"
            << "    \"slim_profile_tag\": " << JsonStrOrNull(loadedMeta.slimProfileTag.empty() ? nullptr : loadedMeta.slimProfileTag.c_str()) << ",\n"
            << "    \"slim_file_sha256\": " << JsonStrOrNull(loadedMeta.slimFileSha256.empty() ? nullptr : loadedMeta.slimFileSha256.c_str()) << ",\n"
            << "    \"slim_payload_sha256\": " << JsonStrOrNull(loadedMeta.slimPayloadSha256.empty() ? nullptr : loadedMeta.slimPayloadSha256.c_str()) << ",\n"
            << "    \"slim_base_sha_ok\": " << (loadedMeta.slimBaseShaOk >= 0 ? std::to_string(loadedMeta.slimBaseShaOk) : std::string("null")) << ",\n"
            << "    \"diff_override_loaded\": " << (loadedMeta.diffLoaded ? "true" : "false") << ",\n"
            << "    \"diff_override_path\": " << JsonStrOrNull(loadedMeta.diffPath.empty() ? nullptr : loadedMeta.diffPath.c_str()) << ",\n"
            << "    \"diff_override_sha256\": " << JsonStrOrNull(loadedMeta.diffSha256.empty() ? nullptr : loadedMeta.diffSha256.c_str()) << ",\n"
            << "    \"diff_override_profile_tag\": " << JsonStrOrNull(loadedMeta.diffProfileTag.empty() ? nullptr : loadedMeta.diffProfileTag.c_str()) << ",\n"
            << "    \"asi_path\": " << JsonStrOrNull(asiPathStr.empty() ? nullptr : asiPathStr.c_str()) << ",\n"
            << "    \"asi_sha256\": " << JsonStrOrNull(asiSha.empty() ? nullptr : asiSha.c_str()) << ",\n"
            << "    \"data_dir\": " << JsonStrOrNull(dataDirStr.empty() ? nullptr : dataDirStr.c_str()) << ",\n"
            << "    \"aco_manifest_sha256\": " << JsonStrOrNull(manSha.empty() ? nullptr : manSha.c_str()) << ",\n"
            << "    \"binary_lt_deep_default\": " << JsonStrOrNull(binDeep.empty() ? nullptr : binDeep.c_str()) << ",\n"
            << "    \"configured_deep\": " << JsonStrOrNull(deepInfo.effective.c_str()) << ",\n"
            << "    \"configured_deep_enabled\": " << (deepInfo.active ? "true" : "false") << ",\n"
            << "    \"configured_deep_source\": " << JsonStrOrNull(deepInfo.source.c_str()) << ",\n"
            << "    \"effective_flow\": " << (effectiveFlow >= 0 ? std::to_string(effectiveFlow) : std::string("null")) << "\n  },\n"
            << "  \"cases\": [\n" << casesStream.str() << "\n  ],\n"
            << "  \"total_ref_frames\": " << totalRefFrames << ",\n"
            << "  \"total_missing_ref_frames\": " << totalMissingRefFrames << ",\n"
            << "  \"total_non_finite\": " << totalNonFinite << "\n}\n";
    std::ofstream(args.outDir / "summary.json", std::ios::binary) << summary.str();
    csv.close();
    gatesCsv.close();
    if (cmpCsv.is_open()) cmpCsv.close();
    if (!args.compareFramesDir.empty())
    {
        std::printf("COMPARE %s (%s): frames=%zu diff_frames=%zu total_diff_halfs=%zu max_ulp=%u min_psnr01_db=%.3f\n",
                    args.suite.c_str(), cfg.name.c_str(), cmpFrames, cmpDiffFrames, cmpTotalDiffHalfs, cmpMaxUlp, cmpMinPsnr01);
    }
    Require(totalNonFinite == 0, "non-finite output halfs detected across readback frames: " + std::to_string(totalNonFinite));
    std::printf("DONE %s / %s -> %s (ref=%zu, missing_ref=%zu, non_finite=%zu)\n",
                args.suite.c_str(), cfg.name.c_str(), args.outDir.string().c_str(),
                totalRefFrames, totalMissingRefFrames, totalNonFinite);
    return 0;
}

int main(int argc, char** argv)
{
    Args args;
    args.outDir = "contrast-out";
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string { Require(i + 1 < argc, std::string(what) + " needs a value"); return argv[++i]; };
        if (a == "--asi") args.asi = next("--asi");
        else if (a == "--data-dir") args.dataDir = next("--data-dir");
        else if (a == "--dlssd") args.dlssd = next("--dlssd");
        else if (a == "--ref-dir") args.refDir = next("--ref-dir");
        else if (a == "--out") args.outDir = next("--out");
        else if (a == "--dump-frames") args.dumpFramesDir = next("--dump-frames");
        else if (a == "--compare-frames") args.compareFramesDir = next("--compare-frames");
        else if (a == "--suite") args.suite = next("--suite");
        else if (a == "--config") args.config = next("--config");
        else if (a == "--preset") args.preset = next("--preset");
        else if (a == "--cases") args.casesJson = next("--cases");
        else if (a == "--pass")
        {
            std::string v = next("--pass");
            std::string cur;
            std::stringstream ss(v);
            while (std::getline(ss, cur, ',')) args.onlyPasses.push_back(cur);
        }
        else if (a == "--case")
        {
            std::string v = next("--case");
            std::string cur;
            std::stringstream ss(v);
            while (std::getline(ss, cur, ',')) args.onlyCases.push_back(cur);
        }
        else if (a == "--no-gpu") args.noGpu = true;
        else Fail("unknown argument " + a);
    }
    Require(!args.asi.empty() || args.noGpu, "--asi required (or --no-gpu for hash-only)");
    Require(!args.dlssd.empty(), "--dlssd required");
    if (args.casesJson.empty())
    {
        const char* ce = std::getenv("ONR_RR_CONTRAST_CASES"); const fs::path def = fs::path((ce && *ce) ? ce : "cases") /
            (args.suite == "v2_motion" ? "cases_v2_motion.json" : "cases.json");
        args.casesJson = def;
    }
    try
    {
        return RunMain(args);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
