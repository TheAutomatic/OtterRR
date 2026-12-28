#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <type_traits>
#include <utility>

namespace openrr::pe {

inline constexpr size_t kMinColdStackHeadroom = 256u * 1024u;
inline constexpr size_t kGuardFiberStackBytes = 2u * 1024u * 1024u;

inline size_t current_stack_headroom() noexcept {
    using PfnStackLimits = VOID(WINAPI*)(PULONG_PTR, PULONG_PTR);
    static const PfnStackLimits pfn = []() -> PfnStackLimits {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<PfnStackLimits>(GetProcAddress(k32, "GetCurrentThreadStackLimits")) : nullptr;
    }();
    if (!pfn) return static_cast<size_t>(-1);
    ULONG_PTR low = 0, high = 0;
    pfn(&low, &high);
    const uintptr_t sp = reinterpret_cast<uintptr_t>(&low);
    return (sp > low && sp <= high) ? static_cast<size_t>(sp - low) : static_cast<size_t>(-1);
}

// Cold-path stack headroom guard for hosts/games calling NGX Init/Create/Release/Shutdown
// from small-stack fibers (e.g. 192 KiB). Fast-paths immediately when sufficient headroom exists;
// switches onto a temporary 2 MiB fiber only when remaining stack is below min_bytes, and restores
// non-fiber threads via ConvertFiberToThread() before returning.
template <class Fn>
auto run_with_stack_headroom(Fn&& fn, size_t min_bytes = kMinColdStackHeadroom) -> decltype(fn()) {
    using Ret = decltype(fn());
    if (current_stack_headroom() >= min_bytes) {
        return fn();
    }
    const bool was_fiber = (IsThreadAFiber() != FALSE);
    void* caller_fiber = was_fiber ? GetCurrentFiber() : ConvertThreadToFiber(nullptr);
    if (!caller_fiber) {
        return fn();
    }
    struct State {
        Fn* fn;
        void* caller;
        std::exception_ptr ep;
        typename std::conditional<std::is_void<Ret>::value, char, Ret>::type result{};
    } st{&fn, caller_fiber, nullptr, {}};

    auto entry = [](LPVOID param) WINAPI {
        auto* s = static_cast<State*>(param);
        try {
            if constexpr (std::is_void<Ret>::value) {
                (*s->fn)();
            } else {
                s->result = (*s->fn)();
            }
        } catch (...) {
            s->ep = std::current_exception();
        }
        SwitchToFiber(s->caller);
    };
    void* work_fiber = CreateFiberEx(64u * 1024u, kGuardFiberStackBytes, 0, +entry, &st);
    if (!work_fiber) {
        if (!was_fiber) ConvertFiberToThread();
        return fn();
    }
    SwitchToFiber(work_fiber);
    DeleteFiber(work_fiber);
    if (!was_fiber) ConvertFiberToThread();
    if (st.ep) std::rethrow_exception(st.ep);
    if constexpr (!std::is_void<Ret>::value) {
        return std::move(st.result);
    }
}

}  // namespace openrr::pe
