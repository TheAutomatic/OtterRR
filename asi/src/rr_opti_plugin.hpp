#pragma once

#include "optiscaler_plugin.h"

namespace openrr::pe::opti_plugin {

using DeferredInitFn = void (*)();

// Called from exported OptiPluginInit (runs under loader lock for normal ASI plugins).
// Registers the OpenRR tab under OptiScaler's PLUGINS sidebar and, when Enabled=true and
// OptiScaler exposes Plugin API v3 RegisterProvider, registers OpenRR as an OptiProvider_Dlssd.
bool init(const OptiPluginApi* api, OptiPlugin* plugin, OptiGetProcFn provider_get_proc,
          DeferredInitFn deferred_init);

// Re-applies a pending [Menu] TTFFontPath write on process exit if OptiScaler's Save INI overwrote it.
void flush_pending_font();

// Trigger OptiScaler's ReInitUpscalers callback (same path as the UI panel); safe from any thread.
bool request_reinit_upscalers();

// Number of ReInitUpscalers requests OptiScaler accepted (UI panel and request_reinit_upscalers).
uint64_t reinit_request_seq();

} // namespace openrr::pe::opti_plugin
