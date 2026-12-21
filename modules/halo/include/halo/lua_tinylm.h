/*
 * Copyright (c) 2026 Valogen BV
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef HALO_LUA_TINYLM_H
#define HALO_LUA_TINYLM_H

#include "lua.h"

/**
 * @brief Register frame.tinylm
 *
 *   text = frame.tinylm.generate(seed_text, max_tokens, temperature [, on_piece])
 *   tokens_per_second, peak_bytes = frame.tinylm.bench(n)
 *   info = frame.tinylm.info()
 */
int lua_open_tinylm_library(lua_State *L);

#endif /* HALO_LUA_TINYLM_H */
