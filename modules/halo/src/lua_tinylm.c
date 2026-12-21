/*
 * Copyright (c) 2026 Valogen BV
 * SPDX-License-Identifier: Apache-2.0
 */
#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include "lua.h"
#include "lauxlib.h"
#include <halo/lua_tinylm.h>
#include <halo/mem_manager.h>
#include <halo/tinylm.h>

LOG_MODULE_REGISTER(lua_tinylm, CONFIG_HALO_LOG_LEVEL);

#define TOP_P 0.9f

static const uint8_t weights[] __aligned(8) = {
#include <tinylm_weights.inc>
};


static int open_model(lua_State *L, struct tinylm_model *m)
{
	if (tinylm_open(m, weights, sizeof(weights)) != 0) {
		return luaL_error(L, "tinylm weights are not valid");
	}
	return 0;
}

static void *work_alloc(size_t size)
{
	void *mem = halo_malloc(size, HALO_MEM_REGION_EXTERNAL);

	return mem ? mem : halo_malloc(size, HALO_MEM_REGION_AUTO);
}

/* Lets lower priority threads run, then gives a pending break, standby or
 * callback one Lua instruction to land on: the runtime delivers them through
 * the VM hook, which a long C function would otherwise hold off. Returns false
 * with the error on the stack.
 */
static bool breathe(lua_State *L, int nop)
{
	k_msleep(1);
	lua_pushvalue(L, nop);
	return lua_pcall(L, 0, 0, 0) == LUA_OK;
}

static int lua_tinylm_generate(lua_State *L)
{
	size_t len;
	const char *seed_text = luaL_optlstring(L, 1, "", &len);
	lua_Integer max_tokens = luaL_optinteger(L, 2, 128);
	float temperature = luaL_optnumber(L, 3, 0.8);
	bool has_callback = !lua_isnoneornil(L, 4);
	struct tinylm_model m;
	struct tinylm_state s;

	if (has_callback) {
		luaL_checktype(L, 4, LUA_TFUNCTION);
	}
	lua_settop(L, 4);
	open_model(L, &m);
	luaL_argcheck(L, max_tokens >= 1, 2, "out of range");
	/* Every byte is at most one token, plus BOS and the leading space */
	luaL_argcheck(L, len + 2 < m.seq_len, 1, "text too long");

	/* Everything that can raise a Lua error for lack of memory comes before
	 * the allocation below, or runs under pcall.
	 */
	if (luaL_loadstring(L, "return") != LUA_OK) {
		return lua_error(L);
	}
	const int nop = lua_gettop(L);
	const size_t text_max = 16u * MIN(max_tokens, m.seq_len);
	char *text = lua_newuserdatauv(L, text_max, 0);
	int *prompt = lua_newuserdatauv(L, (len + 2) * sizeof(int), 0);
	int prompt_len = tinylm_encode(&m, seed_text, len, prompt, len + 2);
	/* The story ends where the model's context does */
	int ctx = MIN(prompt_len + max_tokens, m.seq_len);
	void *mem = work_alloc(tinylm_work_size(&m, ctx));

	if (!mem) {
		return luaL_error(L, "not enough memory for %d tokens", ctx);
	}
	tinylm_start(&s, &m, mem, ctx, k_cycle_get_32());

	size_t used = 0;
	int token = prompt[0];
	bool ok = true;

	for (int pos = 0; pos < ctx - 1; pos++) {
		tinylm_forward(&s, token, pos);

		int next = pos + 1 < prompt_len
				   ? prompt[pos + 1]
				   : tinylm_sample(&s, temperature, TOP_P);

		if (pos + 1 >= prompt_len) {
			if (next == TINYLM_BOS || next == TINYLM_EOS) {
				break;
			}

			int n = tinylm_piece(&m, token, next, text + used,
					     text_max - used);

			if (has_callback && n > 0) {
				lua_pushvalue(L, 4);
				/* cannot fail for memory in practice: pieces
				 * are short strings of a few bytes */
				lua_pushlstring(L, text + used, n);
				ok = lua_pcall(L, 1, 0, 0) == LUA_OK;
			}
			used += n;
		}
		token = next;
		ok = ok && breathe(L, nop);
		if (!ok) {
			break;
		}
	}

	halo_free(mem);
	if (!ok) {
		return lua_error(L);
	}
	lua_pushlstring(L, text, used);
	return 1;
}

static int lua_tinylm_bench(lua_State *L)
{
	lua_Integer n = luaL_optinteger(L, 1, 64);
	struct tinylm_model m;
	struct tinylm_state s;

	open_model(L, &m);
	luaL_argcheck(L, n >= 1 && n <= m.seq_len, 1, "out of range");
	if (luaL_loadstring(L, "return") != LUA_OK) {
		return lua_error(L);
	}

	const int nop = lua_gettop(L);
	size_t size = tinylm_work_size(&m, n);
	void *mem = work_alloc(size);

	if (!mem) {
		return luaL_error(L, "not enough memory for %d tokens", (int)n);
	}
	tinylm_start(&s, &m, mem, n, 1);

	/* Only the model is timed, not the pauses between tokens */
	uint64_t busy = 0;
	int token = TINYLM_BOS;
	bool ok = true;

	for (int pos = 0; pos < n && ok; pos++) {
		uint32_t start = k_cycle_get_32();

		tinylm_forward(&s, token, pos);
		token = tinylm_sample(&s, 0.0f, 1.0f);
		busy += k_cycle_get_32() - start;
		ok = breathe(L, nop);
	}

	halo_free(mem);
	if (!ok) {
		return lua_error(L);
	}
	lua_pushnumber(L, (lua_Number)n * sys_clock_hw_cycles_per_sec() / busy);
	lua_pushinteger(L, size);
	return 2;
}

static int lua_tinylm_info(lua_State *L)
{
	struct tinylm_model m;

	open_model(L, &m);
	lua_newtable(L);
	lua_pushinteger(L, sizeof(weights));
	lua_setfield(L, -2, "weight_bytes");
	lua_pushinteger(L, m.bits);
	lua_setfield(L, -2, "bits");
	lua_pushinteger(L, m.seq_len);
	lua_setfield(L, -2, "max_tokens");
	lua_pushboolean(L, m.synthetic);
	lua_setfield(L, -2, "synthetic");
	return 1;
}

int lua_open_tinylm_library(lua_State *L)
{
	static const luaL_Reg functions[] = {
		{"generate", lua_tinylm_generate},
		{"bench", lua_tinylm_bench},
		{"info", lua_tinylm_info},
		{NULL, NULL},
	};

	lua_getglobal(L, "frame");
	luaL_newlib(L, functions);
	lua_setfield(L, -2, "tinylm");
	lua_pop(L, 1);
	return 0;
}
