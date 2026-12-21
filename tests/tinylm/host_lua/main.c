/*
 * Copyright (c) 2026 Valogen BV
 * SPDX-License-Identifier: Apache-2.0
 *
 * Runs Lua files against lua_tinylm.c on a host computer. break_after(n)
 * raises a break n tokens later, as Ctrl+C does; live() counts allocations.
 */
#include <stdio.h>
#include <stdlib.h>
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"
#include <halo/lua_tinylm.h>
#include <halo/mem_manager.h>

static int live, break_in = -1;
static lua_State *vm;

void *halo_malloc(size_t n, halo_mem_region_t r)
{
	(void)r;
	live++;
	return malloc(n);
}

void halo_free(void *p)
{
	live--;
	free(p);
}

static void hook(lua_State *L, lua_Debug *ar)
{
	(void)ar;
	lua_sethook(L, NULL, 0, 0);
	luaL_error(L, "interrupted");
}

void k_msleep(int ms)
{
	(void)ms;
	if (break_in >= 0 && break_in-- == 0) {
		lua_sethook(vm, hook, LUA_MASKCALL | LUA_MASKRET | LUA_MASKLINE | LUA_MASKCOUNT, 1);
	}
}

static int l_break_after(lua_State *L)
{
	break_in = luaL_checkinteger(L, 1);
	return 0;
}

static int l_live(lua_State *L)
{
	lua_pushinteger(L, live);
	return 1;
}

int main(int argc, char **argv)
{
	lua_State *L = vm = luaL_newstate();

	luaL_openlibs(L);
	lua_newtable(L);
	lua_setglobal(L, "frame");
	lua_open_tinylm_library(L);
	lua_register(L, "break_after", l_break_after);
	lua_register(L, "live", l_live);
	for (int i = 1; i < argc; i++) {
		if (luaL_dofile(L, argv[i]) != LUA_OK) {
			printf("FAIL %s\n", lua_tostring(L, -1));
			return 1;
		}
	}
	lua_close(L);
	return 0;
}
