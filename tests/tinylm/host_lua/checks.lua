local g, bench = frame.tinylm.generate, frame.tinylm.bench
local prompt = "Once upon a time"
local function count(max)
  local n = 0
  local text = g(prompt, max, 0.8, function() n = n + 1 end)
  assert(#text > 0)
  return n
end
assert(g(prompt, 50, 0) == g(prompt, 50, 0), "greedy isn't repeatable")
local pieces = ""
assert(g("hi", 30, 0.5, function(p) pieces = pieces .. p end) == pieces)
assert(count(60) <= 60)
assert(count(500) <= 500)
assert(count(5000) <= 511, "ran past the context")
assert(not pcall(g, prompt, 0) and not pcall(g, prompt, 10, 1, 5))
assert(select(2, pcall(g, ("a"):rep(510), 5)):find("text too long"))
assert(select(2, pcall(g, "x", 20, 1, function() error("mine") end)):find("mine"))
break_after(5) assert(select(2, pcall(g, "x", 100, 1)):find("interrupted"))
break_after(5) assert(select(2, pcall(bench, 64)):find("interrupted"))
break_after(-1)
local speed, bytes = bench(512)
assert(speed > 0 and bytes > 0 and not pcall(bench, 513))
assert(live() == 0, "memory leak")
print("Lua binding: ok")

-- show_story.lua runs next, on a display that checks its lines fit
frame.sleep = function() end
frame.display = {
  power_save = function() end, set_font = function() end, show = function() end, clear = function() end,
  text = function(s, x, y) assert(x + #s * 16 <= 256 and y + 16 <= 256, "off screen") end,
}
