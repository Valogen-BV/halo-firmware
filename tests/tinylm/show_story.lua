-- Copyright (c) 2026 Valogen BV
-- SPDX-License-Identifier: Apache-2.0
--
-- Writes a story on Halo's display as the model generates it, then its speed.
-- Run it from the REPL, or upload it and require() it. Don't save it as
-- main.lua: that would replace the installed app.

local FONT_PX = 16      -- the font is 16 px wide and high at this size
local COLUMNS = 13      -- fits inside the round view
local ROWS = 7
local LEFT, TOP, LINE_PX = 25, 44, 24
local WHITE, GREY = 0xFFFFFF, 0x909090

local lines = { "" }

local function draw(colour)
  frame.display.clear(0x000000)
  local first = math.max(1, #lines - ROWS + 1)
  for i = first, #lines do
    frame.display.text(lines[i], LEFT, TOP + (i - first) * LINE_PX, colour)
  end
  frame.display.show()
end

local function add_word(word)
  local line = lines[#lines]
  local joined = line == "" and word or line .. " " .. word
  if #joined <= COLUMNS then
    lines[#lines] = joined
    return
  end
  if line ~= "" then lines[#lines + 1] = "" end
  while #word > COLUMNS do
    lines[#lines] = word:sub(1, COLUMNS)
    lines[#lines + 1] = ""
    word = word:sub(COLUMNS + 1)
  end
  lines[#lines] = word
end

-- Pieces are parts of words, so hold text back until a space ends the word.
local pending = ""

local function on_piece(piece)
  pending = pending .. piece
  local changed = false
  while true do
    local word, gap, rest = pending:match("^(%S*)(%s)(.*)$")
    if not word then break end
    if word ~= "" then add_word(word) end
    if gap == "\n" and lines[#lines] ~= "" then lines[#lines + 1] = "" end
    pending = rest
    changed = true
  end
  if changed then draw(WHITE) end
end

local function run(prompt, max_tokens, temperature)
  frame.display.power_save(false)
  frame.display.set_font(0, FONT_PX)
  on_piece(prompt)
  frame.tinylm.generate(prompt, max_tokens, temperature, on_piece)
  on_piece(" ")
  frame.sleep(4)

  local speed, bytes = frame.tinylm.bench(64)
  local info = frame.tinylm.info()
  lines = {
    string.format("%.1f tok/s", speed),
    string.format("%d KB RAM", bytes // 1024),
    string.format("%d KB model", info.weight_bytes // 1024),
    info.synthetic and "random model" or "stories260K",
  }
  draw(GREY)
  print(table.concat(lines, ", "))
end

run("Once upon a time", 200, 0.8)
