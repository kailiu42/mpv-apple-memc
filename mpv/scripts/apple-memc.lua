local mp = require("mp")
local msg = require("mp.msg")
local options = require("mp.options")

local opts = {
    backend = "auto",           -- auto | llfi | metal
    buffered_frames = 12,
    concurrent_frames = 2,
    disable_interpolation = true, -- disable mpv temporal interpolation when Metal outputs 60fps
}
options.read_options(opts, "apple_memc")

local LABEL = "apple_memc"
local VS_CANDIDATES = {
    "/opt/homebrew/opt/vapoursynth/libexec/bin/vapoursynth",
    "/usr/local/opt/vapoursynth/libexec/bin/vapoursynth",
    "vapoursynth",
}

local saved_hwdec = nil
local saved_interp = nil
local env_initialized = false

local function set_env(key, value, overwrite)
    local ok_ffi, ffi = pcall(require, "ffi")
    if not ok_ffi then
        msg.error("LuaJIT FFI unavailable; cannot set " .. key)
        return false
    end
    pcall(ffi.cdef, "int setenv(const char *name, const char *value, int overwrite);")
    return ffi.C.setenv(key, value, overwrite and 1 or 0) == 0
end

local function ensure_vsscript_env()
    if env_initialized or os.getenv("VSSCRIPT_PATH") then
        env_initialized = true
        return true
    end

    for _, bin in ipairs(VS_CANDIDATES) do
        local res = mp.command_native({
            name = "subprocess",
            args = { bin, "get-vsscript" },
            capture_stdout = true,
            playback_only = false,
        })
        if res and res.status == 0 and res.stdout then
            local path = res.stdout:gsub("^%s+", ""):gsub("%s+$", "")
            if path ~= "" then
                if set_env("VSSCRIPT_PATH", path, false) then
                    msg.info("Set VSSCRIPT_PATH=" .. path)
                    env_initialized = true
                    return true
                end
            end
        end
    end

    msg.error("Failed to locate libvsscript.dylib via vapoursynth CLI")
    return false
end

local function has_filter()
    local vfs = mp.get_property_native("vf") or {}
    for _, vf in ipairs(vfs) do
        if vf.label == LABEL then
            return true
        end
    end
    return false
end

local function restore_properties()
    if saved_hwdec then
        mp.set_property("hwdec", saved_hwdec)
        saved_hwdec = nil
    end
    if saved_interp ~= nil then
        mp.set_property_bool("interpolation", saved_interp)
        saved_interp = nil
    end
end

local function toggle_memc()
    if has_filter() then
        mp.commandv("vf", "remove", "@" .. LABEL)
        restore_properties()
        mp.osd_message("Apple MEMC: Off", 2)
        return
    end

    local w = mp.get_property_number("width", 0)
    local h = mp.get_property_number("height", 0)
    local fps = mp.get_property_number("container-fps", 0)

    if fps >= 50 then
        mp.osd_message("Apple MEMC: Skipped (source already >= 50fps)", 2.5)
        return
    end

    if not ensure_vsscript_env() then
        mp.osd_message("Apple MEMC: Cannot locate libvsscript.dylib", 3)
        return
    end

    local backend = (opts.backend or "auto"):lower()
    if backend ~= "auto" and backend ~= "llfi" and backend ~= "metal" then
        backend = "auto"
    end
    set_env("APPLE_MEMC_BACKEND", backend, true)

    local is_1080p = (w <= 1920 and h <= 1080 and (w * h) <= 2073600)
    local expect_llfi = (backend == "llfi") or (backend == "auto" and is_1080p)

    local cur_hwdec = mp.get_property("hwdec", "auto")
    if cur_hwdec ~= "auto-copy" and cur_hwdec ~= "videotoolbox-copy" then
        saved_hwdec = cur_hwdec
        mp.set_property("hwdec", "auto-copy")
    end

    if opts.disable_interpolation and not expect_llfi then
        local cur_interp = mp.get_property_bool("interpolation", false)
        if cur_interp then
            saved_interp = true
            mp.set_property_bool("interpolation", false)
        end
    end

    local vf_spec = string.format(
        "@%s:vapoursynth=~~/filters/apple-memc.vpy:buffered-frames=%d:concurrent-frames=%d",
        LABEL, opts.buffered_frames, opts.concurrent_frames
    )

    local ok = mp.commandv("vf", "add", vf_spec)
    if not ok then
        restore_properties()
        mp.osd_message("Apple MEMC: Failed to start (check console)", 3)
        return
    end

    if backend == "metal" then
        mp.osd_message("Apple MEMC: On (Metal -> 60fps)", 2.5)
    elseif backend == "llfi" then
        mp.osd_message(string.format("Apple MEMC: On (VideoToolbox LLFI 2x -> %.1ffps)", fps * 2), 2.5)
    elseif is_1080p then
        mp.osd_message("Apple MEMC: On (Auto: LLFI / Metal)", 2.5)
    else
        mp.osd_message("Apple MEMC: On (Metal 4K -> 60fps)", 2.5)
    end
end

mp.add_key_binding(nil, "toggle", toggle_memc)
