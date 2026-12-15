VS_CLI := $(shell \
	if [ -x /opt/homebrew/opt/vapoursynth/libexec/bin/vapoursynth ]; then \
		echo /opt/homebrew/opt/vapoursynth/libexec/bin/vapoursynth; \
	elif [ -x /usr/local/opt/vapoursynth/libexec/bin/vapoursynth ]; then \
		echo /usr/local/opt/vapoursynth/libexec/bin/vapoursynth; \
	else \
		command -v vapoursynth; \
	fi)
VS_INC := $(shell "$(VS_CLI)" get-include 2>/dev/null)

BUILD_DIR := build
TARGET := $(BUILD_DIR)/libvs_apple_memc.dylib
MPV_DIR ?= $(HOME)/.config/mpv

CXX := clang++
CXXFLAGS := -O3 -std=c++17 -fobjc-arc -fPIC -Wall -Wextra -Isrc -I"$(VS_INC)"
LDFLAGS := -shared -framework Foundation -framework Metal -framework CoreVideo -framework CoreMedia -weak_framework VideoToolbox

SRCS := src/plugin.mm src/backend_metal.mm src/backend_llfi.mm
OBJS := $(patsubst src/%.mm,$(BUILD_DIR)/%.o,$(SRCS))

.PHONY: all install uninstall clean

all: $(TARGET)

$(BUILD_DIR):
	@if [ -z "$(VS_INC)" ]; then \
		echo "Error: VapourSynth headers not found. Install VapourSynth (e.g. brew install vapoursynth) or set VS_INC." >&2; \
		exit 1; \
	fi
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.mm src/backends.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) $(LDFLAGS) -o $@
	codesign --force --sign - $@

install: $(TARGET)
	mkdir -p "$(MPV_DIR)/filters" "$(MPV_DIR)/scripts"
	rm -f "$(MPV_DIR)/filters/libvs_apple_memc.dylib"
	cp "$(TARGET)" "$(MPV_DIR)/filters/libvs_apple_memc.dylib"
	codesign --force --sign - "$(MPV_DIR)/filters/libvs_apple_memc.dylib"
	cp mpv/filters/apple-memc.vpy "$(MPV_DIR)/filters/apple-memc.vpy"
	cp mpv/scripts/apple-memc.lua "$(MPV_DIR)/scripts/apple-memc.lua"
	@echo "Installed to $(MPV_DIR). Add to $(MPV_DIR)/input.conf:"
	@echo "  M script-binding apple_memc/toggle"

uninstall:
	rm -f "$(MPV_DIR)/filters/libvs_apple_memc.dylib" \
	      "$(MPV_DIR)/filters/apple-memc.vpy" \
	      "$(MPV_DIR)/scripts/apple-memc.lua"

clean:
	rm -rf $(BUILD_DIR)
