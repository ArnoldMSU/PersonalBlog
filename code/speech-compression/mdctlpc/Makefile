# mdctlpc: the library, the command-line tool, the tests and the WebAssembly module.
#
#     make            # build/libmdctlpc.a, build/mdctlpc
#     make test       # round trips, threads, the container, lost frames
#     make wasm       # web/mdctlpc.wasm (needs Emscripten's emcc)
#
# The codec itself is the C port of the write-up's PyTorch code in ../call/codec.
CODEC   := ../call/codec
CC      ?= cc
CFLAGS  ?= -O2
CFLAGS  += -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Iinclude -Itools -I$(CODEC)
LDLIBS  := -lm -pthread

CODEC_SRC := $(addprefix $(CODEC)/,bits.c fft.c lpc.c envelope.c pulses.c post.c resample.c tables.c)
# codec_create() lives in codec.c with every family of the call demo; the library only
# needs pulses, so it brings its own (src/family.c).
LIB_SRC   := src/mdctlpc.c src/family.c $(CODEC_SRC)
LIB_OBJ   := $(patsubst %.c,build/obj/%.o,$(notdir $(LIB_SRC)))

vpath %.c src $(CODEC) tools tests

all: build/libmdctlpc.a build/mdctlpc

build/obj/%.o: %.c | build/obj
	$(CC) $(CFLAGS) -pthread -c $< -o $@

build/obj:
	mkdir -p $@

build/libmdctlpc.a: $(LIB_OBJ)
	$(AR) rcs $@ $^

build/mdctlpc: build/obj/mdctlpc_cli.o build/obj/wav.o build/libmdctlpc.a
	$(CC) $^ $(LDLIBS) -o $@

build/test_mdctlpc: build/obj/test_mdctlpc.o build/obj/wav.o build/libmdctlpc.a
	$(CC) $^ $(LDLIBS) -o $@

test: build/test_mdctlpc build/mdctlpc
	build/test_mdctlpc
	sh tests/cli_test.sh

WASM_FLAGS := -O3 -DMDCTLPC_NO_THREADS -Iinclude -I$(CODEC) --no-entry -sSTANDALONE_WASM \
              -sFILESYSTEM=0 -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=16777216 -sSTACK_SIZE=1048576

wasm: web/mdctlpc.wasm

web/mdctlpc.wasm: wasm/exports.c $(LIB_SRC) include/mdctlpc.h
	emcc $(WASM_FLAGS) wasm/exports.c $(LIB_SRC) -o $@
	@echo "built $@ ($$(wc -c <$@) bytes)"

clean:
	rm -rf build

.PHONY: all test wasm clean
