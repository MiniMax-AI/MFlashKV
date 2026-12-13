ROOT := ../..
CC ?= gcc
CFLAGS ?= -O2 -g
override CFLAGS += -std=gnu11 -Wall -Wextra -pthread -I$(ROOT)/include
LDLIBS += -lefa -libverbs -lpthread

mflashkv_efa_target: mflashkv_efa_target.c $(ROOT)/include/mflashkv/target_uapi.h $(ROOT)/include/mflashkv/efa_uapi.h Makefile
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
clean:
	$(RM) mflashkv_efa_target
