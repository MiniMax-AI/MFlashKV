obj-m += mflashkv_target.o
TRANSPORT ?= verbs
OFED ?= /usr/src/ofa_kernel/default
MUSA ?= /usr/local/musa
KERNEL_ARCH ?= $(shell uname -m | sed -e s/x86_64/x86/ -e s/aarch64/arm64/)
KDIR ?= /lib/modules/$(shell uname -r)/build
ifneq ($(TRANSPORT),verbs)
$(error target_musa supports only TRANSPORT=verbs)
endif
ifneq ($(strip $(OFED)),)
NOSTDINC_FLAGS += -I$(OFED)/include -I$(OFED)/include/uapi -include $(OFED)/include/linux/compat-2.6.h
KBUILD_EXTRA_SYMBOLS := $(OFED)/Module.symvers
endif
ccflags-y += -I$(src)/../include
all:
	$(MAKE) -C $(KDIR) ARCH=$(KERNEL_ARCH) M=$(CURDIR) modules
	$(CC) -std=gnu11 -O2 -Wall -Wextra -I../include target_ctl.c -o target_ctl
hbm: all target_hbm
target_hbm: target_hbm.c local_uapi.h ../include/mflashkv/target_uapi.h
	$(CC) -std=gnu11 -O2 -Wall -Wextra -I../include -I$(MUSA)/include $< -L$(MUSA)/lib -L$(MUSA)/lib64 -lmusa -o $@
clean:
	$(MAKE) -C $(KDIR) ARCH=$(KERNEL_ARCH) M=$(CURDIR) clean
	rm -f target_ctl target_hbm
