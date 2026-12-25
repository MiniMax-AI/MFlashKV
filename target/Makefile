obj-m += mflashkv_target.o
TRANSPORT ?= verbs
OFED ?= /usr/src/ofa_kernel/default
CUDA ?= /usr/local/cuda
MUSA ?= /usr/local/musa
KERNEL_ARCH ?= $(shell uname -m | sed -e s/x86_64/x86/ -e s/aarch64/arm64/)
KDIR ?= /lib/modules/$(shell uname -r)/build
ifeq ($(TRANSPORT),verbs)
ccflags-y += -DMFLASHKV_TARGET_LOCAL -DMFLASHKV_TARGET_VERBS
HBM_PROBE_FLAGS := -DMFLASHKV_TARGET_VERBS -libverbs
ifneq ($(strip $(OFED)),)
NOSTDINC_FLAGS += -I$(OFED)/include -I$(OFED)/include/uapi -include $(OFED)/include/linux/compat-2.6.h
KBUILD_EXTRA_SYMBOLS := $(OFED)/Module.symvers
endif
else ifeq ($(TRANSPORT),urma)
ccflags-y += -DMFLASHKV_TARGET_URMA
else ifeq ($(TRANSPORT),local)
ccflags-y += -DMFLASHKV_TARGET_LOCAL
else
$(error TRANSPORT must be verbs, urma or local)
endif
ccflags-y += -I$(src)/../include
clean-files += nvme_queue.generated.h
ifeq ($(SHARED),1)
ifeq ($(TRANSPORT),urma)
$(error SHARED=1 requires a CUDA target)
endif
ccflags-y += -DMFLASHKV_SHARED
endif
all:
ifeq ($(SHARED),1)
	@test "$$(uname -r)" = "$$(cat $(KDIR)/include/config/kernel.release)" || { echo "Shared requires headers for the running kernel"; exit 1; }
	@bpftool btf dump file /sys/kernel/btf/nvme format c | sed -n \
		-e '/^enum nvme_ctrl_state {/,/^};/p' \
		-e '/^struct nvme_ctrl {/,/\*admin_q;/{s/\*admin_q;/&\n};/;p;}' \
		-e '/^struct nvme_queue {/,/^};/p' > nvme_queue.generated.h
	@test -s nvme_queue.generated.h || { echo "Shared needs bpftool and BTF for the loaded nvme driver"; exit 1; }
endif
	$(MAKE) -C $(KDIR) ARCH=$(KERNEL_ARCH) M=$(CURDIR) modules
	$(CC) -std=gnu11 -O2 -Wall -Wextra -I../include target_ctl.c -o target_ctl
hbm: all target_hbm
hbm-musa: all target_hbm_musa
.PHONY: target_hbm target_hbm_musa
target_hbm: target_hbm.c ../include/mflashkv/local_uapi.h ../include/mflashkv/target_uapi.h
	$(CC) -std=gnu11 -O2 -Wall -Wextra -I../include -I$(CUDA)/include $< -L$(CUDA)/lib64/stubs -lcuda -o $@
target_hbm_musa: target_hbm_musa.c ../include/mflashkv/local_uapi.h ../include/mflashkv/target_uapi.h
	$(CC) -std=gnu11 -O2 -Wall -Wextra -I../include -I$(MUSA)/include $< -L$(MUSA)/lib -Wl,-rpath,$(MUSA)/lib -lmusart -lmusa $(HBM_PROBE_FLAGS) -o $@
clean:
	$(MAKE) -C $(KDIR) ARCH=$(KERNEL_ARCH) M=$(CURDIR) clean
	rm -f target_ctl target_hbm target_hbm_musa
