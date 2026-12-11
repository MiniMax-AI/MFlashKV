BUILD ?= ../build/tests
CXXFLAGS ?= -O2 -Wall -Wextra
suites := nvme queue_host queue_protocol

.PHONY: test $(suites)
test: $(suites)

nvme: include/mflashkv/nvme_test.cc
queue_host: src/ascend/queue_host_test.cc ../src/ascend/queue_host.cc
queue_protocol: src/ascend/queue_protocol_test.cc ../src/ascend/queue_host.cc

$(suites): | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -UNDEBUG -I../include -I../src/ascend $^ $(LDFLAGS) -o "$(BUILD)/$@"
	"$(BUILD)/$@"

$(BUILD):
	mkdir -p "$@"
