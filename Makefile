CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wno-sign-compare
INCLUDES = -I.

BIN_DIR = build
RES_DIR = results

BENCH_BIN = $(BIN_DIR)/run_all
TEST_GRAD = $(BIN_DIR)/test_gradients
TEST_ALGO = $(BIN_DIR)/test_algos

.PHONY: all bench test plots clean

all: $(BENCH_BIN) $(TEST_GRAD) $(TEST_ALGO)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BENCH_BIN): benchmarks/run_all.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

$(TEST_GRAD): tests/test_gradients.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

$(TEST_ALGO): tests/test_algos.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

test: $(TEST_GRAD) $(TEST_ALGO)
	./$(TEST_GRAD)
	./$(TEST_ALGO)

plots: bench
	python3 visualisation/plot_trajectories.py
	python3 visualisation/plot_scaling.py
	python3 visualisation/plot_sensitivity.py

clean:
	rm -rf $(BIN_DIR) $(RES_DIR)
