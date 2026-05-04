
# Makefile for convd_hybrid.c — 2D convolution with OpenMP and MPI

CC       = mpicc
CFLAGS   = -O3 -fopenmp
LDFLAGS  = -lm
TARGET   = convd
SRC      = convd_hybrid.c

# Optional debug build
DEBUG_CFLAGS = -g -Wall -fopenmp

.PHONY: all clean debug

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

debug:
	$(CC) $(DEBUG_CFLAGS) $(SRC) -o $(TARGET)_debug $(LDFLAGS)

clean:
	rm -f $(TARGET) $(TARGET)_debug

run: $(TARGET)
	mpirun -np 4 ./$(TARGET) -H 1000 -W 1000 -kH 3 -kW 3 -sH 1 -sW 1
