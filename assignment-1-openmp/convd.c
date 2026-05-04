#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <time.h>
#include <unistd.h>
#include <sys/sysinfo.h>
#include <errno.h>

// Get available system memory in bytes
size_t get_available_memory() {
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        // Use 70% of available RAM to be safe
        size_t available = info.freeram + info.bufferram;
        return (size_t)(available * 0.7);
    }
    // Fallback to 8GB if we can't determine
    return 8ULL * 1024 * 1024 * 1024;
}

// Calculate optimal chunk size based on available memory
int calculate_chunk_rows(int W, int kH, size_t available_mem) {
    // Memory needed per row: input row + output row + overlap buffer
    size_t bytes_per_row = W * sizeof(float) * 2;
    size_t overlap_bytes = (kH / 2) * W * sizeof(float);
    
    size_t usable_mem = available_mem - overlap_bytes - (100 * 1024 * 1024); // Leave 100MB buffer
    int chunk_rows = usable_mem / bytes_per_row;

    if (chunk_rows < kH) chunk_rows = kH;  // Minimum is kernel height as we need at least these many rows for computation
    
    return chunk_rows;
}

// Try to allocate buffers for the chunk_size
typedef struct {
    float *input_chunk;
    float *output_chunk;
    float *overlap_buffer;
    int chunk_rows;
    int success;
} ChunkBuffers;

ChunkBuffers allocate_chunk_buffers(int initial_chunk_rows, int W, int kH) {
    ChunkBuffers buffers = {NULL, NULL, NULL, initial_chunk_rows, 0};
    int min_chunk_rows = kH;  // Minimum viable chunk size
    
    while (buffers.chunk_rows >= min_chunk_rows) {
        // Calculate memory needed
        size_t input_size = (size_t)buffers.chunk_rows * W * sizeof(float);
        size_t output_size = (size_t)buffers.chunk_rows * W * sizeof(float);
        size_t overlap_size = (size_t)(kH / 2) * W * sizeof(float);
        
        printf("Attempting to allocate chunks of %d rows (%.2f MB total)...\n", 
               buffers.chunk_rows, 
               (input_size + output_size + overlap_size) / (1024.0 * 1024.0));
        
        // Try to allocate all buffers
        buffers.input_chunk = aligned_alloc(64, input_size);
        if (!buffers.input_chunk) {
            // Allocation failed, then we half the chunk_rows and do repeatedly unless it is less than kH
            buffers.chunk_rows /= 2;
            continue;
        }
        
        buffers.output_chunk = aligned_alloc(64, output_size); //Aligned_alloc used instead of malloc for cache alignment
        if (!buffers.output_chunk) {
            free(buffers.input_chunk);
            buffers.input_chunk = NULL;
            buffers.chunk_rows /= 2;
            continue;
        }
        
        buffers.overlap_buffer = aligned_alloc(64, overlap_size);
        if (!buffers.overlap_buffer) {
            free(buffers.input_chunk);
            free(buffers.output_chunk);
            buffers.input_chunk = NULL;
            buffers.output_chunk = NULL;
            buffers.chunk_rows /= 2;
            continue;
        }
        
        // All allocations successful
        buffers.success = 1;
        printf("Successfully allocated chunks of %d rows\n", buffers.chunk_rows);
        break;
    }
    
    if (!buffers.success) {
        fprintf(stderr, "Failed to allocate minimum chunk size\n");
    }
    
    return buffers;
}

// Free chunk buffers
void free_chunk_buffers(ChunkBuffers *buffers) {
    if (buffers->input_chunk) free(buffers->input_chunk);
    if (buffers->output_chunk) free(buffers->output_chunk);
    if (buffers->overlap_buffer) free(buffers->overlap_buffer);
    buffers->input_chunk = NULL;
    buffers->output_chunk = NULL;
    buffers->overlap_buffer = NULL;
}

// file reading
typedef struct {
    FILE *fp;
    int H, W;
    int current_row;
    float *buffer;
    int buffer_size;
} FileReader;

FileReader* init_file_reader(const char *filename, int *H, int *W) {
    FileReader *reader = calloc(1, sizeof(FileReader));
    reader->fp = fopen(filename, "r");
    if (!reader->fp) {
        free(reader);
        return NULL;
    }
    
    // Read dimensions
    if (fscanf(reader->fp, "%d %d", H, W) != 2) {
        fclose(reader->fp);
        free(reader);
        return NULL;
    }
    
    reader->H = *H;
    reader->W = *W;
    reader->current_row = 0;
    return reader;
}

// read a chunk of rows from file
void read_chunk(FileReader *reader, float *chunk, int num_rows) {
    for (int i = 0; i < num_rows && reader->current_row < reader->H; i++) {
        for (int j = 0; j < reader->W; j++) {
            if (fscanf(reader->fp, "%f", &chunk[i * reader->W + j]) != 1) {
                chunk[i * reader->W + j] = 0.0f;
            }
        }
        reader->current_row++;
    }
    
    // Fill remaining with zeros if we've reached end for the padding purposes
    for (int i = reader->current_row - (reader->current_row - num_rows); i < num_rows; i++) {
        for (int j = 0; j < reader->W; j++) {
            chunk[i * reader->W + j] = 0.0f;
        }
    }
}

// Close file reader
void close_file_reader(FileReader *reader) {
    if (reader) {
        if (reader->fp) fclose(reader->fp);
        
        free(reader);
    }
}

// file writing
typedef struct {
    FILE *fp;
    char *buffer;
    size_t buffer_size;
    size_t buffer_pos;
} FileWriter;

FileWriter* init_file_writer(const char *filename, int H, int W) {
    FileWriter *writer = calloc(1, sizeof(FileWriter));
    writer->fp = fopen(filename, "w");
    if (!writer->fp) {
        free(writer);
        return NULL;
    }
    

    fprintf(writer->fp, "%d %d\n", H, W);
    
    writer->buffer_size = 4 * 1024 * 1024;  // 4MB write buffer
    writer->buffer = malloc(writer->buffer_size);
    writer->buffer_pos = 0;
    
    return writer;
}

// Write a row to file
// Write rows to the buffer, and if buffer fills up, it flushes to the output file
void write_row(FileWriter *writer, float *row, int W) {
    char temp[32];
    
    for (int j = 0; j < W; j++) {
        int len = snprintf(temp, sizeof(temp), "%f ", row[j]);
        
        // Flush buffer if needed
        if (writer->buffer_pos + len + 2 >= writer->buffer_size) {
            fwrite(writer->buffer, 1, writer->buffer_pos, writer->fp);
            writer->buffer_pos = 0;
        }
        
        memcpy(writer->buffer + writer->buffer_pos, temp, len);
        writer->buffer_pos += len;
    }
    
    writer->buffer[writer->buffer_pos++] = '\n';
}

// Flush and close writer
void close_file_writer(FileWriter *writer) {
    if (writer) {
        if (writer->buffer_pos > 0) {
            fwrite(writer->buffer, 1, writer->buffer_pos, writer->fp);
        }
        if (writer->fp) fclose(writer->fp);
        if (writer->buffer) free(writer->buffer);
        free(writer);
    }
}

// Generate random data for a chunk
//Unlike genrating and pushiing complete matrix to the data, 
// it is generated in chunks, discarded, and then next chunk generated
void generate_random_chunk(float *chunk, int rows, int cols, unsigned int *seed) {
    size_t total_elements = (size_t)rows * cols;
    
    #pragma omp parallel
    {
        unsigned int local_seed = *seed + omp_get_thread_num();
        #pragma omp for schedule(static)
        for (size_t i = 0; i < total_elements; i++) {
            chunk[i] = (float)rand_r(&local_seed) / RAND_MAX;
        }
    }
}

// Load kernel
// No using chunks coz of insignificantly small size
float* load_kernel(const char *filename, int *kH, int *kW) {
    FILE *fp = fopen(filename, "r");
    if (!fp) return NULL;
    
    fscanf(fp, "%d %d", kH, kW);
    
    float *kernel = aligned_alloc(64, (*kH) * (*kW) * sizeof(float));
    if (!kernel) {
        fclose(fp);
        return NULL;
    }
    
    for (int i = 0; i < (*kH) * (*kW); i++) {
        if (fscanf(fp, "%f", &kernel[i]) != 1) {
            kernel[i] = 0.0f;
        }
    }
    
    fclose(fp);
    return kernel;
}

// Generate random kernel
//NO chunks here as wel
float* generate_random_kernel(int kH, int kW) {
    float *kernel = aligned_alloc(64, kH * kW * sizeof(float));
    if (!kernel) return NULL;
    
    unsigned int seed = time(NULL);
    for (int i = 0; i < kH * kW; i++) {
        kernel[i] = (float)rand_r(&seed) / RAND_MAX;
    }
    
    return kernel;
}

// Perform convolution on a chunk
// Same padding applied
void convolve_chunk(float *input_chunk, float *output_chunk, float *kernel,
                   int chunk_rows, int W, int kH, int kW,
                   int global_start_row, int H,
                   float *overlap_buffer, int has_prev_chunk) {
    
    int padH = kH / 2;
    int padW = kW / 2;
    
    #pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for (int local_i = 0; local_i < chunk_rows; local_i++) {
        
        
        for (int j = 0; j < W; j++) {
            int global_i = global_start_row + local_i;
        if (global_i >= H) continue;
        
        size_t row_offset = (size_t)local_i * W;
            float sum = 0.0f;
            
            // Apply convolution kernel
            // We could use simd here, but coz of small loops (kH and kW), overhead costs dominate
            for (int m = 0; m < kH; m++) {
                for (int n = 0; n < kW; n++) {
                    int in_row_global = global_i - padH + m;
                    int in_col = j - padW + n;
                    
                    // Check column bounds and row bounds
                    if (in_col < 0 || in_col >= W) continue;
                    if (in_row_global < 0 || in_row_global >= H) {
                        continue;
                    } else if (in_row_global < global_start_row && has_prev_chunk) {
                        // Read from overlap buffer
                        int overlap_idx = in_row_global - (global_start_row - padH);
                        if (overlap_idx >= 0 && overlap_idx < padH) {
                            size_t idx = (size_t)overlap_idx * W + in_col;
                            sum += overlap_buffer[idx] * kernel[m * kW + n];
                        }
                    } else if (in_row_global >= global_start_row && 
                              in_row_global < global_start_row + chunk_rows) {
                        // Read from current chunk
                        int local_row = in_row_global - global_start_row;
                        size_t idx = (size_t)local_row * W + in_col;
                        sum += input_chunk[idx] * kernel[m * kW + n];
                    }
                }
            }
            
            output_chunk[row_offset + j] = sum;
        }
    }
}

// Save overlap rows for next chunk with bounds checking
void save_overlap(float *chunk, float *overlap, int chunk_rows, int W, int kH) {
    int padH = kH / 2;
    int start_row = chunk_rows - padH;
    
    if (start_row >= 0) {
        size_t copy_size = (size_t)padH * W * sizeof(float);
        size_t offset = (size_t)start_row * W;
        memcpy(overlap, &chunk[offset], copy_size);
    }
}

int main(int argc, char *argv[]) {
    char *f_file = NULL, *g_file = NULL, *o_file = NULL;
    int H = 0, W = 0, kH = 0, kW = 0;
    float *kernel = NULL;
    unsigned int seed = time(NULL);
    
    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-f") == 0 && i+1 < argc) {
            f_file = argv[++i];
        } else if (strcmp(argv[i], "-g") == 0 && i+1 < argc) {
            g_file = argv[++i];
        } else if (strcmp(argv[i], "-o") == 0 && i+1 < argc) {
            o_file = argv[++i];
        } else if (strcmp(argv[i], "-H") == 0 && i+1 < argc) {
            H = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-W") == 0 && i+1 < argc) {
            W = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-kH") == 0 && i+1 < argc) {
            kH = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-kW") == 0 && i+1 < argc) {
            kW = atoi(argv[++i]);
        }
    }
    
    // Determine input dimensions
    FileReader *reader = NULL;
    if (f_file) {
        reader = init_file_reader(f_file, &H, &W);
        if (!reader) {
            fprintf(stderr, "Error reading input file\n");
            return 1;
        }
    } else if (H <= 0 || W <= 0) {
        fprintf(stderr, "Error: Need either -f file or -H and -W dimensions\n");
        return 1;
    }
    
    // Load or generate kernel
    if (g_file) {
        kernel = load_kernel(g_file, &kH, &kW);
        if (!kernel) {
            fprintf(stderr, "Error reading kernel file\n");
            if (reader) close_file_reader(reader);
            return 1;
        }
    } else if (kH > 0 && kW > 0) {
        kernel = generate_random_kernel(kH, kW);
        if (!kernel) {
            fprintf(stderr, "Error generating kernel\n");
            if (reader) close_file_reader(reader);
            return 1;
        }
    } else {
        fprintf(stderr, "Error: Need either -g file or -kH and -kW dimensions\n");
        if (reader) close_file_reader(reader);
        return 1;
    }
    
    size_t available_mem = get_available_memory();
    int initial_chunk_rows = calculate_chunk_rows(W, kH, available_mem);

    if (initial_chunk_rows > H) initial_chunk_rows = H; // to prevent extra allocation
    
    printf("Matrix size: %d x %d\n", H, W);
    printf("Kernel size: %d x %d\n", kH, kW);
    printf("Available memory: %.2f GB\n", available_mem / (1024.0 * 1024.0 * 1024.0));
    printf("Threads: %d\n", omp_get_max_threads());
    
    // Allocate buffers with adaptive sizing
    ChunkBuffers buffers = allocate_chunk_buffers(initial_chunk_rows, W, kH);
    
    if (!buffers.success) {
        fprintf(stderr, "Error: Unable to allocate memory for processing\n");
        fprintf(stderr, "Matrix dimensions may be too large for available memory\n");
        free(kernel);
        if (reader) close_file_reader(reader);
        return 1;
    }
    
    printf("Using chunk size: %d rows (%.2f MB per chunk)\n", 
           buffers.chunk_rows, 
           ((size_t)buffers.chunk_rows * W * sizeof(float) * 2) / (1024.0 * 1024.0));
    
    // Initialize output writer if needed
    FileWriter *writer = NULL;
    if (o_file) {
        writer = init_file_writer(o_file, H, W);
        if (!writer) {
            fprintf(stderr, "Error creating output file\n");
            free(kernel);
            free_chunk_buffers(&buffers);
            if (reader) close_file_reader(reader);
            return 1;
        }
    }
    
    double total_time = 0.0;
    
    // Process matrix in chunks
    int chunks_processed = 0;
    int rows_processed = 0;
    
    while (rows_processed < H) {
        int current_chunk_rows = buffers.chunk_rows;
        if (rows_processed + current_chunk_rows > H) {
            current_chunk_rows = H - rows_processed;
        }
        
        // Read or generate input chunk
        if (reader) {
            read_chunk(reader, buffers.input_chunk, current_chunk_rows);
        } else {
            generate_random_chunk(buffers.input_chunk, current_chunk_rows, W, &seed);
        }
        
        // Perform convolution on this chunk
        double start_time = omp_get_wtime();
        convolve_chunk(buffers.input_chunk, buffers.output_chunk, kernel,
                      current_chunk_rows, W, kH, kW,
                      rows_processed, H,
                      buffers.overlap_buffer, chunks_processed > 0);
        total_time += omp_get_wtime() - start_time; // time of a chunk convolution added to total_time
        // Save overlap for next chunk (if not last chunk)
        if (rows_processed + current_chunk_rows < H) {
            save_overlap(buffers.input_chunk, buffers.overlap_buffer, current_chunk_rows, W, kH);
        }
        
        // Write output if requested
        if (writer) {
            for (int i = 0; i < current_chunk_rows; i++) {
                write_row(writer, &buffers.output_chunk[(size_t)i * W], W);
            }
        }
        
        rows_processed += current_chunk_rows;
        chunks_processed++;
        
        // Progress indicator for large matrices
        // Helps to know just i case a progeam crashes , how far it reached

        if (chunks_processed % 10 == 0 || rows_processed == H) {
            printf("Progress: %d/%d rows processed\n", rows_processed, H);
        }
    }
    
    
    // Report performance
    printf("\nProcessing complete!\n");
    printf("Total chunks: %d\n", chunks_processed);
    printf("Convolution time: %.6f seconds\n", total_time);
    

    
    // Cleanup
    free(kernel);
    free_chunk_buffers(&buffers);
    if (reader) close_file_reader(reader);
    if (writer) close_file_writer(writer);
    
    return 0;
}







// //Serial Implementation:
// // STUDENT NUMBER : 24333718
// // STUDENT NAME : SUKHMAN SINGH DHILLON

// #define _GNU_SOURCE
// #include <stdio.h>
// #include <stdlib.h>
// #include <string.h>
// #include <time.h>
// #include <unistd.h>
// #include <sys/sysinfo.h>
// include <sys/time.h>
// #include <errno.h>

// // Get available system memory in bytes
// size_t get_available_memory() {
//     struct sysinfo info;
//     if (sysinfo(&info) == 0) {
//         // Use 70% of available RAM to be safe
//         size_t available = info.freeram + info.bufferram;
//         return (size_t)(available * 0.7);
//     }
//     // Fallback to 8GB if we can't determine
//     return 8ULL * 1024 * 1024 * 1024;
// }

// // Calculate optimal chunk size based on available memory
// int calculate_chunk_rows(int W, int kH, size_t available_mem) {
//     // Memory needed per row: input row + output row + overlap buffer
//     size_t bytes_per_row = W * sizeof(float) * 2;
//     size_t overlap_bytes = (kH / 2) * W * sizeof(float);
    
//     size_t usable_mem = available_mem - overlap_bytes - (100 * 1024 * 1024); // Leave 100MB buffer
//     int chunk_rows = usable_mem / bytes_per_row;

//     if (chunk_rows < kH) chunk_rows = kH;  // Minimum is kernel height as we need at least these many rows for computation
    
//     return chunk_rows;
// }

// // Try to allocate buffers for the chunk_size
// typedef struct {
//     float *input_chunk;
//     float *output_chunk;
//     float *overlap_buffer;
//     int chunk_rows;
//     int success;
// } ChunkBuffers;

// ChunkBuffers allocate_chunk_buffers(int initial_chunk_rows, int W, int kH) {
//     ChunkBuffers buffers = {NULL, NULL, NULL, initial_chunk_rows, 0};
//     int min_chunk_rows = kH;  // Minimum viable chunk size
    
//     while (buffers.chunk_rows >= min_chunk_rows) {
//         // Calculate memory needed
//         size_t input_size = (size_t)buffers.chunk_rows * W * sizeof(float);
//         size_t output_size = (size_t)buffers.chunk_rows * W * sizeof(float);
//         size_t overlap_size = (size_t)(kH / 2) * W * sizeof(float);
        
//         printf("Attempting to allocate chunks of %d rows (%.2f MB total)...\n", 
//                buffers.chunk_rows, 
//                (input_size + output_size + overlap_size) / (1024.0 * 1024.0));
        
//         // Try to allocate all buffers
//         buffers.input_chunk = aligned_alloc(64, input_size);
//         if (!buffers.input_chunk) {
//             // Allocation failed, then we half the chunk_rows and do repeatedly unless it is less than kH
//             buffers.chunk_rows /= 2;
//             continue;
//         }
        
//         buffers.output_chunk = aligned_alloc(64, output_size); //Aligned_alloc used instead of malloc for cache alignment
//         if (!buffers.output_chunk) {
//             free(buffers.input_chunk);
//             buffers.input_chunk = NULL;
//             buffers.chunk_rows /= 2;
//             continue;
//         }
        
//         buffers.overlap_buffer = aligned_alloc(64, overlap_size);
//         if (!buffers.overlap_buffer) {
//             free(buffers.input_chunk);
//             free(buffers.output_chunk);
//             buffers.input_chunk = NULL;
//             buffers.output_chunk = NULL;
//             buffers.chunk_rows /= 2;
//             continue;
//         }
        
//         // All allocations successful
//         buffers.success = 1;
//         printf("Successfully allocated chunks of %d rows\n", buffers.chunk_rows);
//         break;
//     }
    
//     if (!buffers.success) {
//         fprintf(stderr, "Failed to allocate minimum chunk size\n");
//     }
    
//     return buffers;
// }

// // Free chunk buffers
// void free_chunk_buffers(ChunkBuffers *buffers) {
//     if (buffers->input_chunk) free(buffers->input_chunk);
//     if (buffers->output_chunk) free(buffers->output_chunk);
//     if (buffers->overlap_buffer) free(buffers->overlap_buffer);
//     buffers->input_chunk = NULL;
//     buffers->output_chunk = NULL;
//     buffers->overlap_buffer = NULL;
// }

// // file reading
// typedef struct {
//     FILE *fp;
//     int H, W;
//     int current_row;
//     float *buffer;
//     int buffer_size;
// } FileReader;

// FileReader* init_file_reader(const char *filename, int *H, int *W) {
//     FileReader *reader = calloc(1, sizeof(FileReader));
//     reader->fp = fopen(filename, "r");
//     if (!reader->fp) {
//         free(reader);
//         return NULL;
//     }
    
//     // Read dimensions
//     if (fscanf(reader->fp, "%d %d", H, W) != 2) {
//         fclose(reader->fp);
//         free(reader);
//         return NULL;
//     }
    
//     reader->H = *H;
//     reader->W = *W;
//     reader->current_row = 0;
//     return reader;
// }

// // read a chunk of rows from file
// void read_chunk(FileReader *reader, float *chunk, int num_rows) {
//     for (int i = 0; i < num_rows && reader->current_row < reader->H; i++) {
//         for (int j = 0; j < reader->W; j++) {
//             if (fscanf(reader->fp, "%f", &chunk[i * reader->W + j]) != 1) {
//                 chunk[i * reader->W + j] = 0.0f;
//             }
//         }
//         reader->current_row++;
//     }
    
//     // Fill remaining with zeros if we've reached end for the padding purposes
//     for (int i = reader->current_row - (reader->current_row - num_rows); i < num_rows; i++) {
//         for (int j = 0; j < reader->W; j++) {
//             chunk[i * reader->W + j] = 0.0f;
//         }
//     }
// }

// // Close file reader
// void close_file_reader(FileReader *reader) {
//     if (reader) {
//         if (reader->fp) fclose(reader->fp);
        
//         free(reader);
//     }
// }

// // file writing
// typedef struct {
//     FILE *fp;
//     char *buffer;
//     size_t buffer_size;
//     size_t buffer_pos;
// } FileWriter;

// FileWriter* init_file_writer(const char *filename, int H, int W) {
//     FileWriter *writer = calloc(1, sizeof(FileWriter));
//     writer->fp = fopen(filename, "w");
//     if (!writer->fp) {
//         free(writer);
//         return NULL;
//     }
    

//     fprintf(writer->fp, "%d %d\n", H, W);
    
//     writer->buffer_size = 4 * 1024 * 1024;  // 4MB write buffer
//     writer->buffer = malloc(writer->buffer_size);
//     writer->buffer_pos = 0;
    
//     return writer;
// }

// // Write a row to file
// // Write rows to the buffer, and if buffer fills up, it flushes to the output file
// void write_row(FileWriter *writer, float *row, int W) {
//     char temp[32];
    
//     for (int j = 0; j < W; j++) {
//         int len = snprintf(temp, sizeof(temp), "%f ", row[j]);
        
//         // Flush buffer if needed
//         if (writer->buffer_pos + len + 2 >= writer->buffer_size) {
//             fwrite(writer->buffer, 1, writer->buffer_pos, writer->fp);
//             writer->buffer_pos = 0;
//         }
        
//         memcpy(writer->buffer + writer->buffer_pos, temp, len);
//         writer->buffer_pos += len;
//     }
    
//     writer->buffer[writer->buffer_pos++] = '\n';
// }

// // Flush and close writer
// void close_file_writer(FileWriter *writer) {
//     if (writer) {
//         if (writer->buffer_pos > 0) {
//             fwrite(writer->buffer, 1, writer->buffer_pos, writer->fp);
//         }
//         if (writer->fp) fclose(writer->fp);
//         if (writer->buffer) free(writer->buffer);
//         free(writer);
//     }
// }

// // Generate random data for a chunk
// //Unlike genrating and pushiing complete matrix to the data, 
// // it is generated in chunks, discarded, and then next chunk generated
// void generate_random_chunk(float *chunk, int rows, int cols, unsigned int *seed) {
//     size_t total_elements = (size_t)rows * cols;
    
//     {
//         unsigned int local_seed = *seed;
//         for (size_t i = 0; i < total_elements; i++) {
//             chunk[i] = (float)rand_r(&local_seed) / RAND_MAX;
//         }
//     }
// }

// // Load kernel
// // No using chunks coz of insignificantly small size
// float* load_kernel(const char *filename, int *kH, int *kW) {
//     FILE *fp = fopen(filename, "r");
//     if (!fp) return NULL;
    
//     fscanf(fp, "%d %d", kH, kW);
    
//     float *kernel = aligned_alloc(64, (*kH) * (*kW) * sizeof(float));
//     if (!kernel) {
//         fclose(fp);
//         return NULL;
//     }
    
//     for (int i = 0; i < (*kH) * (*kW); i++) {
//         if (fscanf(fp, "%f", &kernel[i]) != 1) {
//             kernel[i] = 0.0f;
//         }
//     }
    
//     fclose(fp);
//     return kernel;
// }

// // Generate random kernel
// //NO chunks here as wel
// float* generate_random_kernel(int kH, int kW) {
//     float *kernel = aligned_alloc(64, kH * kW * sizeof(float));
//     if (!kernel) return NULL;
    
//     unsigned int seed = time(NULL);
//     for (int i = 0; i < kH * kW; i++) {
//         kernel[i] = (float)rand_r(&seed) / RAND_MAX;
//     }
    
//     return kernel;
// }

// // Perform convolution on a chunk
// // Same padding applied
// void convolve_chunk(float *input_chunk, float *output_chunk, float *kernel,
//                    int chunk_rows, int W, int kH, int kW,
//                    int global_start_row, int H,
//                    float *overlap_buffer, int has_prev_chunk) {
    
//     int padH = kH / 2;
//     int padW = kW / 2;
    
//     for (int local_i = 0; local_i < chunk_rows; local_i++) {
        
        
//         for (int j = 0; j < W; j++) {
//             int global_i = global_start_row + local_i;
//         if (global_i >= H) continue;
        
//         size_t row_offset = (size_t)local_i * W;
//             float sum = 0.0f;
            
//             // Apply convolution kernel
//             // We could use simd here, but coz of small loops (kH and kW), overhead costs dominate
//             for (int m = 0; m < kH; m++) {
//                 for (int n = 0; n < kW; n++) {
//                     int in_row_global = global_i - padH + m;
//                     int in_col = j - padW + n;
                    
//                     // Check column bounds and row bounds
//                     if (in_col < 0 || in_col >= W) continue;
//                     if (in_row_global < 0 || in_row_global >= H) {
//                         continue;
//                     } else if (in_row_global < global_start_row && has_prev_chunk) {
//                         // Read from overlap buffer
//                         int overlap_idx = in_row_global - (global_start_row - padH);
//                         if (overlap_idx >= 0 && overlap_idx < padH) {
//                             size_t idx = (size_t)overlap_idx * W + in_col;
//                             sum += overlap_buffer[idx] * kernel[m * kW + n];
//                         }
//                     } else if (in_row_global >= global_start_row && 
//                               in_row_global < global_start_row + chunk_rows) {
//                         // Read from current chunk
//                         int local_row = in_row_global - global_start_row;
//                         size_t idx = (size_t)local_row * W + in_col;
//                         sum += input_chunk[idx] * kernel[m * kW + n];
//                     }
//                 }
//             }
            
//             output_chunk[row_offset + j] = sum;
//         }
//     }
// }

// // Save overlap rows for next chunk with bounds checking
// void save_overlap(float *chunk, float *overlap, int chunk_rows, int W, int kH) {
//     int padH = kH / 2;
//     int start_row = chunk_rows - padH;
    
//     if (start_row >= 0) {
//         size_t copy_size = (size_t)padH * W * sizeof(float);
//         size_t offset = (size_t)start_row * W;
//         memcpy(overlap, &chunk[offset], copy_size);
//     }
// }

// int main(int argc, char *argv[]) {
//     char *f_file = NULL, *g_file = NULL, *o_file = NULL;
//     int H = 0, W = 0, kH = 0, kW = 0;
//     float *kernel = NULL;
//     unsigned int seed = time(NULL);
//     struct timeval start, end;
    
//     // Parse command line arguments
//     for (int i = 1; i < argc; i++) {
//         if (strcmp(argv[i], "-f") == 0 && i+1 < argc) {
//             f_file = argv[++i];
//         } else if (strcmp(argv[i], "-g") == 0 && i+1 < argc) {
//             g_file = argv[++i];
//         } else if (strcmp(argv[i], "-o") == 0 && i+1 < argc) {
//             o_file = argv[++i];
//         } else if (strcmp(argv[i], "-H") == 0 && i+1 < argc) {
//             H = atoi(argv[++i]);
//         } else if (strcmp(argv[i], "-W") == 0 && i+1 < argc) {
//             W = atoi(argv[++i]);
//         } else if (strcmp(argv[i], "-kH") == 0 && i+1 < argc) {
//             kH = atoi(argv[++i]);
//         } else if (strcmp(argv[i], "-kW") == 0 && i+1 < argc) {
//             kW = atoi(argv[++i]);
//         }
//     }
    
//     // Determine input dimensions
//     FileReader *reader = NULL;
//     if (f_file) {
//         reader = init_file_reader(f_file, &H, &W);
//         if (!reader) {
//             fprintf(stderr, "Error reading input file\n");
//             return 1;
//         }
//     } else if (H <= 0 || W <= 0) {
//         fprintf(stderr, "Error: Need either -f file or -H and -W dimensions\n");
//         return 1;
//     }
    
//     // Load or generate kernel
//     if (g_file) {
//         kernel = load_kernel(g_file, &kH, &kW);
//         if (!kernel) {
//             fprintf(stderr, "Error reading kernel file\n");
//             if (reader) close_file_reader(reader);
//             return 1;
//         }
//     } else if (kH > 0 && kW > 0) {
//         kernel = generate_random_kernel(kH, kW);
//         if (!kernel) {
//             fprintf(stderr, "Error generating kernel\n");
//             if (reader) close_file_reader(reader);
//             return 1;
//         }
//     } else {
//         fprintf(stderr, "Error: Need either -g file or -kH and -kW dimensions\n");
//         if (reader) close_file_reader(reader);
//         return 1;
//     }
    
//     size_t available_mem = get_available_memory();
//     int initial_chunk_rows = calculate_chunk_rows(W, kH, available_mem);

//     if (initial_chunk_rows > H) initial_chunk_rows = H; // to prevent extra allocation
    
//     printf("Matrix size: %d x %d\n", H, W);
//     printf("Kernel size: %d x %d\n", kH, kW);
//     printf("Available memory: %.2f GB\n", available_mem / (1024.0 * 1024.0 * 1024.0));
    
//     // Allocate buffers with adaptive sizing
//     ChunkBuffers buffers = allocate_chunk_buffers(initial_chunk_rows, W, kH);
    
//     if (!buffers.success) {
//         fprintf(stderr, "Error: Unable to allocate memory for processing\n");
//         fprintf(stderr, "Matrix dimensions may be too large for available memory\n");
//         free(kernel);
//         if (reader) close_file_reader(reader);
//         return 1;
//     }
    
//     printf("Using chunk size: %d rows (%.2f MB per chunk)\n", 
//            buffers.chunk_rows, 
//            ((size_t)buffers.chunk_rows * W * sizeof(float) * 2) / (1024.0 * 1024.0));
    
//     // Initialize output writer if needed
//     FileWriter *writer = NULL;
//     if (o_file) {
//         writer = init_file_writer(o_file, H, W);
//         if (!writer) {
//             fprintf(stderr, "Error creating output file\n");
//             free(kernel);
//             free_chunk_buffers(&buffers);
//             if (reader) close_file_reader(reader);
//             return 1;
//         }
//     }
    
//     double total_time = 0.0;
    
//     // Process matrix in chunks
//     int chunks_processed = 0;
//     int rows_processed = 0;
    
//     while (rows_processed < H) {
//         int current_chunk_rows = buffers.chunk_rows;
//         if (rows_processed + current_chunk_rows > H) {
//             current_chunk_rows = H - rows_processed;
//         }
        
//         // Read or generate input chunk
//         if (reader) {
//             read_chunk(reader, buffers.input_chunk, current_chunk_rows);
//         } else {
//             generate_random_chunk(buffers.input_chunk, current_chunk_rows, W, &seed);
//         }
        
//         // Perform convolution on this chunk
//         gettimeofday(&start, NULL);
//         convolve_chunk(buffers.input_chunk, buffers.output_chunk, kernel,
//                       current_chunk_rows, W, kH, kW,
//                       rows_processed, H,
//                       buffers.overlap_buffer, chunks_processed > 0);
//         gettimeofday(&end, NULL);
//         total_time += (end.tv_sec - start.tv_sec) + (end.tv_usec - start.tv_usec) / 1e6;
//         // Save overlap for next chunk (if not last chunk)
//         if (rows_processed + current_chunk_rows < H) {
//             save_overlap(buffers.input_chunk, buffers.overlap_buffer, current_chunk_rows, W, kH);
//         }
        
//         // Write output if requested
//         if (writer) {
//             for (int i = 0; i < current_chunk_rows; i++) {
//                 write_row(writer, &buffers.output_chunk[(size_t)i * W], W);
//             }
//         }
        
//         rows_processed += current_chunk_rows;
//         chunks_processed++;
        
//         // Progress indicator for large matrices
//         // Helps to know just i case a progeam crashes , how far it reached
        
//         if (chunks_processed % 10 == 0 || rows_processed == H) {
//             printf("Progress: %d/%d rows processed\n", rows_processed, H);
//         }
//     }
    
    
//     // Report performance
//     printf("\nProcessing complete!\n");
//     printf("Total chunks: %d\n", chunks_processed);
//     printf("Convolution time: %.6f seconds\n", total_time);
    

    
//     // Cleanup
//     free(kernel);
//     free_chunk_buffers(&buffers);
//     if (reader) close_file_reader(reader);
//     if (writer) close_file_writer(writer);
    
//     return 0;
// }