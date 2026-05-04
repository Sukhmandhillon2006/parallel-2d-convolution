// Hybrid MPI + OpenMP Implementation of Convolution with Chunking

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/sysinfo.h>
#include <errno.h>
#include <mpi.h>
#include <omp.h>

// Get available system memory in bytes
size_t get_available_memory() {
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        size_t available = info.freeram + info.bufferram;
        return (size_t)(available * 0.7);
    }
    return 8ULL * 1024 * 1024 * 1024;
}

// Calculate optimal chunk size based on available memory
int calculate_chunk_rows(int W, int kH, size_t available_mem, int num_procs) {
    size_t bytes_per_row = W * sizeof(float) * 2;
    size_t overlap_bytes = (kH / 2) * W * sizeof(float);
    
    size_t usable_mem = available_mem - overlap_bytes - (100 * 1024 * 1024);
    int chunk_rows = usable_mem / bytes_per_row;

    chunk_rows = chunk_rows / num_procs;
    
    if (chunk_rows < kH) chunk_rows = kH;
    
    return chunk_rows;
}

typedef struct {
    float *input_chunk;
    float *output_chunk;
    float *overlap_buffer;
    int chunk_rows;
    int success;
} ChunkBuffers;

ChunkBuffers allocate_chunk_buffers(int initial_chunk_rows, int W, int kH, int out_W, int sH) {
    ChunkBuffers buffers = {NULL, NULL, NULL, initial_chunk_rows, 0};
    int min_chunk_rows = kH;
    
    while (buffers.chunk_rows >= min_chunk_rows) {
        size_t input_size = (size_t)buffers.chunk_rows * W * sizeof(float);
        
        int out_chunk_rows = (buffers.chunk_rows + sH - 1) / sH;
        size_t output_size = (size_t)out_chunk_rows * out_W * sizeof(float);
        
        size_t overlap_size = (size_t)(kH / 2) * W * sizeof(float);
        
        buffers.input_chunk = aligned_alloc(64, input_size);
        if (!buffers.input_chunk) {
            buffers.chunk_rows /= 2;
            continue;
        }
        
        buffers.output_chunk = aligned_alloc(64, output_size);
        if (!buffers.output_chunk) {
            free(buffers.input_chunk);
            buffers.input_chunk = NULL;
            buffers.chunk_rows /= 2;
            continue;
        }
        
        // Initialize output buffer to zero to avoid garbage values
        memset(buffers.output_chunk, 0, output_size);
        
        buffers.overlap_buffer = aligned_alloc(64, overlap_size);
        if (!buffers.overlap_buffer) {
            free(buffers.input_chunk);
            free(buffers.output_chunk);
            buffers.input_chunk = NULL;
            buffers.output_chunk = NULL;
            buffers.chunk_rows /= 2;
            continue;
        }
        
        buffers.success = 1;
        break;
    }
    
    return buffers;
}

void free_chunk_buffers(ChunkBuffers *buffers) {
    if (buffers->input_chunk) free(buffers->input_chunk);
    if (buffers->output_chunk) free(buffers->output_chunk);
    if (buffers->overlap_buffer) free(buffers->overlap_buffer);
    buffers->input_chunk = NULL;
    buffers->output_chunk = NULL;
    buffers->overlap_buffer = NULL;
}

typedef struct {
    FILE *fp;
    int H, W;
    int current_row;
} FileReader;

FileReader* init_file_reader(const char *filename, int *H, int *W) {
    FileReader *reader = calloc(1, sizeof(FileReader));
    reader->fp = fopen(filename, "r");
    if (!reader->fp) {
        free(reader);
        return NULL;
    }
    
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

void read_chunk(FileReader *reader, float *chunk, int num_rows) {
    for (int i = 0; i < num_rows && reader->current_row < reader->H; i++) {
        for (int j = 0; j < reader->W; j++) {
            if (fscanf(reader->fp, "%f", &chunk[i * reader->W + j]) != 1) {
                chunk[i * reader->W + j] = 0.0f;
            }
        }
        reader->current_row++;
    }
    
    for (int i = reader->current_row - (reader->current_row - num_rows); i < num_rows; i++) {
        for (int j = 0; j < reader->W; j++) {
            chunk[i * reader->W + j] = 0.0f;
        }
    }
}

void close_file_reader(FileReader *reader) {
    if (reader) {
        if (reader->fp) fclose(reader->fp);
        free(reader);
    }
}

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
    
    writer->buffer_size = 4 * 1024 * 1024;
    writer->buffer = malloc(writer->buffer_size);
    writer->buffer_pos = 0;
    
    return writer;
}

void write_row(FileWriter *writer, float *row, int W) {
    char temp[32];
    
    for (int j = 0; j < W; j++) {
        int len = snprintf(temp, sizeof(temp), "%.3f ", row[j]);
        
        if (writer->buffer_pos + len + 2 >= writer->buffer_size) {
            fwrite(writer->buffer, 1, writer->buffer_pos, writer->fp);
            writer->buffer_pos = 0;
        }
        
        memcpy(writer->buffer + writer->buffer_pos, temp, len);
        writer->buffer_pos += len;
    }
    
    writer->buffer[writer->buffer_pos++] = '\n';
}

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

float* generate_random_kernel(int kH, int kW) {
    float *kernel = aligned_alloc(64, kH * kW * sizeof(float));
    if (!kernel) return NULL;
    
    unsigned int seed = time(NULL);
    for (int i = 0; i < kH * kW; i++) {
        kernel[i] = (float)rand_r(&seed) / RAND_MAX;
    }
    
    return kernel;
}

int write_matrix_to_file(const char *filename, float *matrix, int rows, int cols) {
    FILE *fp = fopen(filename, "w");
    if (!fp) return 0;
    
    fprintf(fp, "%d %d\n", rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            fprintf(fp, "%f ", matrix[i * cols + j]);
        }
        fprintf(fp, "\n");
    }
    
    fclose(fp);
    return 1;
}

void convolve_chunk(float *input_chunk, float *output_chunk, float *kernel,
                   int chunk_rows, int W, int kH, int kW,
                   int global_start_row, int H,
                   float *overlap_buffer, int has_prev_chunk,
                   int sH, int sW, int out_W,
                   int rank, int size) {
    
    int padH = kH / 2;
    int padW = kW / 2;
    
    int first_output_row = global_start_row / sH;
    
    int rows_per_proc = chunk_rows / size;
    int extra_rows = chunk_rows % size;
    
    int start_row = rank * rows_per_proc + (rank < extra_rows ? rank : extra_rows);
    int end_row = start_row + rows_per_proc + (rank < extra_rows ? 1 : 0);
    
    #pragma omp parallel for schedule(dynamic, 8)
    for (int local_i = start_row; local_i < end_row; local_i++) {
        int global_i = global_start_row + local_i;
        if (global_i >= H) continue;
        
        if (global_i % sH != 0) continue;
        
        int out_i = global_i / sH;
        int local_out_i = out_i - first_output_row;
        
        for (int j = 0; j < W; j += sW) {
            int out_j = j / sW;
            
            if (out_j >= out_W) continue;
            
            size_t out_idx = (size_t)local_out_i * out_W + out_j;
            float sum = 0.0f;
            
            for (int m = 0; m < kH; m++) {
                for (int n = 0; n < kW; n++) {
                    int in_row_global = global_i - padH + m;
                    int in_col = j - padW + n;
                    
                    if (in_col < 0 || in_col >= W) continue;
                    
                    if (in_row_global < 0 || in_row_global >= H) {
                        continue;
                    } else if (in_row_global < global_start_row && has_prev_chunk) {
                        int overlap_idx = in_row_global - (global_start_row - padH);
                        if (overlap_idx >= 0 && overlap_idx < padH) {
                            size_t idx = (size_t)overlap_idx * W + in_col;
                            sum += overlap_buffer[idx] * kernel[m * kW + n];
                        }
                    } else if (in_row_global >= global_start_row && 
                              in_row_global < global_start_row + chunk_rows) {
                        int local_row = in_row_global - global_start_row;
                        size_t idx = (size_t)local_row * W + in_col;
                        sum += input_chunk[idx] * kernel[m * kW + n];
                    }
                }
            }
            
            output_chunk[out_idx] = sum;
        }
    }
    
    if (size > 1) {
        int out_chunk_rows = (chunk_rows + sH - 1) / sH;
        size_t output_size = (size_t)out_chunk_rows * out_W;
        
        if (rank == 0) {
            float *temp_buffer = malloc(output_size * sizeof(float));
            for (int i = 1; i < size; i++) {
                MPI_Recv(temp_buffer, output_size, MPI_FLOAT, i, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                
                #pragma omp parallel for
                for (size_t j = 0; j < output_size; j++) {
                    if (temp_buffer[j] != 0.0f) {
                        output_chunk[j] = temp_buffer[j];
                    }
                }
            }
            free(temp_buffer);
        } else {
            MPI_Send(output_chunk, output_size, MPI_FLOAT, 0, 0, MPI_COMM_WORLD);
        }
    }
}

void save_overlap(float *chunk, float *overlap, int chunk_rows, int W, int kH) {
    int padH = kH / 2;
    int start_row = chunk_rows - padH;
    
    if (start_row >= 0 && start_row < chunk_rows) {
        size_t copy_size = (size_t)padH * W * sizeof(float);
        size_t offset = (size_t)start_row * W;
        memcpy(overlap, &chunk[offset], copy_size);
    }
}

int main(int argc, char *argv[]) {
    int rank, size;
    int provided;
    
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    if (provided < MPI_THREAD_FUNNELED && rank == 0) {
        printf("Warning: MPI implementation does not provide sufficient thread support\n");
    }
    
    char *f_file = NULL, *g_file = NULL, *o_file = NULL;
    int H = 0, W = 0, kH = 0, kW = 0, sH = 1, sW = 1;
    int H_provided = 0, W_provided = 0, kH_provided = 0, kW_provided = 0;
    float *kernel = NULL;
    unsigned int seed = time(NULL) + rank;
    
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
            H_provided = 1;
        } else if (strcmp(argv[i], "-W") == 0 && i+1 < argc) {
            W = atoi(argv[++i]);
            W_provided = 1;
        } else if (strcmp(argv[i], "-kH") == 0 && i+1 < argc) {
            kH = atoi(argv[++i]);
            kH_provided = 1;
        } else if (strcmp(argv[i], "-kW") == 0 && i+1 < argc) {
            kW = atoi(argv[++i]);
            kW_provided = 1;
        } else if (strcmp(argv[i], "-sH") == 0 && i+1 < argc) {
            sH = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-sW") == 0 && i+1 < argc) {
            sW = atoi(argv[++i]);
        }
    }
    
    // Only rank 0 handles file operations and generation
    FileReader *reader = NULL;
    int generate_and_save_input = 0;
    
    if (rank == 0) {
        if (f_file) {
            reader = init_file_reader(f_file, &H, &W);
            if (!reader && H_provided && W_provided) {
                generate_and_save_input = 1;
                printf("Input file '%s' not found. Generating random %dx%d matrix and saving to file.\n", 
                       f_file, H, W);
            } else if (!reader) {
                fprintf(stderr, "Error: Input file '%s' not found and no dimensions provided\n", f_file);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        } else if (H_provided && W_provided) {
            generate_and_save_input = 0;
        } else {
            fprintf(stderr, "Error: Need either -f file or -H and -W dimensions\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    
    // Broadcast dimensions and flags
    MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&generate_and_save_input, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    // Handle kernel similarly
    int generate_and_save_kernel = 0;
    
    if (rank == 0) {
        if (g_file) {
            kernel = load_kernel(g_file, &kH, &kW);
            if (!kernel && kH_provided && kW_provided) {
                generate_and_save_kernel = 1;
                kernel = generate_random_kernel(kH, kW);
                if (!kernel) {
                    fprintf(stderr, "Error generating kernel\n");
                    if (reader) close_file_reader(reader);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                printf("Kernel file '%s' not found. Generating random %dx%d kernel and saving to file.\n", 
                       g_file, kH, kW);
                
                if (!write_matrix_to_file(g_file, kernel, kH, kW)) {
                    fprintf(stderr, "Warning: Could not write kernel to file '%s'\n", g_file);
                }
            } else if (!kernel) {
                fprintf(stderr, "Error: Kernel file '%s' not found and no dimensions provided\n", g_file);
                if (reader) close_file_reader(reader);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        } else if (kH_provided && kW_provided) {
            kernel = generate_random_kernel(kH, kW);
            if (!kernel) {
                fprintf(stderr, "Error generating kernel\n");
                if (reader) close_file_reader(reader);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        } else {
            fprintf(stderr, "Error: Need either -g file or -kH and -kW dimensions\n");
            if (reader) close_file_reader(reader);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    
    // Broadcast kernel info
    MPI_Bcast(&kH, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&kW, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&sH, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&sW, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&generate_and_save_kernel, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    // Allocate kernel on all ranks
    if (rank != 0) {
        kernel = aligned_alloc(64, kH * kW * sizeof(float));
    }
    
    // Broadcast kernel data
    MPI_Bcast(kernel, kH * kW, MPI_FLOAT, 0, MPI_COMM_WORLD);
    
    // Calculate output dimensions
    int out_H = (H + sH - 1) / sH;
    int out_W = (W + sW - 1) / sW;
    
    // CRITICAL FIX: Only rank 0 calculates chunk size, then broadcasts it
    int initial_chunk_rows = 0;
    if (rank == 0) {
        size_t available_mem = get_available_memory();
        initial_chunk_rows = calculate_chunk_rows(W, kH, available_mem, size);
        if (initial_chunk_rows > H) initial_chunk_rows = H;
        
        printf("Matrix size: %d x %d\n", H, W);
        printf("Kernel size: %d x %d\n", kH, kW);
        printf("Stride: %d x %d\n", sH, sW);
        printf("Output size: %d x %d\n", out_H, out_W);
        printf("  (Calculated as: out_H = ceil(%d/%d) = %d, out_W = ceil(%d/%d) = %d)\n",
               H, sH, out_H, W, sW, out_W);
        printf("Available memory: %.2f GB\n", available_mem / (1024.0 * 1024.0 * 1024.0));
        printf("MPI Processes: %d\n", size);
        printf("OpenMP Threads per process: %d\n", omp_get_max_threads());
        printf("Total parallelism: %d (MPI) x %d (OpenMP) = %d\n", 
               size, omp_get_max_threads(), size * omp_get_max_threads());
    }
    
    // Broadcast chunk size to all processes to ensure consistency
    MPI_Bcast(&initial_chunk_rows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    ChunkBuffers buffers = allocate_chunk_buffers(initial_chunk_rows, W, kH, out_W, sH);
    
    if (!buffers.success) {
        if (rank == 0) {
            fprintf(stderr, "Error: Unable to allocate memory for processing\n");
        }
        free(kernel);
        if (reader) close_file_reader(reader);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
    if (rank == 0) {
        printf("Using chunk size: %d rows\n", buffers.chunk_rows);
    }
    
    FileWriter *writer = NULL;
    FileWriter *input_writer = NULL;
    
    if (rank == 0 && o_file) {
        writer = init_file_writer(o_file, out_H, out_W);
        if (!writer) {
            fprintf(stderr, "Error creating output file\n");
            free(kernel);
            free_chunk_buffers(&buffers);
            if (reader) close_file_reader(reader);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    
    if (rank == 0 && generate_and_save_input && f_file) {
        input_writer = init_file_writer(f_file, H, W);
        if (!input_writer) {
            fprintf(stderr, "Warning: Could not open input file '%s' for writing\n", f_file);
        }
    }
    
    double total_time = 0.0;
    int chunks_processed = 0;
    int rows_processed = 0;
    int out_rows_written = 0;
    
    while (rows_processed < H) {
        int current_chunk_rows = buffers.chunk_rows;
        if (rows_processed + current_chunk_rows > H) {
            current_chunk_rows = H - rows_processed;
        }
        
        // Only rank 0 reads/generates input
        if (rank == 0) {
            if (reader) {
                read_chunk(reader, buffers.input_chunk, current_chunk_rows);
            } else {
                generate_random_chunk(buffers.input_chunk, current_chunk_rows, W, &seed);
                
                if (input_writer) {
                    for (int i = 0; i < current_chunk_rows; i++) {
                        write_row(input_writer, &buffers.input_chunk[i * W], W);
                    }
                }
            }
        }
        
        // Broadcast input chunk to all ranks
        size_t chunk_size = (size_t)current_chunk_rows * W;
        MPI_Bcast(buffers.input_chunk, chunk_size, MPI_FLOAT, 0, MPI_COMM_WORLD);
        
        // Broadcast overlap buffer if needed
        if (chunks_processed > 0) {
            size_t overlap_size = (size_t)(kH / 2) * W;
            MPI_Bcast(buffers.overlap_buffer, overlap_size, MPI_FLOAT, 0, MPI_COMM_WORLD);
        }
        
        // Zero out output buffer before processing each chunk
        int out_chunk_rows = (current_chunk_rows + sH - 1) / sH;
        size_t output_size = (size_t)out_chunk_rows * out_W;
        memset(buffers.output_chunk, 0, output_size * sizeof(float));
        
        double start_time = MPI_Wtime();
        
        convolve_chunk(buffers.input_chunk, buffers.output_chunk, kernel,
                      current_chunk_rows, W, kH, kW,
                      rows_processed, H,
                      buffers.overlap_buffer, chunks_processed > 0,
                      sH, sW, out_W, rank, size);
        
        double chunk_time = MPI_Wtime() - start_time;
        
        if (rank == 0) {
            total_time += chunk_time;
            
            if (rows_processed + current_chunk_rows < H) {
                save_overlap(buffers.input_chunk, buffers.overlap_buffer, current_chunk_rows, W, kH);
            }
            
            // Calculate output rows for this chunk
            int first_valid_input = rows_processed;
            int first_out_row = first_valid_input / sH;
            
            int last_valid_input = rows_processed + current_chunk_rows - 1;
            int last_out_row = last_valid_input / sH;
            
            int out_rows_this_chunk = last_out_row - first_out_row + 1;
            
            if (out_rows_written + out_rows_this_chunk > out_H) {
                out_rows_this_chunk = out_H - out_rows_written;
            }
            
            printf("Chunk %d: input rows [%d-%d], output rows [%d-%d], writing %d output rows\n",
                   chunks_processed + 1, rows_processed, rows_processed + current_chunk_rows - 1,
                   first_out_row, last_out_row, out_rows_this_chunk);
            
            if (writer) {
                for (int i = 0; i < out_rows_this_chunk && out_rows_written < out_H; i++) {
                    write_row(writer, &buffers.output_chunk[(size_t)i * out_W], out_W);
                    out_rows_written++;
                }
            }
            
            chunks_processed++;
            
            if (chunks_processed % 10 == 0 || rows_processed + current_chunk_rows >= H) {
                printf("Progress: %d/%d input rows processed, %d/%d output rows written\n", 
                       rows_processed + current_chunk_rows, H, out_rows_written, out_H);
            }
        }
        
        rows_processed += current_chunk_rows;
        MPI_Bcast(&chunks_processed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    
    if (rank == 0) {
        printf("\nProcessing complete!\n");
        printf("Total chunks: %d\n", chunks_processed);
        printf("Input: %dx%d, Output: %dx%d (with stride %dx%d)\n", H, W, out_H, out_W, sH, sW);
        printf("Convolution time: %.6f seconds\n", total_time);
        
        if (generate_and_save_input && f_file) {
            printf("Generated input matrix saved to: %s\n", f_file);
        }
        if (generate_and_save_kernel && g_file) {
            printf("Generated kernel saved to: %s\n", g_file);
        }
    }
    
    // Cleanup
    free(kernel);
    free_chunk_buffers(&buffers);
    if (reader) close_file_reader(reader);
    if (writer) close_file_writer(writer);
    if (input_writer) close_file_writer(input_writer);
    
    MPI_Finalize();
    return 0;
}

// MPI ONLY VERSION 
// MPI Implementation of Convolution with Chunking
// Converted from OpenMP version

// #define _GNU_SOURCE
// #include <stdio.h>
// #include <stdlib.h>
// #include <string.h>
// #include <time.h>
// #include <unistd.h>
// #include <sys/sysinfo.h>
// #include <errno.h>
// #include <mpi.h>

// // Get available system memory in bytes
// size_t get_available_memory() {
//     struct sysinfo info;
//     if (sysinfo(&info) == 0) {
//         size_t available = info.freeram + info.bufferram;
//         return (size_t)(available * 0.7);
//     }
//     return 8ULL * 1024 * 1024 * 1024;
// }

// // Calculate optimal chunk size based on available memory
// int calculate_chunk_rows(int W, int kH, size_t available_mem, int num_procs) {
//     size_t bytes_per_row = W * sizeof(float) * 2;
//     size_t overlap_bytes = (kH / 2) * W * sizeof(float);
    
//     size_t usable_mem = available_mem - overlap_bytes - (100 * 1024 * 1024);
//     int chunk_rows = usable_mem / bytes_per_row;

//     // Divide by number of processes to ensure each process can handle its share
//     chunk_rows = chunk_rows / num_procs;
    
//     if (chunk_rows < kH) chunk_rows = kH;
    
//     return chunk_rows;
// }

// typedef struct {
//     float *input_chunk;
//     float *output_chunk;
//     float *overlap_buffer;
//     int chunk_rows;
//     int success;
// } ChunkBuffers;

// ChunkBuffers allocate_chunk_buffers(int initial_chunk_rows, int W, int kH, int out_W, int sH) {
//     ChunkBuffers buffers = {NULL, NULL, NULL, initial_chunk_rows, 0};
//     int min_chunk_rows = kH;
    
//     while (buffers.chunk_rows >= min_chunk_rows) {
//         size_t input_size = (size_t)buffers.chunk_rows * W * sizeof(float);
        
//         int out_chunk_rows = (buffers.chunk_rows + sH - 1) / sH;
//         size_t output_size = (size_t)out_chunk_rows * out_W * sizeof(float);
        
//         size_t overlap_size = (size_t)(kH / 2) * W * sizeof(float);
        
//         buffers.input_chunk = aligned_alloc(64, input_size);
//         if (!buffers.input_chunk) {
//             buffers.chunk_rows /= 2;
//             continue;
//         }
        
//         buffers.output_chunk = aligned_alloc(64, output_size);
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
        
//         buffers.success = 1;
//         break;
//     }
    
//     return buffers;
// }

// void free_chunk_buffers(ChunkBuffers *buffers) {
//     if (buffers->input_chunk) free(buffers->input_chunk);
//     if (buffers->output_chunk) free(buffers->output_chunk);
//     if (buffers->overlap_buffer) free(buffers->overlap_buffer);
//     buffers->input_chunk = NULL;
//     buffers->output_chunk = NULL;
//     buffers->overlap_buffer = NULL;
// }

// typedef struct {
//     FILE *fp;
//     int H, W;
//     int current_row;
// } FileReader;

// FileReader* init_file_reader(const char *filename, int *H, int *W) {
//     FileReader *reader = calloc(1, sizeof(FileReader));
//     reader->fp = fopen(filename, "r");
//     if (!reader->fp) {
//         free(reader);
//         return NULL;
//     }
    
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

// void read_chunk(FileReader *reader, float *chunk, int num_rows) {
//     for (int i = 0; i < num_rows && reader->current_row < reader->H; i++) {
//         for (int j = 0; j < reader->W; j++) {
//             if (fscanf(reader->fp, "%f", &chunk[i * reader->W + j]) != 1) {
//                 chunk[i * reader->W + j] = 0.0f;
//             }
//         }
//         reader->current_row++;
//     }
    
//     for (int i = reader->current_row - (reader->current_row - num_rows); i < num_rows; i++) {
//         for (int j = 0; j < reader->W; j++) {
//             chunk[i * reader->W + j] = 0.0f;
//         }
//     }
// }

// void close_file_reader(FileReader *reader) {
//     if (reader) {
//         if (reader->fp) fclose(reader->fp);
//         free(reader);
//     }
// }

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
    
//     writer->buffer_size = 4 * 1024 * 1024;
//     writer->buffer = malloc(writer->buffer_size);
//     writer->buffer_pos = 0;
    
//     return writer;
// }

// void write_row(FileWriter *writer, float *row, int W) {
//     char temp[32];
    
//     for (int j = 0; j < W; j++) {
//         int len = snprintf(temp, sizeof(temp), "%f ", row[j]);
        
//         if (writer->buffer_pos + len + 2 >= writer->buffer_size) {
//             fwrite(writer->buffer, 1, writer->buffer_pos, writer->fp);
//             writer->buffer_pos = 0;
//         }
        
//         memcpy(writer->buffer + writer->buffer_pos, temp, len);
//         writer->buffer_pos += len;
//     }
    
//     writer->buffer[writer->buffer_pos++] = '\n';
// }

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

// void generate_random_chunk(float *chunk, int rows, int cols, unsigned int *seed) {
//     size_t total_elements = (size_t)rows * cols;
    
//     for (size_t i = 0; i < total_elements; i++) {
//         chunk[i] = (float)rand_r(seed) / RAND_MAX;
//     }
// }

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

// float* generate_random_kernel(int kH, int kW) {
//     float *kernel = aligned_alloc(64, kH * kW * sizeof(float));
//     if (!kernel) return NULL;
    
//     unsigned int seed = time(NULL);
//     for (int i = 0; i < kH * kW; i++) {
//         kernel[i] = (float)rand_r(&seed) / RAND_MAX;
//     }
    
//     return kernel;
// }

// // MPI parallelized convolution function
// void convolve_chunk(float *input_chunk, float *output_chunk, float *kernel,
//                    int chunk_rows, int W, int kH, int kW,
//                    int global_start_row, int H,
//                    float *overlap_buffer, int has_prev_chunk,
//                    int sH, int sW, int out_W,
//                    int rank, int size) {
    
//     int padH = kH / 2;
//     int padW = kW / 2;
    
//     int first_output_row = global_start_row / sH;
    
//     // Distribute rows among MPI processes
//     int rows_per_proc = chunk_rows / size;
//     int extra_rows = chunk_rows % size;
    
//     int start_row = rank * rows_per_proc + (rank < extra_rows ? rank : extra_rows);
//     int end_row = start_row + rows_per_proc + (rank < extra_rows ? 1 : 0);
    
//     // Each process computes its portion
//     for (int local_i = start_row; local_i < end_row; local_i++) {
//         int global_i = global_start_row + local_i;
//         if (global_i >= H) continue;
        
//         if (global_i % sH != 0) continue;
        
//         int out_i = global_i / sH;
//         int local_out_i = out_i - first_output_row;
        
//         for (int j = 0; j < W; j += sW) {
//             int out_j = j / sW;
            
//             if (out_j >= out_W) continue;
            
//             size_t out_idx = (size_t)local_out_i * out_W + out_j;
//             float sum = 0.0f;
            
//             for (int m = 0; m < kH; m++) {
//                 for (int n = 0; n < kW; n++) {
//                     int in_row_global = global_i - padH + m;
//                     int in_col = j - padW + n;
                    
//                     if (in_col < 0 || in_col >= W) continue;
                    
//                     if (in_row_global < 0 || in_row_global >= H) {
//                         continue;
//                     } else if (in_row_global < global_start_row && has_prev_chunk) {
//                         int overlap_idx = in_row_global - (global_start_row - padH);
//                         if (overlap_idx >= 0 && overlap_idx < padH) {
//                             size_t idx = (size_t)overlap_idx * W + in_col;
//                             sum += overlap_buffer[idx] * kernel[m * kW + n];
//                         }
//                     } else if (in_row_global >= global_start_row && 
//                               in_row_global < global_start_row + chunk_rows) {
//                         int local_row = in_row_global - global_start_row;
//                         size_t idx = (size_t)local_row * W + in_col;
//                         sum += input_chunk[idx] * kernel[m * kW + n];
//                     }
//                 }
//             }
            
//             output_chunk[out_idx] = sum;
//         }
//     }
    
//     // Gather results from all processes to rank 0
//     if (size > 1) {
//         int out_chunk_rows = (chunk_rows + sH - 1) / sH;
//         size_t output_size = (size_t)out_chunk_rows * out_W;
        
//         if (rank == 0) {
//             // Receive from all other processes
//             float *temp_buffer = malloc(output_size * sizeof(float));
//             for (int i = 1; i < size; i++) {
//                 MPI_Recv(temp_buffer, output_size, MPI_FLOAT, i, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                
//                 // Merge results (add non-zero values)
//                 for (size_t j = 0; j < output_size; j++) {
//                     if (temp_buffer[j] != 0.0f) {
//                         output_chunk[j] = temp_buffer[j];
//                     }
//                 }
//             }
//             free(temp_buffer);
//         } else {
//             // Send to rank 0
//             MPI_Send(output_chunk, output_size, MPI_FLOAT, 0, 0, MPI_COMM_WORLD);
//         }
//     }
// }

// void save_overlap(float *chunk, float *overlap, int chunk_rows, int W, int kH) {
//     int padH = kH / 2;
//     int start_row = chunk_rows - padH;
    
//     if (start_row >= 0 && start_row < chunk_rows) {
//         size_t copy_size = (size_t)padH * W * sizeof(float);
//         size_t offset = (size_t)start_row * W;
//         memcpy(overlap, &chunk[offset], copy_size);
//     }
// }

// int main(int argc, char *argv[]) {
//     int rank, size;
//     MPI_Init(&argc, &argv);
//     MPI_Comm_rank(MPI_COMM_WORLD, &rank);
//     MPI_Comm_size(MPI_COMM_WORLD, &size);
    
//     char *f_file = NULL, *g_file = NULL, *o_file = NULL;
//     int H = 0, W = 0, kH = 0, kW = 0, sH = 1, sW = 1;
//     float *kernel = NULL;
//     unsigned int seed = time(NULL) + rank;
    
//     // Parse command line arguments (all ranks)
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
//         } else if (strcmp(argv[i], "-sH") == 0 && i+1 < argc) {
//             sH = atoi(argv[++i]);
//         } else if (strcmp(argv[i], "-sW") == 0 && i+1 < argc) {
//             sW = atoi(argv[++i]);
//         }
//     }
    
//     // Only rank 0 reads file dimensions
//     FileReader *reader = NULL;
//     if (rank == 0) {
//         if (f_file) {
//             reader = init_file_reader(f_file, &H, &W);
//             if (!reader) {
//                 fprintf(stderr, "Error reading input file\n");
//                 MPI_Abort(MPI_COMM_WORLD, 1);
//             }
//         } else if (H <= 0 || W <= 0) {
//             fprintf(stderr, "Error: Need either -f file or -H and -W dimensions\n");
//             MPI_Abort(MPI_COMM_WORLD, 1);
//         }
//     }
    
//     // Broadcast dimensions to all ranks
//     MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);
//     MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
//     // Load or generate kernel (all ranks need it)
//     if (rank == 0) {
//         if (g_file) {
//             kernel = load_kernel(g_file, &kH, &kW);
//             if (!kernel) {
//                 fprintf(stderr, "Error reading kernel file\n");
//                 if (reader) close_file_reader(reader);
//                 MPI_Abort(MPI_COMM_WORLD, 1);
//             }
//         } else if (kH > 0 && kW > 0) {
//             kernel = generate_random_kernel(kH, kW);
//             if (!kernel) {
//                 fprintf(stderr, "Error generating kernel\n");
//                 if (reader) close_file_reader(reader);
//                 MPI_Abort(MPI_COMM_WORLD, 1);
//             }
//         } else {
//             fprintf(stderr, "Error: Need either -g file or -kH and -kW dimensions\n");
//             if (reader) close_file_reader(reader);
//             MPI_Abort(MPI_COMM_WORLD, 1);
//         }
//     }
    
//     // Broadcast kernel dimensions
//     MPI_Bcast(&kH, 1, MPI_INT, 0, MPI_COMM_WORLD);
//     MPI_Bcast(&kW, 1, MPI_INT, 0, MPI_COMM_WORLD);
//     MPI_Bcast(&sH, 1, MPI_INT, 0, MPI_COMM_WORLD);
//     MPI_Bcast(&sW, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
//     // Allocate kernel on all ranks
//     if (rank != 0) {
//         kernel = aligned_alloc(64, kH * kW * sizeof(float));
//     }
    
//     // Broadcast kernel data
//     MPI_Bcast(kernel, kH * kW, MPI_FLOAT, 0, MPI_COMM_WORLD);
    
//     // Calculate output dimensions
//     int out_H = (H + sH - 1) / sH;
//     int out_W = (W + sW - 1) / sW;
    
//     size_t available_mem = get_available_memory();
//     int initial_chunk_rows = calculate_chunk_rows(W, kH, available_mem, size);
//     if (initial_chunk_rows > H) initial_chunk_rows = H;
    
//     if (rank == 0) {
//         printf("Matrix size: %d x %d\n", H, W);
//         printf("Kernel size: %d x %d\n", kH, kW);
//         printf("Stride: %d x %d\n", sH, sW);
//         printf("Output size: %d x %d\n", out_H, out_W);
//         printf("Available memory: %.2f GB\n", available_mem / (1024.0 * 1024.0 * 1024.0));
//         printf("MPI Processes: %d\n", size);
//     }
    
//     ChunkBuffers buffers = allocate_chunk_buffers(initial_chunk_rows, W, kH, out_W, sH);
    
//     if (!buffers.success) {
//         if (rank == 0) {
//             fprintf(stderr, "Error: Unable to allocate memory for processing\n");
//         }
//         free(kernel);
//         if (reader) close_file_reader(reader);
//         MPI_Abort(MPI_COMM_WORLD, 1);
//     }
    
//     if (rank == 0) {
//         printf("Using chunk size: %d rows\n", buffers.chunk_rows);
//     }
    
//     FileWriter *writer = NULL;
//     if (rank == 0 && o_file) {
//         writer = init_file_writer(o_file, out_H, out_W);
//         if (!writer) {
//             fprintf(stderr, "Error creating output file\n");
//             free(kernel);
//             free_chunk_buffers(&buffers);
//             if (reader) close_file_reader(reader);
//             MPI_Abort(MPI_COMM_WORLD, 1);
//         }
//     }
    
//     double total_time = 0.0;
//     int chunks_processed = 0;
//     int rows_processed = 0;
//     int out_rows_written = 0;
    
//     while (rows_processed < H) {
//         int current_chunk_rows = buffers.chunk_rows;
//         if (rows_processed + current_chunk_rows > H) {
//             current_chunk_rows = H - rows_processed;
//         }
        
//         // Only rank 0 reads input
//         if (rank == 0) {
//             if (reader) {
//                 read_chunk(reader, buffers.input_chunk, current_chunk_rows);
//             } else {
//                 generate_random_chunk(buffers.input_chunk, current_chunk_rows, W, &seed);
//             }
//         }
        
//         // Broadcast input chunk to all ranks
//         size_t chunk_size = (size_t)current_chunk_rows * W;
//         MPI_Bcast(buffers.input_chunk, chunk_size, MPI_FLOAT, 0, MPI_COMM_WORLD);
        
//         // Broadcast overlap buffer if needed
//         if (chunks_processed > 0) {
//             size_t overlap_size = (size_t)(kH / 2) * W;
//             MPI_Bcast(buffers.overlap_buffer, overlap_size, MPI_FLOAT, 0, MPI_COMM_WORLD);
//         }
        
//         double start_time = MPI_Wtime();
//         convolve_chunk(buffers.input_chunk, buffers.output_chunk, kernel,
//                       current_chunk_rows, W, kH, kW,
//                       rows_processed, H,
//                       buffers.overlap_buffer, chunks_processed > 0,
//                       sH, sW, out_W, rank, size);
//         double chunk_time = MPI_Wtime() - start_time;
        
//         if (rank == 0) {
//             total_time += chunk_time;
            
//             if (rows_processed + current_chunk_rows < H) {
//                 save_overlap(buffers.input_chunk, buffers.overlap_buffer, current_chunk_rows, W, kH);
//             }
            
//             int first_out_row = rows_processed / sH;
//             int last_input_row = rows_processed + current_chunk_rows - 1;
//             int last_out_row = last_input_row / sH;
//             int out_rows_this_chunk = last_out_row - first_out_row + 1;
            
//             if (writer) {
//                 for (int i = 0; i < out_rows_this_chunk && out_rows_written < out_H; i++) {
//                     write_row(writer, &buffers.output_chunk[(size_t)i * out_W], out_W);
//                     out_rows_written++;
//                 }
//             }
            
//             chunks_processed++;
            
//             if (chunks_processed % 10 == 0 || rows_processed + current_chunk_rows >= H) {
//                 printf("Progress: %d/%d input rows processed, %d/%d output rows written\n", 
//                        rows_processed + current_chunk_rows, H, out_rows_written, out_H);
//             }
//         }
        
//         rows_processed += current_chunk_rows;
//         MPI_Bcast(&chunks_processed, 1, MPI_INT, 0, MPI_COMM_WORLD);
//     }
    
//     if (rank == 0) {
//         printf("\nProcessing complete!\n");
//         printf("Total chunks: %d\n", chunks_processed);
//         printf("Input: %dx%d, Output: %dx%d (with stride %dx%d)\n", H, W, out_H, out_W, sH, sW);
//         printf("Convolution time: %.6f seconds\n", total_time);
//     }
    
//     // Cleanup
//     free(kernel);
//     free_chunk_buffers(&buffers);
//     if (reader) close_file_reader(reader);
//     if (writer) close_file_writer(writer);
    
//     MPI_Finalize();
//     return 0;
// }




// OPENMP ONLY VERSION 
// STUDENT NUMBER : 24333718
// STUDENT NAME : SUKHMAN SINGH DHILLON

// #define _GNU_SOURCE
// #include <stdio.h>
// #include <stdlib.h>
// #include <string.h>
// #include <omp.h>
// #include <time.h>
// #include <unistd.h>
// #include <sys/sysinfo.h>
// #include <errno.h>

// // Get available system memory in bytes
// size_t get_available_memory() {
//     struct sysinfo info;
//     if (sysinfo(&info) == 0) {
//         size_t available = info.freeram + info.bufferram;
//         return (size_t)(available * 0.7);
//     }
//     return 8ULL * 1024 * 1024 * 1024;
// }

// // Calculate optimal chunk size based on available memory
// int calculate_chunk_rows(int W, int kH, size_t available_mem) {
//     size_t bytes_per_row = W * sizeof(float) * 2;
//     size_t overlap_bytes = (kH / 2) * W * sizeof(float);
    
//     size_t usable_mem = available_mem - overlap_bytes - (100 * 1024 * 1024);
//     int chunk_rows = usable_mem / bytes_per_row;

//     if (chunk_rows < kH) chunk_rows = kH;
    
//     return chunk_rows;
// }

// typedef struct {
//     float *input_chunk;
//     float *output_chunk;
//     float *overlap_buffer;
//     int chunk_rows;
//     int success;
// } ChunkBuffers;

// ChunkBuffers allocate_chunk_buffers(int initial_chunk_rows, int W, int kH, int out_W, int sH) {
//     ChunkBuffers buffers = {NULL, NULL, NULL, initial_chunk_rows, 0};
//     int min_chunk_rows = kH;
    
//     while (buffers.chunk_rows >= min_chunk_rows) {
//         size_t input_size = (size_t)buffers.chunk_rows * W * sizeof(float);
        
//         // Output size is smaller due to stride
//         int out_chunk_rows = (buffers.chunk_rows + sH - 1) / sH;
//         size_t output_size = (size_t)out_chunk_rows * out_W * sizeof(float);
        
//         size_t overlap_size = (size_t)(kH / 2) * W * sizeof(float);
        
//         printf("Attempting to allocate chunks of %d rows (%.2f MB total)...\n", 
//                buffers.chunk_rows, 
//                (input_size + output_size + overlap_size) / (1024.0 * 1024.0));
        
//         buffers.input_chunk = aligned_alloc(64, input_size);
//         if (!buffers.input_chunk) {
//             buffers.chunk_rows /= 2;
//             continue;
//         }
        
//         buffers.output_chunk = aligned_alloc(64, output_size);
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
        
//         buffers.success = 1;
//         printf("Successfully allocated chunks of %d rows\n", buffers.chunk_rows);
//         break;
//     }
    
//     if (!buffers.success) {
//         fprintf(stderr, "Failed to allocate minimum chunk size\n");
//     }
    
//     return buffers;
// }

// void free_chunk_buffers(ChunkBuffers *buffers) {
//     if (buffers->input_chunk) free(buffers->input_chunk);
//     if (buffers->output_chunk) free(buffers->output_chunk);
//     if (buffers->overlap_buffer) free(buffers->overlap_buffer);
//     buffers->input_chunk = NULL;
//     buffers->output_chunk = NULL;
//     buffers->overlap_buffer = NULL;
// }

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

// void read_chunk(FileReader *reader, float *chunk, int num_rows) {
//     for (int i = 0; i < num_rows && reader->current_row < reader->H; i++) {
//         for (int j = 0; j < reader->W; j++) {
//             if (fscanf(reader->fp, "%f", &chunk[i * reader->W + j]) != 1) {
//                 chunk[i * reader->W + j] = 0.0f;
//             }
//         }
//         reader->current_row++;
//     }
    
//     for (int i = reader->current_row - (reader->current_row - num_rows); i < num_rows; i++) {
//         for (int j = 0; j < reader->W; j++) {
//             chunk[i * reader->W + j] = 0.0f;
//         }
//     }
// }

// void close_file_reader(FileReader *reader) {
//     if (reader) {
//         if (reader->fp) fclose(reader->fp);
//         free(reader);
//     }
// }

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
    
//     writer->buffer_size = 4 * 1024 * 1024;
//     writer->buffer = malloc(writer->buffer_size);
//     writer->buffer_pos = 0;
    
//     return writer;
// }

// void write_row(FileWriter *writer, float *row, int W) {
//     char temp[32];
    
//     for (int j = 0; j < W; j++) {
//         int len = snprintf(temp, sizeof(temp), "%f ", row[j]);
        
//         if (writer->buffer_pos + len + 2 >= writer->buffer_size) {
//             fwrite(writer->buffer, 1, writer->buffer_pos, writer->fp);
//             writer->buffer_pos = 0;
//         }
        
//         memcpy(writer->buffer + writer->buffer_pos, temp, len);
//         writer->buffer_pos += len;
//     }
    
//     writer->buffer[writer->buffer_pos++] = '\n';
// }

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

// void generate_random_chunk(float *chunk, int rows, int cols, unsigned int *seed) {
//     size_t total_elements = (size_t)rows * cols;
    
//     #pragma omp parallel
//     {
//         unsigned int local_seed = *seed + omp_get_thread_num();
//         #pragma omp for schedule(static)
//         for (size_t i = 0; i < total_elements; i++) {
//             chunk[i] = (float)rand_r(&local_seed) / RAND_MAX;
//         }
//     }
// }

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

// float* generate_random_kernel(int kH, int kW) {
//     float *kernel = aligned_alloc(64, kH * kW * sizeof(float));
//     if (!kernel) return NULL;
    
//     unsigned int seed = time(NULL);
//     for (int i = 0; i < kH * kW; i++) {
//         kernel[i] = (float)rand_r(&seed) / RAND_MAX;
//     }
    
//     return kernel;
// }

// // FIXED: Now handles stride properly
// void convolve_chunk(float *input_chunk, float *output_chunk, float *kernel,
//                    int chunk_rows, int W, int kH, int kW,
//                    int global_start_row, int H,
//                    float *overlap_buffer, int has_prev_chunk,
//                    int sH, int sW, int out_W) {
    
//     int padH = kH / 2;
//     int padW = kW / 2;
    
//     // Calculate which output rows this chunk will produce
//     int first_output_row = global_start_row / sH;
    
//     #pragma omp parallel for schedule(dynamic, 8)
//     for (int local_i = 0; local_i < chunk_rows; local_i++) {
//         int global_i = global_start_row + local_i;
//         if (global_i >= H) continue;
        
//         // Only process rows that align with vertical stride
//         if (global_i % sH != 0) continue;
        
//         int out_i = global_i / sH;
//         int local_out_i = out_i - first_output_row;
        
//         for (int j = 0; j < W; j += sW) {  // Step by horizontal stride
//             int out_j = j / sW;
            
//             if (out_j >= out_W) continue;
            
//             size_t out_idx = (size_t)local_out_i * out_W + out_j;
//             float sum = 0.0f;
            
//             // Apply kernel at this strided position
//             for (int m = 0; m < kH; m++) {
//                 for (int n = 0; n < kW; n++) {
//                     int in_row_global = global_i - padH + m;
//                     int in_col = j - padW + n;
                    
//                     if (in_col < 0 || in_col >= W) continue;
                    
//                     if (in_row_global < 0 || in_row_global >= H) {
//                         continue;
//                     } else if (in_row_global < global_start_row && has_prev_chunk) {
//                         int overlap_idx = in_row_global - (global_start_row - padH);
//                         if (overlap_idx >= 0 && overlap_idx < padH) {
//                             size_t idx = (size_t)overlap_idx * W + in_col;
//                             sum += overlap_buffer[idx] * kernel[m * kW + n];
//                         }
//                     } else if (in_row_global >= global_start_row && 
//                               in_row_global < global_start_row + chunk_rows) {
//                         int local_row = in_row_global - global_start_row;
//                         size_t idx = (size_t)local_row * W + in_col;
//                         sum += input_chunk[idx] * kernel[m * kW + n];
//                     }
//                 }
//             }
            
//             output_chunk[out_idx] = sum;
//         }
//     }
// }

// void save_overlap(float *chunk, float *overlap, int chunk_rows, int W, int kH) {
//     int padH = kH / 2;
//     int start_row = chunk_rows - padH;
    
//     if (start_row >= 0 && start_row < chunk_rows) {
//         size_t copy_size = (size_t)padH * W * sizeof(float);
//         size_t offset = (size_t)start_row * W;
//         memcpy(overlap, &chunk[offset], copy_size);
//     }
// }

// int main(int argc, char *argv[]) {
//     char *f_file = NULL, *g_file = NULL, *o_file = NULL;
//     int H = 0, W = 0, kH = 0, kW = 0, sH = 1, sW = 1;
//     float *kernel = NULL;
//     unsigned int seed = time(NULL);
    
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
//         } else if (strcmp(argv[i], "-sH") == 0 && i+1 < argc) {
//             sH = atoi(argv[++i]);
//         } else if (strcmp(argv[i], "-sW") == 0 && i+1 < argc) {
//             sW = atoi(argv[++i]);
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
    
//     if (sH <= 0 || sW <= 0) {
//         fprintf(stderr, "Error: -sH and -sW must be positive integers\n");
//         if (reader) close_file_reader(reader);
//         free(kernel);
//         return 1;
//     }
    
//     // FIXED: Calculate output dimensions with stride
//     int padH = kH / 2;
//     int padW = kW / 2;
//     int out_H = ((H + 2 * padH - kH) / sH) + 1;
//     int out_W = ((W + 2 * padW - kW) / sW) + 1;
    
//     // Simplified for same padding
//     out_H = (H + sH - 1) / sH;
//     out_W = (W + sW - 1) / sW;
    
//     size_t available_mem = get_available_memory();
//     int initial_chunk_rows = calculate_chunk_rows(W, kH, available_mem);

//     if (initial_chunk_rows > H) initial_chunk_rows = H;
    
//     printf("Matrix size: %d x %d\n", H, W);
//     printf("Kernel size: %d x %d\n", kH, kW);
//     printf("Stride: %d x %d\n", sH, sW);
//     printf("Output size: %d x %d\n", out_H, out_W);
//     printf("Available memory: %.2f GB\n", available_mem / (1024.0 * 1024.0 * 1024.0));
//     printf("Threads: %d\n", omp_get_max_threads());
    
//     // FIXED: Allocate buffers with output dimensions
//     ChunkBuffers buffers = allocate_chunk_buffers(initial_chunk_rows, W, kH, out_W, sH);
    
//     if (!buffers.success) {
//         fprintf(stderr, "Error: Unable to allocate memory for processing\n");
//         free(kernel);
//         if (reader) close_file_reader(reader);
//         return 1;
//     }
    
//     printf("Using chunk size: %d rows\n", buffers.chunk_rows);
    
//     // FIXED: Initialize writer with output dimensions
//     FileWriter *writer = NULL;
//     if (o_file) {
//         writer = init_file_writer(o_file, out_H, out_W);
//         if (!writer) {
//             fprintf(stderr, "Error creating output file\n");
//             free(kernel);
//             free_chunk_buffers(&buffers);
//             if (reader) close_file_reader(reader);
//             return 1;
//         }
//     }
    
//     double total_time = 0.0;
    
//     int chunks_processed = 0;
//     int rows_processed = 0;
//     int out_rows_written = 0;
    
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
        
//         // FIXED: Pass stride parameters to convolution
//         double start_time = omp_get_wtime();
//         convolve_chunk(buffers.input_chunk, buffers.output_chunk, kernel,
//                       current_chunk_rows, W, kH, kW,
//                       rows_processed, H,
//                       buffers.overlap_buffer, chunks_processed > 0,
//                       sH, sW, out_W);
//         total_time += omp_get_wtime() - start_time;
        
//         if (rows_processed + current_chunk_rows < H) {
//             save_overlap(buffers.input_chunk, buffers.overlap_buffer, current_chunk_rows, W, kH);
//         }
        
//         // FIXED: Calculate how many output rows this chunk produces
//         int first_out_row = rows_processed / sH;
//         int last_input_row = rows_processed + current_chunk_rows - 1;
//         int last_out_row = last_input_row / sH;
//         int out_rows_this_chunk = last_out_row - first_out_row + 1;
        
//         // Write output
//         if (writer) {
//             for (int i = 0; i < out_rows_this_chunk && out_rows_written < out_H; i++) {
//                 write_row(writer, &buffers.output_chunk[(size_t)i * out_W], out_W);
//                 out_rows_written++;
//             }
//         }
        
//         rows_processed += current_chunk_rows;
//         chunks_processed++;
        
//         if (chunks_processed % 10 == 0 || rows_processed >= H) {
//             printf("Progress: %d/%d input rows processed, %d/%d output rows written\n", 
//                    rows_processed, H, out_rows_written, out_H);
//         }
//     }
    
//     printf("\nProcessing complete!\n");
//     printf("Total chunks: %d\n", chunks_processed);
//     printf("Input: %dx%d, Output: %dx%d (with stride %dx%d)\n", H, W, out_H, out_W, sH, sW);
//     printf("Convolution time: %.6f seconds\n", total_time);
    
//     // Cleanup
//     free(kernel);
//     free_chunk_buffers(&buffers);
//     if (reader) close_file_reader(reader);
//     if (writer) close_file_writer(writer);
    
//     return 0;
// }



// SEQUENTIAL VERSION 
// Sequential Implementation of Convolution with Chunking
// No parallelization - baseline version

// #define _GNU_SOURCE
// #include <stdio.h>
// #include <stdlib.h>
// #include <string.h>
// #include <time.h>
// #include <unistd.h>
// #include <sys/sysinfo.h>
// #include <errno.h>

// // Get available system memory in bytes
// size_t get_available_memory() {
//     struct sysinfo info;
//     if (sysinfo(&info) == 0) {
//         size_t available = info.freeram + info.bufferram;
//         return (size_t)(available * 0.7);
//     }
//     return 8ULL * 1024 * 1024 * 1024;
// }

// // Calculate optimal chunk size based on available memory
// int calculate_chunk_rows(int W, int kH, size_t available_mem) {
//     size_t bytes_per_row = W * sizeof(float) * 2;
//     size_t overlap_bytes = (kH / 2) * W * sizeof(float);
    
//     size_t usable_mem = available_mem - overlap_bytes - (100 * 1024 * 1024);
//     int chunk_rows = usable_mem / bytes_per_row;

//     if (chunk_rows < kH) chunk_rows = kH;
    
//     return chunk_rows;
// }

// typedef struct {
//     float *input_chunk;
//     float *output_chunk;
//     float *overlap_buffer;
//     int chunk_rows;
//     int success;
// } ChunkBuffers;

// ChunkBuffers allocate_chunk_buffers(int initial_chunk_rows, int W, int kH, int out_W, int sH) {
//     ChunkBuffers buffers = {NULL, NULL, NULL, initial_chunk_rows, 0};
//     int min_chunk_rows = kH;
    
//     while (buffers.chunk_rows >= min_chunk_rows) {
//         size_t input_size = (size_t)buffers.chunk_rows * W * sizeof(float);
        
//         int out_chunk_rows = (buffers.chunk_rows + sH - 1) / sH;
//         size_t output_size = (size_t)out_chunk_rows * out_W * sizeof(float);
        
//         size_t overlap_size = (size_t)(kH / 2) * W * sizeof(float);
        
//         printf("Attempting to allocate chunks of %d rows (%.2f MB total)...\n", 
//                buffers.chunk_rows, 
//                (input_size + output_size + overlap_size) / (1024.0 * 1024.0));
        
//         buffers.input_chunk = aligned_alloc(64, input_size);
//         if (!buffers.input_chunk) {
//             buffers.chunk_rows /= 2;
//             continue;
//         }
        
//         buffers.output_chunk = aligned_alloc(64, output_size);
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
        
//         buffers.success = 1;
//         printf("Successfully allocated chunks of %d rows\n", buffers.chunk_rows);
//         break;
//     }
    
//     if (!buffers.success) {
//         fprintf(stderr, "Failed to allocate minimum chunk size\n");
//     }
    
//     return buffers;
// }

// void free_chunk_buffers(ChunkBuffers *buffers) {
//     if (buffers->input_chunk) free(buffers->input_chunk);
//     if (buffers->output_chunk) free(buffers->output_chunk);
//     if (buffers->overlap_buffer) free(buffers->overlap_buffer);
//     buffers->input_chunk = NULL;
//     buffers->output_chunk = NULL;
//     buffers->overlap_buffer = NULL;
// }

// typedef struct {
//     FILE *fp;
//     int H, W;
//     int current_row;
// } FileReader;

// FileReader* init_file_reader(const char *filename, int *H, int *W) {
//     FileReader *reader = calloc(1, sizeof(FileReader));
//     reader->fp = fopen(filename, "r");
//     if (!reader->fp) {
//         free(reader);
//         return NULL;
//     }
    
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

// void read_chunk(FileReader *reader, float *chunk, int num_rows) {
//     for (int i = 0; i < num_rows && reader->current_row < reader->H; i++) {
//         for (int j = 0; j < reader->W; j++) {
//             if (fscanf(reader->fp, "%f", &chunk[i * reader->W + j]) != 1) {
//                 chunk[i * reader->W + j] = 0.0f;
//             }
//         }
//         reader->current_row++;
//     }
    
//     for (int i = reader->current_row - (reader->current_row - num_rows); i < num_rows; i++) {
//         for (int j = 0; j < reader->W; j++) {
//             chunk[i * reader->W + j] = 0.0f;
//         }
//     }
// }

// void close_file_reader(FileReader *reader) {
//     if (reader) {
//         if (reader->fp) fclose(reader->fp);
//         free(reader);
//     }
// }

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
    
//     writer->buffer_size = 4 * 1024 * 1024;
//     writer->buffer = malloc(writer->buffer_size);
//     writer->buffer_pos = 0;
    
//     return writer;
// }

// void write_row(FileWriter *writer, float *row, int W) {
//     char temp[32];
    
//     for (int j = 0; j < W; j++) {
//         int len = snprintf(temp, sizeof(temp), "%f ", row[j]);
        
//         if (writer->buffer_pos + len + 2 >= writer->buffer_size) {
//             fwrite(writer->buffer, 1, writer->buffer_pos, writer->fp);
//             writer->buffer_pos = 0;
//         }
        
//         memcpy(writer->buffer + writer->buffer_pos, temp, len);
//         writer->buffer_pos += len;
//     }
    
//     writer->buffer[writer->buffer_pos++] = '\n';
// }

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

// void generate_random_chunk(float *chunk, int rows, int cols, unsigned int *seed) {
//     size_t total_elements = (size_t)rows * cols;
    
//     // Sequential generation
//     for (size_t i = 0; i < total_elements; i++) {
//         chunk[i] = (float)rand_r(seed) / RAND_MAX;
//     }
// }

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

// float* generate_random_kernel(int kH, int kW) {
//     float *kernel = aligned_alloc(64, kH * kW * sizeof(float));
//     if (!kernel) return NULL;
    
//     unsigned int seed = time(NULL);
//     for (int i = 0; i < kH * kW; i++) {
//         kernel[i] = (float)rand_r(&seed) / RAND_MAX;
//     }
    
//     return kernel;
// }

// // Sequential convolution function
// void convolve_chunk(float *input_chunk, float *output_chunk, float *kernel,
//                    int chunk_rows, int W, int kH, int kW,
//                    int global_start_row, int H,
//                    float *overlap_buffer, int has_prev_chunk,
//                    int sH, int sW, int out_W) {
    
//     int padH = kH / 2;
//     int padW = kW / 2;
    
//     int first_output_row = global_start_row / sH;
    
//     // Sequential loop - no parallelization
//     for (int local_i = 0; local_i < chunk_rows; local_i++) {
//         int global_i = global_start_row + local_i;
//         if (global_i >= H) continue;
        
//         if (global_i % sH != 0) continue;
        
//         int out_i = global_i / sH;
//         int local_out_i = out_i - first_output_row;
        
//         for (int j = 0; j < W; j += sW) {
//             int out_j = j / sW;
            
//             if (out_j >= out_W) continue;
            
//             size_t out_idx = (size_t)local_out_i * out_W + out_j;
//             float sum = 0.0f;
            
//             for (int m = 0; m < kH; m++) {
//                 for (int n = 0; n < kW; n++) {
//                     int in_row_global = global_i - padH + m;
//                     int in_col = j - padW + n;
                    
//                     if (in_col < 0 || in_col >= W) continue;
                    
//                     if (in_row_global < 0 || in_row_global >= H) {
//                         continue;
//                     } else if (in_row_global < global_start_row && has_prev_chunk) {
//                         int overlap_idx = in_row_global - (global_start_row - padH);
//                         if (overlap_idx >= 0 && overlap_idx < padH) {
//                             size_t idx = (size_t)overlap_idx * W + in_col;
//                             sum += overlap_buffer[idx] * kernel[m * kW + n];
//                         }
//                     } else if (in_row_global >= global_start_row && 
//                               in_row_global < global_start_row + chunk_rows) {
//                         int local_row = in_row_global - global_start_row;
//                         size_t idx = (size_t)local_row * W + in_col;
//                         sum += input_chunk[idx] * kernel[m * kW + n];
//                     }
//                 }
//             }
            
//             output_chunk[out_idx] = sum;
//         }
//     }
// }

// void save_overlap(float *chunk, float *overlap, int chunk_rows, int W, int kH) {
//     int padH = kH / 2;
//     int start_row = chunk_rows - padH;
    
//     if (start_row >= 0 && start_row < chunk_rows) {
//         size_t copy_size = (size_t)padH * W * sizeof(float);
//         size_t offset = (size_t)start_row * W;
//         memcpy(overlap, &chunk[offset], copy_size);
//     }
// }

// // Simple timing function
// double get_time() {
//     struct timespec ts;
//     clock_gettime(CLOCK_MONOTONIC, &ts);
//     return ts.tv_sec + ts.tv_nsec / 1e9;
// }

// int main(int argc, char *argv[]) {
//     char *f_file = NULL, *g_file = NULL, *o_file = NULL;
//     int H = 0, W = 0, kH = 0, kW = 0, sH = 1, sW = 1;
//     float *kernel = NULL;
//     unsigned int seed = time(NULL);
    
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
//         } else if (strcmp(argv[i], "-sH") == 0 && i+1 < argc) {
//             sH = atoi(argv[++i]);
//         } else if (strcmp(argv[i], "-sW") == 0 && i+1 < argc) {
//             sW = atoi(argv[++i]);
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
    
//     if (sH <= 0 || sW <= 0) {
//         fprintf(stderr, "Error: -sH and -sW must be positive integers\n");
//         if (reader) close_file_reader(reader);
//         free(kernel);
//         return 1;
//     }
    
//     // Calculate output dimensions with stride
//     int out_H = (H + sH - 1) / sH;
//     int out_W = (W + sW - 1) / sW;
    
//     size_t available_mem = get_available_memory();
//     int initial_chunk_rows = calculate_chunk_rows(W, kH, available_mem);

//     if (initial_chunk_rows > H) initial_chunk_rows = H;
    
//     printf("Matrix size: %d x %d\n", H, W);
//     printf("Kernel size: %d x %d\n", kH, kW);
//     printf("Stride: %d x %d\n", sH, sW);
//     printf("Output size: %d x %d\n", out_H, out_W);
//     printf("Available memory: %.2f GB\n", available_mem / (1024.0 * 1024.0 * 1024.0));
//     printf("Mode: Sequential (no parallelization)\n");
    
//     ChunkBuffers buffers = allocate_chunk_buffers(initial_chunk_rows, W, kH, out_W, sH);
    
//     if (!buffers.success) {
//         fprintf(stderr, "Error: Unable to allocate memory for processing\n");
//         free(kernel);
//         if (reader) close_file_reader(reader);
//         return 1;
//     }
    
//     printf("Using chunk size: %d rows\n", buffers.chunk_rows);
    
//     FileWriter *writer = NULL;
//     if (o_file) {
//         writer = init_file_writer(o_file, out_H, out_W);
//         if (!writer) {
//             fprintf(stderr, "Error creating output file\n");
//             free(kernel);
//             free_chunk_buffers(&buffers);
//             if (reader) close_file_reader(reader);
//             return 1;
//         }
//     }
    
//     double total_time = 0.0;
    
//     int chunks_processed = 0;
//     int rows_processed = 0;
//     int out_rows_written = 0;
    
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
        
//         double start_time = get_time();
//         convolve_chunk(buffers.input_chunk, buffers.output_chunk, kernel,
//                       current_chunk_rows, W, kH, kW,
//                       rows_processed, H,
//                       buffers.overlap_buffer, chunks_processed > 0,
//                       sH, sW, out_W);
//         total_time += get_time() - start_time;
        
//         if (rows_processed + current_chunk_rows < H) {
//             save_overlap(buffers.input_chunk, buffers.overlap_buffer, current_chunk_rows, W, kH);
//         }
        
//         int first_out_row = rows_processed / sH;
//         int last_input_row = rows_processed + current_chunk_rows - 1;
//         int last_out_row = last_input_row / sH;
//         int out_rows_this_chunk = last_out_row - first_out_row + 1;
        
//         // Write output
//         if (writer) {
//             for (int i = 0; i < out_rows_this_chunk && out_rows_written < out_H; i++) {
//                 write_row(writer, &buffers.output_chunk[(size_t)i * out_W], out_W);
//                 out_rows_written++;
//             }
//         }
        
//         rows_processed += current_chunk_rows;
//         chunks_processed++;
        
//         if (chunks_processed % 10 == 0 || rows_processed >= H) {
//             printf("Progress: %d/%d input rows processed, %d/%d output rows written\n", 
//                    rows_processed, H, out_rows_written, out_H);
//         }
//     }
    
//     printf("\nProcessing complete!\n");
//     printf("Total chunks: %d\n", chunks_processed);
//     printf("Input: %dx%d, Output: %dx%d (with stride %dx%d)\n", H, W, out_H, out_W, sH, sW);
//     printf("Convolution time: %.6f seconds\n", total_time);
    
//     // Cleanup
//     free(kernel);
//     free_chunk_buffers(&buffers);
//     if (reader) close_file_reader(reader);
//     if (writer) close_file_writer(writer);
    
//     return 0;
// }