// What the model does to its numbers between two matrix products, one command a step.
//
// PyTorch sends a command for every addition and product, and each reads and writes the
// whole batch. Here one command does all of a step.
//
// The encoder's commands round after each operation as PyTorch's separate ones do, so
// the bits are the same: float16 is widened, computed in float32 and rounded back. The
// compiler must not merge a product with a sum (-fmad=false). A function of one float16
// number is a table of its 65,536 answers, which PyTorch itself filled.
//
// A block takes 256 columns of a row; a row is a frame of a piece.

typedef unsigned short half;  // the bits of a float16

#ifdef __CUDACC__
#define KERNEL(name) extern "C" __global__ void name
#define DEVICE __device__ __forceinline__
#define ROW blockIdx.x
#define COLUMN (blockIdx.y * blockDim.x + threadIdx.x)
// For a command whose threads work together: what they share, and a part of the work
// that all of them end before the next one begins.
#define SHARED __shared__
#define THREADS \
    for (int thread = threadIdx.x, once = 1; once; once = 0, __syncthreads())

DEVICE float wide(half bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

DEVICE half narrow(float value) {
    half bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}
#endif

// The first layer of a stack computes in float16, the others in float32.
DEVICE float rounded(float value, int coarse) {
    return coarse ? wide(narrow(value)) : value;
}

// A convolution's bias: PyTorch adds it after the card has rounded the product.
DEVICE half plus(half value, half bias) { return narrow(wide(value) + wide(bias)); }

// 1 / sqrt(mean + eps) of a row, as RMSNormTorch has it.
DEVICE float root(const void* mean, const float* roots, int row, int coarse) {
    if (coarse) return roots[((const half*)mean)[row]];
    return rsqrtf(((const float*)mean)[row] + 1e-6f);
}

DEVICE void square(void* squares, long at, float value, int coarse) {
    if (coarse) {
        ((half*)squares)[at] = narrow(value * value);
    } else {
        ((float*)squares)[at] = value * value;
    }
}

// The activation after a linear layer.
KERNEL(activate)(half* x, const half* table, int width) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    half* place = x + (long)row * width + column;
    *place = table[*place];
}

// The same after a convolution over (pieces, channels, frames, bins): a row is a channel.
// Frames after the end of a piece become zeros.
KERNEL(activate_maps)(half* x, const half* bias, const half* table, const half* valid,
                      int channels, int frames, int bins) {
    int row = ROW, column = COLUMN, width = frames * bins;
    if (column >= width) return;
    half* place = x + (long)row * width + column;
    half value = table[plus(*place, bias[row % channels])];
    if (valid) {
        long frame = (long)(row / channels) * frames + column / bins;
        value = narrow(wide(value) * wide(valid[frame]));
    }
    *place = value;
}

// A stack begins: its input scaled, and what of it goes past the layers.
KERNEL(enter)(const half* projected, float* x, half* input, half* squares, float* bypass,
              float scale, float share, int width) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    long at = (long)row * width + column;
    float value = wide(projected[at]);
    bypass[at] = wide(narrow(share * value));
    value = wide(narrow(scale * value));
    x[at] = value;
    input[at] = narrow(value);
    square(squares, at, value, 1);
}

// What a module gave joins the stream, and the stream becomes the next module's input.
KERNEL(join)(const float* x, const half* given, float* sum, half* input, int width,
             int coarse) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    long at = (long)row * width + column;
    float value = rounded(x[at] + wide(given[at]), coarse);
    sum[at] = value;
    input[at] = narrow(value);
}

KERNEL(normalize)(const float* x, const void* mean, const float* roots, const half* scale,
                  half* input, int width, int coarse) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    long at = (long)row * width + column;
    float value = x[at] * root(mean, roots, row, coarse);
    input[at] = narrow(value * wide(scale[column]));
}

// Rotary positions, in place. width: 2 x heads x size, the queries and the keys of a
// frame; a column is a pair of numbers of one head.
KERNEL(rotate)(half* x, const half* cosines, const half* sines, int frames, int width,
               int pairs) {
    int row = ROW, column = COLUMN;
    if (column >= width / 2) return;
    half* place = x + (long)row * width + 2 * column;
    int turn = row % frames * pairs + column % pairs;
    float first = wide(place[0]), second = wide(place[1]);
    float cosine = wide(cosines[turn]), sine = wide(sines[turn]);
    place[0] = narrow(wide(narrow(first * cosine)) - wide(narrow(second * sine)));
    place[1] = narrow(wide(narrow(first * sine)) + wide(narrow(second * cosine)));
}

// x * sigmoid(gate), in place. The rows of both may be parts of longer ones.
KERNEL(gate)(half* x, int stride, const half* gates, int gate_stride,
             const half* sigmoid, int width) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    half* place = x + (long)row * stride + column;
    half open = sigmoid[gates[(long)row * gate_stride + column]];
    *place = narrow(wide(*place) * wide(open));
}

// The input of the convolution, frame by frame for the mean and channel by channel for
// the convolution itself. valid: 1 for the frames of the piece; none if all are.
KERNEL(part)(const half* x, const half* valid, half* by_frame, half* by_channel,
             int frames, int width) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    half bits = x[(long)row * 2 * width + column];
    if (valid) bits = narrow(wide(bits) * wide(valid[row]));
    int piece = row / frames, frame = row % frames;
    by_frame[(long)row * width + column] = bits;
    by_channel[((long)piece * width + column) * frames + frame] = bits;
}

// The end of the convolution: its own output, the mean of the piece, the gate, and the
// activation. counts: the frames of each piece. out: channel by channel.
KERNEL(finish)(const half* convolved, const half* bias, const half* sums,
               const float* counts, const half* weights, const half* x,
               const half* sigmoid, const half* table, half* out, int frames,
               int width) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    int piece = row / frames, frame = row % frames;
    float mean = wide(narrow(wide(sums[(long)row * width + column]) / counts[piece]));
    mean = wide(narrow(mean * wide(weights[column])));
    long at = ((long)piece * width + column) * frames + frame;
    float value = wide(narrow(wide(plus(convolved[at], bias[column])) + mean));
    half open = sigmoid[x[(long)row * 2 * width + width + column]];
    out[at] = table[narrow(value * wide(open))];
}

// The end of a layer: a quarter of the way from its input to what the modules made.
KERNEL(settle)(float* x, const float* start, const half* given, void* squares,
               int width, int coarse) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    long at = (long)row * width + column;
    float value = rounded(x[at] + wide(given[at]), coarse);
    value = rounded(value - start[at], coarse);
    value = rounded(0.25f * value, coarse);
    value = rounded(start[at] + value, coarse);
    x[at] = value;
    square(squares, at, value, coarse);
}

// The layer's norm, the language's shift, and the layer's share in the output of the
// stack. Then x is the next layer's input. film: (pieces, 2 x width), or none.
KERNEL(leave)(float* x, const void* mean, const float* roots, const half* scale,
              const half* film, half* input, float* squares, float* bypass, float share,
              int frames, int width, int coarse) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    long at = (long)row * width + column;
    float value = x[at] * root(mean, roots, row, coarse);
    value = value * wide(scale[column]);
    if (film) {
        const half* language = film + (long)(row / frames) * 2 * width + column;
        value = value * wide(narrow(wide(*language) + 1.0f));
        value = value + wide(language[width]);
    }
    x[at] = value;
    input[at] = narrow(value);
    square(squares, at, value, 0);
    float part = share * value;
    bypass[at] = bypass[at] + part;
}

// The search (search.py). Its numbers are float32, its places and labels int64.

typedef long long place;

// What the joint network reads: a frame with the prediction, and nothing below zero. A
// row is a frame of the window of a piece; the window starts a frame early.
KERNEL(look)(const float* room, const place* first, const place* last,
             const place* position, const float* predicted, const float* bias,
             float* joined, int window, int width, int stride) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    int piece = row / window;
    place frame = position[piece] + row % window - 1;
    frame = frame < 0 ? 0 : frame > *last ? *last : frame;
    float value = room[(first[piece] + frame) * width + column];
    value += predicted[(long)piece * stride + column] + bias[column];
    joined[(long)row * width + column] = value > 0.0f ? value : 0.0f;
}

struct Best {
    float first, second, third;
    int label, runner_up;
};

DEVICE void take(Best* best, float score, int label) {
    if (score > best->first) {
        best->third = best->second;
        best->second = best->first;
        best->runner_up = best->label;
        best->first = score;
        best->label = label;
    } else if (score > best->second) {
        best->third = best->second;
        best->second = score;
        best->runner_up = label;
    } else if (score > best->third) {
        best->third = score;
    }
}

// The three best scores of a row, and the labels of the first two. A thread reads every
// 256th label. Then sixteen threads take the best of sixteen, and one the best of those.
KERNEL(choose)(const float* scores, const float* bias, float* best, place* labels,
               int classes) {
    SHARED Best kept[256];
    int row = ROW;
    THREADS {
        Best mine = {-3e38f, -3e38f, -3e38f, 0, 0};  // below any score
        for (int label = thread; label < classes; label += 256)
            take(&mine, scores[(long)row * classes + label] + bias[label], label);
        kept[thread] = mine;
    }
    for (int near = 1; near < 256; near *= 16) {
        THREADS {
            if (thread % (16 * near)) continue;
            Best mine = kept[thread];
            for (int other = 1; other < 16; ++other) {
                Best theirs = kept[thread + other * near];
                take(&mine, theirs.first, theirs.label);
                take(&mine, theirs.second, theirs.runner_up);
                take(&mine, theirs.third, 0);
            }
            kept[thread] = mine;
        }
    }
    THREADS {
        if (thread) continue;
        best[3 * row] = kept[0].first;
        best[3 * row + 1] = kept[0].second;
        best[3 * row + 2] = kept[0].third;
        labels[2 * row] = kept[0].label;
        labels[2 * row + 1] = kept[0].runner_up;
    }
}

DEVICE float sigmoid(float value) { return 1.0f / (1.0f + expf(-value)); }

// The end of a step: which label the window says and where the next one starts, as
// decoding.Walk has it; then the LSTM takes the label. A row is a piece, a column a cell
// of the LSTM. entries: what a label gives to its gates; after: what the state gives to
// the joint network, then to the gates.
KERNEL(say)(const float* best, const place* labels, const place* lengths,
            const float* noise, const float* entries, const float* after,
            const place* position, const place* repeats, place* next_position,
            place* next_repeats, float* hidden, float* cell, place* ahead, bool* found,
            place* token, bool* full, int window, int blank, int max_symbols, int width,
            int joint) {
    int row = ROW, column = COLUMN;
    if (column >= width) return;
    // The window without the frames on both sides of it.
    int size = window - 2;
    best += (long)row * window * 3;
    labels += (long)row * window * 2;
    place left = lengths[row] - position[row];
    int at = 0;
    while (at < size && (at >= left || labels[2 * at + 2] == blank)) ++at;
    bool said = at < size;
    place label = said ? labels[2 * at + 2] : blank;
    // A tie in the last frame waits: the next window shows what comes after it.
    if (!said && size <= left && best[3 * size] - best[3 * size + 1] < *noise) --at;
    if (column == 0) {
        place count = !said ? 0 : at > 0 ? 1 : repeats[row] + 1;
        bool most = count >= max_symbols;
        next_position[row] = position[row] + at + most;
        next_repeats[row] = most ? 0 : count;
        ahead[row] = at;
        found[row] = said;
        token[row] = label;
        full[row] = most;
    }
    if (!said) return;
    const float* entry = entries + label * 4 * width + column;
    const float* state = after + (long)row * (joint + 4 * width) + joint + column;
    float input = sigmoid(entry[0] + state[0]);
    float forget = sigmoid(entry[width] + state[width]);
    float fresh = tanhf(entry[2 * width] + state[2 * width]);
    float output = sigmoid(entry[3 * width] + state[3 * width]);
    long number = (long)row * width + column;
    cell[number] = forget * cell[number] + input * fresh;
    hidden[number] = output * tanhf(cell[number]);
}
