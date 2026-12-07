// Each four-way K-split keeps the eight-route path's FP32 reduction order.
// Both eight-route fragments use the same expert weights and scales.
template<bool GateUp>
__device__ __forceinline__ void project_routes16(
    const int* owners, const int* routes,
    const uint4* weights, const uint32_t* scales, const float* global,
    const uint4* up, const uint32_t* up_scales, const float* up_global,
    const uint8_t* input, const uint8_t* input_scales, const float* input_global,
    bf16* output, int width, int out_width, int routes_per_input) {
    constexpr int splits = 4;
    const int stripe_warps = blockDim.x / (32 * splits);
    const int stripe_count = (out_width / 16 + stripe_warps - 1) / stripe_warps;
    // Adjacent route tiles often share an expert. Visit their matching output
    // stripes consecutively so those CTAs can reuse the same weight fragments.
    constexpr int tiles_per_group = 4;
    const int tile_count = gridDim.x / stripe_count;
    const int group = blockIdx.x / (tiles_per_group * stripe_count);
    const int local = blockIdx.x % (tiles_per_group * stripe_count);
    const int first_tile = group * tiles_per_group;
    const int group_size = min(tiles_per_group, tile_count - first_tile);
    const int tile = first_tile + local % group_size;
    const int stripe = local / group_size;
    const int expert = owners[tile];
    if (expert < 0) return;
    const int* tile_routes = routes + 16 * tile;
    const int octets = 1 + (tile_routes[8] >= 0);
    const int lane = threadIdx.x & 31, row = lane / 4, part = lane % 4;
    const int split = threadIdx.x / 32 % splits;
    const int m = 16 * (stripe * stripe_warps + threadIdx.x / (32 * splits));
    const size_t weight_tile = ((size_t(expert) * out_width + (m < out_width ? m : 0))/16) * (width/64);
    size_t input_rows[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int slot = tile_routes[j*8 + row];
        input_rows[j] = (slot < 0 ? 0 : slot) / routes_per_input;
    }
    float4 acc[2] = {}, acc_up[2] = {};
    for (int k = split; k < width/64; k += splits) {
        const size_t fragment = weight_tile + k;
        const size_t wi = fragment*32 + lane, si = fragment*16 + row + 8*(part & 1);
        uint4 a = weights[wi], b;
        uint32_t sa = scales[si], sb;
        if constexpr (GateUp) { b = up[wi]; sb = up_scales[si]; }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (j == 1 && octets == 1) break;
            const uint8_t* x = input + input_rows[j]*(width/2) + part*4 + k*32;
            const uint8_t* xs = input_scales + input_rows[j]*(width/16) + k*4;
            const uint32_t x0 = word(x), x1 = word(x+16), sx = word(xs);
            apply_mma(acc[j], a, x0, x1, sa, sx);
            if constexpr (GateUp) apply_mma(acc_up[j], b, x0, x1, sb, sx);
        }
    }
    __shared__ float4 gate_parts[256], up_parts[GateUp ? 256 : 1];
    const float g = global[expert] * input_global[expert];
    float u = 0;
    if constexpr (GateUp) u = up_global[expert] * input_global[expert];
    for (int j = 0; j < octets; ++j) {
        float4 result = acc[j], result_up = acc_up[j];
        gate_parts[threadIdx.x] = result;
        if constexpr (GateUp) up_parts[threadIdx.x] = result_up;
        __syncthreads();
        if (split == 0 && m < out_width) {
            #pragma unroll
            for (int v = 1; v < splits; ++v) {
                const float4 t = gate_parts[threadIdx.x + 32*v];
                result.x += t.x; result.y += t.y; result.z += t.z; result.w += t.w;
                if constexpr (GateUp) {
                    const float4 p = up_parts[threadIdx.x + 32*v];
                    result_up.x += p.x; result_up.y += p.y; result_up.z += p.z; result_up.w += p.w;
                }
            }
            const int a = tile_routes[8*j + 2*part], b = tile_routes[8*j + 2*part+1];
            if (a >= 0) {
                bf16* y = output + size_t(a)*out_width + m + row;
                if constexpr (GateUp) {
                    y[0] = activate(result.x*g, result_up.x*u); y[8] = activate(result.z*g, result_up.z*u);
                } else { y[0] = __float2bfloat16_rn(result.x*g); y[8] = __float2bfloat16_rn(result.z*g); }
            }
            if (b >= 0) {
                bf16* y = output + size_t(b)*out_width + m + row;
                if constexpr (GateUp) {
                    y[0] = activate(result.y*g, result_up.y*u); y[8] = activate(result.w*g, result_up.w*u);
                } else { y[0] = __float2bfloat16_rn(result.y*g); y[8] = __float2bfloat16_rn(result.w*g); }
            }
        }
        __syncthreads();
    }
}
extern "C" __global__ void qmoe_gate_up16_token_swiglu(const int* owners,const int* routes,
    const uint4* gate,const uint32_t* gs,const float* gg,const uint4* up,const uint32_t* us,
    const float* ug,const uint8_t* x,const uint8_t* xs,const float* ag,bf16* out,
    int width,int cols,int top) {
    project_routes16<true>(owners,routes,gate,gs,gg,up,us,ug,x,xs,ag,out,width,cols,top);
}
extern "C" __global__ void qmoe_nvfp4_fragments16(const int* owners,const int* routes,
    const uint4* down,const uint32_t* ds,const float* dg,const uint8_t* x,
    const uint8_t* xs,const float* ag,bf16* out,int width,int cols) {
    project_routes16<false>(owners,routes,down,ds,dg,nullptr,nullptr,nullptr,x,xs,ag,out,width,cols,1);
}
